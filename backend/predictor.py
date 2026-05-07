"""
DisasterSense AI - Model Inference Engine
Supports Groq LLM (LLaMA) and fine-tuned BERT predictors.
"""

import json
import time
import spacy
import numpy as np
from pathlib import Path

from config import GROQ_API_KEY

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVE_DIR = PROJECT_ROOT / "models" / "saved"

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    nlp = None

RESOURCE_KEYWORDS = [
    "water", "food", "shelter", "medicine", "medical", "ambulance",
    "rescue", "helicopter", "boat", "tent", "blanket", "clothing",
    "fuel", "generator", "electricity", "power", "communication",
    "transport", "volunteer", "doctor", "nurse", "blood", "oxygen",
]

SYSTEM_PROMPT = """You are a disaster classification AI. Given a text (tweet or news snippet), classify it and respond ONLY with a valid JSON object — no explanation, no markdown, no extra text.

JSON format:
{
  "disaster_type": "<one of: Flood, Earthquake, Fire, Cyclone, Landslide, Non-disaster>",
  "urgency": "<one of: Critical, High, Medium, Low>",
  "confidence": <float between 0.0 and 1.0>,
  "location": "<extracted location or empty string>",
  "resources": [<list of needed resources as strings, or empty list>]
}

Rules:
- disaster_type must be exactly one of the 6 options
- urgency: Critical = life-threatening/deaths/trapped, High = injuries/evacuations, Medium = warnings/alerts, Low = minor/contained/non-disaster
- confidence: how confident you are (0.0-1.0)
- location: any city, region, country mentioned
- resources: only if explicitly mentioned (water, food, rescue, medical, etc.)"""


def _extract_location(text: str) -> str:
    if nlp is None:
        return ""
    doc = nlp(text)
    locations = [ent.text for ent in doc.ents if ent.label_ in ("GPE", "LOC", "FAC")]
    return ", ".join(locations) if locations else ""


def _extract_resources(text: str) -> list:
    text_lower = text.lower()
    return [kw for kw in RESOURCE_KEYWORDS if kw in text_lower]


def _keyword_fallback(text: str) -> dict:
    """Keyword-based fallback prediction (used when no model is available)."""
    text_lower = text.lower()
    disaster_keywords = {
        "Flood": ["flood", "flooding", "deluge", "submerged"],
        "Earthquake": ["earthquake", "quake", "tremor", "seismic"],
        "Fire": ["fire", "wildfire", "blaze", "burning", "inferno"],
        "Cyclone": ["cyclone", "hurricane", "typhoon", "storm", "tornado"],
        "Landslide": ["landslide", "mudslide", "avalanche"],
    }
    urgency_keywords = {
        "Critical": [
            "dead", "death", "deaths", "died", "die", "fatalities", "fatality",
            "killed", "kills", "perished", "trapped", "buried", "collapse",
            "collapsed", "destroyed", "devastated", "emergency", "sos",
            "casualties", "casualty", "missing", "survivor", "survivors",
        ],
        "High": [
            "injured", "injuries", "damage", "damaged", "evacuate", "evacuation",
            "warning", "severe", "danger", "dangerous", "rescue", "stranded",
            "homeless", "displaced", "critical", "urgent",
        ],
        "Medium": ["alert", "watch", "advisory", "caution", "risk", "threat", "reported"],
    }

    disaster_type = "Non-disaster"
    for dtype, kws in disaster_keywords.items():
        if any(kw in text_lower for kw in kws):
            disaster_type = dtype
            break

    urgency = "Low"
    if disaster_type != "Non-disaster":
        for level, kws in urgency_keywords.items():
            if any(kw in text_lower for kw in kws):
                urgency = level
                break
        if urgency == "Low":
            urgency = "Medium"

    confidence_map = {"Critical": 0.88, "High": 0.82, "Medium": 0.74, "Low": 0.65}
    confidence = confidence_map.get(urgency, 0.70)

    return {
        "disaster_type": disaster_type,
        "urgency": urgency,
        "confidence": confidence,
        "location": "",
        "resources": [],
    }


# ============================================================
# BERT Predictor
# ============================================================

def _build_bert_model(num_disaster_classes: int, num_urgency_classes: int):
    """
    Build DisasterBERT without downloading anything.
    BertConfig() defaults to bert-base-uncased architecture.
    All weights (BERT encoder + heads) are loaded from our saved state dict.
    """
    import torch.nn as nn
    from transformers import BertConfig, BertModel

    config = BertConfig()          # bert-base-uncased defaults: hidden=768, layers=12
    hidden_size = config.hidden_size   # 768

    class DisasterBERT(nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = BertModel(config)   # random init — weights overwritten by state dict
            self.disaster_head = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(hidden_size, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_disaster_classes),
            )
            self.urgency_head = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(hidden_size, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_urgency_classes),
            )

        def forward(self, input_ids, attention_mask):
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            cls_output = outputs.last_hidden_state[:, 0, :]
            return self.disaster_head(cls_output), self.urgency_head(cls_output)

    return DisasterBERT()


class BERTPredictor:
    """Loads fine-tuned BERT from models/saved/ and runs inference."""

    def __init__(self):
        self.loaded = False
        self.model = None
        self.tokenizer = None
        self.disaster_encoder = None
        self.urgency_encoder = None
        self.device = None
        self.max_seq_len = 128
        self._load()

    def _load(self):
        try:
            import torch
            import pickle
            from transformers import BertTokenizer

            config_path = SAVE_DIR / "bert_config.json"
            if not config_path.exists():
                print("[BERT] bert_config.json not found — BERT predictor disabled.")
                return

            with open(config_path) as f:
                cfg = json.load(f)

            with open(SAVE_DIR / "disaster_encoder.pkl", "rb") as f:
                self.disaster_encoder = pickle.load(f)
            with open(SAVE_DIR / "urgency_encoder.pkl", "rb") as f:
                self.urgency_encoder = pickle.load(f)

            self.tokenizer = BertTokenizer.from_pretrained(str(SAVE_DIR / "bert_tokenizer"))
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.max_seq_len = cfg.get("max_seq_len", 128)

            # Build architecture from scratch — no HuggingFace download required
            self.model = _build_bert_model(
                num_disaster_classes=cfg["num_disaster_classes"],
                num_urgency_classes=cfg["num_urgency_classes"],
            ).to(self.device)

            # Load fine-tuned weights (includes BERT encoder + both heads)
            state = torch.load(str(SAVE_DIR / "bert_model.pt"), map_location=self.device)
            self.model.load_state_dict(state)
            self.model.eval()

            self.loaded = True
            print(f"[BERT] Fine-tuned model loaded on {self.device}.")
        except Exception as e:
            import traceback
            print(f"[BERT] Load error: {e}")
            traceback.print_exc()

    def predict(self, text: str) -> dict:
        if not self.loaded:
            result = _keyword_fallback(text)
        else:
            result = self._infer([text])[0]

        if not result.get("location"):
            result["location"] = _extract_location(text)
        if not result.get("resources"):
            result["resources"] = _extract_resources(text)

        return result

    def batch_predict(self, texts: list) -> list:
        """Batch BERT inference — processes all texts at once for efficiency."""
        if not self.loaded:
            results = []
            for text in texts:
                r = _keyword_fallback(text)
                r["location"] = _extract_location(text)
                r["resources"] = _extract_resources(text)
                results.append(r)
            return results

        results = self._infer(texts)
        for i, text in enumerate(texts):
            if not results[i].get("location"):
                results[i]["location"] = _extract_location(text)
            if not results[i].get("resources"):
                results[i]["resources"] = _extract_resources(text)
        return results

    def _infer(self, texts: list) -> list:
        import torch

        CHUNK = 32
        all_dis_probs, all_urg_probs = [], []

        for i in range(0, len(texts), CHUNK):
            chunk = [str(t) for t in texts[i: i + CHUNK]]  # ensure plain strings
            enc = self.tokenizer(
                chunk,
                max_length=self.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                dis_logits, urg_logits = self.model(
                    enc["input_ids"].to(self.device),
                    enc["attention_mask"].to(self.device),
                )
            all_dis_probs.append(torch.softmax(dis_logits, dim=1).cpu().numpy())
            all_urg_probs.append(torch.softmax(urg_logits, dim=1).cpu().numpy())

        dis_probs = np.concatenate(all_dis_probs)
        urg_probs = np.concatenate(all_urg_probs)

        results = []
        for j in range(len(texts)):
            dis_idx = int(dis_probs[j].argmax())
            urg_idx = int(urg_probs[j].argmax())
            results.append({
                "disaster_type": str(self.disaster_encoder.classes_[dis_idx]),
                "urgency": str(self.urgency_encoder.classes_[urg_idx]),
                "confidence": round(float(dis_probs[j][dis_idx]), 4),
                "location": "",
                "resources": [],
            })
        return results


# ============================================================
# LLM Predictor (Groq / LLaMA)
# ============================================================

class DisasterPredictor:
    """Predictor using Groq API with Llama 3.3 70b Versatile."""

    def __init__(self, **kwargs):
        self.loaded = False
        self.client = None
        self._init_groq()

    def _init_groq(self):
        if not GROQ_API_KEY:
            print("[Predictor] No GROQ_API_KEY found. Running in keyword fallback mode.")
            return
        try:
            from groq import Groq
            self.client = Groq(api_key=GROQ_API_KEY)
            self.loaded = True
            print("[Predictor] Groq client initialised (llama-3.3-70b-versatile).")
        except ImportError:
            print("[Predictor] groq package not installed. Run: pip install groq")
        except Exception as e:
            print(f"[Predictor] Groq init error: {e}")

    def predict(self, text: str) -> dict:
        start_time = time.time()

        if self.loaded:
            result = self._llm_predict(text)
        else:
            result = _keyword_fallback(text)

        if not result.get("location"):
            result["location"] = _extract_location(text)
        if not result.get("resources"):
            result["resources"] = _extract_resources(text)

        result["inference_time"] = round(time.time() - start_time, 4)
        return result

    def _llm_predict(self, text: str) -> dict:
        raw = ""
        api_called = False
        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Classify this text:\n\n{text}"},
                ],
                temperature=0.1,
                max_tokens=256,
            )
            api_called = True
            raw = response.choices[0].message.content.strip()

            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            data = json.loads(raw)

            valid_types = {"Flood", "Earthquake", "Fire", "Cyclone", "Landslide", "Non-disaster"}
            valid_urgency = {"Critical", "High", "Medium", "Low"}

            disaster_type = data.get("disaster_type", "Non-disaster")
            if disaster_type not in valid_types:
                disaster_type = "Non-disaster"

            urgency = data.get("urgency", "Low")
            if urgency not in valid_urgency:
                urgency = "Low"

            confidence = float(data.get("confidence", 0.85))
            confidence = max(0.0, min(1.0, confidence))

            return {
                "disaster_type": disaster_type,
                "urgency": urgency,
                "confidence": round(confidence, 4),
                "location": str(data.get("location", "") or ""),
                "resources": list(data.get("resources", []) or []),
            }

        except json.JSONDecodeError as e:
            print(f"[Predictor] JSON parse error: {e} | Raw: {raw[:200]}")
            return _keyword_fallback(text)
        except Exception as e:
            print(f"[Predictor] LLM error: {e}")
            return _keyword_fallback(text)
        finally:
            if api_called:
                time.sleep(1.5)
