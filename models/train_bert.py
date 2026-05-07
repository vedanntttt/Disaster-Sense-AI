"""
DisasterSense AI - BERT Model Training
Fine-tunes a BERT model for multi-task disaster classification.
"""

import os
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup

from preprocess import load_and_preprocess
from evaluate import run_evaluation

# ============================================================
# Config
# ============================================================
BERT_MODEL_NAME = "bert-base-uncased"
MAX_SEQ_LEN = 128
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.1
SAVE_DIR = os.path.join(os.path.dirname(__file__), "saved")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Dataset
# ============================================================
class BertDisasterDataset(Dataset):
    def __init__(self, texts, disaster_labels, urgency_labels, tokenizer, max_len=MAX_SEQ_LEN):
        self.texts = texts
        self.disaster_labels = disaster_labels
        self.urgency_labels = urgency_labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "disaster_label": torch.tensor(self.disaster_labels[idx], dtype=torch.long),
            "urgency_label": torch.tensor(self.urgency_labels[idx], dtype=torch.long),
        }


# ============================================================
# BERT Multi-task Classifier
# ============================================================
class DisasterBERT(nn.Module):
    def __init__(self, bert_model_name, num_disaster_classes, num_urgency_classes, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        hidden_size = self.bert.config.hidden_size  # 768

        self.disaster_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_disaster_classes),
        )
        self.urgency_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_urgency_classes),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        disaster_logits = self.disaster_head(cls_output)
        urgency_logits = self.urgency_head(cls_output)
        return disaster_logits, urgency_logits


# ============================================================
# Training
# ============================================================
def train():
    print(f"[BERT] Device: {DEVICE}")
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Load data
    print("[BERT] Loading and preprocessing data...")
    data = load_and_preprocess(data_dir="../data")

    num_disaster_classes = len(data["disaster_encoder"].classes_)
    num_urgency_classes = len(data["urgency_encoder"].classes_)

    # BERT tokenizer
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)

    # Datasets
    train_ds = BertDisasterDataset(data["X_train"], data["y_disaster_train"],
                                   data["y_urgency_train"], tokenizer)
    val_ds = BertDisasterDataset(data["X_val"], data["y_disaster_val"],
                                 data["y_urgency_val"], tokenizer)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE)

    # Model
    model = DisasterBERT(
        bert_model_name=BERT_MODEL_NAME,
        num_disaster_classes=num_disaster_classes,
        num_urgency_classes=num_urgency_classes,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[BERT] Total params: {total_params:,} | Trainable: {trainable_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

    total_steps = len(train_dl) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        # --- Train ---
        model.train()
        total_loss = 0
        for step, batch in enumerate(train_dl):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            dis_labels = batch["disaster_label"].to(DEVICE)
            urg_labels = batch["urgency_label"].to(DEVICE)

            optimizer.zero_grad()
            dis_logits, urg_logits = model(input_ids, attention_mask)
            loss = criterion(dis_logits, dis_labels) + criterion(urg_logits, urg_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

            if (step + 1) % 50 == 0:
                print(f"    Step {step+1}/{len(train_dl)} | Loss: {loss.item():.4f}")

        avg_train_loss = total_loss / len(train_dl)

        # --- Validate ---
        model.eval()
        val_loss = 0
        all_dis_preds, all_dis_true = [], []
        all_urg_preds, all_urg_true = [], []

        with torch.no_grad():
            for batch in val_dl:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                dis_labels = batch["disaster_label"].to(DEVICE)
                urg_labels = batch["urgency_label"].to(DEVICE)

                dis_logits, urg_logits = model(input_ids, attention_mask)
                loss = criterion(dis_logits, dis_labels) + criterion(urg_logits, urg_labels)
                val_loss += loss.item()

                all_dis_preds.extend(dis_logits.argmax(dim=1).cpu().numpy())
                all_dis_true.extend(dis_labels.cpu().numpy())
                all_urg_preds.extend(urg_logits.argmax(dim=1).cpu().numpy())
                all_urg_true.extend(urg_labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_dl)

        dis_acc = np.mean(np.array(all_dis_preds) == np.array(all_dis_true))
        urg_acc = np.mean(np.array(all_urg_preds) == np.array(all_urg_true))

        print(f"  Epoch {epoch}/{EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
              f"Disaster Acc: {dis_acc:.4f} | Urgency Acc: {urg_acc:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "bert_model.pt"))
            tokenizer.save_pretrained(os.path.join(SAVE_DIR, "bert_tokenizer"))
            print(f"    ✓ Saved best model (val_loss={best_val_loss:.4f})")

    # Save encoders (same as LSTM, but safe to overwrite)
    with open(os.path.join(SAVE_DIR, "disaster_encoder.pkl"), "wb") as f:
        pickle.dump(data["disaster_encoder"], f)
    with open(os.path.join(SAVE_DIR, "urgency_encoder.pkl"), "wb") as f:
        pickle.dump(data["urgency_encoder"], f)

    # Save config
    config = {
        "bert_model_name": BERT_MODEL_NAME,
        "num_disaster_classes": num_disaster_classes,
        "num_urgency_classes": num_urgency_classes,
        "max_seq_len": MAX_SEQ_LEN,
    }
    with open(os.path.join(SAVE_DIR, "bert_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Final evaluation
    print("\n" + "=" * 60)
    print("Final Evaluation on Validation Set")
    print("=" * 60)
    run_evaluation(
        y_true_disaster=np.array(all_dis_true),
        y_pred_disaster=np.array(all_dis_preds),
        y_true_urgency=np.array(all_urg_true),
        y_pred_urgency=np.array(all_urg_preds),
        disaster_classes=list(data["disaster_encoder"].classes_),
        urgency_classes=list(data["urgency_encoder"].classes_),
        save_dir=SAVE_DIR,
        model_name="bert",
    )

    print("\n[BERT] Training complete! Artifacts saved to", SAVE_DIR)


if __name__ == "__main__":
    train()
