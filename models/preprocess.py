"""
DisasterSense AI - Data Preprocessing Module
Handles loading, cleaning, and preparing the Kaggle Disaster Tweets dataset.
"""

import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ---------------------------------------------------------------------------
# Disaster‑type label mapping
# ---------------------------------------------------------------------------
DISASTER_KEYWORDS = {
    "Flood": ["flood", "flooding", "deluge", "inundation", "submerged", "waterlogged"],
    "Earthquake": ["earthquake", "quake", "tremor", "seismic", "aftershock", "richter"],
    "Fire": ["fire", "wildfire", "blaze", "burning", "arson", "inferno", "bushfire"],
    "Cyclone": ["cyclone", "hurricane", "typhoon", "storm", "tornado", "twister", "gale"],
    "Landslide": ["landslide", "mudslide", "avalanche", "rockslide", "debris flow"],
}

URGENCY_KEYWORDS = {
    "Critical": ["dead", "death", "killed", "trapped", "missing", "collapse", "destroyed",
                  "emergency", "sos", "help", "rescue", "casualties", "fatalities", "devastat"],
    "High": ["injured", "damage", "evacuate", "evacuation", "warning", "severe",
             "critical", "urgent", "danger", "threat", "stranded"],
    "Medium": ["alert", "watch", "advisory", "caution", "prepare", "risk", "possible",
               "expected", "approaching", "forecast"],
    "Low": ["minor", "small", "contained", "no damage", "safe", "all clear", "ended"],
}


def clean_text(text: str) -> str:
    """Clean and normalise a single text string."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # Remove URLs
    text = re.sub(r"@\w+", "", text)  # Remove mentions
    text = re.sub(r"#(\w+)", r"\1", text)  # Remove '#' but keep word
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # Keep only letters & spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def assign_disaster_type(text: str) -> str:
    """Assign disaster type based on keyword matching."""
    text_lower = text.lower()
    for dtype, keywords in DISASTER_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                return dtype
    return "Non-disaster"


def assign_urgency(text: str, is_disaster: bool) -> str:
    """Assign urgency level based on keyword matching."""
    if not is_disaster:
        return "Low"
    text_lower = text.lower()
    for level, keywords in URGENCY_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                return level
    return "Medium"  # default for disaster tweets


def load_and_preprocess(data_dir: str = "../data", test_size: float = 0.2,
                        random_state: int = 42):
    """
    Load the Kaggle disaster tweets CSV, clean, label, and split.

    Parameters
    ----------
    data_dir : str
        Path to directory containing train.csv (and optionally test.csv).
    test_size : float
        Fraction of data used for validation.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    dict with keys: X_train, X_val, y_disaster_train, y_disaster_val,
                     y_urgency_train, y_urgency_val, disaster_encoder, urgency_encoder, df
    """
    train_path = os.path.join(data_dir, "train.csv")
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"train.csv not found in {data_dir}. "
            "Download it from https://www.kaggle.com/competitions/nlp-getting-started/data "
            "and place it in the data/ folder."
        )

    df = pd.read_csv(train_path)
    print(f"[preprocess] Loaded {len(df)} rows from train.csv")

    # Clean text
    df["clean_text"] = df["text"].apply(clean_text)

    # The Kaggle dataset has a 'target' column: 1 = disaster, 0 = not disaster
    # We create fine‑grained labels from the text
    df["disaster_type"] = df.apply(
        lambda row: assign_disaster_type(row["text"]) if row["target"] == 1 else "Non-disaster",
        axis=1,
    )
    df["urgency"] = df.apply(
        lambda row: assign_urgency(row["text"], row["target"] == 1), axis=1
    )

    # Encode labels
    disaster_encoder = LabelEncoder()
    urgency_encoder = LabelEncoder()

    df["disaster_label"] = disaster_encoder.fit_transform(df["disaster_type"])
    df["urgency_label"] = urgency_encoder.fit_transform(df["urgency"])

    print(f"[preprocess] Disaster classes: {list(disaster_encoder.classes_)}")
    print(f"[preprocess] Urgency  classes: {list(urgency_encoder.classes_)}")
    print(f"[preprocess] Disaster distribution:\n{df['disaster_type'].value_counts()}")
    print(f"[preprocess] Urgency  distribution:\n{df['urgency'].value_counts()}")

    # Split
    X_train, X_val, y_dis_train, y_dis_val, y_urg_train, y_urg_val = train_test_split(
        df["clean_text"].values,
        df["disaster_label"].values,
        df["urgency_label"].values,
        test_size=test_size,
        random_state=random_state,
        stratify=df["disaster_label"].values,
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_disaster_train": y_dis_train,
        "y_disaster_val": y_dis_val,
        "y_urgency_train": y_urg_train,
        "y_urgency_val": y_urg_val,
        "disaster_encoder": disaster_encoder,
        "urgency_encoder": urgency_encoder,
        "df": df,
    }


if __name__ == "__main__":
    data = load_and_preprocess(data_dir="../data")
    print(f"\nTrain size: {len(data['X_train'])}, Val size: {len(data['X_val'])}")
