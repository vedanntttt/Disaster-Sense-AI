"""
DisasterSense AI - LSTM Model Training
Trains a bidirectional LSTM classifier for disaster type & urgency prediction.
"""

import os
import sys
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter

from preprocess import load_and_preprocess
from evaluate import run_evaluation

# ============================================================
# Config
# ============================================================
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.3
MAX_SEQ_LEN = 128
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-3
VOCAB_SIZE = 25_000
SAVE_DIR = os.path.join(os.path.dirname(__file__), "saved")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Tokenizer (word-level)
# ============================================================
class SimpleTokenizer:
    """Word-level tokenizer with fixed vocabulary."""

    def __init__(self, vocab_size: int = VOCAB_SIZE):
        self.vocab_size = vocab_size
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}

    def fit(self, texts):
        counter = Counter()
        for t in texts:
            counter.update(t.split())
        for word, _ in counter.most_common(self.vocab_size - 2):
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        return self

    def encode(self, text, max_len=MAX_SEQ_LEN):
        tokens = text.split()[:max_len]
        ids = [self.word2idx.get(w, 1) for w in tokens]
        # Pad
        ids += [0] * (max_len - len(ids))
        return ids

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"word2idx": self.word2idx, "idx2word": self.idx2word,
                          "vocab_size": self.vocab_size}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        tok = cls(data["vocab_size"])
        tok.word2idx = data["word2idx"]
        tok.idx2word = data["idx2word"]
        return tok


# ============================================================
# Dataset
# ============================================================
class DisasterDataset(Dataset):
    def __init__(self, texts, disaster_labels, urgency_labels, tokenizer):
        self.encodings = [tokenizer.encode(t) for t in texts]
        self.disaster_labels = disaster_labels
        self.urgency_labels = urgency_labels

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.encodings[idx], dtype=torch.long),
            "disaster_label": torch.tensor(self.disaster_labels[idx], dtype=torch.long),
            "urgency_label": torch.tensor(self.urgency_labels[idx], dtype=torch.long),
        }


# ============================================================
# LSTM Model (Multi-task: disaster type + urgency)
# ============================================================
class DisasterLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_disaster_classes,
                 num_urgency_classes, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

        self.disaster_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_disaster_classes),
        )
        self.urgency_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_urgency_classes),
        )

    def forward(self, x):
        emb = self.embedding(x)                    # (B, T, E)
        output, (hn, _) = self.lstm(emb)           # hn: (num_layers*2, B, H)
        # Concatenate last hidden states from both directions
        hidden = torch.cat((hn[-2], hn[-1]), dim=1)  # (B, H*2)
        hidden = self.dropout(hidden)
        disaster_logits = self.disaster_head(hidden)
        urgency_logits = self.urgency_head(hidden)
        return disaster_logits, urgency_logits


# ============================================================
# Training
# ============================================================
def train():
    print(f"[LSTM] Device: {DEVICE}")
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Load data
    print("[LSTM] Loading and preprocessing data...")
    data = load_and_preprocess(data_dir="../data")

    num_disaster_classes = len(data["disaster_encoder"].classes_)
    num_urgency_classes = len(data["urgency_encoder"].classes_)

    # Build tokenizer
    tokenizer = SimpleTokenizer(VOCAB_SIZE)
    tokenizer.fit(data["X_train"])
    actual_vocab = len(tokenizer.word2idx)
    print(f"[LSTM] Vocabulary size: {actual_vocab}")

    # Create datasets
    train_ds = DisasterDataset(data["X_train"], data["y_disaster_train"],
                               data["y_urgency_train"], tokenizer)
    val_ds = DisasterDataset(data["X_val"], data["y_disaster_val"],
                             data["y_urgency_val"], tokenizer)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE)

    # Model
    model = DisasterLSTM(
        vocab_size=actual_vocab,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_disaster_classes=num_disaster_classes,
        num_urgency_classes=num_urgency_classes,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    print(f"[LSTM] Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        # --- Train ---
        model.train()
        total_loss = 0
        for batch in train_dl:
            input_ids = batch["input_ids"].to(DEVICE)
            dis_labels = batch["disaster_label"].to(DEVICE)
            urg_labels = batch["urgency_label"].to(DEVICE)

            optimizer.zero_grad()
            dis_logits, urg_logits = model(input_ids)
            loss = criterion(dis_logits, dis_labels) + criterion(urg_logits, urg_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_dl)

        # --- Validate ---
        model.eval()
        val_loss = 0
        all_dis_preds, all_dis_true = [], []
        all_urg_preds, all_urg_true = [], []

        with torch.no_grad():
            for batch in val_dl:
                input_ids = batch["input_ids"].to(DEVICE)
                dis_labels = batch["disaster_label"].to(DEVICE)
                urg_labels = batch["urgency_label"].to(DEVICE)

                dis_logits, urg_logits = model(input_ids)
                loss = criterion(dis_logits, dis_labels) + criterion(urg_logits, urg_labels)
                val_loss += loss.item()

                all_dis_preds.extend(dis_logits.argmax(dim=1).cpu().numpy())
                all_dis_true.extend(dis_labels.cpu().numpy())
                all_urg_preds.extend(urg_logits.argmax(dim=1).cpu().numpy())
                all_urg_true.extend(urg_labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_dl)
        scheduler.step(avg_val_loss)

        dis_acc = np.mean(np.array(all_dis_preds) == np.array(all_dis_true))
        urg_acc = np.mean(np.array(all_urg_preds) == np.array(all_urg_true))

        print(f"  Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
              f"Disaster Acc: {dis_acc:.4f} | Urgency Acc: {urg_acc:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "lstm_model.pt"))
            print(f"    ✓ Saved best model (val_loss={best_val_loss:.4f})")

    # Save tokenizer and encoders
    tokenizer.save(os.path.join(SAVE_DIR, "lstm_tokenizer.pkl"))
    with open(os.path.join(SAVE_DIR, "disaster_encoder.pkl"), "wb") as f:
        pickle.dump(data["disaster_encoder"], f)
    with open(os.path.join(SAVE_DIR, "urgency_encoder.pkl"), "wb") as f:
        pickle.dump(data["urgency_encoder"], f)

    # Save model config
    config = {
        "vocab_size": actual_vocab,
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_disaster_classes": num_disaster_classes,
        "num_urgency_classes": num_urgency_classes,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "max_seq_len": MAX_SEQ_LEN,
    }
    with open(os.path.join(SAVE_DIR, "lstm_config.json"), "w") as f:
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
        model_name="lstm",
    )

    print("\n[LSTM] Training complete! Artifacts saved to", SAVE_DIR)


if __name__ == "__main__":
    train()
