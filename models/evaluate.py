"""
DisasterSense AI - Model Evaluation Module
Computes Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def compute_metrics(y_true, y_pred, class_names, task_name=""):
    """Compute and print classification metrics."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n--- {task_name} Metrics ---")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def plot_confusion_matrix(y_true, y_pred, class_names, title, save_path):
    """Plot and save a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved: {save_path}")


def run_evaluation(y_true_disaster, y_pred_disaster, y_true_urgency, y_pred_urgency,
                   disaster_classes, urgency_classes, save_dir="saved", model_name="model"):
    """Run full evaluation for both tasks."""

    # Disaster type metrics
    dis_metrics = compute_metrics(y_true_disaster, y_pred_disaster,
                                  disaster_classes, f"{model_name.upper()} - Disaster Type")
    plot_confusion_matrix(
        y_true_disaster, y_pred_disaster, disaster_classes,
        f"{model_name.upper()} - Disaster Type Confusion Matrix",
        os.path.join(save_dir, f"{model_name}_disaster_cm.png"),
    )

    # Urgency level metrics
    urg_metrics = compute_metrics(y_true_urgency, y_pred_urgency,
                                  urgency_classes, f"{model_name.upper()} - Urgency Level")
    plot_confusion_matrix(
        y_true_urgency, y_pred_urgency, urgency_classes,
        f"{model_name.upper()} - Urgency Level Confusion Matrix",
        os.path.join(save_dir, f"{model_name}_urgency_cm.png"),
    )

    # Save metrics to JSON
    metrics = {
        "model": model_name,
        "disaster_type": dis_metrics,
        "urgency_level": urg_metrics,
    }
    metrics_path = os.path.join(save_dir, f"{model_name}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics saved: {metrics_path}")

    return metrics
