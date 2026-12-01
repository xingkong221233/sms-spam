import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
RESULTS_DIR = os.path.join(ROOT, "results")
MODELS_DIR = os.path.join(ROOT, "models")
LABELS = ["ham", "spam"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs():
    for d in (PROCESSED_DIR, RESULTS_DIR, MODELS_DIR):
        os.makedirs(d, exist_ok=True)


def load_split(name):
    path = os.path.join(PROCESSED_DIR, name + ".csv")
    return pd.read_csv(path, keep_default_na=False)


def compute_metrics(y_true, y_pred, y_score=None):
    m = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        try:
            m["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            m["roc_auc"] = None
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    m.update({"tn": tn, "fp": fp, "fn": fn, "tp": tp})
    return m


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_confusion_matrix(metrics, path, title):
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2.0 else "black")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_classification_report(y_true, y_pred, path):
    txt = classification_report(y_true, y_pred, target_names=LABELS,
                                digits=4, zero_division=0)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


def plot_curves(history, path, title):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(epochs, history["train_loss"], marker="o", ms=3)
    axes[0].set_title("Train loss")
    axes[0].set_xlabel("Epoch")
    axes[1].plot(epochs, history["val_f1"], marker="o", ms=3, label="val F1")
    axes[1].plot(epochs, history["val_acc"], marker="s", ms=3, label="val acc")
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)