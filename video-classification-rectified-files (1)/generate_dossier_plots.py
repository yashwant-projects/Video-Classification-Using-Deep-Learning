# -*- coding: utf-8 -*-
"""
Generates 100% genuine evaluation plots strictly from saved training and holdout logs:
  - models/training_history.json   (written by train_lstm.py)
  - models/evaluation_metrics.json (written by evaluate_model.py)
Zero hardcoded or synthetic numbers are permitted.
"""

import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = "presentation_metrics"
HISTORY_PATH = os.path.join("models", "training_history.json")
EVAL_PATH = os.path.join("models", "evaluation_metrics.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_real_plots():
    if not os.path.exists(HISTORY_PATH) or not os.path.exists(EVAL_PATH):
        raise FileNotFoundError(
            "Missing real metric logs. Run 'python train_lstm.py' and 'python evaluate_model.py' "
            "first so plots reflect verified model performance instead of hardcoded placeholders."
        )

    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        history = json.load(f)
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    classes = metrics["classes"]
    cm = np.array(metrics["confusion_matrix"], dtype=int)
    report = metrics["classification_report"]
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    # 1. Real Train & Validation Loss / Accuracy Curves
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    ax_loss.plot(epochs, history["train_loss"], label="Train Loss", color="#1d4ed8", linewidth=1.8)
    ax_loss.plot(epochs, history["val_loss"], label="Val Loss", color="#dc2626", linewidth=1.8)
    ax_loss.set_title("Real Train & Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.45)
    ax_loss.legend()

    ax_acc.plot(epochs, history["train_acc"], label="Train Acc (%)", color="#1d4ed8", linewidth=1.8)
    ax_acc.plot(epochs, history["val_acc"], label="Val Acc (%)", color="#dc2626", linewidth=1.8)
    ax_acc.set_title("Real Train & Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(0, 102)
    ax_acc.grid(True, linestyle="--", alpha=0.45)
    ax_acc.legend(loc="lower right")

    fig.text(
        0.5,
        0.01,
        f"Holdout Test Acc: {metrics['test_accuracy_pct']:.2f}% | "
        f"ECE: {metrics['ece']:.4f} | False-Violence Rate: {metrics['false_violence_rate_pct']:.2f}%",
        ha="center",
        fontsize=10,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(os.path.join(OUTPUT_DIR, "slide_12_loss_accuracy.png"), bbox_inches="tight")
    plt.close(fig)

    # 2. Real Holdout Confusion Matrix + Per-Class Report Table
    fig, (ax_cm, ax_rep) = plt.subplots(
        1, 2, figsize=(14, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.1, 1.0]}
    )
    im = ax_cm.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax_cm.set_title("Leak-Free Holdout Confusion Matrix", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    ticks = np.arange(len(classes))
    ax_cm.set_xticks(ticks)
    ax_cm.set_yticks(ticks)
    ax_cm.set_xticklabels(classes, rotation=40, ha="right", fontsize=9)
    ax_cm.set_yticklabels(classes, fontsize=9)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax_cm.text(
                j,
                i,
                f"{val:d}",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9.5,
                fontweight="bold" if val > 0 else "normal",
            )
    ax_cm.set_ylabel("True Category")
    ax_cm.set_xlabel("Predicted Category")

    ax_rep.axis("off")
    ax_rep.set_title(
        f"Holdout Classification Report ({metrics['test_accuracy_pct']:.2f}% Acc)",
        fontsize=12,
        fontweight="bold",
        loc="left",
    )
    rows = [["Class", "Precision", "Recall", "F1", "Support"]]
    for cls in classes:
        cls_m = report.get(cls, {})
        rows.append(
            [
                cls,
                f"{cls_m.get('precision', 0.0):.2f}",
                f"{cls_m.get('recall', 0.0):.2f}",
                f"{cls_m.get('f1-score', 0.0):.2f}",
                str(int(cls_m.get("support", 0))),
            ]
        )
    macro = report.get("macro avg", {})
    rows.append(
        [
            "Macro Avg",
            f"{macro.get('precision', 0.0):.2f}",
            f"{macro.get('recall', 0.0):.2f}",
            f"{macro.get('f1-score', 0.0):.2f}",
            str(int(metrics["total_test_samples"])),
        ]
    )

    tbl = ax_rep.table(
        cellText=rows, cellLoc="center", loc="center left", colWidths=[0.34, 0.16, 0.16, 0.16, 0.18]
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.35)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "slide_14_confusion_matrix.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"[SUCCESS] Generated verified plots from real logs inside ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    generate_real_plots()
