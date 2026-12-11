import os
import json
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, recall_score
from sklearn.preprocessing import label_binarize
from hybrid_inference import SIHActionBiLSTM, CLASSES

PROJECT_ROOT = os.getcwd()
FEATURES_DIR = os.path.join(PROJECT_ROOT, "Dataset_Features")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "sih_lstm_model.pth")
EVAL_JSON_PATH = os.path.join(PROJECT_ROOT, "models", "evaluation_metrics.json")
CLASS_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
VIOLENCE_IDX = CLASS_TO_IDX["Violence"]


class TestFeatureDataset(Dataset):
    def __init__(self, l2_normalize=True):
        self.data = []
        self.l2_normalize = l2_normalize
        test_dir = os.path.join(FEATURES_DIR, "test")
        for cls_name in CLASSES:
            cls_dir = os.path.join(test_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for npy_file in sorted(glob.glob(os.path.join(cls_dir, "*.npy"))):
                self.data.append((npy_file, CLASS_TO_IDX[cls_name]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        npy_path, label = self.data[idx]
        feats = np.load(npy_path).astype(np.float32)
        if self.l2_normalize:
            norms = np.linalg.norm(feats, axis=-1, keepdims=True)
            feats = feats / np.clip(norms, 1e-6, None)
        return torch.tensor(feats, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def compute_ece(probs, labels, n_bins=10):
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float32)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += np.abs(np.mean(accuracies[mask]) - np.mean(confidences[mask])) * np.mean(mask)
    return float(ece)


def run_diagnostics():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)

    if isinstance(ckpt, dict) and ckpt.get("version", 1) >= 2:
        arch = ckpt["arch"]
        temperature = float(ckpt.get("temperature", 1.0))
        l2_norm = bool(ckpt.get("l2_normalized", True))
        model = SIHActionBiLSTM(**arch, num_classes=len(CLASSES)).to(device)
        model.load_state_dict(ckpt["state_dict"])
    else:
        temperature = 1.0
        l2_norm = False
        model = SIHActionBiLSTM(
            input_dim=512, hidden_dim=256, num_layers=2, num_classes=len(CLASSES)
        ).to(device)
        model.load_state_dict(ckpt)
    model.eval()

    test_loader = DataLoader(
        TestFeatureDataset(l2_normalize=l2_norm), batch_size=32, shuffle=False
    )

    all_probs, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for X, y in test_loader:
            logits = model(X.to(device)) / temperature
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_preds.extend(np.argmax(probs, axis=1))
            all_labels.extend(y.numpy())

    all_probs = np.vstack(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    non_violent_mask = all_labels != VIOLENCE_IDX
    false_violence_rate = (
        float(np.mean(all_preds[non_violent_mask] == VIOLENCE_IDX) * 100.0)
        if np.any(non_violent_mask)
        else 0.0
    )
    ece = compute_ece(all_probs, all_labels)
    acc_pct = float(np.mean(all_preds == all_labels) * 100.0)
    macro_recall = float(recall_score(all_labels, all_preds, average="macro"))
    y_bin = label_binarize(all_labels, classes=list(range(len(CLASSES))))
    macro_auc = float(roc_auc_score(y_bin, all_probs, multi_class="ovr", average="macro"))
    cm = confusion_matrix(all_labels, all_preds)
    report_dict = classification_report(
        all_labels, all_preds, target_names=CLASSES, digits=4, output_dict=True
    )

    summary_payload = {
        "classes": CLASSES,
        "total_test_samples": int(len(all_labels)),
        "correct_samples": int(np.sum(all_preds == all_labels)),
        "test_accuracy_pct": round(acc_pct, 2),
        "macro_auc": round(macro_auc, 4),
        "macro_recall": round(macro_recall, 4),
        "ece": round(ece, 4),
        "temperature": temperature,
        "false_violence_rate_pct": round(false_violence_rate, 2),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }
    os.makedirs(os.path.dirname(EVAL_JSON_PATH), exist_ok=True)
    with open(EVAL_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("=" * 65)
    print("[*] LEAK-FREE TEST SET DIAGNOSTICS")
    print("=" * 65)
    print(classification_report(all_labels, all_preds, target_names=CLASSES, digits=4))
    print(f"[*] Macro ROC-AUC                   : {macro_auc:.4f}")
    print(f"[*] Expected Calibration Error (ECE): {ece:.4f}")
    print(f"[*] False-Violence Rate (FVR)       : {false_violence_rate:.2f}%")
    print(f"[*] Metrics exported -> {EVAL_JSON_PATH}")

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Leak-Free Holdout Test Confusion Matrix", fontsize=14, fontweight="bold")
    plt.ylabel("True Class", fontsize=12)
    plt.xlabel("Predicted Class", fontsize=12)
    plt.tight_layout()
    cm_path = os.path.join(PROJECT_ROOT, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    print(f"[SUCCESS] Saved confusion matrix -> {cm_path}")


if __name__ == "__main__":
    run_diagnostics()
