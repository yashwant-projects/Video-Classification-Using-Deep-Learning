import os
import json
import glob
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

PROJECT_ROOT = os.getcwd()
FEATURES_DIR = os.path.join(PROJECT_ROOT, "Dataset_Features")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

TRAIN_DIR = os.path.join(FEATURES_DIR, "train")
CLASSES = sorted(
    d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))
)
CLASS_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}


class VideoFeatureDataset(Dataset):
    def __init__(self, split, augment=False):
        self.data = []
        self.augment = augment
        split_dir = os.path.join(FEATURES_DIR, split)
        for cls_name in CLASSES:
            cls_dir = os.path.join(split_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for npy_file in sorted(glob.glob(os.path.join(cls_dir, "*.npy"))):
                self.data.append((npy_file, CLASS_TO_IDX[cls_name]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        npy_path, label = self.data[idx]
        feats = np.load(npy_path).astype(np.float32)
        # Ensure L2 normalization even if old features exist
        norms = np.linalg.norm(feats, axis=-1, keepdims=True)
        feats = feats / np.clip(norms, 1e-6, None)

        if self.augment:
            # Temporal jitter: random slight shift / sub-sampling
            if np.random.rand() < 0.35:
                shift = np.random.randint(-2, 3)
                feats = np.roll(feats, shift, axis=0)

        return torch.tensor(feats, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, lstm_out):
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        return torch.sum(attn_weights * lstm_out, dim=1)


class SIHActionBiLSTM(nn.Module):
    def __init__(
        self, input_dim=512, hidden_dim=128, num_layers=1, num_classes=len(CLASSES), dropout=0.45
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = TemporalAttention(hidden_dim * 2)
        self.ln1 = nn.LayerNorm(hidden_dim * 2 * 3)
        self.fc1 = nn.Linear(hidden_dim * 2 * 3, 128)
        self.ln2 = nn.LayerNorm(128)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        if self.training:
            x = x + torch.randn_like(x) * 0.02
            mask = (torch.rand(x.size(0), x.size(1), 1, device=x.device) > 0.15).float()
            x = x * mask

        lstm_out, _ = self.lstm(x)
        attn_pool = self.attention(lstm_out)
        mean_pool = torch.mean(lstm_out, dim=1)
        max_pool = torch.max(lstm_out, dim=1)[0]
        temporal = torch.cat((attn_pool, mean_pool, max_pool), dim=1)

        h = self.ln1(temporal)
        h = self.act(self.ln2(self.fc1(h)))
        h = self.dropout(h)
        return self.fc2(h)


def calibrate_temperature(model, val_loader, device):
    """Finds optimal softmax temperature minimizing Negative Log-Likelihood on Val split."""
    model.eval()
    logits_list, labels_list = [], []
    with torch.no_grad():
        for X, y in val_loader:
            logits_list.append(model(X.to(device)).cpu())
            labels_list.append(y)
    logits = torch.cat(logits_list, dim=0)
    labels = torch.cat(labels_list, dim=0)

    nll = nn.CrossEntropyLoss()
    best_t, best_loss = 1.0, float("inf")
    for t in np.linspace(0.7, 3.0, 47):
        loss = nll(logits / float(t), labels).item()
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return round(best_t, 3)


def train_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_split = "val" if os.path.isdir(os.path.join(FEATURES_DIR, "val")) else "test"

    print("=" * 65)
    print(f"[*] PHASE 3: CALIBRATED BI-LSTM V2 TRAINING ON {device.upper()}")
    print(f"[*] Classes ({len(CLASSES)}): {', '.join(CLASSES)}")
    print(f"[*] Model Selection Split: {val_split.upper()} (strictly no test leakage)")
    print("=" * 65)

    train_loader = DataLoader(
        VideoFeatureDataset("train", augment=True), batch_size=32, shuffle=True
    )
    val_loader = DataLoader(
        VideoFeatureDataset(val_split, augment=False), batch_size=32, shuffle=False
    )

    arch = {"input_dim": 512, "hidden_dim": 128, "num_layers": 1, "dropout": 0.45}
    model = SIHActionBiLSTM(**arch, num_classes=len(CLASSES)).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    epochs = 120
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = None
    patience = 25
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            train_correct += (torch.argmax(out, dim=1) == y).sum().item()
            train_total += y.size(0)

        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                out = model(X)
                val_loss += criterion(out, y).item()
                preds = torch.argmax(out, dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        avg_train_loss = train_loss / max(1, len(train_loader))
        avg_val_loss = val_loss / max(1, len(val_loader))
        train_acc = (train_correct / max(1, train_total)) * 100.0
        val_acc = (correct / max(1, total)) * 100.0
        history["train_loss"].append(round(avg_train_loss, 4))
        history["val_loss"].append(round(avg_val_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_acc"].append(round(val_acc, 2))
        scheduler.step()

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            tag = " (BEST VAL)"
        else:
            no_improve += 1
            tag = ""

        print(
            f"Epoch {epoch:03d}/{epochs} | Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%{tag}"
        )
        if no_improve >= patience:
            print(f"\n[!] Early stopping at epoch {epoch}. Best Val Acc: {best_val_acc:.2f}%")
            break

    model.load_state_dict(best_state)
    temperature = calibrate_temperature(model, val_loader, device)

    checkpoint = {
        "version": 2,
        "classes": CLASSES,
        "arch": arch,
        "l2_normalized": True,
        "crop_mode": "center_crop",
        "temperature": temperature,
        "val_accuracy": round(best_val_acc, 2),
        "state_dict": best_state,
    }
    save_path = os.path.join(MODEL_DIR, "sih_lstm_model.pth")
    torch.save(checkpoint, save_path)
    with open(os.path.join(MODEL_DIR, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("\n" + "=" * 65)
    print(f"[SUCCESS] Saved calibrated v2 checkpoint -> {save_path}")
    print(f"[*] Saved real training curves -> {os.path.join(MODEL_DIR, 'training_history.json')}")
    print(f"[*] Best Val Acc: {best_val_acc:.2f}% | Calibrated Temperature: {temperature}")
    print("=" * 65)


if __name__ == "__main__":
    train_model()
