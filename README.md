# Hybrid Video Classification & Intelligent Surveillance Platform (v2)

A production-oriented, dual-stream deep learning video analytics and border surveillance system combining **OpenAI CLIP ViT-B/32 semantic zero-shot matching**, a **temperature-calibrated Bidirectional LSTM with Temporal Attention (~660K params)**, and **Ultralytics YOLOv8 spatial tracking & virtual-fence intrusion alerting**.

---

## Key Capabilities

- **Mode 1 — Forensic Video Classification (7 Classes + Weapon Guard)**: Classifies uploaded or unseen real-world YouTube videos across `Education`, `Entertainment`, `Human_Activities`, `Sports`, `Traffic`, `Violence`, and `Wildlife` using **Bayesian Log-Linear (Product-of-Experts) fusion** between CLIP Top-2 semantic matching and a calibrated 1-layer Bi-LSTM.
- **Zero Black-Bar Bias & Leak-Free Generalization**: Eliminates aspect-ratio letterbox padding shortcuts with CLIP-native **224x224 center cropping**, enforces strict **UCF101 `gXX` group-aware 70/15/15 Train/Val/Test splits** (zero clip leakage), and applies a **Semantic-Temporal Violence False-Positive Guard** + multi-frame YOLOv8 edged-weapon verification.
- **Mode 2 — Live Surveillance & Virtual Fence**: Real-time YOLOv8 person tracking with ray-casting point-in-polygon perimeter breach detection and bottom-center footprint anchoring.
- **Instant Telegram Alerts & SQLite Telemetry**: Environment-variable (`.env`) Telegram Bot integration with asynchronous breach alerts, a `/test_telegram` diagnostic route, and persistent SQLite logging (`surveillance.db`).
- **Automated Verification, Plots & Dossier**: Generates real (non-hardcoded) training curves, confusion matrices, expected calibration diagnostics, executive PDF dossiers (`SIH_Civilian_Safety_Dossier.pdf`), architectural diagrams, and a 22-slide review deck directly from `models/evaluation_metrics.json`.

---

## Live v2 System Showcase (Unseen Real-World Tests)

### Mode 1: Forensic Video Upload — All 7 Classes & Armed Threat

| Sports — 97.42% (Safe) | Entertainment — 96.99% (Safe) |
| :---: | :---: |
| ![Sports Classification](./images/forensic_sports.png) | ![Entertainment Classification](./images/forensic_entertainment.png) |
| *Unseen YouTube football clip (CLIP 94.81%, Bi-LSTM 98.16%)* | *Unseen YouTube violin performance (CLIP 90.49%, Bi-LSTM 98.56%)* |

| Human Activities — 98.96% (Safe) | Education — 95.87% (Safe) |
| :---: | :---: |
| ![Human Activities Classification](./images/forensic_human_activities.png) | ![Education Classification](./images/forensic_education.png) |
| *Unseen YouTube floor mopping (CLIP 99.27%, Bi-LSTM 98.47%)* | *Unseen YouTube blackboard lecture (CLIP 85.40%, Bi-LSTM 98.38%)* |

| Traffic — 95.56% (Monitor) | Wildlife — 96.50% (Monitor) |
| :---: | :---: |
| ![Traffic Classification](./images/forensic_traffic.png) | ![Wildlife Classification](./images/forensic_wildlife.png) |
| *Unseen street/highway clip (CLIP 75.26%, Bi-LSTM 98.62%)* | *Unseen wildlife footage (CLIP 86.25%, Bi-LSTM 98.57%)* |

| Physical Violence — 96.31% (CRITICAL) | Armed Threat — 88.87% (CRITICAL) |
| :---: | :---: |
| ![Violence Classification](./images/forensic_violence.png) | ![Armed Threat Detection](./images/forensic_armed_threat.png) |
| *Real fight detection (CLIP 90.57%, Bi-LSTM 97.58%)* | *Multi-frame YOLOv8 edged-weapon verification* |

### Mode 2: Live Surveillance Feed & Virtual Fence Breach

![Live Surveillance Virtual Fence](./images/live_surveillance.png)

### Real-Time Telegram Bot Mobile Alerts

<p align="center">
  <img src="./images/telegram_alerts.jpeg" alt="Telegram Security Alerts" width="360" />
</p>

---

## Verified v2 Holdout Performance (Zero Leakage)

Evaluated strictly on **161 completely unseen holdout test videos** (23 per class) with zero UCF101 `gXX` source-video overlap between Train / Validation / Test and zero test-set early stopping:

| Metric | Verified v2 Result | Notes |
| :--- | :---: | :--- |
| **Holdout Test Accuracy** | **97.52%** (`157 / 161`) | Strictly unseen holdout split (never used for tuning) |
| **Validation Accuracy** | **97.40%** (Peak **98.05%**) | Early stopping & NLL calibration strictly on Val |
| **Macro ROC-AUC** | **0.9997** | Near-perfect multi-class probability ranking |
| **Expected Calibration Error (ECE)** | **0.0243** (`T = 0.70`) | Post-hoc NLL temperature scaling |
| **False-Violence Rate (FVR)** | **0.72%** | Non-violent test clips misclassified as Violence |
| **Bi-LSTM Parameter Budget** | **~660K params** | Compact 1-layer Bi-LSTM (`hidden_dim=128`), 5.3x leaner than v1 |

### Per-Class Holdout F1 Scores (161 Unseen Test Videos)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Education** | 1.0000 | 1.0000 | **1.0000** | 23 |
| **Human_Activities** | 1.0000 | 1.0000 | **1.0000** | 23 |
| **Wildlife** | 1.0000 | 1.0000 | **1.0000** | 23 |
| **Violence** | 0.9583 | 1.0000 | **0.9787** | 23 |
| **Traffic** | 1.0000 | 0.9565 | **0.9778** | 23 |
| **Entertainment** | 0.9167 | 0.9565 | **0.9362** | 23 |
| **Sports** | 0.9545 | 0.9130 | **0.9333** | 23 |
| **Macro Average** | **0.9756** | **0.9752** | **0.9751** | **161** |

---

## Hybrid v2 Architecture

1. **Zero-Black-Bar Frame Extraction (`extract_frames.py`)**: Uniform 16-frame sampling with CLIP-native **224x224 center cropping** (0% black letterbox bars) and group-aware 70/15/15 Train/Val/Test partitioning.
2. **CLIP ViT-B/32 Feature & Semantic Stream (`extract_features.py`, `hybrid_inference.py`)**: Extracts L2-normalized 512-dim visual embeddings and computes **per-prompt Top-2 semantic matching** (`CLIP_LOGIT_SCALE = 58.0`) across rich multi-domain prompts for all 7 classes.
3. **Compact Calibrated Temporal Stream (`train_lstm.py`)**: 1-layer Bidirectional LSTM (`hidden_dim=128`) with Temporal Attention + Mean/Max Tri-Pooling (768-d head), LayerNorm, GELU, Dropout, and NLL temperature scaling (`T = 0.70`).
4. **Bayesian Log-Linear Fusion + Safety Guards (`hybrid_inference.py`)**: Blends CLIP semantic and Bi-LSTM temporal probabilities via Product-of-Experts fusion, backed by a **Semantic-Temporal Violence False-Positive Guard** and cached YOLOv8n/YOLOv8s multi-frame weapon detection.
5. **Real-Time Spatial Fence (`app.py`)**: Persistent YOLOv8 person tracking + `cv2.pointPolygonTest` breach detection + SQLite `security_events` logging + async Telegram Bot push alerts.

---

## Dataset Details & Hugging Face Hub

- **Hugging Face Dataset Repository**: [yashwant7/Video-Classification-System-Using-Deep-Learning](https://huggingface.co/datasets/yashwant7/Video-Classification-System-Using-Deep-Learning/tree/main)

The v2 dataset contains exactly **1,050 balanced videos (150 per class)** mixing legacy benchmarks with modern 16:9 / 9:16 YouTube clips so aspect ratio never leaks class identity:

- **Education (150 Videos — 6 Equal Sub-Categories, 25 each)**:
  - Typing (25), Chalkboard / Blackboard (25), Smartboard Teaching (25), Pen/Pencil Notebook Writing (25), Reading Textbook / Studying (25), Laptop / Online Lecture (25) — assembled via `dataset_extractor.py` + `scrape_modern_videos.py`.
- **Sports (150 Videos)**: Diverse UCF101 sports (including Soccer/Football) + modern HD YouTube football, basketball, cricket, tennis, and running clips.
- **Human Activities (150 Videos)**: UCF101 daily activities + modern YouTube floor sweeping, mopping, cooking, and household chores.
- **Entertainment (150 Videos)**: UCF101 performances + modern YouTube live music, dance, comedy, and movie clips.
- **Traffic (150 Videos)**: Multi-angle dashcam, aerial drone, and city intersection footage via `scrape_traffic.py`.
- **Violence (150 Videos)**: Curated from the [Real Life Violence Situations Dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset).
- **Wildlife (150 Videos)**: Balanced across Mammals, Birds, Reptiles, Fish, and Amphibians from the [Animal-Kingdom Dataset](https://github.com/sutdcv/Animal-Kingdom) via `wildlife_extractor.py`.

---

## Prerequisites & Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yashwant-projects/Video-Classification-Using-Deep-Learning.git
   cd Video-Classification-Using-Deep-Learning
   ```

2. **Create an environment and install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Telegram Alerts via `.env` (One-Time Setup)**:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your credentials (never commit `.env` to Git):
   ```env
   TELEGRAM_BOT_TOKEN=your_bot_token_from_botfather
   TELEGRAM_CHAT_ID=your_numeric_chat_id
   FLASK_DEBUG=false
   ```
   > **Tip**: Message `/start` to your bot once, then visit `http://127.0.0.1:5000/test_telegram` after launching Flask to confirm delivery. Your Chat ID is permanent — you never need to repeat `/start` or change `.env` on future restarts.

4. **Model Weights**:
   Place your trained v2 `sih_lstm_model.pth` (or download from [GitHub Releases](https://github.com/yashwant-projects/Video-Classification-Using-Deep-Learning/releases)) inside `models/sih_lstm_model.pth`. OpenAI CLIP ViT-B/32 and YOLOv8 weights download automatically on first launch.

---

## Running the Application & Full v2 Pipeline

**Launch the Web Dashboard:**
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser. Verify Telegram connectivity at `http://127.0.0.1:5000/test_telegram`.

**Reproduce Full v2 Retraining, Plots, Diagrams & Deck:**
```bash
# 1. Build domain-balanced 1,050-video dataset (including 6x25 Education sub-categories)
python dataset_extractor.py
python scrape_modern_videos.py

# 2. Extract leak-free 224x224 center-cropped frames & L2-normalized CLIP features
python extract_frames.py
python extract_features.py

# 3. Train calibrated v2 Bi-LSTM & evaluate on strictly unseen holdout split
python train_lstm.py
python evaluate_model.py

# 4. Generate genuine plots, PDF dossier, architectural diagrams & 22-slide deck
python generate_dossier_plots.py
python generate_dossier.py
python generate_design_diagrams.py
python build_presentation.py
```

---

## Project Structure

- `app.py`: Hardened Flask backend powering Mode 1 (Forensic Upload), Mode 2 (Live Virtual Fence), SQLite telemetry, `.env` Telegram alerts, and `/test_telegram`.
- `hybrid_inference.py`: Production inference engine fusing CLIP ViT-B/32 Top-2 semantic matching, calibrated Bi-LSTM temporal dynamics, Violence False-Positive Guard, and cached YOLOv8 weapon detection.
- `templates/index.html`: Dark-slate surveillance HUD showing fused confidence, per-stream CLIP/Bi-LSTM diagnostics, and live virtual-fence feed.
- `extract_frames.py` / `extract_features.py`: Zero-black-bar center cropping, leak-free UCF101 `gXX` 70/15/15 splitting, and L2-normalized CLIP feature serialization.
- `train_lstm.py` / `evaluate_model.py`: Deterministic v2 Bi-LSTM training with Val early stopping, NLL temperature calibration, and full holdout auditing (Accuracy, Macro ROC-AUC, ECE, FVR).
- `dataset_extractor.py` / `scrape_modern_videos.py` / `scrape_traffic.py` / `wildlife_extractor.py`: Reproducible dataset curation and modern domain-balancing utilities.
- `generate_dossier_plots.py` / `generate_dossier.py`: Generates verified plots and `SIH_Civilian_Safety_Dossier.pdf` strictly from `models/training_history.json` and `models/evaluation_metrics.json`.
- `generate_design_diagrams.py` / `build_presentation.py`: Generates v2 architecture diagrams (`design_diagrams/`) and compiles the 22-slide university review deck (`IBVAP_Presentation_v6_Updated.pptx`).
- `.env.example` / `.gitignore` / `requirements.txt`: Safe secret management and complete dependency lock.

## License

This project is licensed under the MIT License — see [LICENSE](./LICENSE) for details.
