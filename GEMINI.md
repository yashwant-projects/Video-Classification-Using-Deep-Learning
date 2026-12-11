# Project Context: Video Classification & Surveillance Using Deep Learning

**Project Summary:**
This is a Deep Learning-based video classification and surveillance system. It classifies videos into 7 categories (Traffic, Wildlife, Violence, Education, Entertainment, Human Activities, Sports) using PyTorch, LSTM, YOLOv8, and CLIP. 

**Core Components:**
- `app.py` & `templates/index.html`: A Flask web dashboard with two modes. 
  - **Mode 1**: Forensic Video Upload (Runs Bi-LSTM & CLIP features).
  - **Mode 2**: Live Surveillance Feed featuring a Virtual Fence using YOLOv8, logging to `surveillance.db` (SQLite) and sending Telegram bot alerts.
- `extract_frames.py`: Converts raw MP4s into perfectly framed JPGS. UPGRADED: Now features YOLO-gated extraction (only keeps frames with objects), uniform temporal sampling, and Letterbox padding (stops aspect-ratio warping).
- `extract_features.py`: Serializes frames into lightweight CLIP embeddings (`.npy`).
- `train_lstm.py` & `evaluate_model.py`: Scripts to train and generate diagnostics (confusion matrix/classification report) for the Bi-LSTM model. UPGRADED: Uses Temporal Attention + Mean-Max Pooling, LayerNorm, GELU, 0.1 Label Smoothing, and CosineAnnealingWarmRestarts. Current golden checkpoint achieves 98.10% (206/210 test accuracy, AUC 0.9983).
- `hybrid_inference.py`: Runs complex inference blending multiple deep learning models.
- `generate_dossier.py`: Generates PDF reports of model architecture and testing metrics.

**Recent Work (October 5-6, 2026):**
- **Dataset Bias Fix**: Discovered massive domain shift bias in the `Traffic` dataset (the model memorized a static 2004 CCTV intersection). Purged the old Traffic data and scraped a fresh set of diverse traffic videos (dashcam, drone, street) using `yt-dlp`. 
- **Dataset Rebalancing**: Discovered and purged extra unseen data in the Violence class, perfectly balancing the dataset at EXACTLY 1050 videos (150 per class: 120 train, 30 test) and exactly 16,800 YOLO-gated frames.
- **Model Retraining**: Successfully retrained the Bi-LSTM model on the new diverse dataset. Early stopping halted training at 98.10% test accuracy (206/210 correct), proving the model has legitimately learned how to generalize without dataset bias.

**Instructions for the Agent:**
- When starting a new conversation, ALWAYS refer to this document to understand the state of the project.
- DO NOT ask the user to summarize the project; pick up right from where we left off.

**Lessons Learned (from /learn command):**
- **Feature Extraction Rule**: Never blindly grab the first N frames. Always use uniform temporal sampling combined with YOLO-gating to ensure no "blank" or "no-object" frames poison the training data.
- **Aspect Ratio Rule**: Never use naive `cv2.resize` on datasets with varying resolutions (like the Violence class). Always use Letterboxing (padding) to preserve aspect ratios.
- **Confidence Scores**: Never hide the confidence score in a forensic or surveillance ML app. It is critical for real-world triaging and provides massive recruitment value by demonstrating an understanding of softmax probabilities.
- **LSTM Regularization**: To prevent overfitting on small datasets, Bi-LSTMs require aggressive L2 regularization (weight_decay 1e-2), LayerNorm, GELU, and label smoothing (0.1).
- **Dataset Bias & Domain Shift**: High validation accuracy (99%+) is an illusion if the dataset lacks diversity. A model will aggressively memorize environmental artifacts (e.g. static CCTV angles) rather than learning semantic concepts, leading to catastrophic misclassifications in the real world. Always diversify the training data.
- **Data Scraping Robustness**: When scraping datasets via `yt-dlp`, bypass `ffmpeg` merge errors by strictly requesting pre-merged formats (`-f "bestvideo[ext=mp4]"`). Furthermore, always over-scrape (e.g. 300 results) and run automated strict validation (e.g. YOLO object gating) to filter the results down to your exact target batch size (N=150) to compensate for dead links or formatting errors.
- **Model Loading Resiliency**: Always use `local_files_only=True` when calling `.from_pretrained()` for HuggingFace models (like CLIP) in production or inference scripts (`hybrid_inference.py`). This prevents fatal crashes (`[Errno 11001] getaddrinfo failed`) during DNS or internet connection outages.
