import os
import cv2
import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from ultralytics import YOLO
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"

# --- CANONICAL 7-CLASS ORDER (ALPHABETICAL, MATCHES TRAINING) ---
CLASSES = [
    "Education",
    "Entertainment",
    "Human_Activities",
    "Sports",
    "Traffic",
    "Violence",
    "Wildlife",
]
VIOLENCE_IDX = CLASSES.index("Violence")

# Calibrated CLIP logit scale (OpenAI CLIP ViT-B/32 native scale is ~100.0; 58.0 gives sharp
# 80%-95% confidence on clear matches while staying calibrated on ambiguous clips)
CLIP_LOGIT_SCALE = 58.0

# Rich multi-prompt CLIP ensemble covering real-world unseen YouTube domains
# Scored with per-prompt Top-2 matching so specific sub-concepts (e.g., solo violin or soccer goal)
# are never diluted by unrelated prompts inside the same class.
CLASS_PROMPTS = {
    "Education": [
        "a professor or teacher teaching students at a blackboard or chalkboard in a classroom",
        "a teacher presenting an academic lesson on a digital smartboard or interactive whiteboard",
        "a student writing study notes or homework with a pen or pencil in a paper notebook",
        "a student reading a textbook or book while studying at a desk or library",
        "a student attending an online lecture, e-learning course, or tutorial on a laptop or computer screen",
        "someone typing on a computer keyboard for study, coding, or academic work",
        "students studying and learning with a teacher in a school or university lecture hall",
    ],
    "Entertainment": [
        "a musician playing violin, guitar, piano, cello, flute, or drums in a musical performance",
        "a street musician or solo artist performing classical or pop music live",
        "a live concert, stage dance performance, parade, or theatrical show",
        "a marching band, festival parade, or public musical celebration",
        "a person juggling, spinning a yoyo, or performing artistic entertainment",
        "people dancing salsa or performing choreography on a stage",
        "an entertainment show, comedy performance, or musical recital",
    ],
    "Human_Activities": [
        "a person sweeping or mopping the floor with a broom or mop indoors",
        "a janitor or homeowner cleaning a floor with a mop or broom",
        "everyday household chores such as cleaning, cooking, washing, or organizing a room",
        "a person doing daily personal care like brushing teeth, applying makeup, or getting a haircut",
        "someone walking a dog, hammering a nail, blowing candles, or cutting vegetables in a kitchen",
        "an ordinary peaceful everyday human routine activity at home or outdoors",
    ],
    "Sports": [
        "a football or soccer match with players running on a green grass field and scoring a goal",
        "a soccer player kicking a ball or scoring an acrobatic goal in a packed stadium",
        "athletes competing in basketball, cricket, tennis, volleyball, or team sports in a stadium",
        "a televised sports broadcast showing players playing soccer, football, or athletics",
        "outdoor individual sports like cycling, skiing, surfing, kayaking, skateboarding, or archery",
        "athletic competition such as fencing, golf, bowling, rock climbing, or ice dancing",
        "sports players celebrating a goal or competing on a court, pitch, or track",
    ],
    "Traffic": [
        "cars, trucks, buses, and motorcycles driving on a road or highway",
        "dashcam video footage of vehicles moving through city street traffic",
        "aerial drone view of highway lanes and commuter traffic flow",
        "busy urban intersection with cars, traffic lights, and moving vehicles",
        "roadway surveillance showing moving automobiles and street traffic",
    ],
    "Violence": [
        "people physically fighting, punching, kicking, and brawling aggressively",
        "a violent street fight, physical assault, or brutal altercation between people",
        "aggressive combat, beating, grappling, or mob violence in public",
        "CCTV or handheld footage of people attacking and hitting each other violently",
        "a real-life physical fight with punches thrown and people wrestling aggressively",
    ],
    "Wildlife": [
        "wild animals such as lions, elephants, deer, bears, monkeys, or birds in nature",
        "wildlife documentary footage of animals in a forest, jungle, savanna, or ocean",
        "wild creatures walking, hunting, flying, swimming, or grazing in their natural habitat",
        "nature footage focused on wild animals, reptiles, or birds outdoors",
    ],
}


# --- MODEL ARCHITECTURES (SUPPORTS BOTH LEGACY V1 & RETRAINED V2 CHECKPOINTS) ---
class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, lstm_out):
        attn_weights = self.attention(lstm_out)
        attn_weights = torch.softmax(attn_weights, dim=1)
        return torch.sum(attn_weights * lstm_out, dim=1)


class SIHActionBiLSTM(nn.Module):
    def __init__(
        self,
        input_dim=512,
        hidden_dim=256,
        num_layers=2,
        num_classes=len(CLASSES),
        dropout=0.5,
    ):
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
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
            noise = torch.randn_like(x) * 0.03
            x = x + noise
            mask = (torch.rand(x.size(0), x.size(1), 1, device=x.device) > 0.15).float()
            x = x * mask

        lstm_out, _ = self.lstm(x)
        attn_pool = self.attention(lstm_out)
        mean_pool = torch.mean(lstm_out, dim=1)
        max_pool = torch.max(lstm_out, dim=1)[0]
        temporal_features = torch.cat((attn_pool, mean_pool, max_pool), dim=1)

        x = self.ln1(temporal_features)
        x = self.act(self.ln2(self.fc1(x)))
        x = self.dropout(x)
        return self.fc2(x)


# --- 1. LOAD MODELS ONCE AT STARTUP ---
print("[*] Booting Rectified Hybrid AI Surveillance Pipeline...")

MODEL_PATH = os.path.join("models", "sih_lstm_model.pth")
CHECKPOINT_VERSION = 1
LSTM_L2_NORMALIZED = False
LSTM_CROP_MODE = "legacy_4_3_letterbox"
LSTM_TEMPERATURE = 1.65  # Calibrates legacy v1 logits without flattening true predictions

raw_ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
if isinstance(raw_ckpt, dict) and raw_ckpt.get("version", 1) >= 2:
    CHECKPOINT_VERSION = int(raw_ckpt["version"])
    arch = raw_ckpt.get("arch", {})
    LSTM_L2_NORMALIZED = bool(raw_ckpt.get("l2_normalized", True))
    LSTM_CROP_MODE = raw_ckpt.get("crop_mode", "center_crop")
    LSTM_TEMPERATURE = float(raw_ckpt.get("temperature", 1.25))
    lstm_model = SIHActionBiLSTM(
        input_dim=arch.get("input_dim", 512),
        hidden_dim=arch.get("hidden_dim", 128),
        num_layers=arch.get("num_layers", 1),
        num_classes=len(CLASSES),
        dropout=arch.get("dropout", 0.4),
    ).to(device)
    lstm_model.load_state_dict(raw_ckpt["state_dict"])
    print(f"[*] Loaded calibrated v{CHECKPOINT_VERSION} Bi-LSTM (T={LSTM_TEMPERATURE:.2f}).")
else:
    lstm_model = SIHActionBiLSTM(
        input_dim=512, hidden_dim=256, num_layers=2, num_classes=len(CLASSES)
    ).to(device)
    lstm_model.load_state_dict(raw_ckpt)
    print("[*] Loaded legacy v1 Bi-LSTM with 4:3 aspect-adapter + CLIP semantic guard.")
lstm_model.eval()

try:
    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32", use_safetensors=True, local_files_only=True
    ).to(device)
    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32", local_files_only=True
    )
except Exception:
    print("[*] Local CLIP cache not found. Downloading openai/clip-vit-base-patch32...")
    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32", use_safetensors=True
    ).to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()


def build_clip_prompt_bank():
    """
    Precomputes L2-normalized CLIP text embeddings for EVERY individual prompt per class.
    Keeping prompts separate (instead of averaging them into one centroid) lets Top-2 prompt
    matching score specific scenes (e.g. solo violin or soccer goal) cleanly without dilution.
    """
    prompt_bank = []
    with torch.no_grad():
        for cls_name in CLASSES:
            prompts = CLASS_PROMPTS[cls_name]
            text_inputs = clip_processor(
                text=prompts, return_tensors="pt", padding=True, truncation=True
            ).to(device)
            text_outputs = clip_model.text_model(
                input_ids=text_inputs.input_ids,
                attention_mask=text_inputs.attention_mask,
            )
            text_embeds = clip_model.text_projection(text_outputs.pooler_output)
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            prompt_bank.append(text_embeds)  # Shape: (num_prompts, 512)
    return prompt_bank


TEXT_PROMPT_BANK = build_clip_prompt_bank()
print("[*] Precomputed 7-class per-prompt CLIP semantic bank (Top-2 prompt matching).")

# Cache BOTH YOLO models once at startup (fixes per-request disk reload leak)
yolo_gater = YOLO("yolov8n.pt")
yolo_weapon_model = YOLO("yolov8s.pt")
THREAT_CLASSES = [43]  # COCO class 43 = knife


# --- 2. IMAGE PREPROCESSING UTILITIES ---
def center_crop_resize(img, target_size=(224, 224)):
    """Aspect-preserving center crop to target_size with ZERO black letterbox bars."""
    h, w = img.shape[:2]
    target_w, target_h = target_size
    scale = max(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x0 = max(0, (new_w - target_w) // 2)
    y0 = max(0, (new_h - target_h) // 2)
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def legacy_4_3_letterbox(img, target_size=(224, 224)):
    """
    Normalizes arbitrary 16:9 or 9:16 frames to 4:3 BEFORE letterboxing so legacy v1
    weights cannot use 49px/50px modern YouTube black bars as a Violence shortcut.
    """
    h, w = img.shape[:2]
    desired_ratio = 4.0 / 3.0
    curr_ratio = w / float(h)
    if curr_ratio > desired_ratio:
        new_w = int(round(h * desired_ratio))
        x0 = (w - new_w) // 2
        cropped = img[:, x0 : x0 + new_w]
    else:
        new_h = int(round(w / desired_ratio))
        y0 = (h - new_h) // 2
        cropped = img[y0 : y0 + new_h, :]

    ch, cw = cropped.shape[:2]
    tw, th = target_size
    scale = min(tw / cw, th / ch)
    rw, rh = int(cw * scale), int(ch * scale)
    resized = cv2.resize(cropped, (rw, rh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    x_off = (tw - rw) // 2
    y_off = (th - rh) // 2
    canvas[y_off : y_off + rh, x_off : x_off + rw] = resized
    return canvas


def read_candidate_frames(video_path, max_scan=64):
    """Safely extracts evenly spaced frames with VFR sequential fallback for YouTube clips."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    if total_frames >= 16:
        scan_points = np.linspace(0, total_frames - 1, min(total_frames, max_scan), dtype=int)
        for idx in scan_points:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                frames.append(frame)

    # Sequential fallback when OpenCV VFR seeking fails or returns too few frames
    if len(frames) < 16:
        cap.release()
        cap = cv2.VideoCapture(video_path)
        all_frames = []
        step = max(1, total_frames // max_scan) if total_frames > max_scan else 1
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                all_frames.append(frame)
            frame_idx += 1
        frames = all_frames

    cap.release()
    return frames


def extract_clip_embeddings(pil_images, normalize=True):
    """Version-proof CLIP ViT-B/32 visual embedding extraction."""
    inputs = clip_processor(images=pil_images, return_tensors="pt").to(device)
    with torch.no_grad():
        vision_outputs = clip_model.vision_model(pixel_values=inputs.pixel_values)
        feats = clip_model.visual_projection(vision_outputs.pooler_output)
        if normalize:
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return feats


# --- 3. BAYESIAN LOG-LINEAR FUSION & VIOLENCE FALSE-POSITIVE GUARD ---
def fuse_predictions(clip_probs, lstm_probs, peak_clip_sims, checkpoint_version=1):
    """
    Combines CLIP Zero-Shot Semantic probabilities and calibrated Bi-LSTM temporal
    probabilities via Log-Linear (Product-of-Experts) Bayesian fusion, then enforces
    a Semantic-Temporal Violence Verification Guard.
    """
    eps = 1e-4
    log_clip = np.log(np.clip(clip_probs, eps, 1.0))
    log_lstm = np.log(np.clip(lstm_probs, eps, 1.0))

    # For legacy v1 weights, dampen known Violence over-prediction when CLIP strongly confirms
    # a non-violent class (e.g. modern football/sports footage unseen by v1 UCF101 weights)
    if (
        checkpoint_version == 1
        and int(np.argmax(lstm_probs)) == VIOLENCE_IDX
        and float(clip_probs[VIOLENCE_IDX]) < 0.08
    ):
        clip_w = 0.88
    else:
        clip_w = 0.78 if checkpoint_version == 1 else 0.45
    lstm_w = 1.0 - clip_w

    log_fused = clip_w * log_clip + lstm_w * log_lstm
    log_fused = log_fused - np.max(log_fused)
    fused = np.exp(log_fused)
    fused = fused / (np.sum(fused) + 1e-8)

    pred_idx = int(np.argmax(fused))
    violence_guard_triggered = False

    # Semantic Violence Guard:
    # Prevents high-motion non-violent clips (sports, sweeping, teaching) from triggering
    # CRITICAL Violence unless CLIP semantics also confirm physical violence.
    if pred_idx == VIOLENCE_IDX:
        clip_violence_prob = float(clip_probs[VIOLENCE_IDX])
        best_non_violent_peak = max(
            float(peak_clip_sims[i]) for i in range(len(CLASSES)) if i != VIOLENCE_IDX
        )
        violence_peak = float(peak_clip_sims[VIOLENCE_IDX])
        semantic_confirmed = (clip_violence_prob >= 0.30) or (
            violence_peak - best_non_violent_peak >= 0.015
        )
        if not semantic_confirmed:
            violence_guard_triggered = True
            non_violent_scores = fused.copy()
            non_violent_scores[VIOLENCE_IDX] = -1.0
            pred_idx = int(np.argmax(non_violent_scores))
            fused[VIOLENCE_IDX] = min(fused[VIOLENCE_IDX], clip_violence_prob)
            fused = fused / (np.sum(fused) + 1e-8)

    return pred_idx, fused, violence_guard_triggered


# --- 4. MAIN ANALYSIS ENTRYPOINT ---
def analyze_video(video_path):
    candidate_frames = read_candidate_frames(video_path, max_scan=64)
    if not candidate_frames:
        return {"error": "Failed to open or decode video file."}

    # 1. YOLO object gating using cached yolov8n model
    valid_frames = []
    for frame in candidate_frames:
        results = yolo_gater(frame, verbose=False, conf=0.30)
        if len(results[0].boxes) > 0:
            valid_frames.append(frame)

    if len(valid_frames) == 0:
        valid_frames = candidate_frames

    # Uniformly sample or resample to exactly 16 frames
    final_indices = np.linspace(0, len(valid_frames) - 1, 16, dtype=int)
    sampled_bgr = [valid_frames[int(i)] for i in final_indices]

    # 2. Stream A: Spatial Weapon Detection across 8 evenly spaced frames
    # Requires >=2 frames at conf>0.55 OR single frame >=0.72 to prevent kitchen-knife false alarms
    weapon_hits = []
    for idx in [0, 2, 4, 6, 8, 10, 12, 15]:
        results = yolo_weapon_model(sampled_bgr[idx], verbose=False)[0]
        frame_max = 0.0
        for box in results.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            if cls_id in THREAT_CLASSES and conf > frame_max:
                frame_max = conf
        if frame_max > 0.55:
            weapon_hits.append(frame_max)

    threat_detected = (len(weapon_hits) >= 2) or (any(c >= 0.72 for c in weapon_hits))
    threat_details = (
        [f"Edged Weapon Confirmed ({max(weapon_hits) * 100:.1f}% across {len(weapon_hits)} frame(s))"]
        if threat_detected
        else []
    )

    # 3. Stream B1: Clean Center-Cropped CLIP Per-Prompt Top-2 Semantic Analysis (0% black bars)
    clean_pil = [
        Image.fromarray(cv2.cvtColor(center_crop_resize(f, (224, 224)), cv2.COLOR_BGR2RGB))
        for f in sampled_bgr
    ]
    clean_norm_embeds = extract_clip_embeddings(clean_pil, normalize=True)  # (16, 512)

    with torch.no_grad():
        class_frame_sims = []
        for prompt_matrix in TEXT_PROMPT_BANK:
            # Similarity of all 16 frames against each prompt of this class -> (16, num_prompts)
            sims = torch.matmul(clean_norm_embeds, prompt_matrix.T)
            k = min(2, sims.size(1))
            top_vals = torch.topk(sims, k=k, dim=1).values
            # Weight the strongest matching prompt + 2nd prompt so sub-concepts stay sharp
            cls_sim = 0.65 * top_vals[:, 0] + 0.35 * top_vals[:, -1]
            class_frame_sims.append(cls_sim)

        frame_sims = torch.stack(class_frame_sims, dim=1)  # (16, 7)
        mean_sims = frame_sims.mean(dim=0)
        topk_sims = torch.topk(frame_sims, k=min(4, frame_sims.size(0)), dim=0).values.mean(dim=0)
        blended_sims = 0.65 * mean_sims + 0.35 * topk_sims
        clip_logits = blended_sims * CLIP_LOGIT_SCALE
        clip_probs = torch.softmax(clip_logits, dim=0).cpu().numpy()
        peak_clip_sims = topk_sims.cpu().numpy()

    # 4. Stream B2: Temporal Bi-LSTM Classification
    if CHECKPOINT_VERSION >= 2 and LSTM_CROP_MODE == "center_crop":
        lstm_feats = (
            clean_norm_embeds
            if LSTM_L2_NORMALIZED
            else extract_clip_embeddings(clean_pil, normalize=False)
        )
    else:
        # Legacy v1 aspect-normalized 4:3 adapter removes modern 16:9 / 9:16 black-bar bias
        legacy_pil = [
            Image.fromarray(
                cv2.cvtColor(legacy_4_3_letterbox(f, (224, 224)), cv2.COLOR_BGR2RGB)
            )
            for f in sampled_bgr
        ]
        lstm_feats = extract_clip_embeddings(legacy_pil, normalize=False)

    X = lstm_feats.unsqueeze(0).to(device=device, dtype=torch.float32)  # (1, 16, 512)
    with torch.no_grad():
        raw_logits = lstm_model(X)[0]
        lstm_probs = torch.softmax(raw_logits / LSTM_TEMPERATURE, dim=0).cpu().numpy()

    # 5. Stream C: Semantic-Temporal Fusion & Threat Synthesis
    pred_idx, fused_probs, guard_triggered = fuse_predictions(
        clip_probs, lstm_probs, peak_clip_sims, checkpoint_version=CHECKPOINT_VERSION
    )
    action_class = CLASSES[pred_idx]
    action_conf = float(fused_probs[pred_idx] * 100.0)

    clip_top_idx = int(np.argmax(clip_probs))
    lstm_top_idx = int(np.argmax(lstm_probs))

    sorted_indices = np.argsort(fused_probs)[::-1]
    top3 = [
        {"class": CLASSES[int(i)], "confidence": round(float(fused_probs[int(i)] * 100.0), 2)}
        for i in sorted_indices[:3]
    ]

    # Suppress knife false alarms on verified peaceful everyday activities (e.g. CuttingInKitchen)
    if threat_detected and action_class == "Human_Activities" and clip_probs[VIOLENCE_IDX] < 0.20:
        threat_detected = False
        threat_details = []

    final_status = "Safe"
    alert_color = "green"
    if threat_detected:
        final_status = "CRITICAL: Armed Threat Detected"
        alert_color = "red"
    elif action_class == "Violence":
        final_status = "CRITICAL: Physical Violence Detected"
        alert_color = "red"
    elif action_class in ["Traffic", "Wildlife"]:
        final_status = f"Monitor: {action_class} Activity"
        alert_color = "yellow"

    return {
        "status": "success",
        "action_prediction": action_class,
        "action_confidence": f"{action_conf:.2f}%",
        "yolo_threat": threat_detected,
        "yolo_details": threat_details,
        "system_status": final_status,
        "alert_color": alert_color,
        "top3_predictions": top3,
        "all_probabilities": {
            CLASSES[i]: round(float(fused_probs[i] * 100.0), 2) for i in range(len(CLASSES))
        },
        "clip_semantic_prediction": CLASSES[clip_top_idx],
        "clip_semantic_confidence": f"{clip_probs[clip_top_idx] * 100.0:.2f}%",
        "lstm_temporal_prediction": CLASSES[lstm_top_idx],
        "lstm_temporal_confidence": f"{lstm_probs[lstm_top_idx] * 100.0:.2f}%",
        "pipeline_mode": f"Hybrid CLIP + Bi-LSTM (v{CHECKPOINT_VERSION})",
        "violence_guard_triggered": guard_triggered,
    }
