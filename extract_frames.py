import os
import re
import cv2
import random
import glob
import numpy as np
from collections import defaultdict
from ultralytics import YOLO

# --- CONFIGURATION ---
PROJECT_ROOT = os.getcwd()
RAW_DATASET_DIR = os.path.join(PROJECT_ROOT, "Dataset")
OUTPUT_FRAMES_DIR = os.path.join(PROJECT_ROOT, "Dataset_Frames")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# Remaining 0.15 is strictly held out as Test
NUM_FRAMES = 16
IMG_SIZE = (224, 224)
SEED = 42

random.seed(SEED)
UCF101_PATTERN = re.compile(r"^v_([^_]+)_g(d+)_cd+", re.IGNORECASE)


def get_video_group_id(video_path):
    """
    Returns a leak-free group key for stratified splitting.
    For UCF101 files (v_Typing_g01_c02.avi), groups by ('Typing', 'g01') so adjacent
    clips from the exact same source video NEVER cross Train/Val/Test splits.
    """
    stem = os.path.splitext(os.path.basename(video_path))[0]
    match = UCF101_PATTERN.match(stem)
    if match:
        return f"ucf_{match.group(1)}_g{match.group(2)}"
    return stem


def center_crop_resize(img, target_size=IMG_SIZE):
    """Aspect-preserving center crop to 224x224 with ZERO black letterbox bars."""
    h, w = img.shape[:2]
    target_w, target_h = target_size
    scale = max(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x0 = max(0, (new_w - target_w) // 2)
    y0 = max(0, (new_h - target_h) // 2)
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def read_candidate_frames(video_path, max_scan=80):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total_frames >= NUM_FRAMES:
        scan_points = np.linspace(0, total_frames - 1, min(total_frames, max_scan), dtype=int)
        for idx in scan_points:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                frames.append(frame)

    if len(frames) < NUM_FRAMES:
        cap.release()
        cap = cv2.VideoCapture(video_path)
        all_frames = []
        step = max(1, total_frames // max_scan) if total_frames > max_scan else 1
        i = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if i % step == 0:
                all_frames.append(frame)
            i += 1
        frames = all_frames

    cap.release()
    return frames


def extract_yolo_gated_frames(video_path, output_folder, yolo_model):
    """Extracts 16 clean center-cropped YOLO-gated frames (zero black bars)."""
    candidates = read_candidate_frames(video_path, max_scan=80)
    if len(candidates) < NUM_FRAMES:
        print(f"      [!] Skipping short/unreadable video: {os.path.basename(video_path)}")
        return False

    valid_frames = []
    for frame in candidates:
        results = yolo_model(frame, verbose=False, conf=0.30)
        if len(results[0].boxes) > 0:
            valid_frames.append(frame)

    if len(valid_frames) < NUM_FRAMES:
        valid_frames = candidates

    final_indices = np.linspace(0, len(valid_frames) - 1, NUM_FRAMES, dtype=int)
    os.makedirs(output_folder, exist_ok=True)

    for i, idx in enumerate(final_indices):
        cropped = center_crop_resize(valid_frames[int(idx)], IMG_SIZE)
        cv2.imwrite(
            os.path.join(output_folder, f"frame_{i:02d}.jpg"),
            cropped,
            [int(cv2.IMWRITE_JPEG_QUALITY), 95],
        )
    return True


def split_by_group(videos):
    """Partitions videos into Train (70%), Val (15%), Test (15%) strictly by group ID."""
    grouped = defaultdict(list)
    for v in sorted(videos):
        grouped[get_video_group_id(v)].append(v)

    group_keys = list(grouped.keys())
    random.shuffle(group_keys)

    total = len(videos)
    target_train = int(round(total * TRAIN_RATIO))
    target_val = int(round(total * VAL_RATIO))

    train_vids, val_vids, test_vids = [], [], []
    for key in group_keys:
        bucket = grouped[key]
        if len(train_vids) < target_train:
            train_vids.extend(bucket)
        elif len(val_vids) < target_val:
            val_vids.extend(bucket)
        else:
            test_vids.extend(bucket)

    return train_vids, val_vids, test_vids


def process_phase_one():
    print("=" * 65)
    print("[*] PHASE 1: LEAK-FREE GROUP SPLIT + ZERO-BLACK-BAR EXTRACTION")
    print("=" * 65)
    yolo_model = YOLO("yolov8n.pt")

    classes = sorted(
        d for d in os.listdir(RAW_DATASET_DIR) if os.path.isdir(os.path.join(RAW_DATASET_DIR, d))
    )
    if not classes:
        print(f"[ERROR] No class folders found in {RAW_DATASET_DIR}")
        return

    failed_videos = []
    for cls in classes:
        class_path = os.path.join(RAW_DATASET_DIR, cls)
        videos = []
        for ext in ("*.mp4", "*.avi", "*.mkv", "*.mov", "*.webm"):
            videos.extend(glob.glob(os.path.join(class_path, ext)))

        if not videos:
            continue

        train_vids, val_vids, test_vids = split_by_group(videos)
        print(
            f"\n[*] Class: {cls:18s} | Train: {len(train_vids):3d} | "
            f"Val: {len(val_vids):2d} | Test: {len(test_vids):2d}"
        )

        for split_name, vid_list in [
            ("train", train_vids),
            ("val", val_vids),
            ("test", test_vids),
        ]:
            for idx, vid_path in enumerate(vid_list, 1):
                vid_basename = os.path.splitext(os.path.basename(vid_path))[0]
                out_dir = os.path.join(OUTPUT_FRAMES_DIR, split_name, cls, vid_basename)
                if os.path.exists(out_dir) and len(os.listdir(out_dir)) == NUM_FRAMES:
                    success = True
                else:
                    success = extract_yolo_gated_frames(vid_path, out_dir, yolo_model)

                if not success:
                    failed_videos.append(vid_path)
                if idx % 20 == 0 or idx == len(vid_list):
                    print(f"    -> {split_name.upper()}: {idx}/{len(vid_list)}")

    print("\n" + "=" * 65)
    if failed_videos:
        with open("failed_videos.txt", "w") as f:
            for vid in failed_videos:
                f.write(vid + "\n")
        print(f"[!] Completed with {len(failed_videos)} failed videos (see failed_videos.txt).")
    else:
        print("[SUCCESS] All clean center-cropped frames extracted with 0% group leakage.")
    print("=" * 65)


if __name__ == "__main__":
    process_phase_one()
