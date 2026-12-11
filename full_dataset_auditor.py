import os
import cv2
import numpy as np
from ultralytics import YOLO
import logging

logging.getLogger("ultralytics").setLevel(logging.ERROR)

DATASET_DIR = "Dataset"
CLASSES = [c for c in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, c))]

def audit_entire_dataset():
    print("============================================================")
    print("FULL DATASET ANALYSIS (ALL 7 CLASSES)")
    print("============================================================\n")
    
    model = YOLO("yolov8n.pt", verbose=False)
    
    total_videos = 0
    short_videos = []
    blank_videos = []
    no_object_videos = []
    
    class_reports = {}
    
    for cls in CLASSES:
        cls_path = os.path.join(DATASET_DIR, cls)
        videos = [v for v in os.listdir(cls_path) if v.endswith(('.mp4', '.avi', '.mkv'))]
        total_videos += len(videos)
        
        resolutions = set()
        durations = []
        fps_list = []
        
        cls_short = 0
        cls_blank = 0
        cls_no_obj = 0
        
        for vid in videos:
            vid_path = os.path.join(cls_path, vid)
            cap = cv2.VideoCapture(vid_path)
            if not cap.isOpened():
                blank_videos.append(f"{cls}/{vid}")
                cls_blank += 1
                continue
                
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            if fps > 0:
                durations.append(frame_count / fps)
                fps_list.append(fps)
            resolutions.add(f"{w}x{h}")
            
            if frame_count < 16:
                short_videos.append(f"{cls}/{vid}")
                cls_short += 1
                cap.release()
                continue
                
            # Check first 16 frames for blankness and objects
            is_blank = False
            has_detection = False
            for _ in range(16):
                ret, frame = cap.read()
                if not ret:
                    break
                if np.mean(frame) < 5 or np.std(frame) < 2:
                    is_blank = True
                
                results = model(frame, verbose=False)
                if len(results[0].boxes) > 0:
                    has_detection = True
                    
            if is_blank:
                blank_videos.append(f"{cls}/{vid}")
                cls_blank += 1
            if not has_detection:
                no_object_videos.append(f"{cls}/{vid}")
                cls_no_obj += 1
                
            cap.release()
            
        class_reports[cls] = {
            'count': len(videos),
            'resolutions': len(resolutions),
            'min_dur': min(durations) if durations else 0,
            'max_dur': max(durations) if durations else 0,
            'avg_dur': np.mean(durations) if durations else 0,
            'short': cls_short,
            'blank': cls_blank,
            'no_obj': cls_no_obj
        }
        
    print(f"Total Videos Checked: {total_videos}\n")
    
    print("--- Class-by-Class Breakdown ---")
    for cls, rep in class_reports.items():
        print(f"\n[{cls}] ({rep['count']} videos)")
        print(f"  - Diversity (Resolutions): {rep['resolutions']} unique formats.")
        print(f"  - Durations: {rep['avg_dur']:.2f}s avg (Min: {rep['min_dur']:.2f}s, Max: {rep['max_dur']:.2f}s)")
        print(f"  - Faults: {rep['short']} Too Short (<16f), {rep['blank']} Blank, {rep['no_obj']} No Objects Detected")
        
    print("\n============================================================")
    print("OVERALL FAULTS & SHORTCOMINGS DETECTED")
    print("============================================================")
    
    if short_videos:
        print(f"\n[!] INSUFFICIENT FRAMES (< 16 frames) - {len(short_videos)} videos")
        print("    These will crash the LSTM model which expects fixed sequence lengths.")
        for v in short_videos[:5]: print(f"      - {v}")
        if len(short_videos) > 5: print(f"      ... and {len(short_videos)-5} more.")
            
    if blank_videos:
        print(f"\n[!] BLANK / CORRUPT / UNREADABLE - {len(blank_videos)} videos")
        print("    These yield zero-matrices (black screens) in the first 16 frames.")
        for v in blank_videos[:5]: print(f"      - {v}")
        if len(blank_videos) > 5: print(f"      ... and {len(blank_videos)-5} more.")
            
    if no_object_videos:
        print(f"\n[!] UNCLASSIFIABLE (NO YOLO DETECTIONS) - {len(no_object_videos)} videos")
        print("    No COCO objects (person, car, animal, etc.) detected in the first 16 frames.")
        for v in no_object_videos[:5]: print(f"      - {v}")
        if len(no_object_videos) > 5: print(f"      ... and {len(no_object_videos)-5} more.")
        
    # Heuristics for overall dataset health
    print("\n--- ARCHITECTURAL & TRAINING RISKS ---")
    res_issues = [c for c, r in class_reports.items() if r['resolutions'] > 5]
    if res_issues:
        print(f"[!] Resolution Inconsistency: Classes like {res_issues} have extreme variance in aspect ratios. This can warp features during resize.")
        
    dur_issues = [c for c, r in class_reports.items() if r['max_dur'] > 20]
    if dur_issues:
        print(f"[!] Duration Inconsistency: Classes like {dur_issues} contain very long videos. The model only looks at early frames, missing late actions.")

if __name__ == "__main__":
    audit_entire_dataset()
