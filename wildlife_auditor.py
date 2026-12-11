import os
import cv2
import openpyxl
import numpy as np
from ultralytics import YOLO

# Suppress YOLO logging
import logging
logging.getLogger("ultralytics").setLevel(logging.ERROR)

PROJECT_ROOT = os.getcwd()
TARGET_FOLDER = os.path.join(PROJECT_ROOT, "Dataset", "Wildlife")
METADATA_FILE = "AR_metadata.xlsx"

def audit_wildlife():
    print("="*60)
    print("WILDLIFE DATASET STRICT AUDIT")
    print("="*60)

    # 1. Duplicates Check
    videos = [v for v in os.listdir(TARGET_FOLDER) if v.endswith(('.mp4', '.avi', '.mkv'))]
    unique_videos = set(videos)
    print(f"[*] Total Videos: {len(videos)}")
    print(f"[*] Unique Videos: {len(unique_videos)}")
    if len(videos) != len(unique_videos):
        print("[!] DUPLICATES DETECTED!")
    else:
        print("[+] No duplicates found.")
        
    if len(videos) != 150:
        print(f"[!] Warning: Expected 150 videos, found {len(videos)}")

    # 2. Diversity Check
    wb = openpyxl.load_workbook(METADATA_FILE, data_only=True)
    sheet = wb["AR"]
    video_ids = set([os.path.splitext(v)[0] for v in videos])
    
    species_found = set()
    for row in sheet.iter_rows(min_row=2, values_only=True):
        vid = row[1]
        if vid in video_ids:
            try:
                import ast
                species_list = ast.literal_eval(row[5])
                if species_list:
                    species_found.add(species_list[0])
            except:
                pass
                
    print(f"[*] Diversity: {len(species_found)} unique species found across the 150 videos.")
    if len(species_found) > 50:
        print("[+] Dataset is highly diverse!")
    else:
        print("[-] Diversity is lower than expected.")

    # 3. First 16 Frames Analysis (Blank / Classifiable)
    print("\n[*] Analyzing first 16 frames of each video for blankness and classifiable objects...")
    
    # Load YOLO model
    model = YOLO("yolov8n.pt", verbose=False)
    
    blank_videos = []
    unclassifiable_videos = []
    
    for i, vid in enumerate(videos):
        vid_path = os.path.join(TARGET_FOLDER, vid)
        cap = cv2.VideoCapture(vid_path)
        
        frames_checked = 0
        is_blank = False
        has_detection = False
        
        while frames_checked < 16:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Check for blank frame (very dark or very bright/uniform)
            # If mean pixel value is extremely low or extremely high with low std dev
            mean_val = np.mean(frame)
            std_val = np.std(frame)
            if mean_val < 5 or std_val < 2:
                is_blank = True
                
            # Run YOLO
            results = model(frame, verbose=False)
            if len(results[0].boxes) > 0:
                has_detection = True
                
            frames_checked += 1
            
        cap.release()
        
        if is_blank or frames_checked < 16:
            blank_videos.append(vid)
        elif not has_detection:
            unclassifiable_videos.append(vid)
            
        if (i+1) % 30 == 0:
            print(f"    ... checked {i+1}/150 videos")

    print("\n--- Frame Analysis Results ---")
    if blank_videos:
        print(f"[!] Found {len(blank_videos)} videos with blank/corrupt frames in the first 16 frames:")
        for b in blank_videos:
            print(f"   - {b}")
    else:
        print("[+] No blank or corrupt frames found in the first 16 frames of any video.")

    if unclassifiable_videos:
        print(f"[!] Found {len(unclassifiable_videos)} videos where YOLOv8 detected NO objects in the first 16 frames:")
        for u in unclassifiable_videos[:10]:
            print(f"   - {u}")
        if len(unclassifiable_videos) > 10:
            print(f"   ... and {len(unclassifiable_videos) - 10} more.")
    else:
        print("[+] All videos have classifiable objects detected within the first 16 frames!")
        
    print("="*60)

if __name__ == "__main__":
    audit_wildlife()
