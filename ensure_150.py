import os
import glob
import cv2
import subprocess
from ultralytics import YOLO
import numpy as np

TRAFFIC_DIR = "Dataset/Traffic"
NUM_FRAMES = 16

def run_scraper():
    print("[*] Downloading extra videos to ensure we have enough valid ones...")
    # Just download an extra 100 videos to be safe
    cmd = [
        "yt-dlp",
        "ytsearch200:traffic camera busy street",
        "--match-filter", "duration > 15 & duration < 240",
        "-f", "bestvideo[ext=mp4][height<=480]/bestvideo[ext=mp4]",
        "--max-downloads", "100",
        "--ignore-errors",
        "-o", f"{TRAFFIC_DIR}/traffic_v3_%(autonumber)s.%(ext)s"
    ]
    subprocess.run(cmd)

def check_video(video_path, yolo_model):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < NUM_FRAMES:
        cap.release()
        return False
    
    scan_points = np.linspace(0, total_frames - 1, min(total_frames, 80), dtype=int)
    valid_frames = 0
    for idx in scan_points:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        results = yolo_model(frame, verbose=False, conf=0.3)
        if len(results[0].boxes) > 0:
            valid_frames += 1
            
    cap.release()
    return valid_frames >= NUM_FRAMES

def main():
    yolo_model = YOLO("yolov8n.pt")
    
    while True:
        videos = glob.glob(os.path.join(TRAFFIC_DIR, "*.*"))
        valid_videos = []
        
        print(f"[*] Validating {len(videos)} videos in {TRAFFIC_DIR}...")
        
        for vid in videos:
            if check_video(vid, yolo_model):
                valid_videos.append(vid)
                if len(valid_videos) == 150:
                    break
            else:
                print(f"[!] Invalid video (no objects or too short): {os.path.basename(vid)}. Deleting...")
                os.remove(vid)
                
        if len(valid_videos) == 150:
            print("[*] Exactly 150 valid videos secured.")
            # Delete any extra videos in the folder that we haven't checked or don't need
            all_vids_now = glob.glob(os.path.join(TRAFFIC_DIR, "*.*"))
            for v in all_vids_now:
                if v not in valid_videos:
                    os.remove(v)
            break
        else:
            print(f"[*] Only found {len(valid_videos)} valid videos. Need 150. Downloading more...")
            run_scraper()

if __name__ == "__main__":
    main()
