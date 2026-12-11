import os
import cv2
import glob

DATASET_DIR = "Dataset"
CLASSES = os.listdir(DATASET_DIR)
MIN_FRAMES = 16

print("="*60)
print(f"SCANNING FOR VIDEOS WITH LESS THAN {MIN_FRAMES} FRAMES")
print("="*60)

short_videos = []
total_videos = 0

for cls in CLASSES:
    cls_path = os.path.join(DATASET_DIR, cls)
    if not os.path.isdir(cls_path):
        continue
    
    videos = glob.glob(os.path.join(cls_path, "*.mp4")) + glob.glob(os.path.join(cls_path, "*.avi")) + glob.glob(os.path.join(cls_path, "*.mkv"))
    
    for vid in videos:
        total_videos += 1
        cap = cv2.VideoCapture(vid)
        if not cap.isOpened():
            continue
            
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < MIN_FRAMES:
            short_videos.append((vid, frame_count))
            
        cap.release()

if len(short_videos) > 0:
    print(f"\nFound {len(short_videos)} video(s) that need to be replaced:\n")
    for vid, count in short_videos:
        print(f"FAILED: {vid} --> Only has {count} frames!")
else:
    print(f"\nPERFECT! Out of {total_videos} videos, ALL of them have at least {MIN_FRAMES} frames.")

print("\n" + "="*60)
