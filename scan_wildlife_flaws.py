from ultralytics import YOLO
import cv2
import os
import glob

DATA_DIR = "Dataset/Wildlife"
videos = glob.glob(os.path.join(DATA_DIR, "*.mp4")) + glob.glob(os.path.join(DATA_DIR, "*.avi")) + glob.glob(os.path.join(DATA_DIR, "*.mkv"))

model = YOLO('yolov8s.pt')

unknown_videos = []
domestic_videos = []
human_videos = []

domestic_classes = {'dog', 'cat', 'cow', 'sheep', 'horse'}

print("="*60)
print(f"ANALYZING {len(videos)} WILDLIFE VIDEOS...")
print("="*60)

for idx, f in enumerate(videos, 1):
    cap = cv2.VideoCapture(f)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        results = model(frame, verbose=False)
        detected = set()
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = model.names[cls_id]
                if conf > 0.15:
                    detected.add(class_name)
                    
        if not detected:
            unknown_videos.append(os.path.basename(f))
        else:
            if 'person' in detected:
                human_videos.append((os.path.basename(f), list(detected)))
            if detected.intersection(domestic_classes):
                domestic_videos.append((os.path.basename(f), list(detected)))
                
    if idx % 25 == 0:
        print(f"Scanned {idx}/{len(videos)}...")

print(f"\n--- UNKNOWN / BLURRY / NO CLEAR DETECTION ({len(unknown_videos)} videos) ---")
print(", ".join(unknown_videos) if unknown_videos else "None")

print(f"\n--- CONTAINS DOMESTIC ANIMALS ({len(domestic_videos)} videos) ---")
for v, d in domestic_videos:
    print(f"{v} -> Detected: {', '.join(d)}")

print(f"\n--- CONTAINS HUMANS ({len(human_videos)} videos) ---")
for v, d in human_videos:
    print(f"{v} -> Detected: {', '.join(d)}")

print("\n" + "="*60)
