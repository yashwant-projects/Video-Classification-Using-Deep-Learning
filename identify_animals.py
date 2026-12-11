from ultralytics import YOLO
import cv2
import os

files = [
    "Dataset/Wildlife/AMVBLLHH.mp4",
    "Dataset/Wildlife/AROHKKEW.mp4",
    "Dataset/Wildlife/BHIXVIMN.mp4",
    "Dataset/Wildlife/DFDDSTEK.mp4",
    "Dataset/Wildlife/EWAZQLHH.mp4"
]

model = YOLO('yolov8s.pt')

print("="*60)
print("IDENTIFYING CREATURES IN SHORT VIDEOS")
print("="*60)

for f in files:
    if not os.path.exists(f):
        print(f"File not found: {f}")
        continue
    
    cap = cv2.VideoCapture(f)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        results = model(frame, verbose=False)
        detected = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = model.names[cls_id]
                if conf > 0.15: # slightly lower threshold to ensure we catch it
                    detected.append(class_name)
                    
        if detected:
            # removing duplicates
            unique_animals = list(set(detected))
            print(f"{os.path.basename(f)}: Detected -> {', '.join(unique_animals)}")
        else:
            print(f"{os.path.basename(f)}: Detected -> Unknown (YOLO could not confidently identify)")
    else:
        print(f"{os.path.basename(f)}: Could not read frame.")
