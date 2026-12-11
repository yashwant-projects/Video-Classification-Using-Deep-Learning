import os
import cv2
import glob

DATASET_DIR = "Dataset"
CLASSES = os.listdir(DATASET_DIR)

print("="*60)
print("DATASET ANALYSIS REPORT")
print("="*60)

total_videos = 0
corrupt_files = []
class_stats = {}

for cls in CLASSES:
    cls_path = os.path.join(DATASET_DIR, cls)
    if not os.path.isdir(cls_path):
        continue
    
    videos = glob.glob(os.path.join(cls_path, "*.mp4")) + glob.glob(os.path.join(cls_path, "*.avi")) + glob.glob(os.path.join(cls_path, "*.mkv"))
    num_videos = len(videos)
    total_videos += num_videos
    
    durations = []
    fps_list = []
    resolutions = set()
    
    for vid in videos:
        if os.path.getsize(vid) == 0:
            corrupt_files.append(vid)
            continue
            
        cap = cv2.VideoCapture(vid)
        if not cap.isOpened():
            corrupt_files.append(vid)
            continue
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if fps > 0:
            duration = frame_count / fps
            durations.append(duration)
            fps_list.append(fps)
        
        resolutions.add(f"{width}x{height}")
        cap.release()
        
    class_stats[cls] = {
        'count': num_videos,
        'durations': durations,
        'fps': fps_list,
        'resolutions': len(resolutions)
    }

print(f"\nTotal Videos Found: {total_videos}")
print(f"Number of Classes: {len(CLASSES)}")

print("\n--- Class Breakdown & Diversity ---")
for cls, stats in class_stats.items():
    durs = stats['durations']
    if len(durs) > 0:
        avg_dur = sum(durs)/len(durs)
        min_dur, max_dur = min(durs), max(durs)
    else:
        avg_dur = min_dur = max_dur = 0
        
    print(f"\n[ {cls} ]:")
    print(f"   - Count: {stats['count']} videos")
    print(f"   - Diversity (Resolutions): {stats['resolutions']} unique resolutions found.")
    print(f"   - Duration: Avg {avg_dur:.2f}s (Min: {min_dur:.2f}s, Max: {max_dur:.2f}s)")

print("\n--- Faults & Corruptions ---")
if corrupt_files:
    print(f"FOUND {len(corrupt_files)} CORRUPT/UNREADABLE FILES:")
    for f in corrupt_files[:5]:
        print(f"   - {f}")
    if len(corrupt_files) > 5:
        print(f"   ... and {len(corrupt_files) - 5} more.")
else:
    print("All Good! No zero-byte or completely corrupt video files detected.")
print("="*60)
