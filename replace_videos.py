import os
import zipfile
import tarfile
import shutil
import glob
from ultralytics import YOLO
import sys

sys.path.append(os.getcwd())
from extract_frames import extract_yolo_gated_frames

DATASET_DIR = os.path.join(os.getcwd(), "Dataset")
TEMP_DIR = os.path.join(os.getcwd(), "temp_extract")
TEMP_FRAMES = os.path.join(TEMP_DIR, "frames")
os.makedirs(TEMP_FRAMES, exist_ok=True)

yolo_model = YOLO("yolov8n.pt")

print("Removing failed videos...")
failed_basenames = []
if os.path.exists("failed_videos.txt"):
    with open("failed_videos.txt", "r") as f:
        for line in f:
            vid_path = line.strip()
            if not vid_path: continue
            failed_basenames.append(os.path.basename(vid_path))
            if os.path.exists(vid_path):
                os.remove(vid_path)
                print(f"Deleted {vid_path}")

def get_existing_basenames(cls):
    path = os.path.join(DATASET_DIR, cls)
    if not os.path.exists(path): return []
    return [os.path.basename(f) for f in glob.glob(os.path.join(path, "*.*"))]

def is_valid_candidate(candidate_name, cls):
    if candidate_name in failed_basenames:
        return False
    if candidate_name in get_existing_basenames(cls):
        return False
    return True

def test_and_move_candidate(video_path, cls):
    success = extract_yolo_gated_frames(video_path, TEMP_FRAMES, yolo_model)
    if success:
        dest_video = os.path.join(DATASET_DIR, cls, os.path.basename(video_path))
        shutil.copy(video_path, dest_video)
        for f in glob.glob(os.path.join(TEMP_FRAMES, "*.jpg")):
            os.remove(f)
        return True
    return False

print("Replacing Traffic...")
found_traffic = 0
try:
    with zipfile.ZipFile("archive (3).zip", "r") as z:
        for name in z.namelist():
            if name.endswith(".avi") and "cctv" in name:
                basename = os.path.basename(name)
                if is_valid_candidate(basename, "Traffic"):
                    extracted_path = z.extract(name, TEMP_DIR)
                    if test_and_move_candidate(extracted_path, "Traffic"):
                        print(f"Successfully replaced 1 Traffic with {basename}")
                        found_traffic += 1
                        break
except Exception as e:
    print(e)

ucf_needs = {
    "Entertainment": {"Drumming": 1},
    "Sports": {"CliffDiving": 2, "HorseRiding": 2, "Kayaking": 3, "Surfing": 1}
}
print("Replacing UCF101 videos...")
try:
    with zipfile.ZipFile("archive.zip", "r") as z:
        names = z.namelist()
        for cls, sub_needs in ucf_needs.items():
            for keyword, count in sub_needs.items():
                found = 0
                for name in names:
                    if found >= count: break
                    if name.endswith(".avi") and keyword in name:
                        basename = os.path.basename(name)
                        if is_valid_candidate(basename, cls):
                            extracted_path = z.extract(name, TEMP_DIR)
                            if test_and_move_candidate(extracted_path, cls):
                                print(f"Successfully replaced {keyword} in {cls} with {basename}")
                                found += 1
except Exception as e:
    print(e)

print("Replacing Wildlife...")
found_wildlife = 0
try:
    with tarfile.open("video.tar.gz", "r:gz") as t:
        for member in t:
            if found_wildlife >= 50:
                break
            if member.isfile() and member.name.endswith(".mp4"):
                basename = os.path.basename(member.name)
                if is_valid_candidate(basename, "Wildlife"):
                    t.extract(member, TEMP_DIR)
                    extracted_path = os.path.join(TEMP_DIR, member.name)
                    if test_and_move_candidate(extracted_path, "Wildlife"):
                        found_wildlife += 1
                        print(f"Successfully replaced Wildlife {basename} ({found_wildlife}/50)")
                    os.remove(extracted_path)
except Exception as e:
    print(e)

print("Replacement Complete!")
