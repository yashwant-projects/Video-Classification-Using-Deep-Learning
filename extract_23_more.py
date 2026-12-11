import os
import ast
import random
import openpyxl
import tarfile
import cv2
import tempfile
import shutil

PROJECT_ROOT = os.getcwd()
METADATA_FILE = "AR_metadata.xlsx"
TAR_FILE = os.path.join(PROJECT_ROOT, "video.tar.gz") 
TARGET_FOLDER = os.path.join(PROJECT_ROOT, "Dataset", "Wildlife")

FORBIDDEN_WORDS = ['dog', 'cat', 'cow', 'human', 'person', 'people', 'man', 'woman', 'child', 'boy', 'girl', 'sheep', 'pig', 'horse', 'chicken', 'goat', 'pet', 'domestic']

def is_wild(species_list):
    for species in species_list:
        sp_lower = species.lower()
        for fw in FORBIDDEN_WORDS:
            if fw in sp_lower:
                return False
    return True

def extract_missing_wildlife():
    print("=" * 50)
    print("[*] Finding 23 replacement Wildlife videos (Wild only, >=16 frames)...")
    
    existing_videos = set(os.listdir(TARGET_FOLDER))
    existing_ids = set([os.path.splitext(v)[0] for v in existing_videos])
    print(f"[*] Currently have {len(existing_videos)} videos in Wildlife.")
    
    wb = openpyxl.load_workbook(METADATA_FILE, data_only=True)
    sheet = wb["AR"]
    
    candidates = []
    
    for row in sheet.iter_rows(min_row=2, values_only=True):
        video_id = row[1]
        animal_str = row[5]
        parent_class_str = row[6]
        
        if not video_id or not parent_class_str or not animal_str:
            continue
            
        if video_id in existing_ids:
            continue 
            
        try:
            species_list = ast.literal_eval(animal_str)
            if is_wild(species_list):
                candidates.append(video_id)
        except:
            continue

    random.shuffle(candidates)
    
    needed = 150 - len(existing_videos)
    if needed <= 0:
        print("Dataset is already full at 150 videos.")
        return
        
    print(f"[*] Found {len(candidates)} wild candidates. Will extract and test until we have {needed} valid videos.")
    
    # We create a set of candidate filenames.
    target_filenames = set()
    for vid in candidates:
        for ext in ['.mp4', '.mkv', '.avi']:
            target_filenames.add(f"{vid}{ext}")
            
    copied_count = 0
    temp_dir = tempfile.mkdtemp()
    
    try:
        with tarfile.open(TAR_FILE, "r") as tar:
            for member in tar: 
                base_name = os.path.basename(member.name)
                if base_name in target_filenames:
                    source_stream = tar.extractfile(member)
                    if source_stream:
                        temp_path = os.path.join(temp_dir, base_name)
                        with open(temp_path, "wb") as f:
                            f.write(source_stream.read())
                            
                        # Check frame count
                        cap = cv2.VideoCapture(temp_path)
                        if cap.isOpened():
                            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            cap.release()
                            if frames >= 16:
                                # Valid video! Move it to final location
                                target_path = os.path.join(TARGET_FOLDER, base_name)
                                shutil.move(temp_path, target_path)
                                copied_count += 1
                                print(f"    -> [VALID] Extracted: {base_name} ({frames} frames) ({copied_count}/{needed})")
                            else:
                                print(f"    -> [INVALID] Skipped {base_name} (Only {frames} frames)")
                                os.remove(temp_path)
                        else:
                            print(f"    -> [INVALID] Skipped {base_name} (Could not open)")
                            os.remove(temp_path)
                            
                        if copied_count >= needed:
                            break
    except FileNotFoundError:
        print(f"\n[ERROR] Could not find {TAR_FILE}.")
    except Exception as e:
        print(f"\n[ERROR] {e}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    print("\n" + "=" * 50)
    print(f"[SUCCESS] REPLACEMENT COMPLETE! Added {copied_count} valid videos.")
    print("=" * 50)

if __name__ == "__main__":
    extract_missing_wildlife()
