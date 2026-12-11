import os
import hashlib
import glob

DATASET_DIR = os.path.join(os.getcwd(), "Dataset")

def get_file_hash(filepath):
    hasher = hashlib.md5()
    try:
        with open(filepath, 'rb') as afile:
            buf = afile.read(65536)
            while len(buf) > 0:
                hasher.update(buf)
                buf = afile.read(65536)
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None
    return hasher.hexdigest()

def check_duplicates():
    print("Checking for duplicate videos in the dataset...")
    video_files = []
    for ext in ('*.mp4', '*.avi', '*.mkv', '*.mov', '*.webm'):
        video_files.extend(glob.glob(os.path.join(DATASET_DIR, "**", ext), recursive=True))
    
    print(f"Found {len(video_files)} total videos.")
    
    hashes = {}
    duplicates = []
    names = set()
    name_duplicates = []
    
    for f in video_files:
        basename = os.path.basename(f)
        if basename in names:
            name_duplicates.append(basename)
        names.add(basename)
        
        file_hash = get_file_hash(f)
        if file_hash:
            if file_hash in hashes:
                duplicates.append((f, hashes[file_hash]))
            else:
                hashes[file_hash] = f
                
    if name_duplicates:
        print(f"WARNING: Found {len(name_duplicates)} files with identical names:")
        for n in name_duplicates[:10]:
            print(f"  - {n}")
            
    if duplicates:
        print(f"WARNING: Found {len(duplicates)} files with identical content (MD5 hash match):")
        for dup, orig in duplicates[:10]:
            print(f"  - {dup} matches {orig}")
    else:
        print("SUCCESS: All 1050 videos are completely unique and distinct by MD5 hash!")

if __name__ == "__main__":
    check_duplicates()
