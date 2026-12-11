import os
import ast
import random
import openpyxl
import tarfile

PROJECT_ROOT = os.getcwd()
METADATA_FILE = "AR_metadata.xlsx"
TAR_FILE = os.path.join(PROJECT_ROOT, "video.tar.gz")
TARGET_FOLDER = os.path.join(PROJECT_ROOT, "Dataset", "Wildlife")
SEED = 42

random.seed(SEED)
os.makedirs(TARGET_FOLDER, exist_ok=True)


def extract_wildlife_from_tar(per_parent_limit=30):
    print("=" * 60)
    print("[*] REPRODUCIBLE ANIMAL-KINGDOM WILDLIFE EXTRACTION")
    print("=" * 60)

    if not os.path.exists(METADATA_FILE):
        print(f"[ERROR] Missing metadata file: {METADATA_FILE}")
        return
    if not os.path.exists(TAR_FILE):
        print(f"[ERROR] Missing archive: {TAR_FILE}")
        return

    wb = openpyxl.load_workbook(METADATA_FILE, data_only=True)
    sheet = wb["AR"]

    targets = {"Mammal": {}, "Bird": {}, "Reptile": {}, "Fish": {}, "Amphibian": {}}
    seen_video_ids = set()

    for row in sheet.iter_rows(min_row=2, values_only=True):
        if not row or len(row) < 7:
            continue
        video_id, animal_str, parent_class_str = row[1], row[5], row[6]
        if not video_id or not parent_class_str or not animal_str:
            continue
        if video_id in seen_video_ids:
            continue

        try:
            parent_classes = ast.literal_eval(str(parent_class_str))
            species_list = ast.literal_eval(str(animal_str))
        except (ValueError, SyntaxError, TypeError):
            continue

        if parent_classes and species_list:
            primary_parent = parent_classes[0]
            primary_species = species_list[0]
            if primary_parent in targets and primary_species not in targets[primary_parent]:
                targets[primary_parent][primary_species] = str(video_id)
                seen_video_ids.add(video_id)

    selected_videos = []
    for animal_class in sorted(targets.keys()):
        unique_videos = sorted(targets[animal_class].values())
        count = min(per_parent_limit, len(unique_videos))
        sampled = random.sample(unique_videos, count)
        selected_videos.extend(sampled)
        print(f"    - {animal_class:10s}: selected {len(sampled)} unique species videos")

    target_filenames = {
        f"{vid}{ext}" for vid in selected_videos for ext in (".mp4", ".mkv", ".avi")
    }
    copied_count = 0

    with tarfile.open(TAR_FILE, "r:*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            base_name = os.path.basename(member.name)
            if base_name in target_filenames:
                stream = tar.extractfile(member)
                if stream is None:
                    continue
                payload = stream.read()
                if len(payload) < 1024:
                    continue
                dest_path = os.path.join(TARGET_FOLDER, base_name)
                with open(dest_path, "wb") as out_f:
                    out_f.write(payload)
                copied_count += 1
                if copied_count >= len(selected_videos):
                    break

    print(f"[SUCCESS] Extracted {copied_count}/{len(selected_videos)} wildlife clips.")


if __name__ == "__main__":
    extract_wildlife_from_tar()
