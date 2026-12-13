import os
import re
import glob
import shutil
import zipfile
import random
from collections import defaultdict

PROJECT_ROOT = os.getcwd()
TARGET_BASE = os.path.join(PROJECT_ROOT, "Dataset")
UCF_ZIP_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "archive.zip"),
    os.path.join(PROJECT_ROOT, "UCF101.zip"),
    os.path.join(PROJECT_ROOT, "UCF-101.zip"),
]
UCF_DIR_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "UCF-101"),
    os.path.join(PROJECT_ROOT, "UCF101"),
    os.path.join(PROJECT_ROOT, "ucf101"),
]
SEED = 42
random.seed(SEED)

# Expanded UCF101 mapping adding Football/Soccer and broader sports/activities
MAPPING = {
    "Human_Activities": [
        "ApplyEyeMakeup", "ApplyLipstick", "BabyCrawling", "BlowDryHair", "BlowingCandles",
        "BrushingTeeth", "CuttingInKitchen", "Haircut", "Hammering", "MoppingFloor",
        "ShavingBeard", "WalkingWithDog", "Knitting", "Mixing",
    ],
    "Sports": [
        "Archery", "BaseballPitch", "Basketball", "BasketballDunk", "Biking", "Bowling",
        "CliffDiving", "CricketShot", "Fencing", "FieldHockeyPenalty", "FrisbeeCatch",
        "GolfSwing", "HorseRiding", "IceDancing", "JumpRope", "Kayaking",
        "RockClimbingIndoor", "Rowing", "SkateBoarding", "Skiing",
        "SoccerJuggling", "SoccerPenalty", "Surfing", "TableTennisShot",
        "TennisSwing", "VolleyballSpiking",
    ],
    "Entertainment": [
        "BandMarching", "Drumming", "JugglingBalls", "MilitaryParade", "PlayingCello",
        "PlayingDhol", "PlayingFlute", "PlayingGuitar", "PlayingPiano", "PlayingSitar",
        "PlayingTabla", "PlayingViolin", "SalsaSpin", "YoYo",
    ],
    "Education": [
        "WritingOnBoard", "Typing",
    ],
}

UCF_GROUP_RE = re.compile(r"^v_([^_]+)_g(d+)_cd+", re.IGNORECASE)


def _group_key(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    m = UCF_GROUP_RE.match(stem)
    return f"{m.group(1)}_g{m.group(2)}" if m else stem


def sample_group_diverse(items, target_count, name_fn):
    """Round-robin samples items across distinct UCF101 gXX groups before taking a 2nd clip."""
    by_group = defaultdict(list)
    for item in items:
        by_group[_group_key(name_fn(item))].append(item)

    selected = []
    group_keys = sorted(by_group.keys())
    random.shuffle(group_keys)

    round_idx = 0
    while len(selected) < target_count:
        added_this_round = False
        for grp in group_keys:
            bucket = by_group[grp]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                added_this_round = True
                if len(selected) >= target_count:
                    break
        if not added_this_round:
            break
        round_idx += 1
    return selected


def _clear_old_ucf_clips(out_dir):
    """Removes previous UCF101 clips (v_*.avi / v_*.mp4) while keeping yt_modern_* clips."""
    if not os.path.isdir(out_dir):
        return
    for fname in os.listdir(out_dir):
        if fname.startswith("yt_modern_"):
            continue
        if fname.lower().endswith((".avi", ".mp4", ".mkv", ".mov")):
            os.remove(os.path.join(out_dir, fname))


def _extract_from_zip(zip_path, target_per_class):
    print(f"[*] Found UCF101 archive: {zip_path}")
    found = {cat: {folder: [] for folder in folders} for cat, folders in MAPPING.items()}
    with zipfile.ZipFile(zip_path, "r") as z:
        for fi in z.infolist():
            if fi.is_dir():
                continue
            parent = os.path.basename(os.path.dirname(fi.filename))
            for cat, valid in MAPPING.items():
                if parent in valid:
                    found[cat][parent].append(fi)

        for cat, folders_dict in found.items():
            active = {k: v for k, v in folders_dict.items() if v}
            if not active:
                continue
            base = target_per_class // len(active)
            rem = target_per_class % len(active)
            chosen = []
            for folder in sorted(active.keys()):
                files = active[folder]
                take = base + (1 if rem > 0 else 0)
                if rem > 0:
                    rem -= 1
                chosen.extend(
                    sample_group_diverse(files, min(take, len(files)), lambda fi: fi.filename)
                )

            out_dir = os.path.join(TARGET_BASE, cat)
            os.makedirs(out_dir, exist_ok=True)
            _clear_old_ucf_clips(out_dir)
            for fi in chosen:
                dest = os.path.join(out_dir, os.path.basename(fi.filename))
                with z.open(fi) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
            print(f"    - {cat:18s}: extracted {len(chosen)} group-diverse UCF101 clips")


def _extract_from_folder(ucf_root, target_per_class):
    print(f"[*] Found extracted UCF101 folder: {ucf_root}")
    for cat, valid_folders in MAPPING.items():
        active = {}
        for folder in valid_folders:
            fdir = os.path.join(ucf_root, folder)
            if os.path.isdir(fdir):
                clips = sorted(
                    p for p in glob.glob(os.path.join(fdir, "*.*"))
                    if p.lower().endswith((".avi", ".mp4", ".mkv", ".mov"))
                )
                if clips:
                    active[folder] = clips
        if not active:
            continue

        base = target_per_class // len(active)
        rem = target_per_class % len(active)
        chosen = []
        for folder in sorted(active.keys()):
            files = active[folder]
            take = base + (1 if rem > 0 else 0)
            if rem > 0:
                rem -= 1
            chosen.extend(sample_group_diverse(files, min(take, len(files)), lambda p: p))

        out_dir = os.path.join(TARGET_BASE, cat)
        os.makedirs(out_dir, exist_ok=True)
        _clear_old_ucf_clips(out_dir)
        for src in chosen:
            shutil.copy2(src, os.path.join(out_dir, os.path.basename(src)))
        print(f"    - {cat:18s}: copied {len(chosen)} group-diverse UCF101 clips")


def _rebalance_existing_dataset(target_per_class):
    """
    Fallback when archive.zip / UCF-101/ is not on disk: prunes existing Dataset/<class>
    UCF101 clips down to the 90 most group-diverse gXX videos, making room for 60 modern
    16:9 / 9:16 YouTube videos from scrape_modern_videos.py.
    """
    print("[*] No local archive.zip or UCF-101/ folder found.")
    print("[*] Rebalancing existing Dataset/ UCF101 clips by distinct gXX groups instead...")
    any_found = False
    for cat in MAPPING.keys():
        out_dir = os.path.join(TARGET_BASE, cat)
        if not os.path.isdir(out_dir):
            continue
        ucf_clips = sorted(
            os.path.join(out_dir, f)
            for f in os.listdir(out_dir)
            if not f.startswith("yt_modern_") and f.lower().endswith((".avi", ".mp4", ".mkv", ".mov"))
        )
        if not ucf_clips:
            continue
        any_found = True
        if len(ucf_clips) <= target_per_class:
            print(f"    - {cat:18s}: keeping all {len(ucf_clips)} existing UCF101 clips")
            continue
        keep = set(sample_group_diverse(ucf_clips, target_per_class, lambda p: p))
        removed = 0
        for p in ucf_clips:
            if p not in keep:
                os.remove(p)
                removed += 1
        print(f"    - {cat:18s}: kept {len(keep)} group-diverse clips (pruned {removed} duplicates)")

    if not any_found:
        print("[ERROR] Neither archive.zip, UCF-101/, nor existing Dataset/ videos were found.")
        print("        Place your Dataset/ folder or UCF101 archive.zip in the project root first.")


def extract_ucf101_balanced(target_per_class=90):
    print("=" * 65)
    print("[*] GROUP-DIVERSE UCF101 DATASET BALANCER (90 UCF101 + 60 MODERN)")
    print("=" * 65)

    zip_path = next((p for p in UCF_ZIP_CANDIDATES if os.path.exists(p)), None)
    dir_path = next((p for p in UCF_DIR_CANDIDATES if os.path.isdir(p)), None)

    if zip_path:
        _extract_from_zip(zip_path, target_per_class)
    elif dir_path:
        _extract_from_folder(dir_path, target_per_class)
    else:
        _rebalance_existing_dataset(target_per_class)

    print("\n[*] Next step: run 'python scrape_modern_videos.py' to add 60 modern HD/portrait clips per class.")


if __name__ == "__main__":
    extract_ucf101_balanced(target_per_class=90)
