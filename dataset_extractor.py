import os
import re
import zipfile
import random
from collections import defaultdict

PROJECT_ROOT = os.getcwd()
TARGET_BASE = os.path.join(PROJECT_ROOT, "Dataset")
UCF_ZIP = os.path.join(PROJECT_ROOT, "archive.zip")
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


def sample_group_diverse(file_infos, target_count):
    """Samples files maximizing distinct UCF101 gXX groups before taking a second clip."""
    by_group = defaultdict(list)
    for fi in file_infos:
        stem = os.path.splitext(os.path.basename(fi.filename))[0]
        m = UCF_GROUP_RE.match(stem)
        grp = m.group(2) if m else stem
        by_group[grp].append(fi)

    selected = []
    group_keys = list(by_group.keys())
    random.shuffle(group_keys)

    # Round-robin across unique groups (1st clip from each group, then 2nd, etc.)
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


def extract_ucf101_balanced(target_per_class=90):
    """
    Extracts target_per_class UCF101 videos per category, leaving room for 60 modern
    16:9 / 9:16 YouTube videos per category from scrape_modern_videos.py (total 150/class).
    """
    if not os.path.exists(UCF_ZIP):
        print(f"[ERROR] Could not find {UCF_ZIP}.")
        return

    found = {cat: {folder: [] for folder in folders} for cat, folders in MAPPING.items()}
    with zipfile.ZipFile(UCF_ZIP, "r") as z:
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
            for folder, files in active.items():
                take = base + (1 if rem > 0 else 0)
                if rem > 0:
                    rem -= 1
                chosen.extend(sample_group_diverse(files, min(take, len(files))))

            out_dir = os.path.join(TARGET_BASE, cat)
            os.makedirs(out_dir, exist_ok=True)
            for fi in chosen:
                dest = os.path.join(out_dir, os.path.basename(fi.filename))
                with z.open(fi) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
            print(f"[*] {cat:18s}: extracted {len(chosen)} group-diverse UCF101 clips.")


if __name__ == "__main__":
    extract_ucf101_balanced(target_per_class=90)
