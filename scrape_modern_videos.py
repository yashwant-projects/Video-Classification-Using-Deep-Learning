import os
import re
import sys
import cv2
import glob
import shutil
import random
import subprocess
from collections import defaultdict

SEED = 42
random.seed(SEED)
TARGET_PER_CLASS = 150
VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".mov", ".webm")
ARCHIVE_FILE = os.path.join("Dataset", ".yt_modern_archive.txt")
UCF_GROUP_RE = re.compile(r"^v_([^_]+)_g(d+)_cd+", re.IGNORECASE)

# --- EDUCATION: 6 EQUAL SUB-CATEGORIES x 25 VIDEOS = EXACTLY 150 ---
#   1. Typing (25 UCF101 v_Typing_* distinct gXX groups)
#   2. Blackboard (15 UCF101 v_WritingOnBoard_* + 10 modern YouTube blackboard = 25)
#   3. Smartboard teaching / presenting (25 modern YouTube)
#   4. Writing with pen/pencil in notebook (25 modern YouTube)
#   5. Reading a book / textbook studying (25 modern YouTube)
#   6. Computer/laptop screen-based education / online lecture (25 modern YouTube)
EDUCATION_MODERN_BUCKETS = [
    (
        "yt_edu_blackboard",
        10,
        [
            "ytsearch45:professor teaching math physics on blackboard lecture",
            "ytsearch45:teacher writing equations on chalkboard classroom",
            "ytsearch45:university blackboard lecture teaching students #shorts",
        ],
    ),
    (
        "yt_edu_smartboard",
        25,
        [
            "ytsearch45:teacher teaching on smartboard interactive whiteboard classroom",
            "ytsearch45:professor presenting lesson on digital smart board screen",
            "ytsearch45:smartboard classroom teaching demo education #shorts",
            "ytsearch45:interactive flat panel digital board teaching class",
        ],
    ),
    (
        "yt_edu_notebook",
        25,
        [
            "ytsearch45:student writing notes with pen in notebook study",
            "ytsearch45:writing homework with pencil on paper notebook #shorts",
            "ytsearch45:hand writing study notes pen notebook closeup",
            "ytsearch45:student taking handwritten notes in class notebook",
            "ytsearch45:calligraphy pen writing notebook desk study #shorts",
        ],
    ),
    (
        "yt_edu_reading",
        25,
        [
            "ytsearch45:student reading textbook studying at desk library",
            "ytsearch45:person reading book flipping pages studying #shorts",
            "ytsearch45:study with me reading a book quiet desk library",
            "ytsearch45:college student studying books in library",
            "ytsearch45:reading novel book pages closeup cozy desk #shorts",
        ],
    ),
    (
        "yt_edu_online",
        25,
        [
            "ytsearch45:student attending online class lecture on laptop",
            "ytsearch45:watching online course tutorial on laptop desk studying",
            "ytsearch45:student learning coding on laptop screen #shorts",
            "ytsearch45:zoom online lecture student taking notes laptop",
            "ytsearch45:e-learning computer screen study session desk #shorts",
        ],
    ),
]

# --- TOP-UP QUERIES FOR OTHER UCF101 CLASSES UNTIL EXACTLY 150 VALID VIDEOS EACH ---
OTHER_CLASS_QUERIES = {
    "Sports": [
        "ytsearch45:football soccer match goal highlights short",
        "ytsearch45:basketball cricket tennis match highlights short",
        "ytsearch45:football skills running stadium sports #shorts",
        "ytsearch45:badminton volleyball athletics competition highlights",
    ],
    "Human_Activities": [
        "ytsearch45:person sweeping mopping floor cleaning house #shorts",
        "ytsearch45:cooking chopping vegetables kitchen home routine #shorts",
        "ytsearch45:folding laundry washing dishes household chores home",
        "ytsearch45:watering plants gardening walking dog daily routine",
        "ytsearch45:cleaning room organizing desk everyday home chores",
    ],
    "Entertainment": [
        "ytsearch45:violin guitar piano street musician performance #shorts",
        "ytsearch45:live music concert band stage dance performance short",
        "ytsearch45:stage show juggling magic parade live entertainment",
        "ytsearch45:classical dance singing musical recital stage performance",
    ],
}


def _resolve_ytdlp_cmd():
    if shutil.which("yt-dlp"):
        return ["yt-dlp"]
    return [sys.executable, "-m", "yt_dlp"]


def _is_valid_video(path):
    """Confirms the file is non-empty and OpenCV can read at least 16 frames."""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) < 40_000:
            return False
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return False
        ok_frames = 0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total >= 16:
            ret, frame = cap.read()
            cap.release()
            return bool(ret and frame is not None)
        while ok_frames < 16:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            ok_frames += 1
        cap.release()
        return ok_frames >= 16
    except Exception:
        return False


def _list_videos(folder, prefix=None):
    if not os.path.isdir(folder):
        return []
    out = []
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith(VIDEO_EXTS):
            continue
        if prefix and not fname.startswith(prefix):
            continue
        out.append(os.path.join(folder, fname))
    return out


def _cleanup_broken_files(folder, prefix=None):
    removed = 0
    if not os.path.isdir(folder):
        return 0
    for fname in os.listdir(folder):
        fpath = os.path.join(folder, fname)
        if not os.path.isfile(fpath):
            continue
        if fname.endswith((".part", ".ytdl", ".temp")):
            os.remove(fpath)
            removed += 1
            continue
        if prefix and not fname.startswith(prefix):
            continue
        if fname.lower().endswith(VIDEO_EXTS) and not _is_valid_video(fpath):
            os.remove(fpath)
            removed += 1
    return removed


def _prune_ucf_by_group(file_paths, keep_count):
    """Keeps keep_count files spanning the maximum number of distinct UCF101 gXX groups."""
    if len(file_paths) <= keep_count:
        return list(file_paths)
    by_group = defaultdict(list)
    for p in sorted(file_paths):
        stem = os.path.splitext(os.path.basename(p))[0]
        m = UCF_GROUP_RE.match(stem)
        grp = f"{m.group(1)}_g{m.group(2)}" if m else stem
        by_group[grp].append(p)

    group_keys = sorted(by_group.keys())
    random.shuffle(group_keys)
    keep = []
    round_idx = 0
    while len(keep) < keep_count:
        added = False
        for grp in group_keys:
            bucket = by_group[grp]
            if round_idx < len(bucket):
                keep.append(bucket[round_idx])
                added = True
                if len(keep) >= keep_count:
                    break
        if not added:
            break
        round_idx += 1

    keep_set = set(keep)
    for p in file_paths:
        if p not in keep_set:
            os.remove(p)
    return keep


def _ytdlp_common_args(remaining, out_template, browser=None):
    args = [
        "--no-playlist",
        "--sleep-requests",
        "1",
        "--sleep-interval",
        "1",
        "--max-sleep-interval",
        "3",
        "--match-filter",
        "duration >= 5 & duration <= 300",
        # Prefer OpenCV-compatible H.264 (avc1) or universal MP4 format 18 (avoids AV1 decode failures)
        "-f",
        "best[height<=720][vcodec^=avc1]/bestvideo[height<=720][vcodec^=avc1]/18/best[height<=720][ext=mp4]/best[height<=720]",
        "--max-downloads",
        str(remaining + 2),
        "--socket-timeout",
        "15",
        "--retries",
        "2",
        "--ignore-errors",
        "--no-overwrites",
        "-o",
        out_template,
    ]
    if browser:
        args.extend(["--cookies-from-browser", browser])
    return args


def _run_ytdlp_query(base_cmd, query, remaining, out_tpl, browser=None):
    res = subprocess.run(
        base_cmd + [query] + _ytdlp_common_args(remaining, out_tpl, browser=browser),
        capture_output=True,
        text=True,
        check=False,
    )
    err_lines = [
        line.strip()
        for line in (res.stderr or "").splitlines()
        if "ERROR:" in line or "Sign in to confirm" in line or "HTTP Error 429" in line
    ]
    return err_lines


def _download_until_target(base_cmd, out_dir, prefix, target_count, queries, browser=None):
    """Downloads videos using primary + fallback queries until prefix hits target_count valid files."""
    for q_idx, query in enumerate(queries):
        _cleanup_broken_files(out_dir, prefix=prefix)
        current = _list_videos(out_dir, prefix=prefix)
        remaining = target_count - len(current)
        if remaining <= 0:
            break

        before_cnt = len(current)
        print(f"    -> [{prefix}] have {before_cnt}/{target_count}, fetching up to {remaining}: {query}")
        out_tpl = os.path.join(out_dir, f"{prefix}_{q_idx}_%(id)s.%(ext)s")
        err_lines = _run_ytdlp_query(base_cmd, query, remaining, out_tpl, browser=browser)
        bad_removed = _cleanup_broken_files(out_dir, prefix=prefix)
        after_cnt = len(_list_videos(out_dir, prefix=prefix))
        print(f"       downloaded +{after_cnt - before_cnt} valid (removed {bad_removed} unreadable)")
        if after_cnt == before_cnt and err_lines:
            print(f"       [yt-dlp error] {err_lines[0][:160]}")

    # Trim any tiny buffer overshoot so count is EXACT
    final_files = _list_videos(out_dir, prefix=prefix)
    while len(final_files) > target_count:
        os.remove(final_files.pop())
    return len(final_files)


def diversify_education_exact_150(base_cmd, browser=None):
    """
    Rebalances Dataset/Education to EXACTLY 150 videos across 6 equal 25-video sub-categories:
      25 Typing + 25 Blackboard (15 UCF101 + 10 modern) + 25 Smartboard
      + 25 Pen/Pencil Notebook + 25 Reading Book + 25 Laptop/Online Lecture = 150.
    """
    edu_dir = os.path.join("Dataset", "Education")
    os.makedirs(edu_dir, exist_ok=True)
    print("\n" + "=" * 65)
    print("[*] DIVERSIFYING EDUCATION INTO 6 EQUAL SUB-CATEGORIES (25 x 6 = 150)")
    print("=" * 65)

    # 1. Reuse any already-downloaded blackboard clips from earlier yt_modern_0_* runs
    old_bb = _list_videos(edu_dir, prefix="yt_modern_0_")
    for idx, src in enumerate(old_bb):
        if idx < 10 and _is_valid_video(src):
            ext = os.path.splitext(src)[1]
            dst = os.path.join(edu_dir, f"yt_edu_blackboard_reused_{idx}{ext}")
            if not os.path.exists(dst):
                os.rename(src, dst)
        else:
            os.remove(src)

    # Remove untagged legacy yt_modern_1_* / yt_modern_2_* clips in Education so buckets stay 100% pure
    for leftover in _list_videos(edu_dir, prefix="yt_modern_"):
        os.remove(leftover)

    # 2. Prune UCF101 Typing -> 25 and WritingOnBoard -> 15 (distinct gXX groups)
    typing_files = [p for p in _list_videos(edu_dir) if os.path.basename(p).startswith("v_Typing_")]
    board_files = [p for p in _list_videos(edu_dir) if os.path.basename(p).startswith("v_WritingOnBoard_")]
    kept_typing = _prune_ucf_by_group(typing_files, 25)
    kept_board = _prune_ucf_by_group(board_files, 15)
    print(f"    - Typing (UCF101)               : {len(kept_typing)}/25")
    print(f"    - Blackboard (UCF101 base)      : {len(kept_board)}/15 (+10 modern YouTube -> 25)")

    # If UCF101 Typing had <25 clips on disk, top up typing from YouTube
    if len(kept_typing) < 25:
        _download_until_target(
            base_cmd,
            edu_dir,
            "yt_edu_typing",
            25 - len(kept_typing),
            ["ytsearch45:person typing on computer keyboard coding study desk #shorts"],
            browser=browser,
        )

    # 3. Fill all 5 modern Education buckets to exact target counts
    for prefix, target_n, queries in EDUCATION_MODERN_BUCKETS:
        eff_target = (25 - len(kept_board)) if prefix == "yt_edu_blackboard" else target_n
        got = _download_until_target(base_cmd, edu_dir, prefix, eff_target, queries, browser=browser)
        print(f"    - {prefix:30s}: {got}/{eff_target}")

    all_edu = _list_videos(edu_dir)
    print(f"\n[*] Education Total: {len(all_edu)}/{TARGET_PER_CLASS}")


def topup_class_to_exact_150(base_cmd, cls_name, queries, browser=None):
    out_dir = os.path.join("Dataset", cls_name)
    os.makedirs(out_dir, exist_ok=True)
    _cleanup_broken_files(out_dir)

    current = _list_videos(out_dir)
    if len(current) >= TARGET_PER_CLASS:
        modern = _list_videos(out_dir, prefix="yt_modern_")
        while len(current) > TARGET_PER_CLASS and modern:
            victim = modern.pop()
            os.remove(victim)
            current.remove(victim)
        print(f"[*] {cls_name:18s}: already at {len(current)}/{TARGET_PER_CLASS}.")
        return

    print(f"\n[*] Topping up {cls_name} from {len(current)} -> {TARGET_PER_CLASS}...")
    for q_idx, query in enumerate(queries):
        current = _list_videos(out_dir)
        remaining = TARGET_PER_CLASS - len(current)
        if remaining <= 0:
            break
        before_cnt = len(current)
        print(f"    -> [{cls_name}] need {remaining} more: {query}")
        out_tpl = os.path.join(out_dir, f"yt_modern_topup_{q_idx}_%(id)s.%(ext)s")
        err_lines = _run_ytdlp_query(base_cmd, query, remaining, out_tpl, browser=browser)
        bad_removed = _cleanup_broken_files(out_dir, prefix="yt_modern_")
        after_cnt = len(_list_videos(out_dir))
        print(f"       downloaded +{after_cnt - before_cnt} valid (removed {bad_removed} unreadable)")
        if after_cnt == before_cnt and err_lines:
            print(f"       [yt-dlp error] {err_lines[0][:160]}")

    # Enforce exact 150 cap
    current = _list_videos(out_dir)
    modern = _list_videos(out_dir, prefix="yt_modern_")
    while len(current) > TARGET_PER_CLASS and modern:
        victim = modern.pop()
        os.remove(victim)
        current.remove(victim)


def scrape_modern_domain_balance(browser=None):
    print("=" * 65)
    print("[*] DOMAIN-BALANCING & EXACT-150 DATASET BUILDER (7 x 150 = 1,050)")
    print("=" * 65)

    # Remove stale download archive from earlier runs so previously rejected AV1 IDs can retry in H.264
    if os.path.exists(ARCHIVE_FILE):
        try:
            os.remove(ARCHIVE_FILE)
        except OSError:
            pass

    base_cmd = _resolve_ytdlp_cmd()
    check = subprocess.run(base_cmd + ["--version"], capture_output=True, text=True, check=False)
    if check.returncode != 0:
        print("[ERROR] yt-dlp is not installed. Run: pip install -U yt-dlp")
        return
    print(f"[*] Using yt-dlp version: {check.stdout.strip()}")
    if browser:
        print(f"[*] Using browser cookies from: {browser}")

    os.makedirs("Dataset", exist_ok=True)

    # 1. Diversify Education into 6 equal 25-video sub-categories (exact 150)
    diversify_education_exact_150(base_cmd, browser=browser)

    # 2. Top up Sports, Human_Activities, and Entertainment to exact 150
    for cls_name, queries in OTHER_CLASS_QUERIES.items():
        topup_class_to_exact_150(base_cmd, cls_name, queries, browser=browser)

    # 3. Final 7-Class Exact-150 Audit
    print("\n" + "=" * 65)
    print("[*] FINAL 7-CLASS DATASET AUDIT (TARGET: 150 VIDEOS PER CLASS)")
    print("=" * 65)
    all_complete = True
    for cls_name in sorted(os.listdir("Dataset")):
        cls_dir = os.path.join("Dataset", cls_name)
        if not os.path.isdir(cls_dir):
            continue
        all_vids = _list_videos(cls_dir)
        modern_vids = [
            f for f in all_vids
            if os.path.basename(f).startswith(("yt_modern_", "yt_edu_"))
        ]
        if len(all_vids) != TARGET_PER_CLASS:
            all_complete = False
        status = "OK (EXACT 150)" if len(all_vids) == TARGET_PER_CLASS else f"NEED {TARGET_PER_CLASS - len(all_vids)}"
        print(f"    - {cls_name:18s}: {len(all_vids):3d}/150 ({len(modern_vids):3d} modern YouTube) [{status}]")

    print("\n[*] Education 6-Subcategory Breakdown:")
    edu_dir = os.path.join("Dataset", "Education")
    edu_buckets = [
        ("Typing (UCF101 + YT)", lambda n: n.startswith(("v_Typing_", "yt_edu_typing"))),
        ("Blackboard (UCF101 + YT)", lambda n: n.startswith(("v_WritingOnBoard_", "yt_edu_blackboard"))),
        ("Smartboard Teaching", lambda n: n.startswith("yt_edu_smartboard")),
        ("Pen/Pencil Notebook", lambda n: n.startswith("yt_edu_notebook")),
        ("Reading Book / Textbook", lambda n: n.startswith("yt_edu_reading")),
        ("Laptop / Online Lecture", lambda n: n.startswith("yt_edu_online")),
    ]
    edu_names = [os.path.basename(p) for p in _list_videos(edu_dir)]
    for label, pred in edu_buckets:
        cnt = sum(1 for n in edu_names if pred(n))
        print(f"    - {label:26s}: {cnt:2d}/25")

    if all_complete:
        print("\n[SUCCESS] All 7 classes are EXACTLY 150/150! Proceed to Step 2.2: delete old Dataset_Frames/Dataset_Features and run 'python extract_frames.py'.")
    else:
        print("\n[!] Some classes are still below 150/150. Check the [yt-dlp error] lines above.")
        print("    Quick fix if YouTube asks to sign in: run 'pip install -U yt-dlp' then:")
        print("    python scrape_modern_videos.py --browser edge   (or chrome / firefox)")


if __name__ == "__main__":
    browser_arg = None
    if "--browser" in sys.argv:
        idx = sys.argv.index("--browser")
        if idx + 1 < len(sys.argv):
            browser_arg = sys.argv[idx + 1]
    scrape_modern_domain_balance(browser=browser_arg)
