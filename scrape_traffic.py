import os
import glob
import shutil
import subprocess

TRAFFIC_DIR = os.path.join("Dataset", "Traffic")
STAGING_DIR = os.path.join("Dataset", "_Traffic_staging")

QUERIES = [
    "ytsearch200:dashcam traffic driving short",
    "ytsearch200:drone traffic highway short",
    "ytsearch200:city street traffic cars intersection short",
]


def scrape_traffic_safely(per_query=50):
    if shutil.which("yt-dlp") is None:
        print("[ERROR] yt-dlp is not installed. Run: pip install yt-dlp")
        return

    os.makedirs(STAGING_DIR, exist_ok=True)
    for old_f in glob.glob(os.path.join(STAGING_DIR, "*.*")):
        os.remove(old_f)

    for idx, query in enumerate(QUERIES):
        print(f"\n[*] Running Search {idx + 1}/{len(QUERIES)}: {query}")
        cmd = [
            "yt-dlp",
            query,
            "--match-filter",
            "duration > 10 & duration < 240",
            "-f",
            "bestvideo[ext=mp4][height<=720]/best[ext=mp4]",
            "--max-downloads",
            str(per_query),
            "--ignore-errors",
            "-o",
            os.path.join(STAGING_DIR, f"traffic_v{idx}_%(id)s.%(ext)s"),
        ]
        subprocess.run(cmd, check=False)

    downloaded = [
        f
        for f in glob.glob(os.path.join(STAGING_DIR, "*.mp4"))
        if os.path.getsize(f) > 50_000
    ]
    if len(downloaded) < 15:
        print(
            f"[!] Only {len(downloaded)} valid clips downloaded. Keeping existing {TRAFFIC_DIR} untouched."
        )
        return

    os.makedirs(TRAFFIC_DIR, exist_ok=True)
    for old_f in glob.glob(os.path.join(TRAFFIC_DIR, "*.*")):
        os.remove(old_f)
    for src in downloaded:
        shutil.move(src, os.path.join(TRAFFIC_DIR, os.path.basename(src)))
    shutil.rmtree(STAGING_DIR, ignore_errors=True)
    print(f"[SUCCESS] Replaced {TRAFFIC_DIR} with {len(downloaded)} verified traffic clips.")


if __name__ == "__main__":
    scrape_traffic_safely()
