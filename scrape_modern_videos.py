import os
import subprocess

# Adds 60 modern 16:9 / 9:16 YouTube clips to each UCF101-sourced class so
# Violence is NO LONGER the only modern HD human class in Dataset/.
MODERN_QUERIES = {
    "Sports": [
        ("ytsearch60:football soccer match goal highlights short", 20),
        ("ytsearch60:basketball cricket tennis match highlights short", 20),
        ("ytsearch60:running athletics stadium sports short", 20),
    ],
    "Education": [
        ("ytsearch60:professor teaching math physics on blackboard lecture", 20),
        ("ytsearch60:teacher explaining lesson on whiteboard classroom", 20),
        ("ytsearch60:university classroom lecture students taking notes", 20),
    ],
    "Human_Activities": [
        ("ytsearch60:person sweeping mopping floor cleaning house short", 20),
        ("ytsearch60:cooking kitchen daily routine chores home short", 20),
        ("ytsearch60:everyday human daily activities walking gardening short", 20),
    ],
    "Entertainment": [
        ("ytsearch60:live music concert band stage performance short", 20),
        ("ytsearch60:street dance guitar piano live performance short", 20),
        ("ytsearch60:stage show juggling parade entertainment short", 20),
    ],
}


def scrape_modern_domain_balance():
    print("=" * 65)
    print("[*] SCRAPING MODERN HD YOUTUBE CLIPS TO ELIMINATE DOMAIN SHIFT")
    print("=" * 65)

    for cls_name, query_list in MODERN_QUERIES.items():
        out_dir = os.path.join("Dataset", cls_name)
        os.makedirs(out_dir, exist_ok=True)
        for q_idx, (query, limit) in enumerate(query_list):
            print(f"\n[*] {cls_name} | Query {q_idx + 1}/{len(query_list)}: {query}")
            cmd = [
                "yt-dlp",
                query,
                "--match-filter",
                "duration > 6 & duration < 180",
                "-f",
                "bestvideo[ext=mp4][height<=720]/best[ext=mp4]",
                "--max-downloads",
                str(limit),
                "--ignore-errors",
                "-o",
                os.path.join(out_dir, f"yt_modern_{q_idx}_%(id)s.%(ext)s"),
            ]
            subprocess.run(cmd, check=False)

    print("\n[SUCCESS] Modern YouTube domain-balancing complete.")


if __name__ == "__main__":
    scrape_modern_domain_balance()
