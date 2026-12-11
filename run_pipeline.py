import subprocess
import sys

def run_cmd(cmd):
    print(f"[*] Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"[!] Command failed with exit code {result.returncode}: {cmd}")
        sys.exit(result.returncode)

if __name__ == "__main__":
    run_cmd("python -u extract_frames.py")
    run_cmd("python -u extract_features.py")
    run_cmd("python -u train_lstm.py")
