import subprocess
import sys

def run_cmd(cmd):
    print(f"[*] Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"[!] Command failed with exit code {result.returncode}: {cmd}")
        sys.exit(result.returncode)

if __name__ == "__main__":
    print("[*] Resuming pipeline from Step 2 (Feature Extraction)")
    run_cmd("python -u extract_features.py")
    print("[*] Feature extraction complete. Starting model training (Step 3)")
    run_cmd("python -u train_lstm.py")
    print("[SUCCESS] Pipeline fully completed!")
