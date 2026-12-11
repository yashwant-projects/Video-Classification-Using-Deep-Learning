import os
import glob
import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

PROJECT_ROOT = os.getcwd()
FRAMES_DIR = os.path.join(PROJECT_ROOT, "Dataset_Frames")
FEATURES_DIR = os.path.join(PROJECT_ROOT, "Dataset_Features")
device = "cuda" if torch.cuda.is_available() else "cpu"


def process_phase_two():
    print("=" * 65)
    print("[*] PHASE 2: L2-NORMALIZED CLIP VIT-B/32 FEATURE SERIALIZATION")
    print("=" * 65)
    print(f"[*] Loading openai/clip-vit-base-patch32 on {device.upper()}...")

    model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32", use_safetensors=True
    ).to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()

    for split in ["train", "val", "test"]:
        split_path = os.path.join(FRAMES_DIR, split)
        if not os.path.exists(split_path):
            continue

        classes = sorted(os.listdir(split_path))
        for cls in classes:
            cls_path = os.path.join(split_path, cls)
            if not os.path.isdir(cls_path):
                continue

            out_cls_dir = os.path.join(FEATURES_DIR, split, cls)
            os.makedirs(out_cls_dir, exist_ok=True)
            videos = sorted(os.listdir(cls_path))
            print(f"\n[*] {split.upper()} | {cls} ({len(videos)} videos)")

            for idx, vid_folder in enumerate(videos, 1):
                out_file = os.path.join(out_cls_dir, f"{vid_folder}.npy")
                if os.path.exists(out_file):
                    continue

                vid_path = os.path.join(cls_path, vid_folder)
                frame_files = sorted(glob.glob(os.path.join(vid_path, "*.jpg")))
                if len(frame_files) != 16:
                    continue

                images = [Image.open(f).convert("RGB") for f in frame_files]
                inputs = processor(images=images, return_tensors="pt").to(device)

                with torch.no_grad():
                    vision_outputs = model.vision_model(pixel_values=inputs.pixel_values)
                    feats = model.visual_projection(vision_outputs.pooler_output)
                    # L2-normalize to remove source brightness/contrast magnitude bias
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    features_np = feats.cpu().numpy().astype(np.float32)  # (16, 512)

                np.save(out_file, features_np)
                if idx % 25 == 0 or idx == len(videos):
                    print(f"    -> Serialized {idx}/{len(videos)}")

    print("\n" + "=" * 65)
    print("[SUCCESS] L2-normalized CLIP embeddings saved to Dataset_Features/.")
    print("=" * 65)


if __name__ == "__main__":
    process_phase_two()
