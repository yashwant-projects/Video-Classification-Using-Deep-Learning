import os

base = 'Dataset_Frames'
for split in ['train', 'test']:
    for cls in os.listdir(os.path.join(base, split)):
        if cls == 'Traffic': continue
        cls_dir = os.path.join(base, split, cls)
        if not os.path.isdir(cls_dir): continue
        vid_dirs = os.listdir(cls_dir)
        valid = sum(1 for v in vid_dirs if len(os.listdir(os.path.join(cls_dir, v))) == 16)
        expected = 120 if split == 'train' else 30
        print(f'{split.upper()} - {cls}: {valid}/{expected} processed videos.')
        if valid != expected:
            print(f'   [!] WARNING: Short by {expected - valid} videos in {cls} {split}!')
