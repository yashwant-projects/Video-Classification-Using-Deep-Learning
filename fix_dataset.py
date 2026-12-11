import os
import shutil

base_frames = 'Dataset_Frames'
base_features = 'Dataset_Features'

def ensure_unique(cls_name):
    train_dir = os.path.join(base_frames, 'train', cls_name)
    test_dir = os.path.join(base_frames, 'test', cls_name)
    
    if not os.path.exists(train_dir) or not os.path.exists(test_dir):
        return

    # Collect all video directories
    train_vids = [v for v in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, v))]
    test_vids = [v for v in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, v))]
    
    unique_vids = {} # name -> path
    for v in train_vids:
        if v not in unique_vids:
            unique_vids[v] = os.path.join(train_dir, v)
    
    for v in test_vids:
        if v not in unique_vids:
            unique_vids[v] = os.path.join(test_dir, v)
        else:
            # Duplicate across splits
            shutil.rmtree(os.path.join(test_dir, v))

    all_names = list(unique_vids.keys())
    all_names.sort()
    
    if len(all_names) < 150:
        print(f"[!] Warning: Not enough unique videos for {cls_name}. Have {len(all_names)}")
        return
        
    # We want exactly 150
    keep_names = all_names[:150]
    delete_names = all_names[150:]
    
    # Delete excess
    for name in delete_names:
        shutil.rmtree(unique_vids[name])
        
    # Now distribute the 150 into 120 train and 30 test
    current_train = []
    current_test = []
    
    for name in keep_names:
        if "train" in unique_vids[name]:
            current_train.append(name)
        else:
            current_test.append(name)
            
    # Need exactly 120 in train
    while len(current_train) > 120:
        name = current_train.pop()
        shutil.move(unique_vids[name], os.path.join(test_dir, name))
        current_test.append(name)
        unique_vids[name] = os.path.join(test_dir, name)
        
    while len(current_train) < 120:
        name = current_test.pop()
        shutil.move(unique_vids[name], os.path.join(train_dir, name))
        current_train.append(name)
        unique_vids[name] = os.path.join(train_dir, name)
        
    print(f"[{cls_name}] Cleaned and perfectly balanced: 120 train, 30 test.")

def main():
    print("[*] Starting Dataset_Frames Cleanup...")
    for cls_name in os.listdir(os.path.join(base_frames, 'train')):
        if os.path.isdir(os.path.join(base_frames, 'train', cls_name)):
            ensure_unique(cls_name)
            
    # Delete old features so we don't accidentally load corrupt/stale tensors
    if os.path.exists(base_features):
        shutil.rmtree(base_features)
        print(f"[*] Deleted stale {base_features} to force clean regeneration.")
        
if __name__ == "__main__":
    main()
