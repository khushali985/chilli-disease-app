""" dataset spliting script for chilli disease detection"""

import os # handle directory operations
import shutil # for copying files from one directory to another
import random # for shuffling data to avoid bias

raw_dir = "data/raw" # contains original images
output_dir = "data" # parent directory for train, val, test directories
train_ratio = 0.7 # 70% for training
val_ratio = 0.15 # 15% for validation
test_ratio = 0.15 # 15% for testing
seed = 42 # for reproducible splits

def create_dirs(base, classes):
    # create new folder if not exists 
    for split in ["train", "val", "test"]:
        for cls in classes:
            folder_path = os.path.join(base, split, cls)
            os.makedirs(folder_path, exist_ok=True)
            
            
def split_class_images(cls):
    # split images of a class into train, val, test sets
    cls_path = os.path.join(raw_dir, cls)
    # list all image files
    images = [
        img for img in os.listdir(cls_path)
        if img.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    
    #shuffle images to avoid bias
    random.shuffle(images)
    
    total = len(images)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    # define splits
    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    # copy images to their respective directories
    for split, imgs in splits.items():
        for img in imgs:
            src = os.path.join(cls_path, img)
            dst = os.path.join(output_dir, split, cls, img)
            shutil.copy2(src, dst)

def main():
    # get class names from raw folder
    classes = [ cls for cls in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, cls))]
    print(f"classes found: {classes}\n")
    
    # create train, val, test folders
    create_dirs(output_dir, classes)
    
    # split images for each class
    for cls in classes:
        print(f"splitting class: {cls}")
        split_class_images(cls)
    
    print("\nDataset splitting complete.")
    
if __name__ == "__main__":
    main()
    