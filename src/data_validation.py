import os

DATA_DIR = "data/raw"

def validate_dataset(data_dir):
    if not os.path.exists(data_dir):
        print(f"Dataset path not found: {data_dir}")
        return

    classes = os.listdir(data_dir)
    print("Classes found:\n")

    for cls in classes:
        cls_path = os.path.join(data_dir, cls)
        if os.path.isdir(cls_path):
            images = [
                img for img in os.listdir(cls_path)
                if img.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            print(f"{cls}: {len(images)} images")

    print("\nDataset validation complete.")

if __name__ == "__main__":
    validate_dataset(DATA_DIR)
