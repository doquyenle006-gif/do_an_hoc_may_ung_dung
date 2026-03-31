import os
import shutil
import random
from pathlib import Path

# Xác định thư mục gốc
PROJECT_ROOT = Path(__file__).parent.absolute()
DATASET_PATH = PROJECT_ROOT / "dataset"
LABEL_PATH = PROJECT_ROOT / "runs" / "detect" / "predict" / "labels"

def prepare():
    # 1. Tạo cấu trúc thư mục YOLO
    for split in ["train", "val"]:
        (DATASET_PATH / split / "images").mkdir(parents=True, exist_ok=True)
        (DATASET_PATH / split / "labels").mkdir(parents=True, exist_ok=True)

    # 2. Thu thập tất cả ảnh hiện có (trừ những ảnh đã nằm trong train/val)
    all_images = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']:
        for p in DATASET_PATH.glob(f"**/{ext}"):
            if "train" not in p.parts and "val" not in p.parts:
                all_images.append(p)

    if not all_images:
        print("❌ Không tìm thấy ảnh nào trong thư mục dataset!")
        return

    # 3. Chia tập dữ liệu (80% train, 20% val)
    random.shuffle(all_images)
    split_idx = int(len(all_images) * 0.8)
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]

    def move_files(files, split_name):
        count = 0
        for img_path in files:
            # Tìm file nhãn tương ứng
            label_file = LABEL_PATH / (img_path.stem + ".txt")
            if label_file.exists():
                # Di chuyển ảnh
                shutil.copy(str(img_path), str(DATASET_PATH / split_name / "images" / img_path.name))
                # Di chuyển nhãn
                shutil.copy(str(label_file), str(DATASET_PATH / split_name / "labels" / label_file.name))
                count += 1
        print(f"✅ Đã chuẩn bị {count} file cho tập {split_name}")

    move_files(train_images, "train")
    move_files(val_images, "val")
    print(f"🚀 Xong! Dữ liệu đã sẵn sàng tại: {DATASET_PATH}")

if __name__ == "__main__":
    prepare()