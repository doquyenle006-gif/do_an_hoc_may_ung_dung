from ultralytics import YOLO
import shutil
import os
from pathlib import Path

# Khởi tạo mô hình pre-trained
model = YOLO("yolov8n.pt")

# Huấn luyện mô hình
results = model.train(
    data="data.yaml", 
    epochs=50, 
    imgsz=640, 
    batch=16,
    device="cpu", # Chuyển thành 0 nếu có GPU
    name="VisionAid_Model",
    exist_ok=True
)

# 1. Xác định đường dẫn file vừa huấn luyện xong
trained_model_path = Path("runs/detect/VisionAid_Model/weights/best.pt")
dest_path = Path("models/best.pt")

# 2. Copy vào thư mục models để App sử dụng
os.makedirs("models", exist_ok=True)
if trained_model_path.exists():
    shutil.copy(trained_model_path, dest_path)
    print(f"✅ Training complete. Model exported to: {dest_path}")