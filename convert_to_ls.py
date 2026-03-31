import json
import os
import uuid
from PIL import Image
import urllib.parse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.absolute()

# Cấu hình đường dẫn
IMAGE_FOLDER = PROJECT_ROOT / "dataset"
LABEL_FOLDER = PROJECT_ROOT / "runs" / "detect" / "predict" / "labels"
OUTPUT_FILE = PROJECT_ROOT / "label_studio_import.json"

CLASS_NAMES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 
    5: "bus", 7: "truck", 9: "traffic light", 11: "stop sign"
}

output_tasks = []

if not os.path.exists(LABEL_FOLDER):
    print(f"❌ Không tìm thấy thư mục nhãn: {LABEL_FOLDER}")
    exit()

for label_file in os.listdir(LABEL_FOLDER):
    if not label_file.endswith(".txt"):
        continue

    base_name = os.path.splitext(label_file)[0]
    image_path = None
    
    # Quét đệ quy tìm ảnh khớp với tên file nhãn
    for root, dirs, files in os.walk(IMAGE_FOLDER):
        for ext in [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]:
            if (base_name + ext) in files:
                full_img_path = os.path.join(root, base_name + ext)
                relative_path = os.path.relpath(full_img_path, PROJECT_ROOT)
                relative_path = relative_path.replace("\\", "/")
                
                # Mã hóa URL để xử lý khoảng trắng và ký tự đặc biệt (ví dụ: 'bicycle road' -> 'bicycle%20road')
                encoded_path = urllib.parse.quote(relative_path)
                image_path = f"/data/local-files/?d={encoded_path}"
                local_img_path = full_img_path
                break
        if image_path: break

    if not image_path:
        print(f"⚠️ Không tìm thấy ảnh cho nhãn: {label_file}")
        continue

    # Lấy kích thước ảnh gốc
    with Image.open(local_img_path) as img:
        width, height = img.size

    predictions = []
    with open(os.path.join(LABEL_FOLDER, label_file), 'r') as f:
        for line in f:
            cls, x, y, w, h = map(float, line.split())
            
            # Chuyển đổi YOLO (center_x, center_y, w, h) sang Label Studio (top_left_x, top_left_y, w, h)
            # và nhân với 100 để có đơn vị %
            ls_x = (x - w/2) * 100
            ls_y = (y - h/2) * 100
            ls_w = w * 100
            ls_h = h * 100

            predictions.append({
                "id": str(uuid.uuid4())[:8],
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": width,
                "original_height": height,
                "value": {
                    "x": ls_x,
                    "y": ls_y,
                    "width": ls_w,
                    "height": ls_h,
                    "rotation": 0,
                    "rectanglelabels": [CLASS_NAMES.get(int(cls), "obstacle")]
                }
            })

    output_tasks.append({
        "data": {
            "image": image_path
        },
        "predictions": [
            {
                "model_version": "yolov8n",
                "result": predictions
            }
        ]
    })

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    json.dump(output_tasks, f, indent=2, ensure_ascii=False)

print(f"✅ Đã tạo xong {OUTPUT_FILE} với {len(output_tasks)} tasks.")