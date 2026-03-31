import json
import os
import uuid
from PIL import Image
import urllib.parse

# Xác định thư mục gốc của dự án (nơi file convert.py đang nằm)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Cấu hình đường dẫn
IMAGE_FOLDER = "dataset"
LABEL_FOLDER = "runs/detect/predict/labels"
OUTPUT_FILE = "output.json"

# Ánh xạ ID của YOLO sang tên nhãn thực tế
CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    15: "cat",
    16: "dog",
    56: "chair",
    57: "couch"
    # Bạn có thể thêm các class khác từ yolov8n tại đây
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
    
    # Tìm ảnh tương ứng trong các thư mục con của dataset
    for root, dirs, files in os.walk(IMAGE_FOLDER):
        for ext in [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]:
            if (base_name + ext) in files:
                # Format đường dẫn cho Label Studio Local Storage
                relative_path = os.path.relpath(os.path.join(root, base_name + ext), PROJECT_ROOT)
                relative_path = relative_path.replace("\\", "/")
                
                # Mã hóa URL để xử lý khoảng trắng và ký tự đặc biệt (ví dụ: 'bicycle road' -> 'bicycle%20road')
                encoded_path = urllib.parse.quote(relative_path)
                image_path = f"/data/local-files/?d={encoded_path}"
                local_img_path = os.path.join(root, base_name + ext)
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