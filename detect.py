from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict(
    source="dataset/**/*",  # Thêm /**/* để quét tất cả ảnh trong các thư mục con
    save=True,
    save_txt=True,
    name="predict",         # Cố định tên thư mục đầu ra là 'predict'
    exist_ok=True           # Ghi đè nếu thư mục đã tồn tại
)

print("Done!")