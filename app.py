import streamlit as st
import os
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import tempfile

st.title("👁️ VisionAid - Nhận diện vật cản")
st.sidebar.title("Cấu hình")

# Load model
@st.cache_resource
def load_model():
    model_path = "models/best.pt"
    if not os.path.exists(model_path):
        st.warning("⚠️ Không tìm thấy model custom trong folder 'models'. Sử dụng yolov8n mặc định.")
        return YOLO("yolov8n.pt")
    return YOLO(model_path)

model = load_model()

option = st.selectbox("Chọn loại dữ liệu", ["Ảnh", "Video"])

if option == "Ảnh":
    uploaded_file = st.file_uploader("Chọn ảnh...", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        img = Image.open(uploaded_file)
        results = model(img)
        res_plotted = results[0].plot()
        st.image(res_plotted, caption="Kết quả nhận diện", use_container_width=True)

elif option == "Video":
    video_file = st.file_uploader("Chọn video...", type=["mp4", "mov", "avi"])
    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())
        cap = cv2.VideoCapture(tfile.name)
        st_frame = st.empty()
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            results = model(frame)
            res_frame = results[0].plot()
            st_frame.image(res_frame, channels="BGR")
        cap.release()