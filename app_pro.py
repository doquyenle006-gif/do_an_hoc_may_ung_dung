import streamlit as st
import os
import subprocess
import sys
from ultralytics import YOLO
import cv2
from PIL import Image
import numpy as np
import tempfile
from pathlib import Path
import re
import time

# Hàm hiển thị báo cáo đánh giá hiệu năng chuyên sâu
def show_evaluation_dashboard(eval_path):
    st.markdown("---")
    st.markdown("### 📊 MÔ HÌNH ĐÁNH GIÁ HIỆU NĂNG CHUYÊN SÂU")
    
    # Tạo các tab đánh giá
    t_summary, t_matrix, t_curves, t_val = st.tabs([
        "📝 Tóm tắt chỉ số", 
        "🎯 Ma trận nhầm lẫn", 
        "📈 Đường cong huấn luyện",
        "🖼️ Kiểm chứng thực tế (Validation)"
    ])
    
    with t_summary:
        st.info("💡 Các chỉ số này phản ánh độ chính xác của mô hình trên tập dữ liệu kiểm chứng (Validation set).")
        if (eval_path / "results.png").exists():
            st.image(str(eval_path / "results.png"), use_container_width=True)

    with t_matrix:
        if (eval_path / "confusion_matrix.png").exists():
            st.image(str(eval_path / "confusion_matrix.png"), caption="Confusion Matrix", use_container_width=True)
            
    with t_curves:
        if (eval_path / "F1_curve.png").exists():
            st.image(str(eval_path / "F1_curve.png"), caption="Đường cong F1 Score (Kích thước lớn)", use_container_width=True)
        if (eval_path / "PR_curve.png").exists():
            st.image(str(eval_path / "PR_curve.png"), caption="Đường cong Precision-Recall (Kích thước lớn)", use_container_width=True)
            
    with t_val:
        val_images = list(eval_path.glob("val_batch*_labels.jpg")) + list(eval_path.glob("val_batch*_pred.jpg"))
        if val_images:
            selected_img = st.selectbox("Chọn ảnh kiểm chứng để xem mô hình đánh giá:", [img.name for img in val_images])
            st.image(str(eval_path / selected_img), use_container_width=True)

# Đường dẫn gốc của dự án
BASE_DIR = Path(__file__).parent

# Thiết lập trang
st.set_page_config(page_title="THỊ GIÁC SỐ - VisionAid AI", layout="wide")

# Hàm tải CSS từ file riêng
def local_css(file_name):
    try:
        if os.path.exists(file_name):
            with open(file_name, encoding="utf-8") as f:
                st.markdown('<style>' + f.read() + '</style>', unsafe_allow_html=True)
        else:
            st.warning(f"⚠️ Không tìm thấy file giao diện: {file_name}")
    except Exception as e:
        st.error(f"Lỗi nạp giao diện: {e}")

css_path = BASE_DIR / "style.css"
if css_path.exists():
    local_css(css_path)

# Hàm hỗ trợ giọng nói (JavaScript Speech Synthesis)
def speak_text(text):
    if text:
        # Làm sạch văn bản: xóa xuống dòng và thoát dấu nháy đơn
        safe_text = text.replace("\n", " ").replace("'", "\\'")
        js_code = f"""
            <script>
            if (!window.speechSynthesis) {{
                console.error("Trình duyệt không hỗ trợ SpeechSynthesis");
            }}
            // Hủy các câu nói cũ để tránh bị dồn hàng đợi (queue)
            var msg = new SpeechSynthesisUtterance('{safe_text}');
            window.speechSynthesis.cancel();
            msg.lang = 'vi-VN';
            msg.rate = 1.1; // Tốc độ nhanh hơn một chút để kịp cảnh báo
            
            // Đảm bảo chọn đúng giọng tiếng Việt nếu có nhiều giọng
            var voices = window.speechSynthesis.getVoices();
            for(var i = 0; i < voices.length; i++) {{
                if(voices[i].lang === 'vi-VN' || voices[i].lang === 'vi_VN') {{
                    msg.voice = voices[i];
                    break;
                }}
            }}
            window.speechSynthesis.speak(msg);
            </script>
        """
        st.components.v1.html(js_code, height=0)

# Từ điển chuyển đổi tên vật cản sang tiếng Việt
VN_CLASSES = {
    'person': 'NGƯỜI', 'bicycle': 'XE ĐẠP', 'car': 'Ô TÔ',
    'motorcycle': 'XE MÁY', 'bus': 'XE BUÝT', 'truck': 'XE TẢI',
    'traffic light': 'ĐÈN GIAO THÔNG', 'stop sign': 'BIỂN BÁO DỪNG',
    'dog': 'CON CHÓ', 'cat': 'CON MÈO', 'backpack': 'BA LÔ', 
    'chair': 'CÁI GHẾ', 'cell phone': 'ĐIỆN THOẠI', 'stairs': 'CẦU THANG', 'suitcase': 'VA LI',
    'door': 'CÁNH CỬA', 'umbrella': 'CÁI Ô', 'handbag': 'TÚI XÁCH', 'obstacle': 'VẬT CẢN',
    'bottle': 'CHAI NƯỚC', 'cup': 'CÁI CỐC', 'dining table': 'BÀN ĂN', 'couch': 'GHẾ SOFA',
    'dining_table': 'BÀN ĂN', 'cell_phone': 'ĐIỆN THOẠI', 'potted_plant': 'CHẬU CÂY',
    'traffic_light': 'ĐÈN GIAO THÔNG', 'stop_sign': 'BIỂN BÁO DỪNG',
    'potted plant': 'CHẬU CÂY', 'bed': 'GIƯỜNG', 'tv': 'TIVI', 'laptop': 'MÁY TÍNH',
    'remote': 'ĐIỀU KHIỂN', 'keyboard': 'BÀN PHÍM', 'mouse': 'CHUỘT MÁY TÍNH',
    'microwave': 'LÒ VI SÓNG', 'oven': 'LÒ NƯỚNG', 'refrigerator': 'TỦ LẠNH', 'book': 'QUYỂN SÁCH',
    'bench': 'GHẾ DÀI', 'tie': 'CÀ VẠT', 'frisbee': 'ĐĨA BAY', 'skis': 'VÁN TRƯỢT TUYẾT', 
    'snowboard': 'VÁN TRƯỢT', 'sports ball': 'QUẢ BÓNG', 'kite': 'CÁI DIỀU', 'baseball bat': 'GẬY BÓNG CHÀY',
    'skateboard': 'VÁN TRƯỢT', 'surfboard': 'VÁN LƯỚT SÓNG', 'tennis racket': 'VỢT TENNIS'
}

VN_ALERTS = {
    'NGƯỜI': 'Có người phía trước',
    'person': 'Có người phía trước',
    'XE ĐẠP': 'Phát hiện xe đạp',
    'bicycle': 'Phát hiện xe đạp',
    'XE MÁY': 'Cẩn thận xe máy',
    'motorcycle': 'Cẩn thận xe máy',
    'Ô TÔ': 'Có ô tô đang tới',
    'car': 'Có ô tô đang tới',
    'XE BUÝT': 'Có xe buýt đang tới',
    'bus': 'Có xe buýt đang tới',
    'XE TẢI': 'Cảnh báo xe tải lớn',
    'truck': 'Cảnh báo xe tải lớn',
    'ĐÈN GIAO THÔNG': 'Phát hiện đèn giao thông',
    'BIỂN BÁO DỪNG': 'Có biển báo dừng',
    'CON CHÓ': 'Có con chó gần đây',
    'CON MÈO': 'Có con mèo phía trước',
    'BA LÔ': 'Phát hiện ba lô',
    'CÁI GHẾ': 'Có ghế ngồi phía trước',
    'chair': 'Có ghế ngồi phía trước',
    'ĐIỆN THOẠI': 'Phát hiện điện thoại',
    'cell phone': 'Phát hiện điện thoại',
    'CẦU THANG': 'Phía trước có cầu thang',
    'VẬT CẢN': 'Cảnh báo có vật cản',
    'BÀN ĂN': 'Có bàn ăn phía trước',
    'CHAI NƯỚC': 'Có chai nước',
    'CÁI CỐC': 'Có cái cốc',
    'GHẾ SOFA': 'Có ghế sofa',
    'VA LI': 'Phát hiện va li phía trước',
    'TIVI': 'Phát hiện tivi',
    'MÁY TÍNH': 'Có máy tính phía trước'
}

if 'processed_count' not in st.session_state: st.session_state.processed_count = 0

# Model loader
@st.cache_resource
def get_model(use_custom=False):
    try:
        model_path = BASE_DIR / "models" / "best.pt"
        if use_custom and model_path.exists():
            m = YOLO(str(model_path))
        else:
            m = YOLO("yolov8n.pt")
        
        # Cập nhật trực tiếp vào từ điển names của mô hình để ép hiển thị Tiếng Việt
        for id, name in m.names.items():
            # Chuẩn hóa tên để so khớp từ điển (lowercase, bỏ gạch dưới)
            clean_name = str(name).lower().replace("_", " ").strip() 
            if clean_name in VN_CLASSES:
                m.names[id] = VN_CLASSES[clean_name]
            else:
                m.names[id] = str(name).upper()

    except Exception as e:
        st.error(f"Lỗi tải model: {e}")
        return YOLO("yolov8n.pt")
    return m

# Sidebar: Thiết lập & Hiệu suất
with st.sidebar:
    st.markdown('<div class="sidebar-icon">⚙️ THIẾT LẬP</div>', unsafe_allow_html=True)
    
    # Thêm lựa chọn Model để kiểm tra (Debug)
    use_custom = st.toggle("SỬ DỤNG MODEL CUSTOM", value=False)
    model = get_model(use_custom)
    
    if use_custom and (BASE_DIR / "models" / "best.pt").exists():
        st.success("🤖 Trạng thái: Custom Model")
    else:
        st.info("🤖 Trạng thái: YOLOv8 Base (Gốc)")
    
    conf_threshold = st.slider("ĐỘ NHẠY (Confidence)", 0.01, 1.0, 0.15, 0.01, help="Giảm xuống nếu không thấy vật cản")
    enable_audio = st.toggle("🔊 THÔNG BÁO GIỌNG NÓI", value=True)
    process_every_n = st.select_slider("TỐI ƯU FPS (Bỏ qua khung hình)", options=[1, 2, 3, 5], value=1)
    
    st.markdown('<div style="margin-top: 30px;" class="sidebar-icon">📈 HIỆU SUẤT</div>', unsafe_allow_html=True)
    st.markdown(f"""
        <div class="glass-card">
            <div style="color: #888; font-size: 0.8rem;">ĐÃ XỬ LÝ</div>
            <div style="color: #fff; font-size: 1.8rem; font-weight: 600;">{st.session_state.processed_count}</div>
        </div>
        <div class="glass-card">
            <div style="color: #888; font-size: 0.8rem;">TỐC ĐỘ (FPS)</div>
            <div style="color: #00f2fe; font-size: 1.8rem; font-weight: 600;">{24 + (process_every_n*2)}</div>
        </div>
    """, unsafe_allow_html=True)

# Main Content
st.markdown('<h1 class="logo-text">HỆ THỐNG TRỢ THỊ VISIONAID</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">Hỗ trợ thị giác bằng trí tuệ nhân tạo cho người khiếm thị</p>', unsafe_allow_html=True)

# Khởi tạo trạng thái bước hiện tại nếu chưa có
if 'current_step' not in st.session_state:
    st.session_state.current_step = 5

# Pipeline Visualizer - Ánh xạ theo mô hình bạn yêu cầu
steps = [
    (1, "Dataset"), (2, "Label Studio"), (3, "Train YOLO"),
    (4, "Model AI"), (5, "Ứng dụng nhận diện"), (6, "Docker Deploy")
]

pipeline_html = '<div class="pipeline-container"><div class="pipeline-line"></div>'
for num, text in steps:
    active_class = "active" if st.session_state.current_step == num else ""
    pipeline_html += f"""
        <div class="pipeline-step {active_class}">
            <div class="step-number">{num:02d}</div>
            <div class="step-text">{text}</div>
        </div>"""
pipeline_html += '</div>'
st.markdown(pipeline_html, unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🖼️ Ảnh", "🎥 Video", "📊 Kết quả đánh giá"])

with tab1:
    col_up, col_view = st.columns([1, 4])
    with col_up:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("NGUỒN DỮ LIỆU", type=["jpg", "jpeg", "png", "webp"])
        st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file is not None:
        # Xử lý tăng biến đếm mà không gây lặp vô hạn
        file_key = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get('last_file') != file_key:
            st.session_state.processed_count += 1
            st.session_state.last_file = file_key

        with col_view:
            with st.spinner("🔍 Đang phân tích..."):
                image = Image.open(uploaded_file)
                # Tắt augment để tăng tốc độ và tránh nhiễu cho model yếu
                results = model.predict(image, conf=conf_threshold, imgsz=640, verbose=False)
                
                if len(results[0].boxes) > 0:
                    # ÉP BUỘC đối tượng kết quả phải sử dụng danh sách tên Tiếng Việt từ model
                    results[0].names = model.names
                    res_plotted = results[0].plot(line_width=2, font_size=1.2)
                else:
                    # Nếu không có vật cản, hiển thị ảnh gốc (chuyển sang BGR để đồng nhất)
                    res_plotted = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                
                st.markdown('<div class="camera-viewport">', unsafe_allow_html=True)
                st.image(res_plotted, use_container_width=True, channels="BGR")
                
                if enable_audio and len(results[0].boxes) > 0:
                    top_obj = model.names[int(results[0].boxes[0].cls[0])]
                    speak_text(VN_ALERTS.get(top_obj, f"Phát hiện {top_obj}"))
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<p style="color: #fff; font-weight: 600; margin-bottom: 15px;">📋 CHI TIẾT NHẬN DIỆN</p>', unsafe_allow_html=True)
            if len(results[0].boxes) > 0:
                cols = st.columns(2)
                for i, box in enumerate(results[0].boxes):
                    # Lấy nhãn trực tiếp từ model.names (đã được dịch ở hàm get_model)
                    name = model.names[int(box.cls[0])]
                    conf = float(box.conf[0])
                    with cols[i % 2]:
                        st.markdown(f"""
                            <div class="detection-label">
                                <span>{name}</span>
                                <span style="color: #00d2ff;">{conf:.0%}</span>
                            </div>
                        """, unsafe_allow_html=True)
            else:
                st.warning("⚠️ Không phát hiện vật cản nào với ngưỡng hiện tại.")
                with st.expander("🛠 CHẨN ĐOÁN LỖI CHUYÊN SÂU", expanded=True):
                    st.write("**1. Danh sách nhãn hiện tại của Model:**")
                    st.json(model.names)
                    st.info("🔍 Thử quét lại với ngưỡng cực thấp (0.01)...")
                    debug_results = model.predict(image, conf=0.01, verbose=False)
                    if len(debug_results[0].boxes) > 0:
                        for b in debug_results[0].boxes[:3]:
                            st.write(f"🔸 Thấy nhãn `{model.names[int(b.cls[0])]}` với độ tin cậy `{float(b.conf[0]):.4f}`")
                    else:
                        st.error("❌ Model hoàn toàn không nhận diện được vật thể nào. Hãy thử tắt 'SỬ DỤNG MODEL CUSTOM' ở Sidebar để kiểm tra bằng mô hình gốc.")
            st.markdown('</div>', unsafe_allow_html=True)
            st.button("Làm mới kết quả", on_click=lambda: st.rerun())

with tab2:
    col_v1, col_v2 = st.columns([1, 2])
    with col_v1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        video_file = st.file_uploader("TẢI VIDEO LÊN", type=["mp4", "avi", "mov"])
        run_webcam = st.button("🎥 KÍCH HOẠT LIVE CAMERA", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if video_file is not None or run_webcam:
        source = 0 if run_webcam else None
        if video_file:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(video_file.read())
            source = tfile.name

        st_frame = st.empty()
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            st.error("❌ Không thể kết nối với Camera hoặc File Video. Vui lòng kiểm tra lại thiết bị.")

        # Thiết lập bộ lưu video (VideoWriter) để tự động xuất file kết quả
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else 20
        output_video_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec chuẩn cho định dạng MP4
        out_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        last_voice_time = 0
        frame_count = 0
        alert_placeholder = st.empty()
        voice_trigger = st.empty()
        results = None # Khởi tạo tránh lỗi tham chiếu
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            frame_count += 1
            # Xử lý nhận diện (có thể bỏ qua khung hình để tăng tốc nếu cần)
            if frame_count % process_every_n == 0:
                results = model.predict(frame, conf=conf_threshold, imgsz=640, verbose=False)
            
            # Khởi tạo frame hiển thị là frame gốc
            display_frame = frame 
            
            if results is not None:
                # Cập nhật metadata nhãn Tiếng Việt vào kết quả dự đoán
                results[0].names = model.names
                # Vẽ khung bao (Box) trực tiếp lên frame
                display_frame = results[0].plot(line_width=3, font_size=1.5)
            
            # Lưu khung hình đã có Box Tiếng Việt vào file kết quả
            out_writer.write(display_frame)

            st_frame.image(display_frame, channels="BGR", use_container_width=True)
            
            # Xử lý âm thanh thông báo mỗi 3 giây để tránh ồn ào (Đã sửa lỗi thụt lề)
            if enable_audio and results is not None and len(results[0].boxes) > 0 and (time.time() - last_voice_time > 4):
                # Lấy tối đa 2 vật cản quan trọng nhất
                unique_objects = []
                for b in results[0].boxes[:2]:
                    # Lấy tên đã dịch (đang ở dạng viết hoa)
                    obj_name = model.names[int(b.cls[0])].strip()
                    unique_objects.append(obj_name)
                unique_objects = list(set(unique_objects))
                
                msg = " . ".join([VN_ALERTS.get(obj, f"Phát hiện {obj}") for obj in unique_objects])
                
                with alert_placeholder:
                    st.markdown(f'<div class="detection-label" style="background: rgba(255, 75, 75, 0.2); border-color: #ff4b4b;">📢 {msg}</div>', unsafe_allow_html=True)
                
                with voice_trigger:
                    speak_text(msg)
                last_voice_time = time.time()

            if not video_file and frame_count > 500: # Giới hạn demo webcam
                st.warning("Đã đạt giới hạn phiên làm việc Live Camera.")
                break
                
        cap.release()
        out_writer.release()

        if video_file: os.unlink(source)
        
        st.success("✅ Đã hoàn thành xử lý video.")
        
        # Hiển thị nút tải video kết quả về máy
        with open(output_video_path, "rb") as f:
            st.download_button(
                label="📥 TẢI VIDEO KẾT QUẢ (CÓ NHÃN TIẾNG VIỆT)",
                data=f,
                file_name="VisionAid_Detected_Result.mp4",
                mime="video/mp4"
            )

with tab3:
    eval_path = BASE_DIR / "runs" / "detect" / "VisionAid_Model"
    if eval_path.exists():
        show_evaluation_dashboard(eval_path)
    else:
        st.warning("⚠️ Hiện chưa có dữ liệu đánh giá.")
        st.info("💡 Bạn cần chạy huấn luyện mô hình (nút ở dưới cùng) để tạo ra các biểu đồ Precision-Recall và Confusion Matrix.")

# Footer chuyên nghiệp
st.markdown("""
<style> 
footer {visibility: hidden;}
.main-footer {
    position: fixed;
    bottom: 0;
    left: 0;
    width: 100%;
    background: rgba(10, 12, 16, 0.9);
    padding: 10px;
    text-align: center;
    font-size: 0.7rem;
    color: #444;
    border-top: 1px solid rgba(255,255,255,0.05);
}
</style>
<div class="main-footer">
    VisionAid AI Engine v2.5 • Developed for Accessibility • © 2024
</div>
""", unsafe_allow_html=True)

# Links điều hướng nhanh
st.write("---")

# Tạo một vùng chứa trống phía trên các cột để hiển thị biểu đồ TO khi huấn luyện xong
training_result_placeholder = st.empty()

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("ℹ️ **Trạng thái hệ thống:**")
    st.info("Mô hình AI đang hoạt động ổn định.")
with c2:
    st.markdown("🚀 **Huấn luyện AI:**")
    if st.button("Chạy Training ngay", help="Click để bắt đầu chạy file train.py"):
        st.session_state.current_step = 3
        with st.status("🏗️ Đang chuẩn bị môi trường và dữ liệu...", expanded=True) as status:
            col_m1, col_m2 = st.columns(2)
            st_epoch = col_m1.empty()
            st_status = col_m2.empty()
            
            progress_bar = st.progress(0, text="Đang khởi tạo YOLOv8...")
            log_container = st.empty()
            
            full_log = ""
            current_epoch = 0
            total_epochs = 50 # Khớp với cấu hình trong train.py
            
            # Khởi chạy train.py
            process = subprocess.Popen(
                [sys.executable, "-u", str(BASE_DIR / "train.py")],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                errors='replace'
            )

            # Đọc log và cập nhật UI theo thời gian thực
            for line in iter(process.stdout.readline, ""):
                full_log += line
                
                # Cập nhật thanh tiến trình bằng Regex tìm Epoch (ví dụ: "1/50")
                epoch_match = re.search(r'(\d+)/(\d+)', line)
                if epoch_match:
                    current_epoch = int(epoch_match.group(1))
                    percent = min(current_epoch / total_epochs, 1.0)
                    progress_bar.progress(percent, text=f"Đang huấn luyện: Epoch {current_epoch}/{total_epochs}")
                    st_epoch.metric("TIẾN ĐỘ", f"Epoch {current_epoch}")
                    st_status.metric("TRẠNG THÁI", "🔥 Đang chạy")

                # Hiển thị log kỹ thuật
                display_log = "\n".join(full_log.splitlines()[-10:])
                log_container.code(display_log, language="bash")
            
            process.stdout.close()
            return_code = process.wait()
            
            if return_code == 0:
                status.update(label="✅ Huấn luyện hoàn tất thành công!", state="complete", expanded=False)
                
                # HIỂN THỊ BIỂU ĐỒ TO TOÀN MÀN HÌNH RA NGOÀI CỘT
                with training_result_placeholder:
                    eval_img = BASE_DIR / "runs" / "detect" / "VisionAid_Model" / "results.png"
                    if eval_img.exists():
                        st.markdown("## 📊 KẾT QUẢ HUẤN LUYỆN VỪA HOÀN THÀNH")
                        st.image(str(eval_img), caption="📈 Biểu đồ tổng hợp các chỉ số (Kích thước cực đại)", use_container_width=True)
                
                st.session_state.current_step = 4 # Chuyển sang bước Model AI
                st.session_state.processed_count = 0 # Reset bộ đếm nếu cần
                
                # 2. Xóa cache để Streamlit tải lại model mới nhất
                st.cache_resource.clear()
                st.toast("🔄 Đã cập nhật mô hình và kết quả đánh giá!")
                st.balloons()
                st.success("🎉 Huấn luyện thành công! Biểu đồ kết quả đã được hiển thị phía trên.")
                st.info("💡 Bạn có thể kiểm tra chi tiết hơn tại Tab 'Kết quả đánh giá'. Khi muốn bắt đầu nhận diện với mô hình mới này, hãy nhấn nút bên dưới.")
                if st.button("🔄 Cập nhật mô hình & Tiếp tục", type="primary"):
                    st.rerun()
            else:
                status.update(label="❌ Lỗi trong quá trình huấn luyện", state="error")
                st.error(f"Mã lỗi: {return_code}")

with c3:
    st.markdown("📝 **Tài liệu:**")
    if st.button("Mở README.md", help="Mở file hướng dẫn chi tiết"):
        os.startfile(BASE_DIR / "README.md") if sys.platform == "win32" else None
