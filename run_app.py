import subprocess
import os
import sys
from pathlib import Path
import webbrowser

if __name__ == "__main__":
    # 1. Ép hệ thống sử dụng UTF-8 để đọc được thư mục tiếng Việt "Học máy ứng dụng"
    if sys.platform == "win32":
        os.system('chcp 65001')

    # Xác định đường dẫn tuyệt đối đến thư mục chứa script
    current_dir = Path(__file__).parent.absolute()
    app_file = current_dir / "app_pro.py"
    
    # Chuyển môi trường làm việc về thư mục dự án
    os.chdir(current_dir)

    print("====================================================")
    print("🚀 HỆ THỐNG THỊ GIÁC SỐ ĐANG KHỞI CHẠY...")
    print(f"📂 Thư mục: {current_dir}")
    print("🌐 Trình duyệt sẽ tự động mở trong giây lát...")
    print("====================================================")
    
    # Chạy Streamlit với cấu hình buộc mở trình duyệt và xử lý utf-8
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    # Thêm các tham số tối ưu hóa tốc độ khởi động
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app_file),
        "--server.headless", "false", # Để Streamlit tự mở trình duyệt khi đã sẵn sàng
        "--server.address", "localhost",
        "--server.port", "8501",
        "--server.maxUploadSize", "100",        # Tăng giới hạn upload file (MB)
        "--server.maxMessageSize", "100",       # Tăng giới hạn dữ liệu WebSocket (MB)
        "--server.enableCORS", "false",         # Tắt CORS để tránh lỗi request local
        "--server.enableXsrfProtection", "false", # Tắt XSRF protection để tránh lỗi 400 do encoding path
        "--browser.gatherUsageStats", "false",  # Tắt thu thập dữ liệu thống kê (nhanh hơn)
        "--client.toolbarMode", "minimal"       # Lược bỏ các menu thừa trên giao diện
    ]
    
    try:
        # Sử dụng run thay vì Popen để theo dõi log trực tiếp
        subprocess.run(cmd, env=env, check=True)
    except KeyboardInterrupt:
        print("\n🛑 Đang đóng ứng dụng...")