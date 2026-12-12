# Tạo môi trường ảo bằng Python 3.13
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Cài PyTorch + Torchvision bản CUDA 12.8 trước (khớp với pipeline_log.md)
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

# Cài các thư viện còn lại từ requirements.txt
pip install -r requirements.txt


# Tải dataset
Lưu vào thư mục tumor_dataset gồm 2 thư mục con test và train
