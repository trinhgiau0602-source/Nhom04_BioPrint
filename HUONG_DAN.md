# Chạy trên VS Code
1. File > Open Folder > chọn thư mục Nhom04_BioPrint (cài extension Python).
2. Mở Terminal:

       python -m venv .venv
       .venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
       pip install -r requirements.txt
       python main_pipeline.py

Ảnh lạ:       python main_pipeline.py duong_dan_anh
Đổi tham số:  python main_pipeline.py --gamma 0.6 --D0 60 --freq_kind ideal --median_k 5
Ảnh nhãn "dat" dùng thêm CFG_DAT (xử lý nhẹ).
Tham số khác: sửa CFG trong main_pipeline.py.
Lưu ý: mỗi lần chạy ghi đè outputs/; BaoCao_Nhom04.pdf là số liệu của cấu hình mặc định.
Nếu PowerShell chặn activate: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

## Định dạng và kích thước ảnh
- Đọc được: png, jpg, jpeg, jfif, bmp, tif, tiff, webp, gif, pgm, heic, heif (chưa đọc PDF).
- Mọi ảnh được tự đổi cỡ để cạnh dài = 309 px (CFG["target"]), không cần sửa gì.
- Ảnh chụp nên cắt sát ngón tay trước, vì nền rộng làm vân bị thu quá nhỏ.
- Template định vị chỉ đúng với ảnh cùng bộ, cùng tỷ lệ vân như data/template.png.
- Hai ảnh trùng tên khác đuôi sẽ ghi vào cùng một thư mục kết quả.
