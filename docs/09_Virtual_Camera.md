# 09 — Camera ảo Windows

- Camera ảo mặc định tắt. Backend đi qua `pyvirtualcam`. Đặt `output.virtual_camera.backend` thành `null` để tự chọn hoặc chọn `obs` hay `unitycapture` trên Windows. Với OBS, khởi tạo thiết bị theo hướng dẫn của OBS và đóng phiên phát đang giữ thiết bị.
- **Đang yêu cầu che** xuất hiện khi bấm Che ngay mà backend chưa xác nhận. **Đang gửi màn hình che** xác nhận backend nhận khung che. Hình phía người nhận cần kiểm tra trực tiếp. Khi gửi quá hạn hoặc kết nối mất, app báo **Camera ảo gặp lỗi** và nhắc tắt video ở đầu nhận.
- Kích thước và FPS backend lấy từ cấu hình phiên. Adapter chuyển BGR sang RGB, giữ nguyên chiều trái–phải của preview và thêm viền đen nếu tỷ lệ ảnh khác tỷ lệ đầu ra. Hình nguồn được căn giữa và giữ đúng tỷ lệ. Nếu cần sửa ảnh lật, tùy chọn trong **Chẩn đoán** áp dụng cho cả hai đầu ra.
- Khi tắt hoặc đổi camera, phiên cũ thử gửi màn hình che và giữ thiết bị mở thêm tối đa hai chu kỳ khung, với giới hạn 200 ms. Bấm bắt đầu phát lại cho nguồn mới. Khi backend báo lỗi, preview cục bộ vẫn có thể chạy và UI cho phép thử mở lại.
- OBS backend có một phiên camera ảo. Nếu cần phát từ OBS tiếp sau khi nhận video của app, kiểm tra backend khác hoặc bố cục luồng phù hợp.

[pyvirtualcam](https://github.com/letmaik/pyvirtualcam#obs) · [OBS Virtual Camera](https://obsproject.com/kb/virtual-camera-guide)

## Kiểm tra thiết bị

```powershell
.venv/Scripts/python.exe privacy-shield-app/main.py --check-camera-output
.venv/Scripts/python.exe scripts/check_virtual_camera.py --backend obs
.venv/Scripts/python.exe scripts/check_virtual_camera.py --backend obs --capture-index 1
```

Lệnh `--check-camera-output` kiểm tra tiến trình phát và gửi thử một khung đen. Mã 0 nghĩa là driver nhận khung. Mã 2 là lỗi driver trả về, chẳng hạn thiết bị chưa cài. Mã 3 là lỗi trao đổi với tiến trình. Lệnh này cũng chạy trên file `.exe`.

Lệnh có `--capture-index` đọc lại mẫu màu và màn che bằng DirectShow. Thay `1` bằng chỉ số của đầu vào ảo. Sau đó đưa tờ giấy có chữ thử vào webcam và kiểm tra chiều chữ ở phía người nhận hoặc bản ghi. Thử tiếp Che ngay, tiếp tục, đổi nguồn và rút camera.

Máy kiểm thử nhận diện được webcam tích hợp. Cả OBS Virtual Camera và Unity Capture đều báo chưa đăng ký thiết bị. Việc nhận hình trong OBS, Zoom và Teams còn chờ máy có driver được hỗ trợ. Trên Windows, đăng ký camera ảo của OBS cần quyền quản trị. [Hướng dẫn cài camera ảo của OBS](https://obsproject.com/kb/virtual-camera-troubleshooting)
