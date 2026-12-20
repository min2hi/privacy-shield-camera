# Privacy Shield Camera 2.0

Ứng dụng Windows xử lý webcam tại máy. Xem trước hình đã xử lý, che khuôn mặt và vùng nhạy cảm, rồi chọn camera ảo trong ứng dụng họp hoặc phát sóng.

## Chạy app

Bản thử nghiệm nội bộ 2.0.11 nằm trong `dist/rc-2.0.11/PrivacyShieldCamera/`. Mở `PrivacyShieldCamera.exe` cùng thư mục `_internal`. Gói này dùng YuNet để che mọi khuôn mặt. Bản chạy từ mã nguồn với cấu hình mặc định có thêm xác minh khuôn mặt tùy chọn. [Bắt đầu kiểm thử](docs/17_Testing_Strategy.md#bắt-đầu-kiểm-thử-trên-windows) · [Trạng thái nghiệm thu](docs/22_V2_Implementation_and_Acceptance.md) · [Đóng gói Windows](docs/18_Release_Packaging.md)

Chạy các lệnh sau từ thư mục repo trên Windows x64 với Python 3.12. Bộ phụ thuộc đã khóa dùng chung cho launcher và CI.

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install --only-binary=:all: --require-hashes -r requirements-win-x64-py312.lock
.venv/Scripts/python.exe privacy-shield-app/main.py --demo
```

Chạy không có `--demo` để mở camera cấu hình mặc định. Cảnh kiểm thử dùng dữ liệu giả lập và có thể chạy khi không có webcam. Các mô hình phát triển đã nằm trong `privacy-shield-app/models/`. App dùng file local và kiểm tra SHA-256 theo manifest của detector và checksum của hai model khuôn mặt.

Sau khi cài môi trường, có thể mở trực tiếp `PrivacyShieldCamera.cmd` từ thư mục repo. Runtime chỉ chạy ONNX và không import Ultralytics/PyTorch. Checkpoint `.pt` là nguồn huấn luyện; chạy `scripts/export_onnx_model.py` để tạo bản ONNX có manifest khớp SHA-256 của checkpoint. Phụ thuộc huấn luyện nằm trong `requirements-training.txt`.

## Sử dụng

1. **Camera.** Chọn webcam theo tên Windows hiển thị. **Xem trước đầu ra** hiển thị ảnh cùng hướng với camera ảo. App tự hiệu chỉnh webcam tích hợp Sonix `13D3:54B6` đã được kiểm tra. Với webcam khác có chữ bị lật, dùng **Chẩn đoán → Sửa ảnh bị lật trái–phải**. App lưu lựa chọn theo từng webcam.
2. **Quy tắc.** Mặc định che mọi khuôn mặt được phát hiện, chưa cần đăng ký. Bật các lớp phù hợp theo nhu cầu. Một số lớp giấy tờ được ghi **Thử nghiệm**. Lớp thiếu model được ghi **Chưa khả dụng**.
3. **Vùng che cố định.** Chọn **Vẽ vùng che** rồi kéo vùng cần che hoặc nhập tọa độ theo phần trăm. Ứng dụng lưu một vùng theo ID của từng thiết bị. Vẽ lại vùng từng lưu theo số thứ tự camera ở bản cũ. Kiểm tra vùng sau khi đổi góc đặt camera.
4. **Camera ảo.** Cài OBS Studio và khởi tạo OBS Virtual Camera nếu máy cần backend OBS. Đóng phiên OBS Virtual Camera đang phát, chọn **Bắt đầu phát**, đợi trạng thái **Đang gửi hình đã xử lý**, rồi chọn thiết bị camera ảo trong Zoom, Teams hoặc OBS. Kiểm tra hình ngay trong ứng dụng nhận. Chọn lại **Bắt đầu phát** sau khi đổi nguồn.
5. **Che ngay.** Bấm nút cạnh màn hình xem trước hoặc dùng **Ctrl+Shift+P** khi cửa sổ được focus. Camera ảo hiển thị **Đang yêu cầu che** trong lúc chờ, sau đó báo **Đang gửi màn hình che** khi backend xác nhận. Nếu camera ảo báo mất kết nối, tắt video trong ứng dụng nhận. Trong tab **Chẩn đoán**, xem loại vùng đang che, số đo xử lý và thông tin model.

### Đăng ký khuôn mặt tùy chọn

Đăng ký giúp dùng hai chế độ theo người đã đăng ký, dựa trên vector đặc trưng và bộ đối chiếu tại máy. Quá trình này không huấn luyện lại detector. App bật màn hình che trong lúc đăng ký, hỏi xác nhận trước khi thu mẫu và chỉ lưu khi bấm **HOÀN THÀNH**. Trên Windows, mẫu mới được mã hóa bằng DPAPI theo tài khoản và lưu tại `%LOCALAPPDATA%/PrivacyShieldCamera/`. Có thể xóa mẫu ngay trong **Quy tắc**.

Mô hình có thể bỏ sót người hoặc vật. Đặt vùng che cố định cho vị trí luôn có thông tin riêng tư. Kết quả xác minh một người có thể sai, vì vậy dùng **Che mọi khuôn mặt** khi ưu tiên che mặt. Hướng dẫn chi tiết ở [Face Privacy](docs/07_Face_Privacy.md).

## Model được triển khai thế nào?

| Nhu cầu | Cách làm |
|---|---|
| Chạy ứng dụng hằng ngày | Suy luận cục bộ với YOLOv8n qua ONNX Runtime trên CPU, YuNet và OpenCV. QR dùng ZXing-C++ kèm bước khôi phục nhòe do chuyển động. Xác minh khuôn mặt tùy chọn dùng MobileFaceNet. |
| Hỗ trợ tốt hơn các vật như thẻ, hóa đơn và giấy tờ | Fine-tune một detector dùng chung trên dữ liệu đã gắn nhãn và kiểm tra theo cảnh trước khi thay baseline. |
| Cá nhân hóa | Lưu quy tắc, vùng cố định theo camera và mẫu mặt do người dùng tự chọn. |
| Thử model mới | Trỏ `model.path` và `model.manifest_path` tới trọng số đáng tin cậy và manifest tương ứng. Giữ model ở trạng thái `candidate` cho tới khi nghiệm thu. |

[Quy trình huấn luyện](docs/08_Model_Training.md) · [Kết quả triển khai và nghiệm thu 2.0](docs/22_V2_Implementation_and_Acceptance.md) · [Bộ tài liệu kỹ thuật](docs/README.md)

## Kiểm thử, đo và đóng gói

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/export_onnx_model.py
.venv/Scripts/python.exe scripts/benchmark_camera.py --frames 90 --warmup 15
.venv/Scripts/python.exe scripts/benchmark_camera.py --paced --frames 90 --warmup 15
.venv/Scripts/python.exe privacy-shield-app/main.py --verify-demo
.venv/Scripts/python.exe scripts/build_exe.py
```

Bản build phục vụ phát triển và kiểm thử. Script đóng gói tự chuẩn bị bundle ONNX. Dùng [kiểm tra camera ảo](docs/09_Virtual_Camera.md) để xác minh backend trên từng máy. Trước khi phân phối, thực hiện các bước trong [Đóng gói và nghiệm thu](docs/18_Release_Packaging.md).

[Kiến trúc hiện tại](docs/05_System_Architecture.md) · [Cây thư mục](docs/14_Project_Structure.md)
