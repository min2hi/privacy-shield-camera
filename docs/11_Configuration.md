# 11 — Configuration

Cấu hình YAML được xác thực trước khi khởi tạo model và camera. Kích thước, FPS và độ phân giải model phải dương. Confidence, IoU và tỷ lệ mở rộng vùng che nằm trong [0, 1]. Số khung giữ mặt nạ và thời hạn gửi phải là số nguyên dương. Chế độ che phải thuộc danh sách cho phép.

Tệp YAML cũ vẫn đọc được. Các trường `privacy.frame_skipping` và `privacy.fail_safe` đã ngừng được áp dụng. Pipeline luôn xử lý khung hiện tại và chuyển sang màn hình che khi có lỗi.

- `model.cpu_threads` đặt số luồng suy luận ONNX Runtime, mặc định 2 và cho phép từ 1 đến 32.
- `model.qr_backend` mặc định `zxing`, gồm định vị và khôi phục vùng mã bị nhòe. Đặt `opencv` để đối chiếu với đường phát hiện cũ.
- `model.optimized_path` và `model.optimized_manifest_path` chỉ dùng cùng nhau khi manifest ghi đúng SHA-256 của checkpoint `model.path`. Để chỉ định trực tiếp một model ONNX, đặt `model.path` và `model.manifest_path` tới bundle tương ứng.
- Khi bật `model.phone_reference`, đường dẫn `path` và `manifest_path` trỏ tới bundle ONNX dành cho lớp điện thoại. `image_size` mặc định là 320. Ứng dụng kiểm tra SHA-256 và lớp `cell phone` khi tải bundle.
- `model.learned_confidence` đặt ngưỡng tối thiểu riêng cho từng lớp của model chính. `model.learned_confidence_min_box_fraction` giới hạn ngưỡng này cho hộp chiếm ít nhất phần khung được đặt. Hai cài đặt áp dụng trước khi theo dõi vùng che.
- Tuỳ chọn `face_recognition.yunet_onnx` gồm đường dẫn và SHA-256 của bản YuNet đầu vào động. Tạo bản này từ model gốc bằng `scripts/export_yunet_onnx.py`. Tùy chọn giữ ngưỡng và kích thước ảnh khuôn mặt của YuNet.
- `output.virtual_camera.backend` dùng `null` để tự chọn thiết bị. Giá trị trên Windows gồm `obs` và `unitycapture`. Xem [cách kiểm tra camera ảo](09_Virtual_Camera.md).
- `camera.device_index` là lựa chọn khởi tạo cho hồ sơ mới. Sau khi người dùng chọn thiết bị, desktop dùng ID từ Qt Multimedia cho lựa chọn nguồn và vùng che. Khi thiết bị vắng mặt, người dùng chọn lại nguồn.
- `face_recognition.verification_enabled` mặc định `true`, kể cả khi cấu hình cũ chưa khai báo. Đặt `false` để chỉ che mặt bằng YuNet mà không nạp MobileFaceNet hay mẫu đã đăng ký. `face_recognition.enabled` tiếp tục điều khiển khả năng che mặt.

Path tương đối resolve theo root của `privacy-shield-app`, không phụ thuộc current working directory. Secrets chỉ qua environment/`.env` không commit. Runtime config và training config tách riêng; frozen run lưu bản config đã resolve và hash.
