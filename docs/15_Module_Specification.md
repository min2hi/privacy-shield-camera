# 15 — Hợp đồng mô-đun

| Mô-đun | Hợp đồng |
|---|---|
| `storage.config.ConfigLoader` | Đọc YAML, xác thực bounds và xác định đường dẫn tài sản trước khi mở camera. |
| `bootstrap.build_pipeline` | Nạp bundle đã kiểm tra và tạo pipeline với detector, recognizer và cấu hình. |
| `inference.object_detector.Detector` | BGR và danh sách lớp → detection trên khung hiện tại. Lỗi được chuyển về pipeline. |
| `privacy.face_policy.face_masks` | Chọn mặt cần che bằng thông tin của khung hiện tại. Khớp nhiều người thì chỉ lấy mẫu gần nhất. |
| `privacy.pipeline.PrivacyPipeline` | Trả khung đã che cùng metrics hoặc màn hình che khi thiếu lớp hoặc xử lý lỗi. |
| `privacy.temporal_smoothing.TemporalSmoothing` | Giữ vùng che theo lớp với TTL hữu hạn, có reset khi đổi chính sách. |
| `camera.session.CameraSession` | Đọc nguồn, áp phiên bản quy tắc, quản lý phiên ghi danh và giao khung xử lý cho bộ phát. |
| `camera.output_publisher.OutputPublisher` | Giữ khung mới nhất, xử lý nút Che ngay và tuổi khung độc lập với capture. |
| `camera.output_process.ProcessVirtualCameraOutput` | Gửi khung qua bộ nhớ chia sẻ, chờ xác nhận với thời hạn và thu hồi worker native khi lỗi. |
| `desktop.camera_source.QtCameraSource` | Mở thiết bị theo ID Qt, đệm khung mới nhất và cung cấp ảnh BGR cho session. |
| `desktop.camera_worker.CameraWorker` | Chạy session trên QThread, chuyển dữ liệu ảnh sở hữu riêng và phát Qt signals. |
| `desktop.preferences.DesktopPreferences` | Đọc và lưu các khóa QSettings của hồ sơ, gồm tọa độ vùng che theo nguồn. |
| `inference.face_recognizer.FaceRecognizer` | Detect, xác minh, giữ mẫu đang đăng ký, lưu hoặc phục hồi khi hủy. |
| `storage.biometrics` | Ghi mã hóa nguyên tử và đọc các định dạng lưu mẫu tương thích. |
