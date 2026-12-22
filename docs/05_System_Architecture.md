# 05 — Kiến trúc hệ thống

Privacy Shield Camera là ứng dụng desktop Windows. Công cụ model chuẩn bị và đánh giá bundle ngoài phiên camera.

```mermaid
flowchart LR
    Start["main.py + bootstrap"] --> Desktop["Desktop PySide6"]
    Start --> Engines["Model local đã kiểm tra"]
    Desktop --> Session["CameraSession"]
    Sources["Webcam hoặc cảnh kiểm thử"] --> Session
    Session --> Policy["Pipeline xử lý khung hiện tại"]
    Engines --> Policy
    Policy --> Session
    Session --> Preview["Preview Qt"]
    Session --> Publisher["Bộ phát độc lập"]
    Publisher --> Virtual["Tiến trình camera ảo"]
    Training["Công cụ dữ liệu, train, benchmark"] --> Engines
```

## Ranh giới trong app

| Package | Sở hữu | Phụ thuộc |
|---|---|---|
| `desktop/` | Controller `MainWindow`, panels (`panels.py`), logic hiển thị không Qt (`presenter.py`), thiết bị Qt Multimedia, QSettings, adapter QThread và QImage | Qt và API phiên camera |
| `camera/` | Phiên xử lý, thời hạn khung, phiên bản quy tắc và bộ phát độc lập | Nguồn được tiêm, pipeline xử lý ảnh, tiến trình pyvirtualcam |
| `privacy/` | Lớp yêu cầu, che mặt theo quy tắc, giữ mặt nạ có thời hạn và phủ kín | Detector/recognizer được tiêm và OpenCV |
| `inference/` | Façade `Detector`, các stage trong `inference/detection/`, YuNet/MobileFaceNet và xác minh bundle | File model cục bộ, OpenCV, ONNX Runtime (không Ultralytics/PyTorch) |
| `contracts.py` | Kiểu dữ liệu chung `Detection`, `FrameMetrics` và Protocol `ObjectDetector`/`FaceDetector` | Chỉ NumPy |
| `storage/` | Đọc cấu hình và lưu mảng mẫu sinh trắc học | YAML, ổ đĩa, DPAPI trên Windows |
| `bootstrap.py` | Đọc thông số model, chọn thư mục dữ liệu người dùng và lắp các thành phần | Inference, storage và pipeline |

`main.py` dựng cấu hình và pipeline trước khi mở camera. Qt Multimedia mở camera theo ID thiết bị và cập nhật một vị trí đệm cho khung mới nhất. `CameraWorker` chuyển ảnh đã xử lý tới preview, còn `OutputPublisher` kiểm tra hạn dùng và phiên bản quy tắc trước khi giao khung cho tiến trình giữ driver camera ảo. [Qt CameraDevice](https://doc.qt.io/qt-6/qcameradevice.html)

Khi đăng ký mặt, UI gửi lệnh bắt đầu, chụp góc, lưu hoặc hủy. Dữ liệu đang lấy và bản sao để phục hồi nằm trong recognizer. Các khóa đồng bộ nằm trong session và recognizer.

Benchmark trên cảnh tổng hợp dùng cùng factory và pipeline với desktop. Desktop dùng model có sẵn để suy luận tại máy.

Bản Windows đóng gói chạy YOLOv8n trực tiếp qua ONNX Runtime trên CPU. Bootstrap đặt OpenCV dùng một luồng trước khi mở camera và ONNX Runtime dùng hai luồng theo mặc định. Runtime chỉ chạy ONNX: khi `model.path` là checkpoint `.pt`, bootstrap dùng bản xuất ONNX có manifest ghi đúng SHA-256 của checkpoint, nếu thiếu hoặc lệch thì dừng và yêu cầu chạy `scripts/export_onnx_model.py`. Khi nạp model, runtime kiểm tra SHA-256 của file thực tế và xác minh các lớp khai báo. [ONNX Runtime threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)

## Kiến trúc detector

```mermaid
flowchart LR
    Frame["Khung BGR"] --> Yolo["ONNX YOLO chính + model điện thoại"]
    Yolo --> Verify["SemanticVerifier: bằng chứng chữ in"]
    Verify --> Calib["Ngưỡng theo lớp (learned_confidence)"]
    Frame --> Scene["SceneChangeMonitor"]
    Scene --> QR["QRStage: ZXing-C++"]
    Scene --> Docs["DocumentRecoveryStage: cụm DBNet + dò lại khi xoay"]
    Verify -- "hộp đã kiểm chứng" --> Docs
    Calib -- "detection đã biết" --> Docs
    QR -- "QR đã tìm" --> Docs
    Calib --> Merge["Danh sách Detection"]
    QR --> Merge
    Docs --> Merge
```

`Detector` chỉ điều phối. Mỗi stage giữ cache và nhịp quét riêng, được reset cùng `reset_caches()` và kiểm thử độc lập. Ngưỡng nằm trong `DetectorTuning` (dataclass bất biến), có thể ghi đè qua `model.tuning`; mặc định bằng đúng hằng số trước đây. Ngữ cảnh theo yêu cầu như vùng thân người (`excluded_zones`) được truyền qua tham số, không gán vào thuộc tính detector. `Detector.from_backend()` cho phép tiêm backend khác (test, benchmark) mà không đọc file.

## Cổng chất lượng

| Cổng | Chạy khi | Chặn điều gì |
|---|---|---|
| Ruff + mypy toàn package runtime | Mọi push/PR | Lỗi lint, sai kiểu, vi phạm contract |
| pytest (kể cả `slow`) | Mọi push/PR | Hồi quy hành vi, công cụ đánh giá lệch khỏi runtime |
| Golden detections (`tests/fixtures/golden_detections.json`) | Mọi push/PR | Refactor làm đổi output pipeline trên 48 kịch bản tổng hợp |
| Privacy quality gate (`packaging/privacy-release-gate.json`) | Mọi push/PR | Độ che < 98%, lộ trường nhạy cảm, QR còn đọc được, che lan p95 > 5% |
| Smoke EXE + inventory | Mọi push/PR | Gói Windows không chạy được hoặc thiếu file |

Thay đổi hành vi có chủ đích phải ghi lại golden bằng `scripts/record_golden_detections.py --record` trong cùng commit và giải thích lý do.

## Kết quả review và ưu tiên tiếp theo

- **Đã xử lý.** Thay package chung tên `app` bằng `privacy_shield`. Tách Qt, vòng lặp camera, chính sách mặt, cấu hình và thông tin hồ sơ. Bỏ scheduler, cache QR, CLI webcam cũ và bản sao theme PyDracula. Chuyển các chức năng kiểm tra sang `--demo`, `check_environment.py` và benchmark.
- **Hiệu năng.** Trên cảnh tổng hợp 720p, chuyển từ PyTorch sang ONNX giảm p95 của pipeline từ **148,00 ms** xuống **26,19 ms** trong lần đo liên tục. Bài đo với nguồn giả lập 30 FPS đạt khoảng **29,6 FPS**. Bốn vùng giả lập đều đạt ngưỡng phủ kín 98% trên 90/90 khung mỗi vùng.
- **Độ tin cậy đầu ra.** Bộ phát chủ động gửi màn che khi nguồn ngừng cập nhật hoặc người dùng bấm Che ngay. Khi driver quá hạn phản hồi, app đóng tiến trình con và báo lỗi. Đầu nhận có thể giữ khung cuối trước khi mất kết nối, cần xác minh riêng trong Zoom, Teams và OBS.
- **Đóng gói.** PyInstaller dùng ONNX Runtime cho detector và vòng đời Qt giải phóng cửa sổ sau khi worker dừng. Smoke test của gói Windows kiểm tra khung đã xử lý, màn hình che, khung tiếp tục và mã thoát.

Danh sách kiểm thử hiện tại gồm mô phỏng kẹt đọc nguồn, kẹt gửi, hết hạn khung, contract kiểu, golden detections và công cụ cổng chất lượng. Máy kiểm thử chưa có backend camera ảo đã đăng ký để đo đến ứng dụng nhận.

[Cây dự án hiện tại](14_Project_Structure.md) · [Hợp đồng mô-đun](15_Module_Specification.md) · [Bằng chứng nghiệm thu 2.0](22_V2_Implementation_and_Acceptance.md)
