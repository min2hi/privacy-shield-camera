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
| `desktop/` | Giao diện, thiết bị Qt Multimedia, QSettings, adapter QThread và QImage | Qt và API phiên camera |
| `camera/` | Phiên xử lý, thời hạn khung, phiên bản quy tắc và bộ phát độc lập | Nguồn được tiêm, pipeline xử lý ảnh, tiến trình pyvirtualcam |
| `privacy/` | Lớp yêu cầu, che mặt theo quy tắc, giữ mặt nạ có thời hạn và phủ kín | Detector/recognizer được tiêm và OpenCV |
| `inference/` | Chạy detector vật thể, YuNet/MobileFaceNet và xác minh bundle | File model cục bộ, OpenCV, Ultralytics, ONNX Runtime |
| `storage/` | Đọc cấu hình và lưu mảng mẫu sinh trắc học | YAML, ổ đĩa, DPAPI trên Windows |
| `bootstrap.py` | Đọc thông số model, chọn thư mục dữ liệu người dùng và lắp các thành phần | Inference, storage và pipeline |

`main.py` dựng cấu hình và pipeline trước khi mở camera. Qt Multimedia mở camera theo ID thiết bị và cập nhật một vị trí đệm cho khung mới nhất. `CameraWorker` chuyển ảnh đã xử lý tới preview, còn `OutputPublisher` kiểm tra hạn dùng và phiên bản quy tắc trước khi giao khung cho tiến trình giữ driver camera ảo. [Qt CameraDevice](https://doc.qt.io/qt-6/qcameradevice.html)

Khi đăng ký mặt, UI gửi lệnh bắt đầu, chụp góc, lưu hoặc hủy. Dữ liệu đang lấy và bản sao để phục hồi nằm trong recognizer. Các khóa đồng bộ nằm trong session và recognizer.

Benchmark trên cảnh tổng hợp dùng cùng factory và pipeline với desktop. Desktop dùng model có sẵn để suy luận tại máy.

Bản Windows đóng gói chạy YOLOv8n trực tiếp qua ONNX Runtime trên CPU. Bootstrap đặt OpenCV dùng một luồng trước khi mở camera và ONNX Runtime dùng hai luồng theo mặc định. Khi chạy từ mã nguồn, bootstrap chỉ tự chọn bản xuất ONNX nếu manifest liên kết đúng SHA-256 của checkpoint đang cấu hình. Khi nạp model, runtime kiểm tra SHA-256 của file thực tế và xác minh các lớp khai báo. [ONNX Runtime threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)

## Kết quả review và ưu tiên tiếp theo

- **Đã xử lý.** Thay package chung tên `app` bằng `privacy_shield`. Tách Qt, vòng lặp camera, chính sách mặt, cấu hình và thông tin hồ sơ. Bỏ scheduler, cache QR, CLI webcam cũ và bản sao theme PyDracula. Chuyển các chức năng kiểm tra sang `--demo`, `check_environment.py` và benchmark.
- **Hiệu năng.** Trên cảnh tổng hợp 720p, chuyển từ PyTorch sang ONNX giảm p95 của pipeline từ **148,00 ms** xuống **26,19 ms** trong lần đo liên tục. Bài đo với nguồn giả lập 30 FPS đạt khoảng **29,6 FPS**. Bốn vùng giả lập đều đạt ngưỡng phủ kín 98% trên 90/90 khung mỗi vùng.
- **Độ tin cậy đầu ra.** Bộ phát chủ động gửi màn che khi nguồn ngừng cập nhật hoặc người dùng bấm Che ngay. Khi driver quá hạn phản hồi, app đóng tiến trình con và báo lỗi. Đầu nhận có thể giữ khung cuối trước khi mất kết nối, cần xác minh riêng trong Zoom, Teams và OBS.
- **Đóng gói.** PyInstaller dùng ONNX Runtime cho detector và vòng đời Qt giải phóng cửa sổ sau khi worker dừng. Smoke test của gói Windows kiểm tra khung đã xử lý, màn hình che, khung tiếp tục và mã thoát.

Đã chạy 113 bài pytest, gồm mô phỏng kẹt đọc nguồn, kẹt gửi và hết hạn khung. Máy kiểm thử chưa có backend camera ảo đã đăng ký để đo đến ứng dụng nhận.

[Cây dự án hiện tại](14_Project_Structure.md) · [Hợp đồng mô-đun](15_Module_Specification.md) · [Bằng chứng nghiệm thu 2.0](22_V2_Implementation_and_Acceptance.md)
