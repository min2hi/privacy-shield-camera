# 18 — Đóng gói và nghiệm thu Windows

## Tạo bản phát triển

```powershell
.venv/Scripts/python.exe -m pip install --only-binary=:all: --require-hashes -r requirements-win-x64-py312.lock
.venv/Scripts/python.exe scripts/build_exe.py
```

Kết quả là thư mục `dist/PrivacyShieldCamera/`. Chạy `PrivacyShieldCamera.exe` tại đó, giữ nguyên `_internal`. Chọn thư mục đích mới bằng `--dist-dir` khi muốn giữ nhiều bản.

Script xuất hoặc tái sử dụng bundle YOLOv8n ONNX đã kiểm tra, dựng cấu hình riêng và đóng gói model cùng manifest detector. Gói PyInstaller onedir dùng ONNX Runtime, OpenCV, Qt Multimedia và pyvirtualcam. Dữ liệu người dùng, PyTorch và công cụ huấn luyện nằm ngoài gói. Cài backend camera ảo riêng trên máy sử dụng.

Thêm `--without-face-verification` để đóng gói với YOLOv8n và YuNet. Gói này còn chế độ che mọi khuôn mặt, vẫn cho phép xóa mẫu cũ và bỏ đăng ký cùng chế độ phân biệt theo người dùng. MobileFaceNet và dữ liệu sinh trắc nằm ngoài bundle. Gói PyInstaller của CI chạy cấu hình này. Quyền phân phối YOLOv8n và các thư viện vẫn cần được xác nhận.

Để đóng gói một ứng viên, truyền `--config` tới YAML đã kiểm thử. Script xác minh SHA-256 của model chính, model điện thoại tham chiếu và YuNet ONNX nếu cấu hình dùng các model này, rồi dùng đường dẫn tương đối trong gói. Bản Windows độc lập dùng ONNX Runtime CPU. Cấu hình GPU dùng launcher GPU trong thư mục dự án.

```powershell
.venv/Scripts/python.exe scripts/build_exe.py --config runs/privacy-v1-preflight-20261204/previous-high.yaml --without-face-verification --dist-dir dist/v1-candidate
```

## Kiểm tra file chạy

```powershell
$process = Start-Process -FilePath .\dist\PrivacyShieldCamera\PrivacyShieldCamera.exe -ArgumentList '--verify-demo' -Wait -PassThru
$process.ExitCode
```

Mã thoát 0 xác nhận app đã hiển thị khung xử lý, màn hình che và khung tiếp tục trước khi đóng. Demo dùng cài đặt và đường dẫn mẫu tạm thời. Kết quả nghiệm thu trên máy build ở [báo cáo kiểm thử](22_V2_Implementation_and_Acceptance.md).

Thử lại với `--check-camera-output` để kiểm tra tiến trình camera ảo của gói Windows. Xem các mã thoát tại [Camera ảo Windows](09_Virtual_Camera.md).

Bộ cài nội bộ 2.0.12 trong `dist/v1-preflight-20261204/` đã qua cài, chạy demo từ ngoài thư mục dự án và gỡ trên máy phát triển. Tệp thực thi và bốn tệp ONNX sau cài khớp mã băm của bundle. Vòng cài 2.0.11, nâng lên 2.0.12 rồi quay về 2.0.11 đã xác minh shortcut và demo của từng phiên bản. Bộ cài chưa ký và cổng đầu ra camera ảo chưa đạt trên máy này. Nhật ký lần lượt ở `artifacts/preflight-20261204/installer-smoke.json` và `artifacts/preflight-20261204/installer-lifecycle.json`.

## Chuẩn bị bản ứng viên

File lock dành cho Python 3.12 trên Windows x64. CI cài đúng wheel theo SHA-256. Khi cập nhật phụ thuộc, tạo lại lock bằng `uv pip compile requirements-dev.txt --python-version 3.12 --python-platform x86_64-pc-windows-msvc --only-binary :all: --generate-hashes -o requirements-win-x64-py312.lock`. [Tài liệu uv](https://docs.astral.sh/uv/concepts/resolution/)

```powershell
.venv/Scripts/python.exe scripts/build_exe.py --without-face-verification --dist-dir dist/rc-2.0.11
.venv/Scripts/python.exe scripts/release_inventory.py dist/rc-2.0.11/PrivacyShieldCamera --version 2.0.11 --output-dir dist/rc-2.0.11
```

`inventory.json` ghi file, model và các gói Python đối chiếu từ archive cùng các mô-đun native cấp gốc. `SHA256SUMS` liệt kê mã băm để xác minh. Gói có metadata và tệp giấy phép đi cùng wheel ZXing-C++. Lưu inventory sau khi ký để checksum trùng với file được bàn giao. [Giấy phép ZXing-C++](https://github.com/zxing-cpp/zxing-cpp/blob/master/LICENSE)

Trên máy có Inno Setup, biên dịch từ thư mục repo. Thay các đường dẫn bằng thư mục của bản ứng viên và truyền tên `ReleaseSignTool` đã cấu hình khi dùng chứng chỉ ký.

```powershell
$bundle = (Resolve-Path dist/rc-2.0.11/PrivacyShieldCamera).Path
$output = (Resolve-Path dist/rc-2.0.11).Path
& ISCC.exe /dReleaseVersion=2.0.11 "/dBundleDir=$bundle" "/dInstallerDir=$output" packaging/windows/PrivacyShieldCamera.iss
```

Recipe dùng cài đặt theo người dùng và thư mục ứng dụng riêng cho mỗi phiên bản. Sau khi nâng cấp hoặc chạy lại installer cũ, kiểm tra shortcut trỏ đúng phiên bản. Dữ liệu cá nhân nằm bên ngoài thư mục cài đặt. Trên VM Windows sạch, chạy cài mới, demo, nâng cấp, rollback và gỡ. Kiểm tra cả chữ ký installer, uninstaller và chương trình phát hành. [Inno Setup ISCC](https://jrsoftware.org/inno-setup/documentation/topic_compilercmdline.htm) · [Cấu hình SignTool](https://jrsoftware.org/inno-setup/documentation/topic_setup_signtool.htm)

### Hồ sơ model

| Tài sản | Bằng chứng | Việc cần chốt trước khi phân phối |
|---|---|---|
| YOLOv8n-Privacy & YOLOv8n-Phone ONNX | Manifest ghi SHA-256 của checkpoint `privacy_yolov8n.pt`, `privacy_yolov8n.onnx` và `yolov8n.onnx` | Xác định điều khoản phân phối áp dụng cho trọng số và gói kết hợp. [Ultralytics Licensing](https://www.ultralytics.com/license) |
| PP-OCRv3 DBNet (`text_detection_db.onnx`) | Manifest xác thực SHA-256 của trọng số OpenCV Zoo / PaddleOCR | Kèm giấy phép Apache-2.0 và ghi nhận bản quyền trong `THIRD_PARTY_NOTICES.txt`. [OpenCV Zoo Text Detection DB](https://github.com/opencv/opencv_zoo/tree/main/models/text_detection_db) |
| MiniFASNetV2 (`face_liveness_minifasnet.onnx`) | Manifest xác thực SHA-256 của trọng số Minivision `2.7_80x80_MiniFASNetV2` | Kèm giấy phép Apache-2.0 và ghi nhận bản quyền trong `THIRD_PARTY_NOTICES.txt`. [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) |
| YuNet (`yunet-dynamic.onnx` / `face_detection_yunet.onnx`) | SHA-256 khớp bản ghi OpenCV Zoo | Kèm thông báo MIT của đúng model trong `THIRD_PARTY_NOTICES.txt`. [Bản ghi upstream](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) · [Giấy phép YuNet](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE) |
| MobileFaceNet (`mobilefacenet.onnx`) | SHA-256 khớp `w600k_mbf.onnx` trong gói `buffalo_sc.zip` chính thức của InsightFace v0.7 | Điều khoản công bố giới hạn các model phát hành của InsightFace cho nghiên cứu phi thương mại. Dùng `--without-face-verification` khi đóng gói công khai hoặc thay trọng số thương mại trước khi phát hành. [Tệp phát hành](https://github.com/deepinsight/insightface/releases/tag/v0.7) · [Điều khoản InsightFace](https://github.com/deepinsight/insightface/blob/master/README.md) |

## Duyệt trước khi chia sẻ

1. Chạy app trên Windows sạch có và chưa có OBS Virtual Camera. Thử không có webcam bằng cảnh giả.
2. Kiểm tra vùng cố định, pause/resume, đổi nguồn, rút camera và backend đang bận trong Zoom, Teams và OBS.
3. Đo FPS và p95 trên phần cứng đích. Kiểm tra khung nhận khi rơi tín hiệu. Chạy phiên dài và theo dõi RAM/CPU.
4. Rà điều khoản mã nguồn, thư viện Qt, Ultralytics và từng trọng số. Lưu danh mục license, hash và điều kiện phân phối trước khi tạo installer hoặc chia sẻ công khai.
5. Bản phát hành kèm phiên bản, hướng dẫn cài và gỡ, ma trận tương thích, checksum và kết quả đo. Các bước này độc lập với PyInstaller build thành công.

[Ultralytics Licensing](https://www.ultralytics.com/license) · [Qt for Python Licensing](https://doc.qt.io/qtforpython-6/licenses.html)
