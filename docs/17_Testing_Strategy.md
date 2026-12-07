# 17 — Testing Strategy

## Bắt đầu kiểm thử trên Windows

1. Mở gói ứng viên từ README với thư mục `_internal` đi kèm. Chọn **Cảnh kiểm thử** và thử **Che ngay**, **Tiếp tục** và đóng app.
2. Dùng thẻ mẫu và QR chứa nội dung hư cấu để kiểm tra khung che. Thử đưa QR lại gần, xoay, di chuyển ngang và dọc, rồi đặt một mã rõ cạnh mã đang di chuyển.
3. Chọn webcam thật và đưa tờ giấy có chữ thử vào khung. Nếu chữ bị lật, dùng **Chẩn đoán → Sửa ảnh bị lật trái–phải**. Kiểm tra chữ đọc xuôi, tỷ lệ ảnh và vị trí vùng che cố định. Trên máy có driver camera ảo, kiểm tra lại từ phía người nhận hoặc bản ghi của ứng dụng nhận. Thử mất nguồn, đổi nguồn và **Che ngay**, rồi chạy phiên 720p dài 30 phút.

## Test matrix

| Layer | Bắt buộc |
|---|---|
| Config | schema, bounds, path resolution, secrets absent |
| Unit CV | Hộp giới hạn, mask, IoU, TTL và reset khi đổi quy tắc |
| Pipeline | fake detector/face components, fail-safe, metrics, unsupported classes |
| CameraSession và Qt | Capture/output giả, kẹt đọc/gửi, khung quá hạn, ID khi đổi thứ tự, vùng cuộn, quyền sở hữu ảnh, hướng ảnh và vùng che khi xoay |
| Model | class map, cold reload, deterministic fixture, corrupt bundle |
| Privacy | no raw disk/log/output under injected failures |
| Performance | warmup, p50/p95 latency, FPS, memory/CPU soak |

Unit tests không chứng minh webcam/driver/OBS hoạt động. Hardware checklist phải chạy thủ công trên thiết bị đích và lưu metadata/evidence không chứa frame nhạy cảm. Không dùng camera smoke để suy accuracy của model.

Các bài test giao diện dùng chung vòng đời QApplication với plugin Qt `minimal` trên CI. CI xuất bundle ONNX, đo pipeline trên cảnh tổng hợp, kiểm tra demo từ mã nguồn và trong gói Windows, rồi gọi tiến trình camera ảo của gói. Lệnh benchmark trả mã lỗi khi pipeline không xử lý được khung. Smoke test `--verify-demo` yêu cầu worker gửi khung đã xử lý, màn che và khung tiếp tục trước khi thoát.

Lệnh chuẩn:

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m pytest --cov=privacy-shield-app/privacy_shield --cov-report=term-missing
.venv/Scripts/python.exe scripts/check_environment.py
.venv/Scripts/python.exe scripts/benchmark_camera.py --paced --frames 90 --warmup 15
```

So sánh p50/p95 của pipeline và `wall_clock_fps` của bài đo có nhịp. Tốc độ theo đồng hồ tính cả tạo khung và kiểm tra vùng che. Đo FPS phía nhận riêng trên webcam và camera ảo.

Lưu JSON của lần nghiệm thu trong `artifacts/` và ghi cấu hình, thời gian, số đo cùng trạng thái lỗi. Khi bổ sung log, chỉ ghi metadata cần cho chẩn đoán như ID phiên, thời điểm, loại vật, độ tin cậy, diện tích vùng che và mã lỗi. Tránh đưa pixel, nội dung QR/OCR, mẫu mặt hoặc đường dẫn chứa thông tin riêng vào log. Changelog ghi kết quả tóm tắt, còn JSON lưu phép đo gốc.

## Kiểm tra chất lượng trước khi đóng gói bản phát hành

CI chạy phép đo nghiêm ngặt khi đẩy tag `v*` hoặc bấm chạy workflow thủ công. CI tạo 16 clip, 16 khung mỗi clip và chạy detector mặc định. Nếu bất kỳ tiêu chí nào bị trượt, bước kiểm tra trả mã 1, CI lưu báo cáo JSON và dừng trước khi đóng gói. Các bài test của pull request kiểm tra cả nhánh đạt lẫn nhánh thất bại của công cụ.

```powershell
.venv/Scripts/python.exe scripts/evaluate_privacy_video.py --generate datasets/ci-privacy --fixture-frames 16
.venv/Scripts/python.exe scripts/evaluate_privacy_video.py --manifest datasets/ci-privacy/manifest.json --quality-gate packaging/privacy-release-gate.json --output artifacts/privacy-release.json
```

[Chính sách nghiệm thu](../packaging/privacy-release-gate.json) yêu cầu ít nhất 224 lượt cho từng lớp giấy định danh, thẻ thanh toán, hóa đơn và tài liệu, cùng 256 lượt QR, 120 mã đọc được trước khi xử lý và 32 khung âm tính. Mỗi vùng phải được che ít nhất 98%. Với bốn lớp chứa chữ, mọi pixel của vùng dòng chữ được gắn nhãn cũng phải được phủ kín. Phép đo này kiểm tra pixel đầu ra. QR có thêm phép giải mã trước và sau xử lý. Manifest mới có nhãn `sensitive_polygon` với bốn góc theo thứ tự quanh vùng, tọa độ chuẩn hóa 0–1. Có thể dùng manifest cũ để so độ phủ lịch sử; hãy tạo lại bộ có nhãn chữ bằng lệnh trên để chạy chính sách mới.

Ngưỡng lỗi pipeline, mã QR còn đọc được và khung âm tính bị che nhầm đều bằng 0. Diện tích mặt nạ ngoài vùng nhãn mở rộng tối đa **5% khung ở p95** và **15% trên mọi khung**. Các ngưỡng áp dụng cho dữ liệu giả lập. Video webcam độc lập và đầu nhận thật cần được nghiệm thu riêng.

## Nghiệm thu từ nguồn tới đầu nhận

```powershell
.venv/Scripts/python.exe scripts/benchmark_session.py --duration 45 --output artifacts/session-local.json
.venv/Scripts/python.exe scripts/benchmark_session.py --list-cameras
.venv/Scripts/python.exe scripts/benchmark_session.py --backend obs --capture-index 1 --duration 1800 --cover-trials 20 --output artifacts/session-obs.json
```

Dòng đầu chạy phiên xử lý và bộ phát của app với cảnh và đầu nhận giả lập. Dòng cuối dùng driver OBS và đầu đọc DirectShow. Thay `1` bằng index đầu vào ảo của driver. Để đo từ webcam vật lý, thêm `--camera-id` với giá trị lấy từ `--list-cameras` và đặt cảnh thử không nhạy cảm trước webcam. Công cụ đo đánh dấu khung sau khi căn ảnh vào kích thước đầu ra để đầu đọc nhận đúng vị trí đánh dấu.

Công cụ ghi ID khung sau khi áp quy tắc. Đầu nhận giải mã ID để đếm khung mới và đo độ trễ. Màn che của bài thử cũng có mã riêng, vì hình đen từ một driver mất tín hiệu có thể trông giống màn che. DirectShow yêu cầu định dạng của phiên và kiểm tra kích thước của khung thật nhận được. Nếu kích thước khác mục tiêu, bài đo kết thúc với lỗi. Báo cáo JSON chỉ lưu số đo. `pipeline_live_frames_prepared` đếm khung xử lý để so với số khung tới đầu nhận. `session_process_cpu_cores_mean` ghi số lõi CPU trung bình của tiến trình phiên, với 1,0 tương đương một lõi chạy đầy tải. Mốc `preview_owned_frame_copy` ước tính chi phí tạo bản sao BGR cho preview.

- Mã thoát 0 nghĩa là đạt ngưỡng đã chọn cho lần đo. Mã 1 là thiếu bằng chứng hoặc không đạt ngưỡng. Mã 2 là tiến trình đã gọi driver và driver báo không mở được.
- Tiêu chí nội bộ là tối thiểu 24 khung mới/giây ở mọi cửa sổ trượt 10 giây đầy đủ trong phiên 30 phút ổn định, với p95 nút Che ngay không quá 250 ms trên driver hoạt động. Với phép chạy ngắn hơn 10 giây, báo cáo chỉ có FPS trung bình. Kết quả từ đầu nhận giả lập chỉ xác nhận phần mềm.
- Sau DirectShow, kiểm tra mỗi ứng dụng nhận với cảnh giả, ghi Windows, webcam, driver và phiên bản ứng dụng. Thử Che ngay, tiếp tục, đổi nguồn, rút webcam, driver bận và sleep/resume. Dùng một bản ghi màn hình có cả thao tác và đầu nhận để đếm khung khi cần đo độ trễ. Khi mất tín hiệu, ghi thời điểm đầu nhận thay khung cũ hay tắt video.
- Thêm `--qr-backend opencv` để đối chiếu bộ đọc QR cũ với cấu hình mặc định. Lưu báo cáo ở hai đường dẫn riêng và dùng cùng nguồn, máy và tải.

| Đầu nhận | Chạy 720p trong 30 phút | Che ngay, tiếp tục | Đổi hoặc mất nguồn | Driver bận hoặc sleep/resume |
|---|---|---|---|---|
| DirectShow | Cần driver hỗ trợ | Cần driver hỗ trợ | Cần webcam và driver | Cần driver hỗ trợ |
| Zoom | Chờ kiểm thử | Chờ kiểm thử | Chờ kiểm thử | Chờ kiểm thử |
| Teams | Chờ kiểm thử | Chờ kiểm thử | Chờ kiểm thử | Chờ kiểm thử |
| OBS | Chờ kiểm thử | Chờ kiểm thử | Chờ kiểm thử | Chờ kiểm thử |
