# 03 — Privacy Threat Model

## Tài sản cần bảo vệ

Khung hình thô, vùng văn bản/QR/thẻ, mẫu xác minh khuôn mặt, thông tin nguồn gốc model và dataset, cùng log runtime.

## Threat chính

- Model miss hoặc bbox chớp tắt làm lộ dữ liệu.
- Exception, camera reconnect hoặc virtual-camera failure trả raw frame.
- UI “protection off” bypass pipeline ngoài ý muốn.
- Log/screenshot/debug lưu frame.
- Face template bị commit, sao lưu hoặc đọc ngoài ý muốn.

## Policy

Khi lỗi, bản phát hành gửi màn che. Mọi tùy chọn xem khung thô chỉ được dùng trong bản phát triển. Log giới hạn ở metadata như thời điểm, lớp, confidence, tọa độ tương đối, độ trễ và mã lỗi. Mẫu xác minh khuôn mặt chỉ lưu trên máy, có chức năng xóa và nằm ngoài log, gói phát hành và dữ liệu kiểm thử.
