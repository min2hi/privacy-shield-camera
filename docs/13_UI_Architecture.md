# 13 — Giao diện desktop 2.0

Màn hình **Camera** ưu tiên khung xem trước và nút **Che ngay**. Cột phải có trạng thái đầu ra, tab **Quy tắc** và **Chẩn đoán**. Thiết kế dùng màu xanh than, phông Segoe UI và trạng thái có chữ. Việc vẽ vùng che có thêm lựa chọn nhập tọa độ cho người dùng bàn phím.

- MainWindow hiển thị trạng thái preview và backend riêng. CameraWorker phát thông báo chứa một khung mới nhất đang chờ tải. MainWindow bỏ khung từ worker cũ, phiên quy tắc cũ hoặc quá hạn, và dùng timer để che preview nếu khung mới ngừng đến.
- VideoPreview giữ tỉ lệ khung hình đầu vào và quy đổi thao tác kéo trên vùng hiển thị sang tọa độ chuẩn hóa.
- DesktopPreferences giữ ngưỡng, kiểu che điện thoại, chế độ mặt và lớp được chọn trong QSettings. Vùng che mới gắn với ID của thiết bị do Qt Multimedia trả về. Vùng từng lưu theo index cần vẽ lại.
- Hộp thoại đăng ký gọi API bắt đầu, chụp góc, lưu và hủy. Session và recognizer quản lý khóa đồng bộ và trạng thái mẫu.
- Khi đổi nguồn hoặc đóng app, giao diện yêu cầu bộ phát gửi màn che, dừng nguồn và chờ worker kết thúc qua signal. Khi lệnh gửi hết hạn, tiến trình driver bị kết thúc và UI báo lỗi.
- Tab Quy tắc và Chẩn đoán có vùng cuộn riêng ở kích thước cửa sổ nhỏ. Chẩn đoán tách thời gian xử lý khung và thời gian từ lúc nguồn giao khung đến khi xử lý xong.
