# 07 — Quyền riêng tư khuôn mặt

**Che mọi khuôn mặt** dùng YuNet để tìm mặt và phủ kín trên luồng camera. Chế độ này vẫn hoạt động nếu chưa đăng ký hoặc đã xóa mẫu. Đăng ký là tùy chọn để dùng **Chỉ hiện người đã đăng ký** hoặc **Che người đã đăng ký**. Khi chưa có mẫu, hai lựa chọn chuyển về che mọi mặt và UI báo lý do.

Trong gói chỉ dùng YuNet, danh sách quy tắc gồm **Che mọi khuôn mặt** và **Tắt che khuôn mặt**. Gói này không nạp mẫu xác minh. Người dùng vẫn có thể xóa tệp mẫu từ phiên bản trước bằng **Xóa mẫu**.

Đăng ký yêu cầu xác nhận và giữ đầu ra ở màn hình che. Ứng dụng lấy mẫu ở ba góc, một khuôn mặt tại mỗi lần lấy mẫu. Hủy đăng ký phục hồi mẫu trước đó. Chọn **HOÀN THÀNH** để lưu. Windows dùng DPAPI theo tài khoản để mã hóa vector đặc trưng và metadata của model trong cùng một tệp, rồi thay thế tệp cũ bằng một thao tác. Nếu lần ghi thất bại, app giữ được tệp cũ. Mẫu mới nằm trong `%LOCALAPPDATA%/PrivacyShieldCamera/` theo cấu hình mặc định.

Mẫu từ bản cũ có thể được đọc từ vùng cấu hình cũ nếu chưa có mẫu ở đường dẫn mới. Chọn đăng ký lại để tạo mẫu DPAPI hoặc xóa mẫu cũ bằng nút **Xóa mẫu**. Sau khi đã chọn lưu mẫu mới, bản sao cũ có thể vẫn ở vị trí trước đó cho đến khi người dùng xóa. Khi xóa từ UI, app xóa mẫu đang dùng và tệp cũ tại vị trí tương thích nếu có.

Xác minh bằng embedding có thể nhận nhầm hoặc bỏ sót. Trước khi phát hành tính năng giữ mặt người trình bày, đo tỉ lệ nhận nhầm và tỉ lệ từ chối theo góc, ánh sáng và chất lượng khung. [Hướng đo NIST FRTE 1:1](https://pages.nist.gov/frvt/html/frvt11.html)
