# 06 — Luồng camera 2.0

`CameraSession` lấy khung BGR mới nhất từ Qt Multimedia hoặc cảnh tổng hợp, áp quy tắc trên khung hiện tại và chuyển kết quả sang preview cùng bộ phát. `CameraWorker` giữ một QImage BGR đang chờ và một thông báo Qt. Bộ phát có luồng điều phối riêng, trao đổi một khung đã xử lý qua bộ nhớ chia sẻ với tiến trình driver.

`VideoInbox` áp góc xoay của từng khung trước khi chạy detector và giữ chiều trái–phải của ảnh gốc. Vùng che cố định lưu theo hệ tọa độ ảnh trước bước xoay và được xoay cùng ảnh. Khi hướng thay đổi, phiên xóa dữ liệu theo dõi cũ và yêu cầu màn che trong lúc chờ khung mới. [Quy ước hướng khung của Qt](https://doc.qt.io/qt-6/qvideoframe.html#toImage)

Ứng dụng mặc định hiệu chỉnh trái–phải với giao diện USB `VID_13D3&PID_54B6&MI_00` đã được kiểm tra. Tùy chọn lưu theo webcam được ưu tiên khi người dùng đã chỉnh. `CameraSession` áp hiệu chỉnh trước khi chạy detector và chuyển vùng che cố định theo cùng chiều. Khi đổi lựa chọn, bộ phát loại các khung đang chờ của hướng cũ.

## Điều kiện gửi

- Quy tắc phải còn cùng phiên áp dụng. Nếu người dùng đổi giữa lúc xử lý, khung đang xử lý được thay bằng màn hình che.
- Pipeline chạy detector trên từng khung chuẩn bị phát. Temporal smoothing có thể giữ thêm các hộp gần đây trong thời hạn cấu hình.
- Cấu hình QR mặc định dùng ZXing và bước khôi phục mã nhòe theo trục. Bộ tìm QR theo hình học của OpenCV chỉ chạy trong cấu hình đối chiếu `opencv`.
- Khi có vùng giấy tờ nghi vấn, YuNet kiểm tra vị trí mắt và mũi để tránh nhận nhầm vùng khuôn mặt, kể cả khi đang tắt che mặt. Vùng trùng rõ với khuôn mặt được loại khỏi cả phát hiện mới và danh sách đang giữ.
- Tuổi khung thực tính từ lúc Qt nhận video frame. Cảnh tổng hợp tính từ khi `read()` trả ảnh. Tiến trình camera ảo kiểm tra hạn dùng và phiên áp dụng sau khi chuyển màu, ngay trước khi gọi driver. Khi khung đã quá hạn hoặc bị vô hiệu lúc qua IPC, bộ phát gửi màn che. Giao diện cũng từ chối khung đến trễ và tự xóa preview lúc quá hạn.
- Khi đổi quy tắc, bấm Che ngay hoặc mất nguồn, bộ phát vô hiệu khung chưa qua bước kiểm tra cuối. Che ngay có thể yêu cầu màn che khi vòng lặp xử lý đang chờ ảnh. Khi dừng, bộ phát thử gửi màn che trước khi đóng backend.
- Cùng một khung sau khi áp quy tắc được dùng cho preview và output. Trong trạng thái lỗi, preview có thể trình bày lý do bằng thành phần giao diện thay vì chữ trên ảnh gửi.
- Thẻ, QR, hóa đơn, tài liệu và màn hình điện thoại dùng mặt nạ phủ kín. Vùng che tọa độ chuẩn hóa được phủ sau lớp che tự động. Một số hiệu ứng điện thoại có thể chỉnh trong Chẩn đoán.

Khi khung đã qua bước kiểm tra cuối, lượt gửi có thể đang diễn ra trong driver. Nếu worker quá hạn phản hồi, app kết thúc tiến trình driver và báo lỗi chưa bảo đảm đầu ra. Hệ điều hành hoặc ứng dụng nhận vẫn có thể giữ khung cuối khi mất kết nối. Kiểm tra đầu nhận trong từng cấu hình OBS, Zoom và Teams trước khi phát hành.
