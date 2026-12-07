# 16 — Kế hoạch từ bản ứng viên đến phát hành

20/11/2026 · Windows x64

Dự án có ứng dụng desktop, suy luận tại máy, luồng camera ảo và môi trường build có khóa phiên bản. Bản 2.0.5 đạt cổng chất lượng giả lập cho QR và thẻ thanh toán, sẵn sàng cho testing nội bộ trên Windows. Nghiệm thu độ ổn định theo phiên 30 phút và thử trên đầu nhận thật vẫn đang mở. [Báo cáo nghiệm thu](22_V2_Implementation_and_Acceptance.md)

Đợt 2.0.3 cải thiện nhịp phát và bổ sung đo theo cửa sổ trượt. Các phiên 70 và 45 giây tại đầu nhận giả lập đạt ngưỡng FPS ngắn hạn. Kiểm thử QR bổ sung cảnh có nhiều mã chất lượng khác nhau. Có cấu hình đóng gói che mặt bằng YuNet để loại MobileFaceNet khỏi gói thử nghiệm. Cổng 30 phút qua đầu nhận thật và các điều kiện thử nghiệm với dữ liệu nhạy cảm còn mở.

CI có bước chặn đóng gói khi thẻ thanh toán hoặc QR trượt ngưỡng trên tập giả lập. Thử nghiệm với người dùng cần thêm video webcam độc lập và xác nhận camera ảo. [Tiêu chí kiểm tra](17_Testing_Strategy.md#kiểm-tra-chất-lượng-trước-khi-đóng-gói-bản-phát-hành)

## Thứ tự triển khai

| Ưu tiên | Hạng mục và công việc | Tiêu chí đạt | Đầu vào còn cần |
|---|---|---|---|
| **P0** | Củng cố vòng đời khung hình. Giữ một khung chờ trên giao diện, che preview khi khung quá hạn, bỏ khung gửi trễ và kiểm tra các cuộc đua khi đổi chính sách hoặc dừng. | Test giả lập kẹt nguồn, nghẽn giao diện và từ chối khung quá hạn ở tiến trình gửi đều đạt. Bản nguồn và bản Windows qua luồng demo che, tiếp tục và đóng. | Đã hoàn thành trong bản ứng viên 2.0.2. Đo đầu nhận thật ở P1. |
| **P1** | Kiểm tra từ webcam tới DirectShow, rồi Zoom, Teams và OBS. Ghi kết quả khi bấm Che ngay, đổi nguồn, rút camera, driver bận và sleep/resume. | Chạy ma trận thiết bị có phiên bản và cấu hình rõ. Trên driver khỏe, mục tiêu p95 từ nút Che ngay đến màn che phía nhận là ≤250 ms. Khi driver lỗi, ghi thời gian giữ khung cuối và xác nhận app báo đúng trạng thái. | Máy Windows có OBS Virtual Camera hoặc Unity Capture đã đăng ký và ứng dụng nhận. |
| **P1** | Ổn định 720p. Profile capture, YOLO, YuNet, QR, mask, preview và driver trên cùng máy và cùng tải. Ghi cả p50/p95, FPS khung mới, CPU và RAM. | Tối thiểu 24 khung mới/giây ở mọi cửa sổ 10 giây đầy đủ trong phiên 30 phút trên máy đích. Chạy cả lúc máy rảnh và khi chia sẻ màn hình. Mỗi tối ưu giữ được chất lượng che trên tập đối chiếu và thời gian Che ngay của đầu nhận. | Có thể tối ưu và đo trước bằng đầu nhận giả lập. Xác nhận cuối cần P1 camera thật. |
| **P2** | Chuẩn bị bộ video webcam có nhãn cho khuôn mặt, thẻ, hóa đơn, tài liệu và QR. Đo theo chuyển động, ánh sáng, kích cỡ và cảnh có nhiều QR chất lượng khác nhau. Đối chiếu detector hiện tại và ứng viên trên cùng tập. | Tách train, validation và test theo thiết bị hoặc phiên quay. Ghi độ che, vùng che nhầm, số khung lộ liên tiếp và khả năng đọc lại QR theo từng lớp. Chốt ngưỡng theo lớp trên validation trước khi mở test. Chỉ thay detector khi kết quả test và hiệu năng đều đạt. | Video được cấp quyền, nhãn đã rà và biên bản phạm vi sử dụng. Tập giả lập hiện có dùng cho hồi quy. |
| **P2** | Kiểm tra vòng đời dữ liệu người dùng và khả năng hỗ trợ. Thử đăng ký, hủy, xóa mẫu, lỗi quyền truy cập, nhiều camera và tỷ lệ DPI 100–200%. Rà log đầu nhận, thời gian chạy dài và thông báo khôi phục. | Xóa hoặc hủy mẫu được kiểm tra cả khi app mở lại. Log chẩn đoán chỉ chứa metadata. Trạng thái lỗi chỉ rõ người dùng cần chọn lại nguồn, bật driver hay tắt video phía nhận. | Có thể rà phần mềm trước. Cần thiết bị và phiên Windows thật để nghiệm thu DPI, hotplug và dữ liệu sinh trắc. |
| **P3** | Chuẩn hóa bản phân phối. Chốt quyền dùng trọng số và thư viện, tạo installer, ký số, kiểm tra chữ ký và lưu danh mục file. | Từ mã nguồn và lock tái tạo được onedir cùng tài sản xác minh. Trên Windows sạch, cài, mở, nâng cấp, rollback và gỡ đều đạt. Hồ sơ công bố gồm checksum, giấy phép, phiên bản và ma trận tương thích. | Compiler Inno Setup, chứng chỉ ký, VM Windows sạch và quyết định quyền phân phối. |

## Mốc bàn giao

1. **Bản ứng viên nội bộ.** P0 đạt, có gói Windows onedir, SHA-256 và kết quả demo. Dùng cảnh giả lập và ghi rõ các cổng còn mở.
2. **Thử nghiệm với người dùng.** Hoàn thành P1 và P2, giữ bộ dữ liệu test độc lập và ký xác nhận kết quả trên cấu hình hỗ trợ. Giữ một bản có thể rollback.
3. **Phát hành Windows.** Hoàn thành P3, bộ cài ký số vượt thử nghiệm trên máy sạch, tài liệu công bố khớp artifact.

Phần cứng, dữ liệu và chuẩn bị phát hành có thể chạy song song. Mỗi thay đổi ảnh hưởng đến che hình phải chạy lại kiểm thử lỗi, so bộ video và ghi số đo trước khi thay bản đang dùng.

[Quy trình kiểm thử](17_Testing_Strategy.md) · [Đánh giá detector](08_Model_Training.md) · [Phát hành Windows](18_Release_Packaging.md)
