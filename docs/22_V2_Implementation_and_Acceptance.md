# Privacy Shield Camera 2.0 · Triển khai và nghiệm thu

25/11/2026 · Windows · Bản ứng viên nội bộ 2.0.11

Bản ứng viên qua 155 bài kiểm thử và có gói Windows onedir cho testing nội bộ. Nghiệm thu cho cuộc gọi hoặc phát sóng thật còn phụ thuộc đầu nhận, FPS ổn định và đánh giá trên video webcam. [Bắt đầu kiểm thử](17_Testing_Strategy.md#bắt-đầu-kiểm-thử-trên-windows)

## 2.0.11 — Giấy tờ nghiêng, thiếu sáng và vùng chữ

- Trên bộ 16 clip gốc có cùng SHA-256 với báo cáo 2.0.10, số lượt che đạt 98% tăng từ 123 lên 224/224 cho giấy định danh, từ 96 lên 224/224 cho từng lớp hóa đơn và tài liệu. QR đạt 256/256, thẻ thanh toán đạt 224/224 và cả 32 khung âm tính đều không bị che nhầm. Trong lần đo hiện tại, 0/166 mã đọc được trước xử lý còn đọc được sau xử lý. [Báo cáo cùng dữ liệu gốc](../artifacts/acceptance/privacy-2.0.11-ci-baseline.json)
- Trên bộ giả lập tạo mới có nhãn bốn góc cho một dòng chữ mẫu, cả 896 lượt vùng chữ đều được phủ kín. Phiên bản trung gian còn hở ba lượt trên hóa đơn nhỏ. Bản sửa đọc chi tiết của hóa đơn nhỏ từ ảnh gốc sau khi định vị trên ảnh thu nhỏ. [Báo cáo vùng chữ](../artifacts/acceptance/privacy-2.0.11-ci-fields.json)
- Các quy tắc giấy tờ thử nghiệm có hướng dẫn dùng vùng che cố định. Gói Windows mở demo, che và tiếp tục thành công. Kiểm tra đầu ra trả mã 2 trên máy này do thiếu driver OBS Virtual Camera hoặc Unity Capture. Môi trường dựng gói cài đủ 69 gói từ tệp khóa Windows x64 của CI với kiểm tra hash. Phiên bản thành phần đóng gói nằm trong `dist/rc-2.0.11/inventory.json`.

- Phiên giả lập 720p trong 45 giây với môi trường khóa phiên bản đạt 9,47 khung mới/giây, cửa sổ 10 giây thấp nhất đạt 8,70. Mục tiêu là 24. Trong 10 lần Che ngay, p95 đến bộ nhận trong tiến trình là 0,29 ms và không ghi nhận khung cũ hoặc mất dấu quay lại trong khoảng được theo dõi. p50 của YOLO là 37,83 ms và YuNet là 26,14 ms. Bản Windows qua demo và đối chiếu SHA-256 cho 301 tệp. [Báo cáo phiên giả lập](../artifacts/acceptance/session-2.0.11-locked-720p.json)

## 2.0.10 — Giảm nhận nhầm mã QR trên webcam

- So sánh hai bộ dò trên cùng khung webcam bằng thông tin loại phát hiện. OpenCV phát hiện QR theo hình học trong ba sự kiện mà bản sửa dùng ZXing không tạo mặt nạ. Phiên kiểm tra chỉ dùng dữ liệu loại phát hiện, trạng thái và thời điểm.
- Cấu hình giữ bước khôi phục QR nhòe đạt **256/256 vùng QR**, **224/224 vùng thẻ** và **0/166 mã QR còn đọc được**. Chế độ thử chỉ nhận mã giải được của ZXing hụt độ che ở 10 vùng QR nên không được dùng. Báo cáo cấu hình phát hành ở `artifacts/acceptance/privacy-2.0.10.json`.

## 2.0.9 — Giảm che nhầm mặt bởi quy tắc giấy tờ

- Kiểm thử chế độ tắt che mặt xác nhận app gỡ phát hiện giấy tờ trùng khuôn mặt và gỡ mặt nạ đã giữ từ khung trước. Thẻ ở gần mặt, mã QR và phát hiện từ model vẫn được che trong các ca kiểm thử.
- Cổng dữ liệu giả lập đạt **256/256 vùng QR** và **224/224 vùng thẻ thanh toán**. Gói Windows qua demo, đối chiếu 301 mã SHA-256 và kiểm tra bốn mô-đun thay đổi trong gói. Báo cáo ở `artifacts/acceptance/privacy-2.0.9.json`.

## 2.0.8 — Áp dụng hiệu chỉnh mặc định cho webcam đã kiểm tra

- Chữ in đọc xuôi trên webcam tích hợp khi người dùng thử hiệu chỉnh ở bản 2.0.7. Bản 2.0.8 tự áp dụng cho giao diện USB `VID_13D3&PID_54B6&MI_00` khi chưa có cài đặt. Kiểm thử với hai webcam trùng tên xác nhận chỉ thiết bị khớp mã phần cứng nhận hiệu chỉnh mặc định và tùy chọn đã lưu vẫn được ưu tiên.
- Gói Windows qua demo và đối chiếu 301 mã SHA-256. Đã mở webcam tích hợp ở bản đóng gói sau khi bỏ thiết lập lật thủ công.

## 2.0.7 — Hiệu chỉnh ảnh lật theo thiết bị

- Người dùng xác nhận chữ in bị lật trên webcam tích hợp. Hiệu chỉnh từ **Chẩn đoán** áp dụng trước nhận diện và lưu theo webcam.
- Bài kiểm thử xác nhận ảnh xem trước và bộ phát giữ cùng chiều, vùng che theo đúng tọa độ khi vừa xoay vừa lật, và khung hướng cũ bị loại khi đổi hiệu chỉnh. Gói Windows qua `--verify-demo`. Thiết lập được lưu và webcam tích hợp tiếp tục xử lý trong bản Windows.

## 2.0.6 — Hướng ảnh webcam và tỷ lệ camera ảo

- Kiểm thử bốn góc xoay với mẫu trái–phải khác nhau, vùng che cố định ở cả preview và output, khung dọc giữ tỷ lệ và dấu đo ở đúng vị trí đầu nhận. Gói `.exe` qua `--verify-demo` và được đối chiếu **301 mã SHA-256**.
- Cổng dữ liệu giả lập đạt **256/256 vùng QR** và **224/224 vùng thẻ thanh toán**, với **0/166 mã** còn đọc được. Báo cáo cục bộ ở `artifacts/acceptance/privacy-2.0.6.json`.
- `--check-camera-output` trả mã 2 trên máy build. Nghiệm thu hướng ảnh từ phía người nhận và phiên 30 phút còn chờ driver camera ảo tương thích.

## 2.0.5 — Đạt cổng QR và thẻ thanh toán trên tập giả lập

- **Chất lượng.** 16 clip với 256 khung. Cả **256/256 vùng QR** và **224/224 vùng thẻ thanh toán** đạt độ che ít nhất 98%, **0/166 mã** còn đọc được sau xử lý và **0/32 khung âm tính** bị che nhầm. Số đo ngoài nhãn lớn nhất là **0,173%** diện tích khung. Test hồi quy bổ sung trường hợp mã nhòe theo chiều ngang hoặc dọc nằm cạnh mã rõ. Báo cáo cục bộ ở `artifacts/acceptance/privacy-2.0.5.json`.
- **Hiệu năng giả lập 720p.** Lượt 45 giây đầu đạt **26,02 FPS** trung bình, thấp nhất **22,70 FPS** ở cửa sổ trượt 10 giây. Lượt lặp 25 giây đạt **27,76 FPS**, thấp nhất **27,10 FPS**. Khi bỏ QR khỏi cảnh, lượt 25 giây đạt **25,20 FPS**, thấp nhất **24,80 FPS**. Cổng 30 phút qua driver thật vẫn mở. Số đo ở `artifacts/acceptance/session-2.0.5-*.json`.
- **Bản Windows.** Gói nội bộ có ZXing-C++ 3.1.1 cùng tệp giấy phép, kiểm tra được **301 mã SHA-256** và bốn mô-đun QR/cấu hình so với mã nguồn. Hai lượt demo từ `.exe` đã đạt. Kiểm tra camera ảo trên máy build trả mã 2 vì chưa có driver tương thích.

## 2.0.4 — Ổn định Che ngay, lưu mẫu và cổng chất lượng

- **Luồng phát.** Tiến trình camera ảo kiểm tra cả thời hạn và phiên áp dụng sau chuyển màu. Test tái hiện đổi quy tắc, bấm Che ngay và mất nguồn giữa lúc đã chọn khung và lúc gửi. Các khung chưa qua kiểm tra cuối đều bị loại và bộ phát gửi màn che.
- **Lưu mẫu.** Mẫu xác minh và metadata được mã hóa trong một tệp và thay thế nguyên tử. Test giả lập lỗi thay tệp xác nhận mẫu cũ vẫn được dùng khi mở lại. Đường nạp vẫn đọc định dạng cũ.
- **Cổng chất lượng.** Cả OpenCV mặc định và ZXing thử nghiệm đều đạt ngưỡng che ngoài nhãn và che đủ 224 vùng thẻ. Cổng vẫn trượt vì QR. OpenCV còn 34/166 mã đọc lại được, ZXing còn 32/256 vùng chưa đạt độ che 98%. Báo cáo nằm ở `artifacts/acceptance/privacy-2.0.4-*.json`.
- **Gói Windows.** Bản onedir nội bộ build từ snapshot mã nguồn cục bộ, qua hai lượt demo, đối chiếu **294 mã SHA-256** và sáu mô-đun với mã nguồn. Kiểm tra camera ảo trả mã 2 do host thiếu driver hỗ trợ. Giữ 2.0.3 để đối chiếu. Vẫn cần chốt mã nguồn trong Git và nghiệm thu gói trên đầu nhận thật trước khi phân phối.

## Cập nhật mã nguồn sau 2.0.3 — Thẻ thanh toán và QR nhỏ

- **Thẻ thanh toán.** Thêm nhánh OpenCV phát hiện vùng màu có dạng chữ nhật xoay và chi tiết in bên trong. Trên cùng 16 clip, số vùng thẻ dưới ngưỡng che 98% giảm từ **224/224** xuống **0/224**. Cả hai lần đo sau thay đổi có **0/32 khung âm tính bị che nhầm**, và số vùng che thiếu của giấy tờ, hóa đơn và tài liệu giữ nguyên.
- **QR.** Ứng viên ZXing với ảnh đầu vào lớn hơn giảm số vùng dưới 98% từ **76/256** xuống **32/256**, tập trung ở cảnh nhòe do chuyển động. Đầu ra ứng viên vẫn có **0/166 mã đọc lại được**. Ứng dụng dùng OpenCV mặc định, với **34/166 mã còn đọc được** trên tập này. Cả hai cấu hình vẫn trượt cổng phát hành vì QR.
- **Chi phí xử lý.** Trong ba lượt 720p giả lập 20 giây, hai lượt dùng detector cũ đạt **27,70** và **27,50 FPS** ở đầu nhận. Lượt dùng detector mới đạt **26,70 FPS**, thấp nhất **25,90** ở cửa sổ trượt 10 giây. p50 chặng QR và giấy tờ tăng từ khoảng **13,8 ms** lên **15,26 ms**. Cần xác nhận lại qua driver thật trên máy đích.
- **Dữ liệu và kiểm thử.** `datasets/privacy-release-fixture/manifest.json` mô tả 16 clip giả lập và nhãn theo từng khung. Lần so sánh dùng cùng hash dữ liệu và bộ phụ thuộc. Báo cáo mới lưu ở `artifacts/acceptance/privacy-cards-area-*.json`. Mã nguồn đã qua **134 bài kiểm thử**. Gói onedir 2.0.3 lịch sử vẫn là artifact của bản trước các thay đổi này.

## 2.0.3 — Nhịp camera ảo và chất lượng che

- **Hiệu năng 720p.** Hai lượt 70 giây, cùng model, OpenCV và đầu nhận giả lập. Nhịp phát cũ đạt **25,73 FPS**, thấp nhất **24,90** ở cửa sổ trượt 10 giây. Nhịp mới đạt **27,39 FPS**, thấp nhất **25,60**. Pipeline chuẩn bị lần lượt 2.025 và 2.014 khung. Một lượt lặp 45 giây với nhịp mới đạt **27,71 FPS**, thấp nhất **27,30**. Trong bộ đo ngắn thử ZXing với 1, 2, 4 và 6 luồng ONNX, chặng QR nhanh hơn nhưng đầu nhận vẫn hụt mục tiêu ở cả bốn lượt. Giữ hai luồng ONNX trong cấu hình desktop. Báo cáo gốc ở `artifacts/acceptance/session-2.0.3-*.json`.
- **Phiên 120 giây.** Cấu hình YuNet với đầu nhận giả lập đạt **27,64 khung mới/giây**, thấp nhất **26,90** ở cửa sổ trượt 10 giây, p95 từ nguồn đến đầu nhận **60,30 ms**. Đầu nhận giả lập nhận Che ngay ở p95 **0,09 ms** qua 10 lượt. Cổng 30 phút với driver và ứng dụng nhận thật vẫn mở. Số đo gốc ở `artifacts/acceptance/session-2.0.3-720p-120s.json`.
- **QR trên 16 clip giả lập.** 256 khung có hai clip trộn mã rõ với mã nhỏ hoặc mờ. Trong **166 mã đọc được ở đầu vào**, OpenCV còn **34** mã đọc được sau khi che. Ứng viên ZXing còn **0**, nhưng **16/64 vùng QR** ở hai clip trộn mã vẫn dưới ngưỡng che kín 98%. Cả hai phiên có 0 lỗi pipeline và 0/32 khung âm tính bị che nhầm. Số liệu chưa đủ để đổi mặc định hoặc quyết định fine-tune. Báo cáo ở `artifacts/acceptance/privacy-video-2.0.3-*.json`.
- **Gói Windows.** Gói 2.0.3 chỉ chứa YOLOv8n và YuNet. Hai lượt demo từ `.exe` đều đạt. Gói vẫn che mặt và cho xóa mẫu cũ. Các lựa chọn đăng ký hoặc xác minh theo người dùng chỉ có trong cấu hình dùng MobileFaceNet. Đã đối chiếu **294 mã SHA-256** và nội dung biên dịch của năm mô-đun cập nhật.
- **Đầu nhận và bộ cài.** DirectShow trả mã 2 do cả hai driver camera ảo đều chưa đăng ký. Môi trường thực thi chặn lệnh chuẩn bị compiler Inno Setup portable. Bộ cài ký số, kiểm thử trên Windows sạch và xác nhận quyền phân phối YOLOv8n còn mở.

## 2.0.2 — Hạn dùng khung hình

- Preview chỉ giữ một khung chờ. Khi khung hiển thị hết hạn hoặc chính sách che thay đổi, giao diện chuyển sang màn che.
- Tiến trình camera ảo kiểm tra thời hạn sau bước chuyển màu và đổi kích thước, ngay trước khi gửi vào driver. Nếu khung đã hết hạn, bộ phát gửi màn che. Khi lời gọi native đã bắt đầu, driver hoặc ứng dụng nhận có thể giữ lại khung cuối. Mốc nghiệm thu P1 đo hiện tượng đó ở đầu nhận.
- Bộ phụ thuộc đã khóa chạy đạt **123 bài kiểm thử**. Gói Windows qua ba lượt `--verify-demo`, gồm một lượt với Qt `minimal`, và đối chiếu đủ **295 mã SHA-256**. Phép thử `--check-camera-output` trả mã 2 trên máy build vì chưa có driver camera ảo tương thích.
- Phiên giả lập 720p trong 12 giây với đầu nhận cùng tiến trình đạt **9,50 khung mới/giây**. p95 từ nguồn đến đầu nhận là **201,12 ms**, p95 của ba lần bấm che là **0,48 ms** và khi giữ nguồn, màn che đến sau **211,11 ms**. Phiên này kiểm tra luồng che, đặt ngưỡng FPS bằng 0 và để mở cổng hiệu năng P1. Báo cáo JSON nằm ở `artifacts/acceptance/session-2.0.2.json`.

## Quyết định về model

**Suy luận trên máy.** Bản Windows xuất cùng trọng số YOLOv8n sang ONNX và chạy bằng ONNX Runtime CPU, kết hợp YuNet và OpenCV. MobileFaceNet trích xuất vector trên máy khi người dùng bật chế độ xác minh với mẫu đã đăng ký.

**Fine-tune cho bài toán chung.** Khi cần nhận diện tốt hơn thẻ thanh toán, giấy tờ và màn hình điện thoại, huấn luyện một detector trên dữ liệu đã gắn nhãn. Giữ dữ liệu test theo cảnh và thiết bị. So kết quả với baseline rồi mới thay bundle. Công cụ dự án tạo manifest cho candidate và kiểm tra các nhóm dữ liệu, nhãn và nội dung ảnh trùng. [Quy trình huấn luyện](08_Model_Training.md)

**Cá nhân hóa cho người dùng.** Lưu lớp được chọn, quy tắc che mặt và vùng cố định theo nguồn. Tùy chọn đăng ký một người dùng thực hiện bằng mẫu embedding và đồng ý rõ ràng. Huấn luyện lại detector theo người dùng cần dữ liệu, chi phí và bài đánh giá riêng, trong khi các tùy chọn trên giải quyết cách họ dùng app hằng ngày.

## Phần đã triển khai

| Hạng mục | Bản 2.0 |
|---|---|
| Giao diện | Màn hình Camera với preview, camera ảo, Che ngay, Quy tắc và Chẩn đoán. Vùng che lưu riêng cho từng nguồn, nhập được bằng bàn phím hoặc vẽ trên preview. |
| Luồng xử lý | Áp kết quả suy luận trên cùng khung đã đọc. Có kiểm tra phiên quy tắc và tuổi khung trước khi gửi. Gửi màn hình che khi pause, mất nguồn, quá hạn hoặc khi xử lý gặp lỗi. |
| Camera ảo | Phân biệt đang mở, đang gửi, đang gửi màn hình che, đang dừng và lỗi. Khi dừng, thử gửi màn hình che trước khi đóng thiết bị. |
| Cách che | Mặc định che mọi khuôn mặt được phát hiện. Các vùng nhạy cảm như QR, giấy tờ và vùng cố định được phủ kín. Chế độ xác minh người đã đăng ký là tùy chọn. |
| Dữ liệu | Mẫu mới trên Windows dùng DPAPI theo tài khoản. Gói phát triển chỉ chứa model asset và YAML mặc định từ danh sách của script. |
| Công cụ model | Benchmark dữ liệu tổng hợp ở đầu ra pipeline, kiểm tra dữ liệu theo nhóm, fine-tune và tạo manifest candidate. |

## Kết quả khi dựng bản 2.0

- **105 bài kiểm thử đạt**. Có kiểm tra mất camera, đổi quy tắc khi xử lý, khung quá hạn, camera ảo giả lập và đối chiếu manifest ONNX với checkpoint.
- **Kiểm tra giao diện Windows** với cảnh tổng hợp. Xác minh mặt nạ vùng cố định, Che ngay, tiếp tục và đóng worker. Kiểm tra bố cục ở 1180×760 và 800×550 điểm logic.
- **Đóng gói Windows.** Đã chạy `--verify-demo` thành công 5 lần liên tiếp trên `PrivacyShieldCamera.exe` và thêm một lần với Qt `minimal`. Các lần kiểm tra qua xử lý, che, tiếp tục và thoát với mã 0. Đối chiếu 22 mô-đun với mã nguồn và ba model ONNX với bundle nguồn.
- **Benchmark pipeline 720p trên CPU i5-12450HX.** Chạy 15 khung làm nóng, sau đó đo 90 khung của cảnh tổng hợp. ONNX Runtime đạt p50 **23,91 ms**, p95 **26,19 ms** và thông lượng pipeline **41,25 FPS**, với 0 lỗi. Mốc p95 trước thay đổi là **148,00 ms**. Cả bốn vùng giấy tờ định danh, thẻ, hóa đơn và QR đều đạt ngưỡng phủ kín 98% trên 90/90 khung mỗi vùng. Bộ đo có thể tính mặt nạ chồng lấp và chưa đo độ chính xác phân loại.
- **Nguồn mô phỏng theo nhịp.** Benchmark với nguồn 30 FPS đạt **29,64 FPS** theo đồng hồ và p95 pipeline **26,65 ms**. Lần chạy 300 khung đạt **29,25 FPS**, p95 **28,89 ms** và 0 lỗi. Phiên `CameraSession` với bộ nhận trong tiến trình đạt **29,67 FPS** trên 90 khoảng cách giữa khung và chuyển qua phát, che, dừng. Kết quả còn phụ thuộc tải hệ thống và cần đo thời gian tới ứng dụng nhận trên phần cứng thật.
- **Đối chiếu bản xuất.** Trên hai ảnh mẫu đi kèm Ultralytics, YOLOv8n `.pt` và `.onnx` cho cùng số lượng và lớp của sáu phát hiện. IoU nhỏ nhất là 0,989 và chênh lệch confidence dưới 0,002. Kết quả chỉ phản ánh hai ảnh đã kiểm tra.
- **Camera ảo.** Lệnh chẩn đoán native đã xác nhận máy kiểm thử chưa đăng ký thiết bị OBS Virtual Camera hoặc Unity Capture. Ma trận đầu nhận OBS, Zoom và Teams cần một máy có driver và webcam. [Hướng dẫn kiểm tra thiết bị](09_Virtual_Camera.md)
- **Kiểm tra công cụ fine-tune.** Một lần chạy CPU với 20 ảnh giả lập, chia 12 train, 4 validation và 4 test, đã tạo checkpoint và manifest candidate. Lần chạy một epoch xác nhận quy trình train chạy được. Bộ dữ liệu nhỏ dành cho kiểm thử công cụ, chưa dùng để chọn model phát hành.

## Điều kiện trước khi phát hành

1. Đo đầu nhận thực tế trong Zoom, Teams và OBS, bao gồm đổi nguồn, backend bận, rút webcam và độ trễ của nút Che ngay. Ghi nhận nếu driver giữ lại khung cuối trong lúc native I/O bị kẹt.
2. Đo 720p đến ứng dụng nhận trên thiết bị đích theo mục tiêu 24 FPS. Ghi nhận p95, tốc độ khung nhận và độ ổn định trong phiên dài.
3. Chuẩn bị tập webcam có thông tin nguồn và điều kiện sử dụng, rồi đánh giá thẻ, QR, tài liệu và mặt ở góc khó. Báo theo từng lớp và đo che thiếu, che nhầm, thời lượng lộ và độ trễ.
4. Xác minh quyền phân phối model, thư viện và trọng số, rồi nghiệm thu installer và ma trận thiết bị trên máy Windows sạch.

## Review độ sẵn sàng phát hành

**Bản hiện tại phù hợp để demo và thử nghiệm nội bộ với dữ liệu giả lập.** Lần sửa sau review có 113 bài pytest đạt. Kiểm tra hồi quy xác nhận màn che được gửi dù nguồn đọc khung bị kẹt, giao diện cập nhật được yêu cầu che khi lệnh gửi đang chờ, và tiến trình driver bị kết thúc nếu phản hồi quá hạn. Cảnh có hai QR bật quy tắc mặc định đã được dùng để tái hiện lỗi. Test hồi quy xác nhận cả hai mã mất khả năng giải mã sau khi che. Kiểm tra giao diện 800×550 trên Windows xác nhận tab Chẩn đoán cuộn được.

Benchmark có nhịp 720p sau khi thêm phát hiện nhiều QR đạt **27,87 FPS**, p95 pipeline **32,42 ms** và 0 lỗi trong 300 khung. Phép chạy phiên hoàn chỉnh 45 giây với đầu nhận giả lập chỉ đạt **8,29 khung mới/giây**, p95 pipeline **127,02 ms**. Lần đo 90 khung tiếp theo bỏ qua bộ phát vẫn chỉ đạt **12,82 FPS**. Các lần đo này xác nhận tốc độ còn dao động trên máy build, chưa xác định được nguyên nhân của toàn bộ mức giảm. Mục tiêu 24 FPS ổn định cần nghiệm thu trên máy đích và ở ứng dụng nhận.

Trong phiên giả lập 45 giây, bộ nhận ghi nhận được yêu cầu che và màn che do khung hết hạn trong lúc nguồn bị giữ. Thời gian từ lúc bắt đầu giữ nguồn đến màn che tự động khoảng **327 ms**. Đây là thời gian đến đầu nhận trong tiến trình thử nghiệm. App còn cần đo thời gian đến Zoom, Teams hoặc OBS qua driver thật.

Bản Windows mới qua ba lần demo với plugin Windows, thêm một lần với Qt `minimal` và đã đối chiếu 25 mô-đun với mã nguồn. Kiểm tra tiến trình camera ảo trên bản đóng gói trả mã 2 do máy thiếu thiết bị OBS Virtual Camera và Unity Capture. [Kiểm tra camera ảo](09_Virtual_Camera.md)

| Ưu tiên | Mục còn thiếu | Bằng chứng cần có |
|---|---|---|
| Trước pilot có dữ liệu nhạy cảm | Tương thích đầu ra và phản ứng sự cố | Ma trận webcam/driver/Zoom/Teams/OBS. Đo thời gian đến khung che phía nhận khi bấm Che ngay, mất hoặc đổi nguồn, ứng dụng giữ driver và sleep/resume. |
| Trước pilot có dữ liệu nhạy cảm | Độ bao phủ của model và các quy tắc che | Một tập video độc lập có nguồn và quyền sử dụng rõ. Báo tỷ lệ che thiếu, che nhầm và số khung lộ liên tiếp theo nhóm mặt, QR, thẻ và giấy tờ. Dùng kết quả để quyết định fine-tune detector dùng chung. |
| Trước phân phối | Bản phát hành tái lập và cài đặt được | Build từ bộ phụ thuộc đã khóa, kiểm tra trên Windows sạch, chữ ký file phát hành, installer có cài/gỡ và rollback, checksum và danh mục thư viện, trọng số cùng giấy phép. Gói onedir đang dùng có mã thoát kiểm thử và chưa ký. |
| Trước vận hành dài hạn | Hiệu năng và khả năng hỗ trợ người dùng | Phiên test dài trên máy đích, mẫu CPU/RAM và FPS phía nhận, chạy ở các mức DPI khác nhau, hướng dẫn thiết lập camera ảo và chẩn đoán chỉ chứa metadata. |

## Kết quả nghiệm thu đến 2.0.1

- **Đầu nhận.** Bài đo có ID khung và màn che riêng để kiểm tra từ nguồn đến DirectShow hoặc đầu nhận giả lập. Phép đo nền ở 720p với đầu nhận giả lập đạt **8,35 khung mới/giây**, thấp nhất **6,7 FPS** trong cửa sổ 10 giây. p95 từ nguồn đến đầu nhận là **205,66 ms**. p95 lệnh che ở đầu nhận giả lập là **0,17 ms** qua 5 lần thử. Probe DirectShow trả mã 2 vì máy thiếu thiết bị OBS Virtual Camera và Unity Capture. [Quy trình và ma trận đầu nhận](17_Testing_Strategy.md)
- **Hiệu năng.** Trong lần so A/B/A với mỗi lượt 12 giây, ứng viên QR dùng ZXing-C++ và OpenCV fallback đạt **11,33 khung mới/giây**, so với **7,25** và **7,50** FPS của hai lượt OpenCV. Trên venv khóa phiên bản, lượt 12 giây đạt **13,17 FPS** với ứng viên và **9,25 FPS** với baseline. p95 chặng QR và giấy tờ trên venv đó giảm từ **68,17 ms** xuống **11,25 ms**. Thử nghiệm chạy ba chặng nhận diện song song cho số đo thấp hơn trong lúc máy có tải nền, nên giữ xử lý tuần tự. Ngưỡng 24 FPS của phiên 30 phút vẫn mở.
- **Độ che.** Tập kiểm tra có **14 clip, 224 khung**, gồm 32 khung âm tính. Trên venv khóa phiên bản, cùng 121 mã QR đọc được ở đầu vào, baseline để **15 mã** còn đọc được và ứng viên để **0**. Yêu cầu che kín 98% hộp vẫn chưa đạt trên **60/192 vùng QR** với ứng viên. Baseline còn che thiếu giấy tờ, thẻ và hóa đơn ở nhiều điều kiện. Ứng viên chỉ dùng trong công cụ đánh giá. Cần thêm video webcam được cấp quyền và dữ liệu khuôn mặt trước khi chọn model hoặc fine-tune. [Hướng dẫn đánh giá video](08_Model_Training.md)
- **Đóng gói.** Đã cài bộ phụ thuộc có SHA-256 cho Windows x64/Python 3.12 vào venv mới, xuất lại ONNX từ checkpoint trong cây build riêng và tạo bản onedir ứng viên 2.0.1. **117 bài test** đạt trên venv mới. Bản onedir qua hai lần demo, kiểm tra tiến trình đầu ra và đối chiếu **295 checksum**, trong đó có ba tài sản ONNX. Đã thêm cấu hình Inno Setup. Môi trường chặn bước thiết lập compiler, chưa có chứng chỉ ký số và chưa có nghiệm thu cài/gỡ trên Windows sạch. Tệp MobileFaceNet đã đối chiếu đúng gói InsightFace v0.7 và cần chốt quyền phân phối. [Hồ sơ phát hành Windows](18_Release_Packaging.md)

## Hồ sơ bàn giao

Mỗi bản ứng viên lưu phiên bản và phạm vi, thay đổi liên quan, lệnh và kết quả kiểm thử, mã băm gói, bằng chứng đầu nhận và các hạn chế còn mở. Trước phát hành, rà cả ba đường lỗi camera, suy luận và đầu ra để xác nhận hình thô được giữ ngoài file, log và camera ảo. Xác nhận riêng vòng đời đồng ý đăng ký, lưu và xóa mẫu mặt. Quy trình Windows sạch và dữ liệu thực nằm trong bảng nghiệm thu trên.

[Cách chạy bản 2.0](../README.md) · [Khảo sát sản phẩm](21_V2_Research_and_Product_Direction.md) · [Đóng gói Windows](18_Release_Packaging.md)
