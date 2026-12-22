# Changelog

## 2026-12-22 - Chốt phiên bản Release Candidate (RC Sign-off): tối ưu thông lượng GPU & gia cố kịch bản phòng báo cáo

- **Tối ưu thông lượng 720p trên GPU & triệt tiêu rung cache vùng mặt (`documents.py`, `scene.py`, `bootstrap.py`, `onnx_text_detector.py`):** Chuyển `OnnxTextDetector` (khung cố định `192x192` / `320x192` / `192x320`) chạy trực tiếp trên `CUDAExecutionProvider` có warmup khởi động (nhanh hơn ~2.5–3.4 lần); bổ sung tín hiệu chuyển động tinh `active_changed` (`max_delta > 6.0`) và trễ so sánh vùng thân `excluded_zones` (`> 16 px`) để giấy tờ đứng yên và rung nhẹ `±3 px` của khuôn mặt không kích hoạt quét xoay lặp lại mỗi khung (giảm độ trễ p95 từ `~763 ms` xuống `~108 ms`, loại bỏ nguy cơ vấp ngưỡng `800 ms` `FRAME TOO OLD`).
- **Siết cô lập màn hình điện thoại nền sáng & cửa sổ trình duyệt trên monitor/laptop (`object_detector.py`, `tuning.py`):** Hạ `unselected_phone_iou` về `0.44` và chỉ miễn trừ thẻ vật lý có độ tin cậy cao (`id_card`/`credit_card` `>= 0.74`, không áp cho `text_cluster` hay `document`), đạt `0/49` che nhầm trên tập ảnh điện thoại thật (cả Light Mode lẫn Dark Mode) và chặn hoàn toàn cửa sổ trình duyệt/tài liệu nền trắng trên monitor/laptop nhưng vẫn che kín thẻ thật cầm trước màn hình hoặc nhét sau ốp lưng.
- **Gia cố kịch bản phòng bảo vệ khóa luận / thuyết trình (`onnx_face_liveness.py`, `face_recognizer.py`, `semantic.py`, `default.yaml`):** Hạ ngưỡng bác bỏ chữ phía trên đầu `_POSTER_TEXT_VETO_PROB` từ `0.34` về `0.10` để người thật ngồi dưới tiêu đề slide máy chiếu/bảng trắng/banner không bao giờ bị lọc nhầm thành poster; siết ngưỡng sinh trắc `face_recognition.threshold` mặc định từ `1.15` xuống `1.04` và ưu tiên vector căn chỉnh 5 điểm `emb_aligned` (đưa tỷ lệ nhận nhầm người lạ đứng cạnh chủ sở hữu từ `11.9%` về `0.0%`); đồng thời hỗ trợ che giấy nhớ Post-it màu vàng sáng đều màu có ghi mật khẩu/thông tin nhạy cảm.

## 2026-12-22 - Rà soát QA diện rộng, vá hổng che chắn và gia cố gói thực thi GPU

- **Bảo vệ thẻ thật đặt trên/sau ốp lưng điện thoại trong suốt khi tắt quy tắc `Điện thoại` (`object_detector.py`, `tuning.py`):** Bổ sung tỷ lệ diện tích tối thiểu (`unselected_phone_min_area_ratio = 0.52`, `unselected_phone_iou = 0.47`) và cố định ngưỡng `phone_conf`/`screen_conf` độc lập với thanh trượt độ nhạy để không che nhầm 150 biến thể màn hình điện thoại nhưng vẫn che kín CCCD/thẻ ngân hàng nhét sau ốp lưng hoặc cầm chìa qua mép điện thoại, cũng như giấy tờ thật giơ trước màn hình laptop/monitor.
- **Loại trừ lịch treo tường vuông nền sáng & giữ mặt nạ thẻ chứa mã QR nội bộ (`semantic.py`, `documents.py`):** Chặn các bảng lưới gần vuông (`0.85..1.18`, `>= 3` dòng ngang trải dài) bị nhận nhầm thành thẻ thanh toán (kiểm chứng `0/316` thẻ thật bị loại nhầm) và đưa vùng bị bác bỏ vào `semantic_boxes` để không xoay phục hồi nhầm; đồng thời ngăn hộp `qr_code` in góc trên CCCD/hóa đơn VietQR triệt tiêu mặt nạ của toàn bộ thẻ/tờ giấy bao quanh.
- **Theo dõi tích lũy đa kênh màu & bám sát giấy tờ nghiêng đang di chuyển (`scene.py`, `documents.py`, `onnx_text_detector.py`, `pipeline.py`):** `SceneChangeMonitor` đối chiếu cả 3 kênh BGR với ảnh mốc riêng của từng stage để bắt chuyển động trượt chậm và vật thể đỏ/xanh; `DocumentRecoveryStage` cập nhật liên tục khi đang có vùng khôi phục hoạt động và tự hủy cache khi đổi `detector.confidence`/`iou`; `OnnxTextDetector` giữ tỷ lệ khung dọc (`720x1280`) và xét toàn bộ ứng viên góc nghiêng Scharr.
- **Nhận diện thẻ đeo dọc, khử nháy đen mặt chủ sở hữu & chuẩn hóa đăng ký khi bật lật ngang (`semantic.py`, `face_policy.py`, `pipeline.py`, `session.py`, `masking.py`):** Chấp nhận thẻ nhân viên dọc có ảnh chân dung nửa trên và khối chữ nửa dưới cũng như thẻ chuyển động mờ; xóa ngay vết giữ `hold_frames` trên mặt chủ sở hữu ngay khi khung kế tiếp xác thực lại thành công; sửa đảo góc quay đầu trái/phải và lật kép ảnh hướng dẫn khi bật `Sửa ảnh bị lật trái–phải`; xóa trước vùng `solid_mask` để mosaic/blur chồng lấn không làm loang điểm ảnh nhạy cảm ra ngoài.
- **Gia cố bản đóng gói GPU `.exe`, tiến trình camera ảo & lưu cấu hình (`config.py`, `bootstrap.py`, `output_process.py`, `output_publisher.py`, `main_window.py`, `camera_source.py`, `theme.py`, `build_exe.py`):** Bản `.exe` đóng gói luôn ưu tiên `configs/default.yaml` đi kèm trong `_MEIPASS` thay vì thư mục làm việc hiện tại; tự động chuyển sang `CPUExecutionProvider` nếu driver máy đích không khởi tạo được CUDA 13; cho phép hủy tức thì `output.open()` đang chờ khi tắt/đổi camera và chặn lỗi `BrokenPipeError` ở tiến trình con; lưu `QSettings` ngay ở lượt `closeEvent` đầu tiên và `aboutToQuit`; tự động lùi về webcam vật lý khi webcam USB cũ đã rút hoặc thiết bị lưu cũ là camera ảo; ưu tiên chuẩn UVC NTSC `29.97 FPS`, bọc ngoặc kép `url("...")` trong QSS, ghi log xoay vòng tại `%LOCALAPPDATA%` và loại bỏ 13 MB tệp header/static lib thừa khỏi gói GPU.

## 2026-12-22 - Khắc phục che nhầm màn hình điện thoại & cô lập chéo toàn bộ quy tắc

- **Loại trừ chéo điện thoại nền sáng/tối & màn hình máy tính nền (`object_detector.py`, `tuning.py`):** Khi bỏ tích `Điện thoại`, detector đối chiếu lười với `phone_model` ở ngưỡng `0.25` (bao phủ cả giao diện Light Mode lẫn Dark Mode) và các lớp màn hình điện tử `tv`/`laptop` (`>= 0.45`) để hủy các ứng viên thẻ/giấy tờ trùng vùng, đồng thời vẫn che chuẩn `qr_code` hiển thị trên màn hình và thẻ thật cầm cạnh thiết bị.
- **Khử hộp á quân chồng lấn giữa các lớp (`suppress_dominated_by_unselected` trong `semantic.py`, `documents.py`):** Khi một đối tượng đã được xác định rõ thuộc một lớp đang tắt (`confidence >= 0.72`, hơn lớp á quân `>= 0.15` tại `IoU >= 0.55`), hộp bóng mờ của lớp á quân trên cùng vật thể bị triệt tiêu để không che nhầm sang quy tắc khác đang bật; đồng thời giữ nguyên cơ chế fail-safe `CLOSEUP_PRIORITY` cho vật in dí sát tràn khung hoặc bị ngón tay che góc.
- **Mở rộng lọc bảng tối nhiều dòng sang màn hình ngang & nền OLED đen (`SemanticVerifier`):** Mở dải tỷ lệ `menu_board` thành `0.40..2.40` (chặn cả màn hình chat dọc lẫn màn hình máy tính widescreen 16:9/16:10 nền tối `>= 5` dòng) và thêm `document_min_value = 45.0` loại nền OLED đen khỏi lớp giấy in/hóa đơn.

## 2026-12-20 - Hoàn thiện kiến trúc (branch `refactor/architecture-hardening`)

- **Runtime chỉ dùng ONNX.** Ứng dụng không còn import Ultralytics/PyTorch; bản ONNX lệch checkpoint sẽ báo lỗi thay vì âm thầm nạp `.pt`. Phụ thuộc train tách sang `requirements-training.txt`. `THIRD_PARTY_NOTICES.txt` ghi rõ trọng số YOLOv8 thuộc AGPL-3.0 và chặn phân phối ngoài kiểm thử nội bộ cho tới khi có quyết định giấy phép.
- **Detector tách thành stage** (`inference/detection/`): `SceneChangeMonitor`, `SemanticVerifier`, `QRStage`, `DocumentRecoveryStage`. Ngưỡng chuyển vào `DetectorTuning` có kiểm tra kiểu, ghi đè được qua `model.tuning`. Output giữ nguyên, xác nhận bằng golden fixture 48 kịch bản / 913 detection.
- **Contract có kiểu** (`contracts.py`) cho `Detection`, `FrameMetrics`, `ObjectDetector`, `FaceDetector`. Pipeline truyền `excluded_zones` qua tham số thay vì sửa thuộc tính riêng của detector.
- **Desktop**: `MainWindow` giữ vai trò controller; widget chuyển sang `panels.py`, logic hiển thị sang `presenter.py` (không phụ thuộc Qt, có unit test), hộp thoại tọa độ sang `zone_dialog.py`.
- **CI**: mypy toàn package runtime (0 lỗi, trước đó 37), privacy quality gate chạy trên mọi push/PR thay vì chỉ khi gắn tag. Sửa công cụ đánh giá bọc `Detector.detect` không nhận tham số mới – lỗi khiến cổng trượt toàn bộ khung và nay được test `slow` canh giữ.
- **Thay đổi hành vi có chủ đích**: `QRStage` báo lỗi với backend QR không hợp lệ thay vì âm thầm bỏ qua QR; `detect(excluded_zones=None)` không còn đọc thuộc tính ẩn `_active_excluded_zones`; `model.tuning` được kiểm tra ngay trong `ConfigLoader` (giá trị âm, NaN, `refresh_interval`/`*_side` < 1, tỷ lệ/độ tin cậy > 1 bị từ chối khi khởi động thay vì gây màn che liên tục khi chạy).
- **Golden fixture** ghi cả output thô của detector (giữ `source`: model/heuristic/text_cluster) lẫn mặt nạ cuối, thêm cảnh tờ văn bản cận cảnh. Reviewer độc lập đã chạy detector trước refactor trên fixture cũ: khớp tuyệt đối.

### Còn mở sau đợt đóng băng

- Quyết định giấy phép trọng số YOLOv8 (AGPL-3.0) trước khi phân phối ngoài nội bộ.
- Đo lại hiệu năng CPU trên máy sạch: phép đo ngày 20/12 chỉ đạt ~2,8 FPS ở 720p cho cả bản trước lẫn sau refactor, thấp xa số đo 03/12 (~27 FPS); cần xác định do môi trường hay hồi quy cũ.
- Golden fixture chưa có cảnh có khuôn mặt (nhánh `excluded_zones`/vùng thân) và nhánh QR OpenCV.
- Bộ webcam độc lập, exposure rate, camera ảo không cần OBS.

## 2026-11-25 - Bản thử nghiệm nội bộ 2.0.11

- Nhận diện giấy tờ theo cạnh của hình chữ nhật xoay và chi tiết in bên trong. Với hóa đơn nhỏ, lấy mẫu từ khung gốc để giữ nét chữ. Quy tắc giấy tờ có hướng dẫn dùng vùng che cố định khi góc quay hoặc ánh sáng bất lợi.
- Phép đo video chấm cả vùng chứa chữ mẫu. Phép đo phiên camera kiểm tra khung cũ và khung mất dấu sau khi nhận màn che tới khi thấy khung mới sau lệnh tiếp tục. [Kết quả nghiệm thu](22_V2_Implementation_and_Acceptance.md)

## 2026-11-20 — Bản dùng cho testing nội bộ 2.0.10

- Bộ phát hiện QR mặc định dùng ZXing và khôi phục mã nhòe. OpenCV chỉ chạy khi được chọn làm bộ phát hiện QR, nhằm tránh áp thêm mặt nạ dựa riêng trên hình học.

## 2026-11-20 — Bản dùng cho testing nội bộ 2.0.9

- Lọc vùng giấy tờ trùng rõ với khuôn mặt đã phát hiện, kể cả khi chọn **Tắt che khuôn mặt**. Gỡ vùng nhận nhầm khỏi bộ giữ mặt nạ giữa các khung.
- Hiển thị loại vùng đang che trong **Chẩn đoán**.

## 2026-11-20 — Bản dùng cho testing nội bộ 2.0.8

- Tự áp hiệu chỉnh cho webcam tích hợp Sonix đã xác nhận bị lật chữ, kể cả khi chưa có thiết lập người dùng.

## 2026-11-20 — Bản dùng cho testing nội bộ 2.0.7

- Thêm hiệu chỉnh trái–phải lưu theo webcam cho trường hợp chữ trong ảnh gốc bị lật. Áp hiệu chỉnh trước khi nhận diện và che ở cả ảnh xem trước và camera ảo.

## 2026-11-20 — Bản dùng cho testing nội bộ 2.0.6

- Chuẩn hóa góc xoay của webcam trước khi che. Hình xem trước và camera ảo giữ chiều chữ như người đối diện nhìn thấy.
- Giữ tỷ lệ ảnh ở camera ảo và chuyển vùng che cố định theo hướng của khung hình.

## 2026-11-20 — Bản dùng cho testing nội bộ 2.0.5

- Dùng ZXing-C++ trong app và khôi phục vùng QR nhòe theo trục trước khi định vị lại. Giữ lựa chọn OpenCV để đối chiếu.
- Vượt cổng chất lượng QR và thẻ thanh toán trên 16 clip giả lập. Đóng gói dependency và giấy phép cùng bản Windows.

## 2026-11-20 — Bản ứng viên nội bộ 2.0.4

- Kiểm tra phiên áp dụng của khung tại tiến trình camera ảo ngay trước lời gọi driver.
- Lưu mẫu xác minh và metadata cùng nhau trong tệp mã hóa được thay thế nguyên tử.
- Thêm ngưỡng diện tích che ngoài nhãn và build gói nội bộ từ mã nguồn đã kiểm tra.

## 2026-11-20 — Thu gọn repo theo phạm vi ứng dụng Windows

- Bỏ trợ lý phát triển, hạ tầng Docker và tài liệu, kiểm thử riêng của chúng.
- Dọn các gói Windows cũ, bộ clip giả lập cũ và cache. Giữ bản ứng viên hiện tại, bộ clip dùng để nghiệm thu và báo cáo đối chiếu.

## 2026-11-19 — Phát hiện thẻ nghiêng và lưu bộ clip nghiệm thu

- Bổ sung phát hiện thẻ màu dựa trên hình chữ nhật xoay và chi tiết bên trong. Dùng lọc trung bình theo diện tích khi thu nhỏ để giữ viền thẻ.
- Cho ứng viên QR thử nghiệm đọc ảnh có cạnh dài tới 960 pixel để giữ chi tiết ở mã nhỏ.
- Ghi rõ nơi lưu trọng số, bộ clip giả lập và cấu trúc tập dữ liệu huấn luyện.

## 2026-11-19 — Cổng chất lượng cho thẻ thanh toán và QR

- Thêm chính sách nghiệm thu có ngưỡng độ che, số mẫu tối thiểu và kiểm tra QR còn đọc được. Báo cáo ghi kết quả từng tiêu chí.
- CI chạy chính sách trước khi đóng gói cho tag phát hành hoặc lần chạy thủ công và giữ JSON khi trượt.

## 2026-11-19 — Nhịp camera ảo, kiểm thử QR và đóng gói YuNet

- Giữ nhịp gửi khi bộ phát thức dậy muộn. Nghiệm thu dùng cửa sổ FPS trượt và kiểm tra kích thước khung DirectShow đã giải mã.
- Đánh giá mặt nạ che kín trên ảnh đầu ra, bổ sung cảnh có hai mã QR khác kích thước và độ tương phản.
- Thêm chế độ đóng gói dùng YuNet để che mặt, với hai quy tắc tắt hoặc che mọi mặt và khả năng xóa mẫu cũ.

## 2026-11-19 — Hạn dùng khung hình và kế hoạch phát hành

- Giữ một khung preview chờ, dùng QImage BGR giữ dữ liệu riêng và che preview khi khung quá hạn hoặc khi đổi quy tắc.
- Kiểm tra hạn dùng trước khi gọi driver. Đồng bộ lại trạng thái khi dừng trước lúc mở đầu ra và khi nhận xác nhận màn che cũ.
- Cập nhật kế hoạch từ bản ứng viên đến thử nghiệm webcam và phát hành Windows.

## 2026-11-19 — Dọn cây dự án và cập nhật trạng thái

- Dọn gói build trung gian, môi trường kiểm thử tạm, cache và thư mục rỗng của bản cũ.
- Gom bằng chứng 2.0.1 vào `artifacts/acceptance/` và các phép đối chiếu cũ vào `artifacts/history/`.
- Gộp yêu cầu log vào chiến lược kiểm thử và tiêu chí bàn giao vào báo cáo nghiệm thu.

## 2026-11-19 — Công cụ nghiệm thu và bản ứng viên Windows

- Thêm bài đo phiên 720p bằng ID khung ở đầu nhận và thời gian che, có hỗ trợ DirectShow.
- Thêm bộ sinh video giả lập, báo cáo độ che theo lớp và ứng viên QR thử nghiệm.
- Khóa bộ phụ thuộc Windows x64/Python 3.12 có SHA-256, thêm inventory bản build và cấu hình installer.

## 2026-11-19 — Độ tin cậy camera và QR

- Tách luồng phát khỏi đọc camera và chạy pyvirtualcam trong tiến trình có thời hạn phản hồi. Gửi màn che khi người dùng yêu cầu hoặc khung quá hạn.
- Dùng Qt Multimedia để mở và lưu vùng che theo ID camera. Thêm thông báo đặt lại vùng từng gắn với số thứ tự.
- Che nhiều mã QR trong cùng một khung và sửa chồng chữ tại tab Chẩn đoán ở kích thước cửa sổ nhỏ.

## 2026-11-19 — ONNX Runtime và bản Windows

- Dùng YOLOv8n ONNX trực tiếp trên CPU. Liên kết bundle xuất với SHA-256 của checkpoint và kiểm tra class map khi nạp.
- Đóng gói Windows bằng PyInstaller với ONNX Runtime. Thêm smoke test cho vòng đời demo và thoát app.
- Thêm chọn backend camera ảo, báo tên thiết bị nhận và cung cấp lệnh kiểm tra DirectShow.

## 2026-11-19 — Tách kiến trúc desktop 2.0

- Dùng package `privacy_shield` với ranh giới giữa desktop, camera, privacy, inference và storage.
- Dùng một đường xử lý khung hiện tại cho desktop và benchmark. Bỏ bộ bỏ khung, cache nhận diện cũ và đường CLI webcam nguyên mẫu.
- Chuyển lưu hồ sơ vào DesktopPreferences và thu mẫu khuôn mặt vào phiên ghi danh của recognizer.
- Xóa bản sao PyDracula và ba tài liệu nguyên mẫu đã được thay thế. Cập nhật đường dẫn kiểm thử và sơ đồ kiến trúc.

## 2026-11-18 — Privacy Shield Camera 2.0 · bản phát triển

- Xây màn hình Camera, tab Quy tắc và Chẩn đoán. Bổ sung màn hình che và vùng cố định theo nguồn.
- Ghép xử lý với khung hiện tại, kiểm tra phiên quy tắc và báo trạng thái gửi từ backend camera ảo.
- Dùng model local có kiểm tra tài sản. Thêm benchmark tổng hợp và công cụ kiểm tra dữ liệu, fine-tune một detector candidate.
- Đăng ký mẫu mặt tùy chọn, lưu khi xác nhận và dùng DPAPI theo tài khoản trên Windows.
- Đóng gói Windows theo danh sách tài sản model/config rõ ràng.

## 2026-10-08 — Phase 0 started

- Established root README, Git ignore policy, test/lint configuration and 01–20 documentation structure.
- Declared desktop app as primary product and isolated AI agent from realtime path.
- Recorded current limitations: COCO-only detector, no custom training/evaluation, no implemented virtual camera, no existing tests/package acceptance.
- Phase 0 remains in progress until clean Python 3.12 install, environment smoke and baseline tests pass.

## 2026-10-08 — Phase 1/2 safety baseline

- Added config bounds/path validation, injectable/lazy runtime dependencies and explicit model capability reporting.
- Added bbox clipping, small-ROI-safe blur and reset contracts for scheduler/tracks.
- Changed protection-off behavior to a privacy screen; removed fake FPS and per-frame face pose debug output.
- Added owned `QImage` copies, bounded camera read failure, disconnect privacy screen and processed-only virtual-camera adapter.
- Corrected Ollama topology: host-managed Ollama is checked with its CLI instead of calling a nonexistent Compose container.
- Expanded agent sensitive-path policy to deny biometric templates, data, datasets, runs, logs and checkpoints.
- Baseline regression: 25 tests passed under an existing Python 3.12 CV environment. Project `.venv` full dependency install remains pending because registry downloads stalled; this is not yet clean-environment acceptance.
