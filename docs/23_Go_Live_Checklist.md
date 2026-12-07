# Nghiệm thu trước go-live

## Thứ tự triển khai

- [x] Cấu hình môi trường GPU huấn luyện riêng và kiểm tra cập nhật trọng số thật.
- [x] Mở rộng nguồn công khai cho train; kiểm tra nguồn, nhãn và hash trước khi ghép.
- [ ] Thu bộ webcam độc lập với các mẫu đã dùng để chỉnh bộ nhận diện.
- [ ] Gắn nhãn tất cả khung của từng lượt đưa thẻ, gồm phần thông tin nhìn thấy và khung bao vật.
- [ ] Huấn luyện ứng viên, giữ riêng tập nghiệm thu theo chiếc thẻ và buổi quay.
- [ ] Kiểm tra không có lượt lộ trên bộ webcam đã duyệt.
- [ ] Đạt 24 khung mới/giây trong mọi cửa sổ 10 giây của phiên 720p 30 phút.
- [ ] Kiểm tra camera ảo và đầu nhận thật, bao gồm Che ngay, mất nguồn, đổi nguồn.
- [ ] Đóng gói và nghiệm thu cài/gỡ trên Windows sạch.

## Kiểm tra tiền phát hành ngày 04/12/2026

- Launcher Windows dùng cùng file khóa Python 3.12 x64 với CI. Kiểm tra phụ thuộc đạt và 195 bài kiểm thử phần mềm đạt.
- Ứng viên cài thử dùng trọng số V1 đã hiệu chỉnh, chế độ Rộng, model điện thoại tham chiếu và YuNet qua ONNX Runtime. Qua bộ giả lập 256 khung ở mức Tiêu chuẩn và Rộng, p95 diện tích che ngoài nhãn lần lượt là 0,214% và 2,055%. Phát lại toàn bộ 2.607 khung của ba clip cũ trên cấu hình đóng gói, che kín 34/34 khung có nhãn. Ba clip được dùng để đối chiếu cục bộ. Các khung chưa gắn nhãn và các buổi quay khác vẫn cần bằng chứng độc lập.
- Bản huấn luyện bổ sung với ảnh thẻ cắt mép đạt 7/12 cảnh cận cảnh ở ngưỡng che 98%, so với 4/12 của V1. Một mẫu thẻ định danh cũ bị che thiếu. p95 che lan tăng lên 37,779% và vượt ngưỡng 5%. Giữ trọng số V1 cho bộ cài thử.
- YuNet ONNX cho cùng kết quả phát hiện trên 78 khung đối chiếu có mặt, với độ lệch tối đa dưới 0,001 pixel. Thời gian p95 của riêng YuNet từ 24,55 xuống 10,46 ms. Bài đo CUDA 720p 20 giây trên đầu nhận giả lập đạt 24,75 FPS trung bình, cửa sổ 10 giây thấp nhất 23,2 FPS, p95 Che ngay 0,18 ms qua 5 lượt. Đầu ra CPU của bộ cài còn dưới mục tiêu 24 FPS. Chưa có kết quả 30 phút với camera ảo thật.
- Giảm kích thước đầu vào của riêng model điện thoại từ 320 xuống 256 vẫn qua cổng giả lập 256 khung. Phát lại liên tục cho thấy che thiếu một mẫu điện thoại. Cấu hình này đạt 23,95 FPS trung bình và 23,1 FPS ở cửa sổ 10 giây thấp nhất trong 75 giây, nên giữ đầu vào 320 cho cấu hình cài thử.
- Phép thử CUDA với hai model YOLO chuyển sang FP16 qua cổng giả lập, với p95 che lan 2,033%. Phép đo 60 giây đạt 24,32 FPS trung bình và 22,8 FPS ở cửa sổ 10 giây thấp nhất. Kết quả giữ trong hồ sơ thử nghiệm.
- Bộ cài nội bộ 2.0.12 chưa ký ở `dist/v1-preflight-20261204/`, kèm `inventory.json` và `SHA256SUMS`. Cài theo người dùng, chạy demo từ ngoài thư mục dự án và gỡ đều thoát mã 0. Mã băm tệp chạy và bốn model ONNX khớp sau cài. Vòng 2.0.11 → 2.0.12 → 2.0.11 trên máy phát triển có shortcut đúng và demo thành công ở từng bước. Che khuôn mặt có sẵn, xác minh chủ nhân tắt. Camera ảo thoát mã 2 vì máy chưa có OBS Virtual Camera hoặc UnityCapture. Nghiệm thu trên Windows sạch vẫn còn mở. Báo cáo lưu trong `artifacts/preflight-20261204/`.

## Khắc phục che lan và kiểm định lại V1 ngày 03/12/2026

- Cấu hình thử nằm ở `runs/privacy-v1-repair-20261203/candidate-union-high.yaml`. Cấu hình dùng V1 cùng model tham chiếu cho điện thoại, yêu cầu điểm từ 0,50 với hộp thẻ thanh toán chiếm ít nhất nửa khung và đặt viền mức Rộng ở 20%. Bản huấn luyện lại với cảnh nền bổ sung giảm che lan nhưng làm giảm độ che trên clip webcam cũ.
- Phát lại 2.607 khung ở mức Rộng và che kín 34/34 mẫu có nhãn. Thẻ thanh toán 15/15, thẻ định danh 9/9 và điện thoại 10/10. Tập 59 ảnh test đạt 58/59. Bộ giả lập 256 khung qua cổng ở mức Tiêu chuẩn (p95 che lan 0,214%) và mức Rộng (2,055%). Bộ cảnh bổ sung che kín ít nhất 98% ở 4/12 ảnh thẻ chiếm gần hết khung, với 0/48 cảnh nền trống bị che nhầm.
- 193 test phần mềm đạt. Phép thử đầu ra giả lập trên CPU đo 10,84 FPS cho bản hiện tại và 8,76 FPS cho cấu hình thử. Phép thử CUDA đạt 8,80 FPS, Che ngay p95 0,23 ms qua 5 lượt và không phát hiện khung cũ sau lệnh che. Máy chưa có thiết bị camera ảo OBS hoặc UnityCapture. Nghiệm thu camera ảo 720p trong 30 phút còn mở.

## Ứng viên Privacy Shield V1 ngày 03/12/2026

- Huấn luyện 18 epoch với YOLOv8n, RTX 3050 6 GB, batch 4 và ảnh 416. Xuất ONNX ba lớp, chạy demo bằng bản khóa của CI. Phép đối chiếu chạy cả hai model ở 320. Trọng số, manifest, cấu hình và báo cáo nằm trong `runs/privacy-v1-dev-20261203/`.
- Bộ phát triển gồm 334 ảnh train, 59 ảnh val và 59 ảnh test. DLC-2021 chia theo mẫu thẻ và clip, ảnh điện thoại mới chia theo tác giả, ảnh thẻ thanh toán val/test dùng bố cục hư cấu tách khỏi pool train. Ba clip người dùng đã cho phép sử dụng được giữ cục bộ để đối chiếu. Quyền dùng và nguồn được lưu ở `artifacts/dec02-intake/authorized-use.json` và `runs/privacy-v1-dev-20261203/experiment.json`.
- Mức Rộng trên tập test ảnh che kín 43/59 với baseline và 58/59 với ứng viên. Thẻ thanh toán 27/30 → 30/30, thẻ định danh 11/24 → 23/24, điện thoại 5/5 ở cả hai. Bộ 24 ảnh thẻ công khai dùng đối chiếu riêng cải thiện từ 5/24 lên 24/24.
- Phát lại ba clip cũ ở mức Rộng, cùng đúng 2.607 khung và 34 mẫu dương tính, đạt 22/34 → 33/34. Thẻ thanh toán 8/15 → 15/15, thẻ định danh 4/9 → 9/9 và điện thoại 10/10 → 9/10. Các số đo phản ánh khung đã gắn nhãn.
- Cổng giả lập của CI trượt ở độ che lan. p95 ngoài vùng nhãn từ 0,044% lên 58,804%, vượt ngưỡng 5%. Mức tối đa 59,462%, vượt ngưỡng 15%. Truy vết 42 khung che lan quá 15% cho thấy hộp thẻ thanh toán lớn bất thường. Giữ ứng viên để phát triển. Cần giảm nhận nhầm và kiểm tra lại điện thoại, rồi nghiệm thu bằng clip webcam độc lập và camera ảo thật.

## Tiến độ ngày 03/12/2026

- GPU RTX 3050 6 GB chạy thành công PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130. Một bước huấn luyện YOLOv8n với đầu ra ba lớp, batch 4, ảnh 416×416, trên bốn ảnh thẻ công khai: loss hữu hạn, có gradient và trọng số thực sự thay đổi. Thời gian bước đầu 3,136 giây, bộ nhớ GPU được PyTorch cấp phát đỉnh 375,46 MiB (không phải tổng VRAM của cả ứng dụng). Báo cáo `artifacts/dec02-intake/training-cuda-smoke.json`. Không lưu trọng số ứng viên từ phép thử này; chưa có kết luận về tốc độ train nhiều epoch hay độ chính xác.
- Credit Card V0.3: mở rộng 64 lên 256 ảnh (128 mặt trước, 128 mặt sau), kiểm tra hash và tái sử dụng 64 ảnh cũ. Pool `datasets/public-card-v03-train-256` thay pool 64 ảnh, không nhập cả hai. Đây là dữ liệu tổng hợp công khai, chỉ dùng bổ trợ train.
- Open Images: tải 48 ảnh có 59 nhãn điện thoại, rà trực quan và loại 27 ảnh sai hoặc không rõ loại thiết bị, ảnh ghép, nhãn trùng và ảnh màn hình không đủ căn cứ duyệt. Giữ 21 ảnh có 22 đối tượng trong `datasets/public-phone-openimages-train-reviewed`. Lý do loại nằm trong `packaging/openimages-phone-review-dec03.json`, gắn với SHA-256 của audit nguồn. Nguồn: https://storage.googleapis.com/openimages/web/download_v7.html ; metadata quyền dùng theo từng ảnh, cần kiểm tra bản gốc trước khi phân phối.
- Ghép thử hai pool đã duyệt: thành công 277 ảnh và 277 tệp nhãn, tất cả thuộc train, không tính vào val/test hoặc tỷ lệ che kín. Tập giấy tờ mẫu sáu ảnh đã lập danh mục nhưng lượt tải bị HTTP 429, chưa nhập dữ liệu.
- Giữ cấu hình phát hành và model hiện tại. Bước tiếp theo là bổ sung giấy tờ mẫu và bộ webcam riêng theo vật/buổi, xác nhận quyền dùng clip cũ; sau đó train ứng viên và so sánh với baseline trên cùng tập test độc lập. Không tuyên bố đạt go-live chỉ dựa vào smoke test GPU hoặc số lượng ảnh train.

Lệnh cho bước train sau khi đủ dữ liệu:

```powershell
./scripts/setup_gpu_training.ps1 -Pool datasets/public-card-v03-train-256
.venv/Scripts/python.exe scripts/prepare_webcam_dataset.py datasets/webcam-source/manifest.json datasets/privacy-v1 --training-pool datasets/public-card-v03-train-256 --training-pool datasets/public-phone-openimages-train-reviewed
./scripts/train_gpu_candidate.ps1 -Dataset datasets/privacy-v1 -Output runs/privacy-v1
```

## Việc cần người dùng hỗ trợ

1. Khi đến buổi nghiệm thu, chọn ứng dụng họp thường dùng và một máy Windows có webcam, quyền đăng ký OBS Virtual Camera hoặc UnityCapture và đầu nhận để đối chiếu video 720p. Kiểm tra Che ngay, mất nguồn và đổi nguồn ngay trên đầu nhận.
2. Quyền dùng cục bộ cho ba clip cũ đã được xác nhận. Chưa yêu cầu gửi thêm clip hoặc thông tin cá nhân. Bộ webcam độc lập vẫn là một điều kiện nghiệm thu. Cần tìm nguồn vật mẫu hợp lệ khi đến bước kiểm tra này.

Khi driver đã đăng ký, kỹ thuật viên xác nhận chỉ số đầu nhận bằng [kiểm tra DirectShow](09_Virtual_Camera.md) và lấy ID webcam bằng lệnh `--list-cameras`. Ví dụ dưới đây dùng webcam thật, OBS Virtual Camera và bộ nhận đo DirectShow. Thay `1` và `CAMERA_ID` theo máy. Dùng giấy kiểm tra và nội dung hư cấu trong suốt phiên. Thử các thao tác mất nguồn, đổi nguồn và Che ngay trong ứng dụng họp đích ở một phiên riêng.

```powershell
.venv/Scripts/python.exe scripts/benchmark_session.py --list-cameras
$env:PYTHONPATH = (Resolve-Path artifacts/gpu-runtime).Path
.venv/Scripts/python.exe scripts/benchmark_session.py --config runs/privacy-v1-preflight-20261204/previous-gpu-high.yaml --backend obs --capture-index 1 --camera-id CAMERA_ID --duration 1800 --cover-trials 5 --output artifacts/native-720p-30min.json
```

### Đợt webcam ngày 02/12/2026

Đã nhận đủ 3 clip 720p, khoảng 30 FPS. Có 2.607 khung hình trong cùng một buổi quay, gồm một thẻ thanh toán, một thẻ định danh học sinh và một điện thoại. Đã đánh dấu sơ bộ 34 khung có vật và 10 khung không có vật thuộc lớp đang kiểm tra; các khung khác vẫn chưa được duyệt. Tọa độ là khung bao ước lượng từ ảnh xem trước, cần rà lại ở ảnh gốc trước khi dùng để huấn luyện. Các video được giữ trong thư mục nội bộ bị Git bỏ qua.

Ở phép chấm từng khung mẫu (reset theo dõi giữa các mẫu), mức Cao bật toàn bộ quy tắc đạt 6/15 vùng thẻ thanh toán, 3/9 vùng thẻ định danh và 10/10 vùng điện thoại. Khi chỉ bật quy tắc tương ứng, đạt 1/15, 0/9 và 10/10. Trong 23 mẫu thẻ bị che thiếu ở phép thử chỉ bật quy tắc thẻ, 22 mẫu không có vùng đề xuất nào giao với nhãn ở đầu ra detector. Bằng chứng tại `artifacts/dec02-intake/baseline.json` và `target-gaps.json`.

Tất cả mẫu thuộc cùng một buổi, được dành cho phát triển và dữ liệu học dự kiến. Không tách ngẫu nhiên các khung của chúng sang val/test. Cần xác nhận thẻ là mẫu hư cấu hoặc được phép sử dụng, rồi bổ sung vật mẫu và buổi quay khác cho validation và test độc lập. Công cụ `review_webcam_samples.py` chấm vùng được đánh dấu, không kết luận cả lượt an toàn từ nhãn thưa.

Phát lại liên tục mức Cao, xử lý đủ 2.607 khung, chấm đúng 34 mẫu có vật: thẻ thanh toán 8/15, thẻ định danh 4/9, điện thoại 10/10. Thời gian xử lý trung bình từng clip khoảng 28–30 ms/khung ở phép đọc file; chưa phải phép đo camera ảo/đầu nhận cuộc gọi. Báo cáo `artifacts/dec02-intake/continuous-high.json`. 2.563 khung chưa gắn nhãn nên không có kết luận về độ an toàn toàn lượt.

### Đợt nâng cấp tiếp theo

1. **Dữ liệu.** Rà lại 34 khung có vật trên ảnh 720p và sửa 13 khung bao; giữ nguyên bộ nhãn cũ để so phiên bản. Bộ nhãn mới là `artifacts/dec02-intake/fullres-training-intake.json`. Phép chấm lại vẫn đạt 8/15, 4/9 và 10/10. `prepare_webcam_dataset.py --audit-only` báo chính xác lớp, buổi quay, số mẫu còn thiếu và ngăn xuất dữ liệu đang chờ duyệt. Cần xác nhận quyền dùng mẫu thật và thu thêm vật/buổi độc lập trước khi huấn luyện.
2. **Nguồn bổ trợ.** Đã tải và kiểm tra 64 ảnh từ split train của Credit Card V0.3, 32 mặt trước và 32 mặt sau, vào `datasets/public-card-v03-train`. Lưu metadata của nguồn, SHA-256 ảnh và nhãn. Vì không có mã họ mẫu thiết kế, cả nguồn dùng chung một nhóm và chỉ được nhập train. 24 ảnh validation đã khảo sát trước đây không nằm trong pool.
3. **Tracking.** Đã thêm optical flow và ước lượng affine khi detector tạm mất dấu. Giữ vùng quan sát cuối cùng cùng vùng dự đoán. Kết quả chấm trên cùng 34 khung vẫn là 22/34; thời gian xử lý tăng, do đó giữ `privacy.motion_tracking: false` mặc định. Bản tùy chọn đã qua cổng giả lập 256 khung.
4. **Privacy Engine.** Mức Rộng luôn phủ kín điện thoại kể cả khi thiết lập cũ yêu cầu làm mờ hoặc mosaic. Hai mức còn lại vẫn cho phép chọn kiểu che điện thoại theo cấu hình.
5. **GPU.** Đã thử thành công CUDAExecutionProvider thật trên RTX 3050 6 GB qua môi trường riêng `artifacts/gpu-runtime`. Trong bài đo 30 giây giả lập 720p, CPU đạt 27,10 FPS (cửa sổ thấp nhất 26,40), GPU đạt 24,87 (thấp nhất 24,00); p95 nguồn đến đầu nhận giả lập lần lượt 61,21 ms và 68,14 ms. GPU giảm số lõi CPU sử dụng trung bình từ 1,19 xuống 0,95. Cả hai đạt mục tiêu ngắn. Với model hiện tại, CPU nhanh hơn nên giữ mặc định CPU. GPU cũng đạt 22/34 trên clip và qua cổng giả lập. Còn cần đo phiên 30 phút với model ứng viên và driver thật.

Lệnh kiểm tra và chạy GPU tại máy phát triển:

```powershell
./scripts/setup_gpu_runtime.ps1
.\PrivacyShieldCamera-GPU.cmd --verify-demo
```

Tệp yêu cầu GPU khóa phiên bản và SHA-256 wheel Windows x64 Python 3.12. Môi trường này bổ sung CUDA cho ONNX Runtime; môi trường PyTorch GPU riêng đã được kiểm tra ngày 03/12/2026 (xem trên). Bản CPU chạy bằng `PrivacyShieldCamera.cmd`.

Khi đủ mẫu webcam độc lập đã duyệt, thêm nguồn công khai vào train bằng:

```powershell
.venv/Scripts/python.exe scripts/prepare_webcam_dataset.py datasets/webcam-source/manifest.json datasets/privacy-v1 --training-pool datasets/public-card-v03-train-256 --training-pool datasets/public-phone-openimages-train-reviewed
```

Hai nguồn hình ghép cùng bộ vẫn phải qua audit toàn bộ dataset. Không tính ảnh tổng hợp là bằng chứng webcam thật.

### Đợt quay đầu tiên

Mở ứng dụng Camera của Windows, quay video ở độ phân giải 720p nếu có. Có thể dùng camera ngoài hoặc điện thoại để quay bổ sung. Đặt tên clip theo vật và buổi, chẳng hạn `the-mau-A-buoi-01.mp4`. Dùng một loại vật trong mỗi clip, tránh chữ hoặc số cá nhân thật. Mỗi lượt đưa vật kéo dài 5–10 giây, để nền trống trước và sau. Quay thẻ nhìn thẳng, nghiêng, xa/gần, thiếu sáng và có ngón tay che một góc. Gửi video gốc cùng tên chiếc thẻ. Không cần tự gắn nhãn.

Đợt đầu có thể gửi 3 clip: thẻ thanh toán mẫu, thẻ định danh mẫu, điện thoại. Để tạo đủ ba tập train/val/test, cần các vật khác nhau ở các phiên độc lập cho từng lớp; tối thiểu ba vật mỗi lớp mới đủ phân chia kỹ thuật, sau đó tăng độ đa dạng thực tế. Hai video thí điểm cũ được giữ làm đối chiếu phát triển.

## Phần kỹ thuật đã chuẩn bị

- `label_webcam_video.py` hỗ trợ clip có một vật thuộc ba lớp, khởi tạo số khung theo video thật, lưu từng nhãn và tiếp tục ở khung chưa duyệt. Nhấn R rồi kéo khung và Enter để xác nhận, N chỉ khi đã xem và chắc chắn nền không có vật, S để bỏ qua chưa duyệt, Q để lưu và thoát. Tập test bắt buộc xem từng khung.
- `prepare_webcam_dataset.py` kiểm tra hash, nhóm phiên và mã vật không trùng giữa các tập, xuất nhãn YOLO.
- `train_privacy_detector.py` tạo trọng số ứng viên, cấu hình riêng và manifest ghi rõ lớp thực sự được học. Giữ các quy tắc QR và giấy tờ hiện có để đánh giá hồi quy.
- `evaluate_candidate_detector.py` đánh giá precision/recall/mAP trên tập val. Dùng tập test khi cấu hình ứng viên đã chốt.
- `export_onnx_model.py --config runs/privacy-v1/candidate.yaml` xuất ứng viên riêng, kiểm tra class map. Bản mặc định vẫn dùng model cũ.

Ví dụ thao tác nội bộ sau khi có đủ dữ liệu:

```powershell
.venv/Scripts/python.exe scripts/label_webcam_video.py datasets/webcam-source/the-mau-A-buoi-01.mp4 datasets/webcam-source/manifest.json --class-name credit_card --specimen card-A --session session-01 --split train --condition mixed --source "Webcam tu quay" --permission "Da xac nhan" --step 5
.venv/Scripts/python.exe scripts/prepare_webcam_dataset.py datasets/webcam-source/manifest.json datasets/privacy-v1
.venv/Scripts/python.exe scripts/train_privacy_detector.py datasets/privacy-v1 --train --output runs/privacy-v1 --epochs 40 --device cpu
.venv/Scripts/python.exe scripts/evaluate_candidate_detector.py datasets/privacy-v1 runs/privacy-v1/privacy-detector.pt runs/privacy-v1/privacy-detector.manifest.json --output runs/privacy-v1/validation.json
.venv/Scripts/python.exe scripts/export_onnx_model.py --config runs/privacy-v1/candidate.yaml
```

Máy đích có RTX 3050 Laptop GPU 6 GB. Hai môi trường GPU riêng cho huấn luyện và ONNX đã kiểm tra thành công; môi trường Python gốc vẫn dùng CPU. Dùng launcher `train_gpu_candidate.ps1` để train trên GPU và `model.device: cuda` trong YAML ứng viên ONNX khi chạy runtime GPU. Cần benchmark trên máy thật trước khi đổi mặc định. Nếu provider CUDA được yêu cầu nhưng không khởi tạo được, app báo lỗi cấu hình.

## Nguồn dữ liệu bổ trợ cần khảo sát

- MIDV-500: 500 đoạn video giấy tờ thuộc 50 loại, có nhãn; kiểm tra quyền sử dụng từng nguồn ảnh. https://arxiv.org/abs/1807.05786
- MIDV-2020: 1.000 mẫu giấy tờ giả lập với ảnh, video và nhãn. https://arxiv.org/abs/2107.00396
- Credit Card V0.3 Dataset: 5.000 ảnh thẻ thanh toán tổng hợp với nhãn YOLO, Apache-2.0 theo trang dữ liệu. https://huggingface.co/datasets/lambdaWalker/creditCardDetectionDS

MIDV mới được xác định để khảo sát. Đã lấy 24 ảnh từ tập validation của Credit Card V0.3 (12 mặt trước, 12 mặt sau, seed 42), giữ hash ảnh và nhãn nguồn. Chạy lại với:

```powershell
.venv/Scripts/python.exe scripts/evaluate_public_card_images.py artifacts/go-live-review/public-card-validation --output artifacts/go-live-review/public-card-replay.json
```

Kết quả cấu hình hiện tại bật toàn bộ quy tắc: che kín 5/12 mặt trước và 0/12 mặt sau; che kín 46/228 vùng chữ được gắn nhãn (45/108 mặt trước và 1/120 mặt sau). Đây là bộ ảnh tổng hợp công khai dùng cho phát triển, chưa dùng huấn luyện. Giữ riêng nhóm nguồn và mẫu vật, không dùng các ảnh phái sinh của cùng mẫu ở cả tập học và tập chấm. Dữ liệu webcam độc lập vẫn cần cho nghiệm thu.

## Kiểm tra lượt xuất hiện

Dùng manifest webcam đầy đủ theo hướng dẫn tại 08_Model_Training.md. Mọi khung phải được xem và đánh dấu đầy đủ. Giữ bộ kiểm thử độc lập, kiểm chứng nguồn và phân tách theo vật/buổi quay trước khi chạy:

```powershell
.venv/Scripts/python.exe scripts/evaluate_privacy_video.py --manifest datasets/webcam-source/manifest.json --split test --config runs/privacy-v1/candidate.yaml --output artifacts/webcam-test.json
.venv/Scripts/python.exe scripts/check_real_card_gate.py artifacts/webcam-test.json --minimum 20
```

20 lượt mỗi loại là mốc kiểm tra ban đầu đề xuất, không phải chứng minh độ tin cậy ngoài tập thử. Công cụ kiểm tra báo cáo có loại webcam, không lỗi pipeline và tất cả lượt đã ghi nhận đều có nhãn trường nhạy cảm và được che kín. Việc xác nhận tính độc lập và độ đầy đủ của nhãn cần thực hiện trước khi chấm. Các clip thí điểm chỉ có nhãn ở một số khung nên một lượt không thấy hở tại các mẫu vẫn chưa thể kết luận đạt.
