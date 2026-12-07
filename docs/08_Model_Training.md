# 08 — Huấn luyện detector chuyên dụng

## Trước khi train

### Đợt quay thử và đo từng lượt đưa thẻ

Mục tiêu đầu tiên là che kín số mẫu khi một người đưa thẻ vào webcam. Giữ hai nhãn `id_card` và `credit_card` để đánh giá và bật từng quy tắc độc lập. Một lượt kéo dài từ khung thẻ xuất hiện tới khung cuối trước khi nó rời hình. Cùng chiếc thẻ quay lại sau ít nhất một khung vắng mặt sẽ mở lượt mới.

1. Dùng thẻ mẫu với số hư cấu, quay ở độ phân giải dự kiến sử dụng. Giữ cả đoạn đi vào và rời khung. Thử chính diện, nghiêng, che góc, phản sáng và để hai thẻ cùng xuất hiện. Quay thêm cảnh chỉ có điện thoại, danh thiếp và tay trống. Ghi mã mẫu, thiết bị, điều kiện, mã phiên và quyền sử dụng. Dành riêng một số mẫu và toàn bộ phiên quay cho lần đánh giá độc lập.
2. Trong manifest video, đặt `kind` thành `webcam`. Mỗi clip có `id`, `file`, `slice`, `source`, `permission` và mảng `frames` theo thứ tự. Mỗi khung là danh sách vật thể; khung trống dùng `[]`. Với mỗi thẻ, giữ cùng `track_id` trong suốt lượt. Khoanh phần nhìn thấy vào `box` và vẽ `sensitive_polygon` quanh dòng số, gồm bốn góc liên tiếp, tọa độ chuẩn hóa 0–1. Bỏ thuộc tính vùng số nếu không xác định được. Nhờ người thứ hai kiểm tra một clip, nhất là khung đầu, khung cuối và lúc ngón tay che thẻ.
3. Chạy lệnh bên dưới với video đã gắn nhãn. Công cụ đếm số lượt có ít nhất một khung hở vùng số, số lượt được che kín suốt lượt và số lượt còn thiếu bằng chứng. Báo cáo ghi khung bắt đầu từ 0. Thư mục xem lại là tùy chọn, chứa ảnh đầu ra có thể còn thấy số mẫu, đánh số clip theo thứ tự manifest từ 1.

```powershell
.venv/Scripts/python.exe scripts/evaluate_privacy_video.py --manifest datasets/webcam-pilot/manifest.json --output artifacts/webcam-pilot.json --review-dir artifacts/webcam-pilot-review
```

Khi xem ảnh, ghi riêng lượt **đọc được số**, **không đọc được** hoặc **chưa xác định**. Một góc vùng chữ hở có thể chỉ lộ nền trắng. Đối chiếu video gốc với ảnh xử lý để phân biệt mất dấu vật và mặt nạ thiếu mép. Nếu ảnh xử lý đã che nhưng cuộc gọi còn lộ, đo ở máy nhận. Chỉ chuyển sang huấn luyện khi đã xác nhận các lỗi nhận diện lặp lại.

Dùng YOLOv8n pre-trained làm mốc cho điện thoại. Định vị QR bằng ZXing-C++ và OpenCV. Thẻ thanh toán và giấy tờ tiếp tục ở trạng thái **Thử nghiệm**. Huấn luyện khi lớp mới cần độ chính xác cao hơn và đã có tập dữ liệu phù hợp. Mô hình huấn luyện dùng chung cho người dùng. App cá nhân hóa bằng quy tắc, vùng che và mẫu mặt tùy chọn.

`privacy-shield-app/models/yolov8n.pt` chứa trọng số đã học. Ảnh, video và nhãn gốc của tập huấn luyện nằm ở bộ dữ liệu riêng. Trong repo này, `datasets/privacy-release-fixture/manifest.json` mô tả 16 clip giả lập và các hộp gắn nhãn để đo độ che. Nếu thư mục cục bộ chưa có, tạo lại bằng lệnh bên dưới. Khi chạy app, detector trả tọa độ và tầng masking tạo mặt nạ trên khung hình hiện tại. Tập huấn luyện chuyên dụng cho thẻ và giấy tờ cần được chuẩn bị và đánh giá riêng.

Để chẩn đoán một lượt có vùng số hở, mở `gap_evidence` trong mục `card_presentations` của báo cáo video. `raw_overlaps` liệt kê các khung do bộ dò vật thể trả về có giao với thẻ được gắn nhãn. `final_overlaps` liệt kê các khung giao với thẻ sau khi kết hợp quy tắc và theo dõi. Cả hai dùng tọa độ pixel và giữ cả lớp nhận nhầm. Danh sách rỗng ở cả hai bước cho biết trên khung đó không có khung bao nào giao với vị trí thẻ. Nếu có khung bao, so lớp và vị trí của nó với ảnh đầu ra trước khi kết luận. IoU đo mức trùng giữa hai khung bao. Một vùng giao nhỏ có thể đến từ vật nằm cạnh thẻ. `opaque_fraction_of_card_box` đo phần diện tích thẻ đã phủ kín. Khả năng đọc chữ cần kiểm tra trên ảnh thực tế.

## Xuất lại model đang dùng

`scripts/export_onnx_model.py` kiểm tra SHA-256 của checkpoint YOLOv8n đi kèm, xuất ONNX và tạo manifest chứa hash của cả checkpoint lẫn file xuất. Script dùng trọng số sẵn có. Bản Windows chạy detector qua ONNX Runtime CPU. Xem lệnh và số đo trong [Tạo bản Windows](18_Release_Packaging.md) và [Nghiệm thu](22_V2_Implementation_and_Acceptance.md). [Ultralytics Export](https://docs.ultralytics.com/modes/export/)

Chuẩn bị dữ liệu YOLO detection theo cấu trúc sau.

```text
dataset/
  classes.json
  manifest.csv
  images/train/...
  images/val/...
  images/test/...
  labels/train/...
  labels/val/...
  labels/test/...
```

`classes.json` là mảng có thứ tự, ví dụ `["id_card", "credit_card"]`. Ở mỗi thư mục `labels/`, file `.txt` cùng stem ảnh có các hàng `class_id center_x center_y width height`. Tọa độ chuẩn hóa 0–1. Ảnh nền âm tính có file nhãn rỗng. Mỗi lớp phải xuất hiện trong cả ba tập. Dùng các tên lớp từ cấu hình mặc định.

`manifest.csv` có cột `image,split,group,source,license`. `group` đại diện mẫu thẻ hoặc phiên quay mà ta muốn giữ trong một tập. Kiểm tra source và giấy phép bằng quy trình của dự án trước khi chạy. Công cụ kiểm tra có đủ thông tin, group không trùng qua tập, không trùng nội dung ảnh, nhãn hợp lệ và xuất hash đại diện dữ liệu.

## Chạy

### Từ clip webcam đến ảnh học nhận diện thẻ

Đợt đầu dùng ba lớp `id_card` (gồm thẻ học sinh), `credit_card` và `cell phone`. Quay mẫu có thông tin hư cấu bằng webcam, ở nhiều buổi, với thẻ có bố cục khác nhau. Đưa từng thẻ ra xa, lại gần, xoay nghiêng rồi rút khỏi hình. Giữ cả những đoạn nền trống và vật dễ bị nhận nhầm. Dành riêng các buổi và các vật cho từng tập ngay từ lúc quay. Hai clip thí điểm đã xem nhiều lần được giữ để so phiên bản. Không dùng lại hai clip này, kể cả bản cắt hay đổi định dạng, làm nguồn dữ liệu học. Công cụ phát hiện bản sao nguyên tệp bằng SHA-256.

Trong thư mục riêng `datasets/webcam-source`, đặt video và `manifest.json` cạnh nhau. Ví dụ dưới đây minh họa cách ghi nhãn cho một clip ba khung. Khi chuẩn bị bộ hoàn chỉnh, thêm các clip có đủ ba lớp cho từng tập `train`, `val` và `test`. Dùng `(Get-FileHash .\buoi-01.mp4 -Algorithm SHA256).Hash.ToLower()` trong PowerShell để lấy mã của video thật.

```json
{
  "schema": 1,
  "kind": "webcam",
  "clips": [{
    "file": "buoi-01.mp4",
    "video_sha256": "<mã SHA-256 của clip>",
    "split": "train",
    "session_id": "buoi-01",
    "source": "Webcam tự quay",
    "permission": "<quyền sử dụng đã xác nhận cho clip>",
    "frames": [
      [{"class": "id_card", "track_id": "1", "specimen_id": "the-mau-A",
        "box": [0.10, 0.25, 0.52, 0.61]}],
      null,
      []
    ]
  }]
}
```

Mỗi phần tử của `frames` ứng với một khung video theo thứ tự giải mã. Ghi `null` khi chưa xem, `[]` khi đã xem và chắc chắn khung không có vật nào thuộc ba lớp. Với khung đã gắn nhãn, khoanh **toàn bộ phần nhìn thấy của từng vật** bằng tọa độ trái, trên, phải, dưới chia cho chiều rộng và chiều cao ảnh. Một vùng chữ nhỏ dùng để kiểm tra che kín có mục đích khác với khung bao toàn vật dùng để học. Dùng cùng `specimen_id` cho cùng chiếc thẻ hoặc điện thoại qua mọi buổi quay.

```powershell
.venv/Scripts/python.exe scripts/prepare_webcam_dataset.py datasets/webcam-source/manifest.json datasets/privacy-v1
```

Công cụ chỉ xuất ảnh đã xem, ghi nguồn và số khung vào CSV, rồi chạy kiểm tra của bước huấn luyện trước khi tạo bộ kết quả. Nếu thiếu một lớp trong một tập hoặc có thẻ trùng giữa các tập, sửa dữ liệu nguồn và chạy lại. Các con số về số ảnh và số vật sau khi xuất giúp kiểm tra dữ liệu đã thu. Khả năng nhận diện phải được đo tiếp trên các buổi quay độc lập.

Với bộ webcam mới, bổ sung hai cột `session_id` và `specimen_ids` vào manifest CSV. Ví dụ, hai buổi quay cùng chiếc thẻ dùng hai mã phiên khác nhau và cùng mã mẫu `card-01`. Giá trị của `specimen_ids` là một mảng JSON, ví dụ `["card-01","phone-02"]` khi trong ảnh có cả hai vật. Ghi `[]` cho ảnh nền không có vật được gắn nhãn. Công cụ audit sẽ từ chối khi một phiên quay hoặc một mã mẫu xuất hiện ở hai tập. Đặt mã mẫu cố định qua mọi buổi quay.

Để so trực tiếp với mốc 2.0.11 trên video đã có vùng kiểm tra, chạy:

```powershell
.venv/Scripts/python.exe scripts/compare_card_rules.py clip.mp4 labels.json --output report.json
```

`labels.json` chứa `video_sha256`, `class` và mảng `samples`. Mỗi phần tử có số khung `frame` bắt đầu từ 0 và `box` gồm bốn tọa độ trái, trên, phải, dưới chuẩn hóa 0–1 của vùng kiểm tra. Chỉ số báo cáo là tỷ lệ pixel phủ kín tại vùng đó. Hai lượt chạy xử lý tuần tự toàn bộ video, lần lượt chỉ bật lớp thẻ rồi bật tất cả quy tắc. Truyền `--config` của model ứng viên để dùng lại đúng video và nhãn. Kết quả chỉ bật thẻ vẫn bao gồm các bước nhận diện thẻ bằng OpenCV của ứng dụng.

```powershell
.venv/Scripts/python.exe scripts/train_privacy_detector.py datasets/privacy-v1
.venv/Scripts/python.exe scripts/train_privacy_detector.py datasets/privacy-v1 --train --output runs/privacy-v1 --epochs 40 --device cpu
```

Mặc định lệnh chỉ kiểm tra dữ liệu. Huấn luyện cần thêm `--train` và một thư mục kết quả mới. `--base` nhận file `.pt` cục bộ đã kiểm tra nguồn. Lần chạy ghi cấu hình dữ liệu, hash, log huấn luyện, `privacy-detector.pt` và manifest `candidate`. Phần validation dùng để điều chỉnh. Giữ test cho bước nghiệm thu độc lập. [Ultralytics Train](https://docs.ultralytics.com/modes/train)

## Thử bundle

Sao chép cấu hình mẫu sang một YAML riêng. Đổi `model.path` và `model.manifest_path` sang đường dẫn tuyệt đối của hai file candidate, rồi chạy `main.py --config <yaml> --demo`. Các mô hình lớp khác cần có class map trong manifest. Mỗi lớp chỉ được đưa vào preset phát hành sau khi đạt mục tiêu che và kiểm thử phần cứng.

Lưu lại phiên bản công cụ, nguồn trọng số, điều khoản giấy phép, SHA-256, số ảnh mỗi tập, ngưỡng, recall/precision từng lớp và độ trễ ở cấu hình CPU đích. Khi chọn xuất ONNX, ghi thêm nguồn checkpoint, kiểm tra dự đoán tương đương và tạo manifest cho chính file ONNX. [Ultralytics Licensing](https://www.ultralytics.com/license)

## Kiểm tra đầu ra trên video đã gắn nhãn

```powershell
.venv/Scripts/python.exe scripts/evaluate_privacy_video.py --generate datasets/privacy-release-fixture --fixture-frames 16
.venv/Scripts/python.exe scripts/evaluate_privacy_video.py --manifest datasets/privacy-release-fixture/manifest.json --output artifacts/privacy-video.json
.venv/Scripts/python.exe scripts/evaluate_privacy_video.py --manifest datasets/privacy-release-fixture/manifest.json --qr-backend opencv --output artifacts/privacy-video-opencv.json
```

Lệnh đầu tạo 16 clip với giấy tờ, thẻ và QR hư cấu ở các điều kiện sáng, chuyển động và góc khác nhau. Có hai clip đặt mã QR nhỏ hoặc tương phản thấp cạnh mã rõ. Cảnh âm tính dùng để phát hiện trường hợp che nhầm. Công cụ ghi số vùng đạt 98% độ che, số khung liên tiếp che thiếu, diện tích che ngoài nhãn và số QR vẫn đọc được. Độ che chỉ tính các vùng do mặt nạ che kín tạo ra và kiểm chứng trên ảnh đầu ra, để vùng tối sẵn trong cảnh không làm tăng điểm. Dùng hash video cùng manifest để so sánh các bản.

Video từ webcam có thể dùng cùng cấu trúc manifest. Mỗi clip khai báo `id`, đường dẫn tương đối `file`, nhóm điều kiện `slice`, `source`, `permission` và mảng `frames` theo thứ tự giải mã. Mỗi khung có danh sách `track_id`, `class` và `box` kiểu `[x1, y1, x2, y2]` chuẩn hóa. Dùng `[]` cho khung không có vật cần che. Đánh dấu rõ nguồn và quyền dùng từng clip. Tập giả lập hiện tại chưa có khuôn mặt thật. Tách các phiên quay dùng để chỉnh hoặc train khỏi các phiên nghiệm thu.

Đường mặc định dùng ZXing-C++ lấy tọa độ trên ảnh có cạnh dài tối đa 960 pixel. Với các vùng có biên và chi tiết phù hợp, app thử khôi phục nhòe theo trục rồi xác nhận lại bằng ZXing-C++. App gọi OpenCV khi cả hai bước chưa tìm được vùng QR. Báo cáo chỉ ghi số lượng và vùng che. Dùng `--qr-backend opencv` để đối chiếu với đường cũ.

Dùng `--quality-gate packaging/privacy-release-gate.json` để áp tiêu chí phát hành cho thẻ thanh toán và QR. JSON ghi tiêu chí, kết quả từng phép kiểm tra và trạng thái chung, kể cả khi chương trình trả mã 1 vì chất lượng dưới ngưỡng. [Cách chạy cổng chất lượng](17_Testing_Strategy.md#kiểm-tra-chất-lượng-trước-khi-đóng-gói-bản-phát-hành)
