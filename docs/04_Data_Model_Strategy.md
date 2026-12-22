# 04 — Dữ liệu và mô hình

## Năng lực hiện tại

| Lớp | Cách phát hiện | Trạng thái |
|---|---|---|
| Điện thoại | YOLOv8n pretrained COCO | Baseline phát triển |
| Mã QR | ZXing-C++ với khôi phục nhòe theo trục, kèm OpenCV fallback | Đạt bộ giả lập, chờ nghiệm thu webcam |
| Thẻ, giấy tờ, hóa đơn | Heuristic vùng hình chữ nhật và đặc trưng ảnh | Thử nghiệm |
| Màn hình điện thoại | Lớp dành cho detector tương lai | Chưa khả dụng trên bundle hiện tại |
| Khuôn mặt | YuNet | Có chế độ che mọi mặt, không cần mẫu |
| Xác minh người đã đăng ký | MobileFaceNet ONNX | Tùy chọn, cần đo nhận nhầm và bỏ sót trên webcam thật |

App đọc model từ máy và chỉ chạy ONNX qua ONNX Runtime. Checkpoint PyTorch (Ultralytics, AGPL-3.0) chỉ dùng khi train và phải xuất sang ONNX bằng `scripts/export_onnx_model.py` trước khi chạy. Khi dùng manifest, app kiểm tra SHA-256 và các lớp đã khai báo. Model mặc định vẫn là gói phát triển.

## Dữ liệu để nâng detector

Dùng thẻ, tài liệu và QR giả lập. Với cảnh webcam có người thật, chỉ dùng dữ liệu đã có đồng ý và điều khoản sử dụng rõ. Chia tập theo mẫu thẻ, thiết bị và cảnh quay. Giữ riêng một tập test cho góc khó, ngược sáng, chuyển động và camera phổ thông. Không đưa ảnh webcam, mẫu mặt hoặc tập train vào Git.

Bộ [MIDV-2020](https://arxiv.org/abs/2107.00396) là tài liệu xuất phát cho giấy tờ giả lập. Bổ sung clip webcam của dự án để đo khoảng cách từ dữ liệu tài liệu chụp gần tới họp trực tuyến.

Đo riêng từng lớp và từng điều kiện. Các chỉ số chính là số khung che thiếu, thời gian lộ liên tục và che nhầm mỗi phút. Dùng thêm recall, precision và p95 để giải thích mức cải thiện. Xem [Model Training](08_Model_Training.md) và [Testing Strategy](17_Testing_Strategy.md).
