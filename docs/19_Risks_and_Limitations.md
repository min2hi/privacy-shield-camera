# 19 — Risks and Limitations

- Detector có thể miss vật nhỏ, mờ, nghiêng, phản sáng hoặc bị che khuất.
- Temporal hold giảm chớp nhưng có thể che vùng cũ khi vật di chuyển nhanh.
- Blur/mosaic không phù hợp cho dữ liệu critical; solid mask là default an toàn hơn.
- YOLOv8n dùng trọng số COCO. Phát hiện giấy tờ và thẻ còn phụ thuộc heuristic, cần đánh giá trên video độc lập.
- Face recognition có bias/false match; embedding là biometric data nhạy cảm.
- Camera ảo phụ thuộc driver và ứng dụng nhận. Khi worker mất kết nối, ứng dụng nhận có thể giữ khung cuối.
- Đã có benchmark CPU trên cảnh tổng hợp. FPS và độ trễ tại đầu nhận cần đo trên thiết bị đích.
- Synthetic data có domain gap; metrics không đại diện mọi giấy tờ/ngôn ngữ/quốc gia.

Sản phẩm không thay thế kiểm soát chia sẻ màn hình, DLP, redaction thủ công hay tư vấn pháp lý. Không tuyên bố GDPR/luật Việt Nam “hoàn toàn compliant” chỉ dựa trên thiết kế.
