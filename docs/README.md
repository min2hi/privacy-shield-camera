# Privacy Shield Camera — Bộ tài liệu dự án

Đọc [hướng dẫn chạy app](../README.md) và [hồ sơ triển khai 2.0](22_V2_Implementation_and_Acceptance.md) trước. Hồ sơ triển khai ghi những gì đã chạy, cách đánh giá detector và những việc cần xác minh trước khi phát hành.

## Đọc theo nhu cầu

- Mới vào dự án: 01 → 02 → 05 → 16.
- Làm CV/model: 04 → 06 → 08 → 15 → 17.
- Làm UI/runtime: 03 → 06 → 07 → 09 → 13.
- Chuẩn bị release: 22 → 17 → 18 → 19.

## Mục lục

| Tài liệu | Nội dung |
|---|---|
| [01 — Project Overview](01_Project_Overview.md) | Mục tiêu, phạm vi, success criteria |
| [02 — Problem Definition](02_Problem_Definition.md) | Bài toán, đối tượng và trạng thái unsupported |
| [03 — Privacy Threat Model](03_Privacy_Threat_Model.md) | Tài sản, threat, fail-closed policy |
| [04 — Data & Model Strategy](04_Data_Model_Strategy.md) | Synthetic data, labels, provenance, evaluation |
| [05 — System Architecture](05_System_Architecture.md) | Ứng dụng Windows, luồng khung hình và công cụ model |
| [06 — Runtime Pipeline](06_Runtime_Pipeline.md) | Frame flow, latency và failure states |
| [07 — Face Privacy](07_Face_Privacy.md) | Embedding, enrollment, consent và deletion |
| [08 — Model Training](08_Model_Training.md) | Dataset → train → bundle → promotion |
| [09 — Virtual Camera](09_Virtual_Camera.md) | Output contract và fail-closed behavior |
| [11 — Configuration](11_Configuration.md) | Schema, path, secrets và validation |
| [13 — UI Architecture](13_UI_Architecture.md) | QThread, state, accessibility, shutdown |
| [14 — Project Structure](14_Project_Structure.md) | Source-of-truth tree và generated artifacts |
| [15 — Module Specification](15_Module_Specification.md) | Interfaces và ownership |
| [16 — Kế hoạch đến phát hành](16_Development_Roadmap.md) | Ưu tiên, tiêu chí đạt và đầu vào cho từng mốc |
| [17 — Testing Strategy](17_Testing_Strategy.md) | Test matrix và hardware acceptance |
| [18 — Release & Packaging](18_Release_Packaging.md) | Windows package, install và rollback |
| [19 — Risks & Limitations](19_Risks_and_Limitations.md) | Hạn chế phải công bố |
| [21 — Nghiên cứu và hướng sản phẩm 2.0](21_V2_Research_and_Product_Direction.md) | Khảo sát trước khi triển khai, so sánh với GitHub và sản phẩm quốc tế |
| [22 — Triển khai và nghiệm thu 2.0](22_V2_Implementation_and_Acceptance.md) | Tính năng đã triển khai, số đo baseline và mốc phát hành |
| [CHANGELOG](CHANGELOG.md) | Lịch sử implementation/evidence |

Kiến trúc hiện tại nằm ở [05](05_System_Architecture.md), [13](13_UI_Architecture.md), [14](14_Project_Structure.md) và [15](15_Module_Specification.md). Mục 21–22 lưu nghiên cứu và bằng chứng của mốc 2.0.
