# 14 — Cấu trúc dự án

```text
AI project/
├── .github/workflows/ci.yml       # Kiểm thử, cổng chất lượng và build Windows
├── PrivacyShieldCamera.cmd        # Đường chạy Windows
├── README.md
├── pyproject.toml                 # Thiết lập pytest, Ruff và mypy
├── requirements-win-x64-py312.lock # Phụ thuộc Windows đã khóa và có SHA-256
├── requirements-training.txt      # Ultralytics/ONNX chỉ cho train và export (AGPL, không ship)
├── privacy-shield-app/
│   ├── main.py                    # CLI và vòng đời QApplication
│   ├── privacy_shield/
│   │   ├── bootstrap.py           # Dựng pipeline với model cục bộ
│   │   ├── contracts.py           # Kiểu dữ liệu chung: Detection, FrameMetrics, Protocol detector
│   │   ├── logging_config.py
│   │   ├── camera/                # Cảnh demo, phiên xử lý, luồng phát và tiến trình driver
│   │   ├── desktop/               # Controller MainWindow, panels, presenter (không Qt), preview, enrollment
│   │   ├── inference/             # Façade Detector, face recognizer, ONNX session và manifest
│   │   │   └── detection/         # Stage: scene, semantic verifier, QR, document recovery + tuning
│   │   ├── privacy/               # Pipeline, policy khuôn mặt, mask và smoothing
│   │   └── storage/               # Config YAML và mã hóa mẫu sinh trắc học
│   ├── configs/default.yaml
│   ├── models/                    # Bundle phát triển đi kèm
│   └── requirements.txt
├── scripts/
│   ├── check_environment.py       # Môi trường và tài sản local
│   ├── check_virtual_camera.py    # Kiểm tra camera ảo và đầu nhận DirectShow
│   ├── benchmark_camera.py        # Đo pipeline trên cảnh tổng hợp
│   ├── benchmark_session.py       # Đo khung mới và màn che tại đầu nhận
│   ├── evaluate_privacy_video.py   # Đánh giá độ che trên video có nhãn
│   ├── export_onnx_model.py        # Xuất và xác minh bundle từ checkpoint đi kèm
│   ├── record_golden_detections.py # Ghi/so golden output của pipeline (an toàn khi refactor)
│   ├── train_privacy_detector.py  # Kiểm tra dataset và fine-tune offline
│   ├── build_exe.py               # Tạo gói Windows ứng viên
│   └── release_inventory.py       # Liệt kê file và SHA-256 của gói
├── packaging/                     # Tiêu chí nghiệm thu và cấu hình installer Windows
├── tests/                         # Kiểm thử theo mô-đun và hồi quy tích hợp
└── docs/                          # Kiến trúc, vận hành và bằng chứng nghiệm thu
```

Thêm code vào package sở hữu hành vi. Adapter camera phụ thuộc Qt nằm trong `desktop/`, còn `camera/` giữ logic phiên và phát độc lập với Qt. Quy tắc che mặt thuộc `privacy/`.

`.venv/` là môi trường chạy từ mã nguồn. `datasets/privacy-release-fixture/` giữ clip giả lập và nhãn nghiệm thu. `build/` được tạo khi đóng gói. `dist/` giữ bản Windows hiện tại, một bản trước để đối chiếu và thư mục bàn giao đồ án. `artifacts/acceptance/` chứa kết quả nghiệm thu, còn `artifacts/history/` giữ phép đo đối chiếu. Mẫu mặt, log, ảnh webcam, tập huấn luyện và checkpoint sinh ra lưu cục bộ theo cấu hình.
