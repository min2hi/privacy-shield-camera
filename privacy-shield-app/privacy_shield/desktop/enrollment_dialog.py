"""Multi-pose face enrollment dialog matching the desktop workspace theme."""

from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from privacy_shield.desktop.theme import APP_STYLE

DIALOG_STYLE = (
    APP_STYLE
    + """
QDialog { background: #111b18; }
QLabel#dialog_title { font-size: 13pt; font-weight: 650; color: #e9f2ee; }
QLabel#dialog_badge {
    color: #c6ded2; background: #22362e; border: 1px solid #355043;
    border-radius: 9px; padding: 3px 10px; font-size: 9pt; font-weight: 600;
}
QLabel#dialog_desc { color: #acc1b7; font-size: 9.5pt; }
QFrame#preview_card, QFrame#instruction_card {
    background: #172420; border: 1px solid #2e433a; border-radius: 12px;
}
QLabel#preview_frame {
    background: #0d1512; border: 1px solid #263830; border-radius: 9px;
    color: #879a90; font-size: 9pt;
}
QLabel#pose_hint { color: #acc1b7; font-size: 9pt; }
QLabel#instruction { color: #e9f2ee; font-size: 9.5pt; }
QPushButton#capture_btn {
    background: #a4dec0; border: 1px solid #a4dec0; color: #10251a;
    font-weight: 650; padding: 7px 18px; border-radius: 9px;
}
QPushButton#capture_btn:hover { background: #bce8d0; border-color: #bce8d0; }
QPushButton#capture_btn:disabled { background: #26352e; color: #879a90; border-color: #35483f; }
"""
)


class FaceEnrollmentDialog(QDialog):
    def __init__(self, worker, parent=None):
        super().__init__(parent)
        self.worker = worker
        self.current_step = 0  # 0: Nhìn thẳng, 1: Nghiêng trái, 2: Nghiêng phải
        self._completed = False
        self._enrollment_active = False

        self.setWindowTitle("Đăng ký khuôn mặt")
        self.setMinimumSize(520, 470)
        self.resize(520, 470)
        self.setStyleSheet(DIALOG_STYLE)

        self.setup_ui()
        self.update_step_ui()
        self.worker.begin_enrollment()
        self._enrollment_active = True

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(12)

        header_row = QHBoxLayout()
        title = QLabel("Đăng ký khuôn mặt", self)
        title.setObjectName("dialog_title")

        badge = QLabel("3 góc chụp", self)
        badge.setObjectName("dialog_badge")

        header_row.addWidget(title)
        header_row.addStretch()
        header_row.addWidget(badge)
        layout.addLayout(header_row)

        desc = QLabel(
            "Camera ảo tự động chuyển sang màn hình che trong lúc thu mẫu. "
            "Thực hiện chụp đủ 3 góc để nhận diện ổn định khi xoay đầu.",
            self,
        )
        desc.setObjectName("dialog_desc")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        self.steps_layout = QHBoxLayout()
        self.steps_layout.setSpacing(8)
        self.step_widgets = []
        for name in ("1. Nhìn thẳng", "2. Nghiêng trái", "3. Nghiêng phải"):
            box = QFrame(self)
            box.setFixedHeight(36)
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(8, 4, 8, 4)
            lbl = QLabel(name, box)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            box_layout.addWidget(lbl)
            self.steps_layout.addWidget(box, 1)
            self.step_widgets.append((box, lbl))
        layout.addLayout(self.steps_layout)

        preview_card = QFrame(self)
        preview_card.setObjectName("preview_card")
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(12, 10, 12, 10)
        preview_layout.setSpacing(6)

        self.preview_label = QLabel("Đang chờ khung hình từ camera...", preview_card)
        self.preview_label.setObjectName("preview_frame")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setFixedSize(288, 162)
        preview_row = QHBoxLayout()
        preview_row.addStretch()
        preview_row.addWidget(self.preview_label)
        preview_row.addStretch()
        preview_layout.addLayout(preview_row)

        self.pose_hint_lbl = QLabel("Giữ khuôn mặt trong khung xem trước để căn góc.", preview_card)
        self.pose_hint_lbl.setObjectName("pose_hint")
        self.pose_hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pose_hint_lbl.setWordWrap(True)
        preview_layout.addWidget(self.pose_hint_lbl)
        layout.addWidget(preview_card)

        self.content_frame = QFrame(self)
        self.content_frame.setObjectName("instruction_card")
        content_layout = QVBoxLayout(self.content_frame)
        content_layout.setContentsMargins(14, 10, 14, 10)
        self.instruction_lbl = QLabel(self)
        self.instruction_lbl.setObjectName("instruction")
        self.instruction_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.instruction_lbl.setWordWrap(True)
        content_layout.addWidget(self.instruction_lbl)
        layout.addWidget(self.content_frame)

        btn_layout = QHBoxLayout()
        self.cancel_btn = QPushButton("Hủy", self)
        self.cancel_btn.clicked.connect(self.reject)

        self.capture_btn = QPushButton("CHỤP GÓC 1/3", self)
        self.capture_btn.setObjectName("capture_btn")
        self.capture_btn.clicked.connect(self.on_capture_clicked)

        btn_layout.addWidget(self.cancel_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(self.capture_btn)
        layout.addLayout(btn_layout)

    @Slot(QImage, str)
    def on_preview_frame(self, image: QImage, hint: str):
        if not image.isNull():
            scaled = QPixmap.fromImage(image).scaled(
                self.preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.preview_label.setPixmap(scaled)
        if hint:
            self.pose_hint_lbl.setText(hint)

    def update_step_ui(self):
        instructions = [
            "Bước 1/3: Nhìn thẳng vào camera, giữ khuôn mặt rõ nét rồi bấm chụp.",
            "Bước 2/3: Xoay đầu nhẹ sang bên trái của bạn (khoảng 15°–25°) rồi bấm chụp.",
            "Bước 3/3: Xoay đầu nhẹ sang bên phải của bạn (khoảng 15°–25°) rồi bấm chụp.",
        ]
        self.instruction_lbl.setText(instructions[self.current_step])
        self.instruction_lbl.setStyleSheet("color: #e9f2ee;")
        self.capture_btn.setText(f"CHỤP GÓC {self.current_step + 1}/3")
        self.capture_btn.setEnabled(True)

        for i, (box, lbl) in enumerate(self.step_widgets):
            if i < self.current_step:
                box.setStyleSheet("background: #244736; border: 1px solid #3d6b54; border-radius: 9px;")
                lbl.setStyleSheet("color: #d6f2e2; font-weight: 650; border: none;")
            elif i == self.current_step:
                box.setStyleSheet("background: #263a31; border: 1px solid #7ab998; border-radius: 9px;")
                lbl.setStyleSheet("color: #e9f2ee; font-weight: 650; border: none;")
            else:
                box.setStyleSheet("background: #14221d; border: 1px solid #283831; border-radius: 9px;")
                lbl.setStyleSheet("color: #879a90; border: none;")

    def on_capture_clicked(self):
        if self._completed:
            self.accept()
            return
        self.capture_btn.setEnabled(False)
        self.instruction_lbl.setText("Đang trích xuất đặc trưng khuôn mặt, vui lòng giữ nguyên tư thế...")
        self.instruction_lbl.setStyleSheet("color: #ffdd9e;")
        self.worker.request_pose_enrollment(self.current_step)

    @Slot(bool, str)
    def on_enroll_result(self, success, message):
        if success:
            if self.current_step < 2:
                self.current_step += 1
                self.update_step_ui()
            else:
                self._completed = True
                box, lbl = self.step_widgets[2]
                box.setStyleSheet("background: #244736; border: 1px solid #3d6b54; border-radius: 9px;")
                lbl.setStyleSheet("color: #d6f2e2; font-weight: 650; border: none;")
                self.instruction_lbl.setText(
                    "Đã thu đủ 3 góc khuôn mặt. Chọn HOÀN THÀNH để mã hóa và lưu mẫu trên máy."
                )
                self.instruction_lbl.setStyleSheet("color: #b8efcf; font-weight: 650;")
                self.capture_btn.setText("HOÀN THÀNH")
                self.capture_btn.setEnabled(True)
        else:
            self.instruction_lbl.setText(f"Chưa đạt yêu cầu: {message}")
            self.instruction_lbl.setStyleSheet("color: #ffc4c8;")
            self.capture_btn.setEnabled(True)
            self.capture_btn.setText("THỬ LẠI GÓC NÀY")

    def _end_enrollment(self, *, save: bool) -> bool:
        if not self._enrollment_active:
            return True
        ok = bool(self.worker.finish_enrollment(save=save))
        if not save or ok:
            self._enrollment_active = False
        return ok

    def reject(self):
        self._end_enrollment(save=False)
        super().reject()

    def accept(self):
        if not self._end_enrollment(save=True):
            self.instruction_lbl.setText("Không lưu được mẫu đã mã hóa. Thử lại hoặc chọn Hủy.")
            self.instruction_lbl.setStyleSheet("color: #ffc4c8;")
            return
        super().accept()

    def closeEvent(self, event):
        self._end_enrollment(save=False)
        super().closeEvent(event)
