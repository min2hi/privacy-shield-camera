"""Widget composition for the desktop studio.

Panels only build widgets and wire them to controller callbacks; all decisions
live in ``MainWindow`` (controller) and ``presenter`` (pure presentation logic).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QPushButton, QSlider

from privacy_shield.desktop.presenter import (
    CLASS_NAMES,
    MASK_MODE_TITLES,
    PRESET_TITLES,
    PRESETS,
    class_checkbox_title,
)
from privacy_shield.desktop.widgets import label, panel, scroll_panel, tab_contents

FACE_POLICY_ITEMS: tuple[tuple[str, tuple[bool, bool], bool], ...] = (
    ("Che mọi khuôn mặt", (True, True), False),
    ("Chỉ hiện người đã đăng ký", (False, True), True),
    ("Che người đã đăng ký", (True, False), True),
    ("Tắt che khuôn mặt", (False, False), False),
)
DOCUMENT_HINT_CLASSES = frozenset({"id_card", "document", "receipt"})


class OutputCard:
    """Virtual-camera status and publish toggle."""

    def __init__(self, *, publish_initially: bool, on_publish: Callable[[bool], None]) -> None:
        self.widget, layout = panel()
        layout.setContentsMargins(14, 11, 14, 11)
        layout.setSpacing(6)
        layout.addWidget(label("Camera ảo", "section_title"))
        self.status_label = label("", "output_state", wrap=True)
        layout.addWidget(self.status_label)
        self.detail_label = label("", "muted", wrap=True)
        layout.addWidget(self.detail_label)
        self.publish_button = QPushButton("Bắt đầu phát")
        self.publish_button.setObjectName("publish_button")
        self.publish_button.setCheckable(True)
        self.publish_button.setChecked(publish_initially)
        self.publish_button.toggled.connect(on_publish)
        layout.addWidget(self.publish_button)


class RulesTab:
    """Face policy, sensitive classes and fixed zones."""

    def __init__(
        self,
        *,
        verification_enabled: bool,
        face_available: bool,
        initial_policy: tuple[bool, bool],
        configured_classes: Iterable[str],
        supported: Collection[str],
        experimental: Collection[str],
        on_face_policy: Callable[[int], None],
        on_enroll: Callable[[], None],
        on_remove_face: Callable[[], None],
        on_classes: Callable[[], None],
        on_draw_toggled: Callable[[bool], None],
        on_edit_zone: Callable[[], None],
        on_clear_zone: Callable[[], None],
    ) -> None:
        contents, layout = tab_contents(spacing=5)
        layout.addWidget(label("Khuôn mặt", "section_title"))
        self.face_combo = QComboBox()
        self.face_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.face_combo.setAccessibleName("Quy tắc che khuôn mặt")
        for title, policy, needs_verification in FACE_POLICY_ITEMS:
            if verification_enabled or not needs_verification:
                self.face_combo.addItem(title, policy)
        self.face_combo.setCurrentIndex(max(0, self.find_face_policy(initial_policy)))
        self.face_combo.setEnabled(face_available)
        self.face_combo.currentIndexChanged.connect(on_face_policy)
        layout.addWidget(self.face_combo)
        self.face_status = label("", "muted", wrap=True)
        layout.addWidget(self.face_status)
        face_buttons = QHBoxLayout()
        face_buttons.setSpacing(8)
        self.enroll_button = QPushButton("Đăng ký mẫu")
        self.enroll_button.setEnabled(False)
        self.enroll_button.setToolTip("Mở camera thật để đăng ký mẫu khuôn mặt trên máy.")
        self.enroll_button.setVisible(verification_enabled)
        self.enroll_button.clicked.connect(on_enroll)
        face_buttons.addWidget(self.enroll_button, 1)
        self.remove_face_button = QPushButton("Xóa mẫu")
        self.remove_face_button.clicked.connect(on_remove_face)
        face_buttons.addWidget(self.remove_face_button, 1)
        layout.addLayout(face_buttons)

        layout.addSpacing(4)
        layout.addWidget(label("Đối tượng nhạy cảm", "section_title"))
        configured = set(configured_classes)
        self.class_checkboxes: dict[str, QCheckBox] = {}
        for name in CLASS_NAMES:
            if name not in configured or (name == "smartphone_screen" and name not in supported):
                continue
            box = QCheckBox(class_checkbox_title(name, supported=name in supported, experimental=name in experimental))
            box.setEnabled(name in supported)
            box.setChecked(name in supported)
            box.toggled.connect(on_classes)
            layout.addWidget(box)
            self.class_checkboxes[name] = box

        layout.addSpacing(4)
        layout.addWidget(label("Vùng che cố định", "section_title"))
        if DOCUMENT_HINT_CLASSES.intersection(experimental, self.class_checkboxes):
            layout.addWidget(label(
                "Giấy tờ có thể bị che sót khi đặt nghiêng hoặc thiếu sáng. "
                "Nếu giấy nằm ở một vị trí cố định, hãy vẽ vùng che tại đó.",
                "muted", wrap=True,
            ))
        self.zone_status = label("", "muted", wrap=True)
        layout.addWidget(self.zone_status)
        zone_buttons = QHBoxLayout()
        zone_buttons.setSpacing(8)
        self.draw_button = QPushButton("Vẽ vùng che")
        self.draw_button.setToolTip("Kéo trên hình xem trước để đặt vùng che cho camera đang chọn.")
        self.draw_button.setCheckable(True)
        self.draw_button.setEnabled(False)
        self.draw_button.toggled.connect(on_draw_toggled)
        zone_buttons.addWidget(self.draw_button, 3)
        coordinates = QPushButton("Tọa độ…")
        coordinates.clicked.connect(on_edit_zone)
        zone_buttons.addWidget(coordinates, 2)
        self.clear_zone_button = QPushButton("Xóa")
        self.clear_zone_button.clicked.connect(on_clear_zone)
        zone_buttons.addWidget(self.clear_zone_button, 2)
        layout.addLayout(zone_buttons)
        layout.addStretch()
        self.widget = scroll_panel(contents)

    def find_face_policy(self, policy: tuple[bool, bool]) -> int:
        for index in range(self.face_combo.count()):
            if self.face_combo.itemData(index) == policy:
                return index
        return -1


class TuningTab:
    """Live metrics, orientation fix, mask expansion and detection threshold."""

    def __init__(
        self,
        *,
        preset: str,
        default_confidence: int,
        on_flip: Callable[[bool], None],
        on_preset: Callable[[int], None],
        on_mask_mode: Callable[[int], None],
        on_confidence: Callable[[int], None],
        on_confidence_released: Callable[[], None],
    ) -> None:
        contents, layout = tab_contents(spacing=6)
        layout.addWidget(label("Hiệu năng trực tiếp", "section_title"))
        self.metrics_label = label("Đang chờ khung hình", "metrics", wrap=True)
        self.metrics_label.setMinimumHeight(118)
        self.metrics_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.metrics_label)
        self.flip_checkbox = QCheckBox("Sửa ảnh bị lật trái–phải")
        self.flip_checkbox.setToolTip("Áp dụng cho ảnh xem trước và camera ảo. Dùng chữ in để kiểm tra chiều ảnh.")
        self.flip_checkbox.toggled.connect(on_flip)
        layout.addWidget(self.flip_checkbox)
        layout.addWidget(label("Độ mở rộng mặt nạ", "section_title"))
        self.preset_combo = QComboBox()
        self.preset_combo.setAccessibleName("Độ mở rộng mặt nạ")
        self.preset_combo.addItems(list(PRESET_TITLES))
        self.preset_combo.setCurrentIndex(PRESETS.index(preset) if preset in PRESETS else 1)
        self.preset_combo.currentIndexChanged.connect(on_preset)
        layout.addWidget(self.preset_combo)
        layout.addWidget(label("Kiểu che điện thoại", "section_title"))
        self.mask_mode_combo = QComboBox()
        self.mask_mode_combo.setAccessibleName("Kiểu che điện thoại")
        self.mask_mode_combo.addItems(list(MASK_MODE_TITLES))
        self.mask_mode_combo.currentIndexChanged.connect(on_mask_mode)
        layout.addWidget(self.mask_mode_combo)
        self.phone_mask_note = label("Mức Rộng luôn phủ kín điện thoại.", "muted", wrap=True)
        self.phone_mask_note.hide()
        layout.addWidget(self.phone_mask_note)
        layout.addWidget(label("Ngưỡng phát hiện vật thể", "section_title"))
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(1, 99)
        self.conf_slider.setAccessibleName("Ngưỡng phát hiện vật thể")
        self.conf_slider.setValue(default_confidence)
        self.conf_value_label = label("", "muted", wrap=True)
        self.conf_value_label.setMinimumHeight(22)
        self.reset_conf_button = QPushButton("Mặc định")
        self.reset_conf_button.setToolTip(f"Khôi phục ngưỡng chuẩn ({default_confidence / 100:.2f})")
        self.reset_conf_button.clicked.connect(lambda: self.conf_slider.setValue(default_confidence))
        self.conf_slider.valueChanged.connect(on_confidence)
        self.conf_slider.sliderReleased.connect(on_confidence_released)
        layout.addWidget(self.conf_slider)
        footer = QHBoxLayout()
        footer.setSpacing(8)
        footer.addWidget(self.conf_value_label, 1)
        footer.addWidget(self.reset_conf_button)
        layout.addLayout(footer)
        layout.addStretch()
        self.widget = scroll_panel(contents)
