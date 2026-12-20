"""Privacy Shield Camera desktop studio."""

from __future__ import annotations

import math
import time
from contextlib import contextmanager

from PySide6.QtCore import QSettings, Qt, QTimer, Slot
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtMultimedia import QCamera, QMediaDevices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from privacy_shield.camera.capture import DEMO_DEVICE
from privacy_shield.camera.session import mirror_zone, rotate_zone
from privacy_shield.desktop.app_icon import brand_header_pixmap, load_app_icon
from privacy_shield.desktop.camera_source import (
    QtCameraSource,
    camera_id,
    default_horizontal_flip,
    is_virtual_camera_device,
)
from privacy_shield.desktop.camera_worker import CameraWorker
from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog
from privacy_shield.desktop.preferences import DesktopPreferences, DesktopProfile
from privacy_shield.desktop.theme import APP_STYLE
from privacy_shield.desktop.video_preview import VideoPreview
from privacy_shield.logging_config import get_logger

logger = get_logger(__name__)

CLASS_NAMES = {
    "cell phone": "Điện thoại",
    "qr_code": "Mã QR",
    "id_card": "Giấy tờ định danh",
    "credit_card": "Thẻ thanh toán",
    "receipt": "Hóa đơn",
    "document": "Tài liệu",
    "smartphone_screen": "Màn hình điện thoại",
}
OUTPUT_LABELS = {
    "stopped": ("Chưa phát", "Bấm Bắt đầu phát để truyền hình đã xử lý sang camera ảo."),
    "opening": ("Đang mở camera ảo", "Đang chờ backend nhận khung hình đầu tiên."),
    "sending": ("Đang gửi hình đã xử lý", "Chọn camera ảo của backend trong Zoom, Teams hoặc OBS."),
    "cover_pending": ("Đang yêu cầu che", "Chờ camera ảo xác nhận đã nhận màn hình che."),
    "covering": ("Đang gửi màn hình che", "Camera ảo đã nhận màn hình che."),
    "stopping": ("Đang dừng camera ảo", "Đang gửi màn hình che trước khi đóng."),
    "error": ("Camera ảo gặp lỗi", "Kiểm tra cấu hình backend."),
}
PREVIEW_LABELS = {
    "stopped": ("Camera đang tắt", "Mở camera hoặc chọn Cảnh kiểm thử."),
    "starting": ("Đang chuẩn bị hình ảnh", "Chờ khung hình đầu tiên theo quy tắc mới."),
    "protected": ("Đang xử lý", ""),
    "paused_safe": ("Màn hình che đang bật", "Chọn Tiếp tục để trở lại hình ảnh đã xử lý."),
    "degraded": ("Đang hiển thị màn hình che", "Khung hình vượt thời gian chờ hoặc thiếu quy tắc."),
    "error": ("Nguồn hình gặp lỗi", "Kiểm tra camera rồi thử mở lại."),
}
PRESETS = ("low", "medium", "high")


def label(text, name="", wrap=False):
    item = QLabel(text)
    item.setObjectName(name)
    item.setWordWrap(wrap)
    return item


def panel(name="panel"):
    frame = QFrame()
    frame.setObjectName(name)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    return frame, layout


def scroll_panel(contents):
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(contents)
    return scroll


class MainWindow(QMainWindow):
    def __init__(
        self, config, pipeline, auto_start=True, demo=False,
        settings=None,
    ):
        super().__init__()
        self.config = config
        self.pipeline = pipeline
        self._verification_enabled = getattr(pipeline.face_recognizer, "verification_enabled", True)
        self.worker = None
        self._restart_pending = False
        self._resume_publish_on_restart = False
        self._closing = False
        self._output_state = "stopped"
        self._output_detail = ""
        self.last_frame_state = None
        self._preview_deadline = None
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.preview_timer.timeout.connect(self._expire_preview)
        self._source_zone = None
        self._source_rotation = 0
        self._source_flipped = False
        if settings is None:
            settings = QSettings("PrivacyShield", "PrivacyShieldCamera")
        self.preferences = DesktopPreferences(settings)
        self._auto_publish = auto_start and not demo and self.config.get("output.virtual_camera.enabled", False)

        self.setWindowTitle("Privacy Shield Camera")
        self.setWindowIcon(load_app_icon())
        self.resize(1180, 760)
        self.setMinimumSize(800, 550)
        self.setStyleSheet(APP_STYLE)
        self.init_ui()

        self.media_devices = QMediaDevices(self)
        self.media_devices.videoInputsChanged.connect(self._refresh_cameras)
        self._refresh_cameras(initial=True, demo=demo)
        self._load_settings()
        self._load_camera_settings()
        self.camera_combo.currentIndexChanged.connect(self.on_camera_changed)
        self._update_status_banner("stopped")
        self._render_output("stopped")
        self.output_timer = QTimer(self)
        self.output_timer.setInterval(50)
        self.output_timer.timeout.connect(self._sync_output_status)
        if auto_start:
            QTimer.singleShot(0, self.start_camera)

    def init_ui(self):
        root = QWidget()
        root.setObjectName("workspace")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(20, 14, 20, 12)
        outer.setSpacing(12)

        header = QHBoxLayout()
        header.setSpacing(10)
        brand_logo = label("", "brand_mark")
        brand_px = brand_header_pixmap(26, self.devicePixelRatioF())
        if not brand_px.isNull():
            brand_logo.setPixmap(brand_px)
            brand_logo.setFixedSize(28, 28)
            brand_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(brand_logo)
        header.addWidget(label("Privacy Shield Camera", "brand"))
        header.addSpacing(4)
        header.addWidget(label("Xử lý tại máy", "local_badge"))
        header.addStretch()
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(210)
        self.camera_combo.setAccessibleName("Nguồn camera")
        self.camera_combo.setToolTip("Nguồn camera đầu vào (ưu tiên chọn camera vật lý của máy)")
        header.addWidget(self.camera_combo)
        self.camera_button = QPushButton("Mở camera")
        self.camera_button.setObjectName("camera_button")
        self.camera_button.clicked.connect(self._toggle_camera)
        header.addWidget(self.camera_button)
        outer.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(16)
        outer.addLayout(body, 1)

        monitor, monitor_layout = panel("monitor")
        monitor_layout.setContentsMargins(16, 13, 16, 13)
        monitor_layout.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(label("Xem trước đầu ra", "section_title"))
        top.addStretch()
        self.status_banner = label("", "preview_state")
        top.addWidget(self.status_banner)
        monitor_layout.addLayout(top)
        self.video_label = VideoPreview()
        self.video_label.zone_drawn.connect(self._set_zone)
        monitor_layout.addWidget(self.video_label, 1)
        footer = QHBoxLayout()
        self.live_detection_pill = label("", "muted")
        footer.addWidget(self.live_detection_pill, 1)
        self.cover_button = QPushButton("Che ngay")
        self.cover_button.setObjectName("cover_button")
        self.cover_button.setCheckable(True)
        self.cover_button.setEnabled(False)
        self.cover_button.setToolTip("Mở camera để dùng Che ngay · Ctrl+Shift+P")
        self.cover_button.toggled.connect(self._cover_toggled)
        footer.addWidget(self.cover_button)
        monitor_layout.addLayout(footer)
        body.addWidget(monitor, 7)
        shortcut = QShortcut(QKeySequence("Ctrl+Shift+P"), self)
        shortcut.activated.connect(self.cover_button.click)

        sidebar = QWidget()
        sidebar.setMinimumWidth(346)
        sidebar.setMaximumWidth(416)
        right = QVBoxLayout(sidebar)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(10)
        output_panel, output = panel()
        output.setContentsMargins(14, 11, 14, 11)
        output.setSpacing(6)
        output.addWidget(label("Camera ảo", "section_title"))
        self.vcam_status_lbl = label("", "output_state", wrap=True)
        output.addWidget(self.vcam_status_lbl)
        self.output_detail = label("", "muted", wrap=True)
        output.addWidget(self.output_detail)
        self.vcam_switch = QPushButton("Bắt đầu phát")
        self.vcam_switch.setObjectName("publish_button")
        self.vcam_switch.setCheckable(True)
        self.vcam_switch.setChecked(self.config.get("output.virtual_camera.enabled", False))
        self.vcam_switch.toggled.connect(self.on_vcam_toggled)
        output.addWidget(self.vcam_switch)
        right.addWidget(output_panel)

        tabs = QTabWidget()
        tabs.addTab(self._build_rules(), "Quy tắc")
        tabs.addTab(self._build_diagnostics(), "Tùy chỉnh")
        right.addWidget(tabs, 1)
        body.addWidget(sidebar, 3)
        self.status_bar = self.statusBar()
        self.status_bar.setSizeGripEnabled(False)

    def _build_rules(self):
        contents = QWidget()
        contents.setObjectName("tab_contents")
        layout = QVBoxLayout(contents)
        layout.setContentsMargins(13, 9, 13, 9)
        layout.setSpacing(5)
        layout.addWidget(label("Khuôn mặt", "section_title"))
        self.face_combo = QComboBox()
        self.face_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.face_combo.setAccessibleName("Quy tắc che khuôn mặt")
        self.face_combo.addItem("Che mọi khuôn mặt", (True, True))
        if self._verification_enabled:
            self.face_combo.addItem("Chỉ hiện người đã đăng ký", (False, True))
            self.face_combo.addItem("Che người đã đăng ký", (True, False))
        self.face_combo.addItem("Tắt che khuôn mặt", (False, False))
        desired = (bool(self.pipeline.mask_owner_face), bool(self.pipeline.mask_strangers_face))
        self.face_combo.setCurrentIndex(max(0, self._find_face_policy_index(desired)))
        face_available = getattr(self.pipeline, "face_rec_enabled", True)
        self.face_combo.setEnabled(face_available)
        self.face_combo.currentIndexChanged.connect(self.on_face_config_changed)
        layout.addWidget(self.face_combo)
        self.face_status_lbl = label("", "muted", wrap=True)
        layout.addWidget(self.face_status_lbl)
        face_buttons = QHBoxLayout()
        face_buttons.setSpacing(8)
        self.enroll_button = QPushButton("Đăng ký mẫu")
        self.enroll_button.setEnabled(False)
        self.enroll_button.setToolTip("Mở camera thật để đăng ký mẫu khuôn mặt trên máy.")
        self.enroll_button.setVisible(self._verification_enabled)
        self.enroll_button.clicked.connect(self.on_enroll_clicked)
        face_buttons.addWidget(self.enroll_button, 1)
        self.remove_face_button = QPushButton("Xóa mẫu")
        self.remove_face_button.clicked.connect(self.on_reset_face_clicked)
        face_buttons.addWidget(self.remove_face_button, 1)
        layout.addLayout(face_buttons)
        self.update_face_status_label()

        layout.addSpacing(4)
        layout.addWidget(label("Đối tượng nhạy cảm", "section_title"))
        supported = self.pipeline.detector.supported_class_names
        experimental = getattr(self.pipeline.detector, "experimental_class_names", ())
        self.class_checkboxes = {}
        for name, title in CLASS_NAMES.items():
            if name not in self.config.get("model.class_mask_presets", {}):
                continue
            if name == "smartphone_screen" and name not in supported:
                continue
            suffix = " · Chưa khả dụng" if name not in supported else " · Thử nghiệm" if name in experimental else ""
            box = QCheckBox(title + suffix)
            box.setEnabled(name in supported)
            box.setChecked(name in supported)
            box.toggled.connect(self.on_classes_changed)
            layout.addWidget(box)
            self.class_checkboxes[name] = box
        self.on_classes_changed()

        layout.addSpacing(4)
        layout.addWidget(label("Vùng che cố định", "section_title"))
        if {"id_card", "document", "receipt"}.intersection(experimental, self.class_checkboxes):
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
        self.draw_button.toggled.connect(self._on_draw_toggled)
        zone_buttons.addWidget(self.draw_button, 3)
        coordinates = QPushButton("Tọa độ…")
        coordinates.clicked.connect(self._edit_zone)
        zone_buttons.addWidget(coordinates, 2)
        self.clear_zone_button = QPushButton("Xóa")
        self.clear_zone_button.clicked.connect(lambda: self._set_zone(None))
        zone_buttons.addWidget(self.clear_zone_button, 2)
        layout.addLayout(zone_buttons)
        layout.addStretch()

        return scroll_panel(contents)

    def _build_diagnostics(self):
        contents = QWidget()
        contents.setObjectName("tab_contents")
        layout = QVBoxLayout(contents)
        layout.setContentsMargins(13, 9, 13, 9)
        layout.setSpacing(6)
        layout.addWidget(label("Hiệu năng trực tiếp", "section_title"))
        self.metrics_label = label("Đang chờ khung hình", "metrics", wrap=True)
        self.metrics_label.setMinimumHeight(118)
        self.metrics_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.metrics_label)
        self.flip_checkbox = QCheckBox("Sửa ảnh bị lật trái–phải")
        self.flip_checkbox.setToolTip("Áp dụng cho ảnh xem trước và camera ảo. Dùng chữ in để kiểm tra chiều ảnh.")
        self.flip_checkbox.toggled.connect(self._on_flip_changed)
        layout.addWidget(self.flip_checkbox)
        layout.addWidget(label("Độ mở rộng mặt nạ", "section_title"))
        self.preset_combo = QComboBox()
        self.preset_combo.setAccessibleName("Độ mở rộng mặt nạ")
        self.preset_combo.addItems(["Hẹp", "Tiêu chuẩn", "Rộng"])
        preset = self.config.get("app.privacy_mode", "medium")
        self.preset_combo.setCurrentIndex(PRESETS.index(preset) if preset in PRESETS else 1)
        self.preset_combo.currentIndexChanged.connect(self.on_preset_changed)
        layout.addWidget(self.preset_combo)
        layout.addWidget(label("Kiểu che điện thoại", "section_title"))
        self.mask_mode_combo = QComboBox()
        self.mask_mode_combo.setAccessibleName("Kiểu che điện thoại")
        self.mask_mode_combo.addItems(["Theo cấu hình", "Phủ kín", "Làm mờ", "Mosaic"])
        self.mask_mode_combo.currentIndexChanged.connect(self.on_mask_mode_changed)
        layout.addWidget(self.mask_mode_combo)
        self.phone_mask_note = label("Mức Rộng luôn phủ kín điện thoại.", "muted", wrap=True)
        self.phone_mask_note.hide()
        layout.addWidget(self.phone_mask_note)
        layout.addWidget(label("Ngưỡng phát hiện vật thể", "section_title"))
        self._default_conf = round(self.config.get("model.confidence", 0.25) * 100)
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(1, 99)
        self.conf_slider.setAccessibleName("Ngưỡng phát hiện vật thể")
        self.conf_slider.setValue(self._default_conf)
        self.conf_val_label = label("", "muted", wrap=True)
        self.conf_val_label.setMinimumHeight(22)
        self.reset_conf_button = QPushButton("Mặc định")
        self.reset_conf_button.setToolTip(f"Khôi phục ngưỡng chuẩn ({self._default_conf / 100:.2f})")
        self.reset_conf_button.clicked.connect(lambda: self.conf_slider.setValue(self._default_conf))
        self.conf_slider.valueChanged.connect(self.on_confidence_changed)
        self.conf_slider.sliderReleased.connect(self._commit_slider_confidence)
        self.on_confidence_changed(self.conf_slider.value())
        layout.addWidget(self.conf_slider)
        conf_footer = QHBoxLayout()
        conf_footer.setSpacing(8)
        conf_footer.addWidget(self.conf_val_label, 1)
        conf_footer.addWidget(self.reset_conf_button)
        layout.addLayout(conf_footer)
        layout.addStretch()
        return scroll_panel(contents)

    def _refresh_cameras(self, *, initial=False, demo=False):
        raw_devices = [device for device in QMediaDevices.videoInputs() if bytes(device.id())]  # type: ignore[call-overload]
        ordered = sorted(raw_devices, key=is_virtual_camera_device)
        self._camera_devices = {camera_id(device): device for device in ordered}
        selected = self.camera_combo.currentData()
        if initial:
            selected = self.preferences.load_camera()
            configured = int(self.config.get("camera.device_index", 0))
            if demo or configured == DEMO_DEVICE:
                selected = DEMO_DEVICE
            elif selected is None:
                physical = [device for device in ordered if not is_virtual_camera_device(device)]
                if physical:
                    index = configured if 0 <= configured < len(physical) else 0
                    selected = camera_id(physical[index])
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        self.camera_combo.addItem("Chọn camera", None)
        for identifier, device in self._camera_devices.items():
            self.camera_combo.addItem(device.description(), identifier)
        self.camera_combo.addItem("Cảnh kiểm thử", DEMO_DEVICE)
        available = self.camera_combo.findData(selected)
        self.camera_combo.setCurrentIndex(max(0, available))
        self.camera_combo.blockSignals(False)
        if not initial and available < 0:
            if self.worker is not None:
                self._restart_pending = False
                self._stop_camera()
                self.on_camera_error("Camera đã ngắt kết nối. Chọn nguồn để mở lại.")
            self._load_camera_settings()

    def _reset_cover_button(self):
        self.cover_button.blockSignals(True)
        self.cover_button.setChecked(False)
        self.cover_button.setText("Che ngay")
        self.cover_button.blockSignals(False)
        self.cover_button.setEnabled(False)
        self.cover_button.setToolTip("Mở camera để dùng Che ngay · Ctrl+Shift+P")

    def start_camera(self):
        if self._closing:
            return
        device = self.camera_combo.currentData()
        if device is None:
            self._restart_pending = False
            self._resume_publish_on_restart = False
            if self.worker is not None:
                self._stop_camera()
            else:
                self._reset_cover_button()
            return
        if self.worker is not None:
            self._resume_publish_on_restart = (
                self._resume_publish_on_restart or self._auto_publish or self.vcam_switch.isChecked()
            )
            self._restart_pending = True
            self._stop_camera()
            return
        source = None
        if device != DEMO_DEVICE:
            camera = self._camera_devices.get(device)
            if camera is None:
                self._auto_publish = False
                self._resume_publish_on_restart = False
                self._reset_cover_button()
                self._render_output("stopped")
                self.on_camera_error("Camera đã ngắt kết nối. Chọn nguồn để mở lại.")
                return
            source = QtCameraSource(camera, self.config, self)
            source.camera.errorOccurred.connect(self._on_native_camera_error)
        self._source_rotation = 0
        self._source_flipped = self.flip_checkbox.isChecked()
        worker = CameraWorker(self.pipeline, device, self.selected_classes, source=source)
        self.worker = worker
        worker.frame_ready.connect(self.on_frame_ready)
        worker.camera_error.connect(self.on_camera_error)
        worker.finished.connect(self._on_worker_finished, Qt.ConnectionType.QueuedConnection)
        owner, stranger = self._face_policy()
        publish = self._auto_publish or self._resume_publish_on_restart or self.vcam_switch.isChecked()
        self._auto_publish = False
        self._resume_publish_on_restart = False
        worker.update_config(
            safe_mode=not self.cover_button.isChecked(),
            override_mask=self._mask_override(),
            confidence=self.conf_slider.value() / 100,
            mask_owner_face=owner,
            mask_strangers_face=stranger,
            virtual_camera_enabled=publish,
            fixed_zones=[self._source_zone] if self._source_zone else [],
            flip_horizontal=self._source_flipped,
            **self._preset_changes(),
        )
        self.camera_button.setText("Tắt camera")
        self.cover_button.setEnabled(True)
        self.cover_button.setToolTip("Che toàn bộ hình ảnh · Ctrl+Shift+P")
        self._update_status_banner("starting")
        self._sync_output_status()
        self.output_timer.start()
        worker.start()
        if source is not None:
            source.start()

    def _stop_camera(self):
        if self.worker is not None:
            self._update_status_banner("stopped")
            self.camera_button.setEnabled(False)
            self.worker.stop()
            self._sync_output_status()
            if self.worker.source is not None:
                self.worker.source.stop()

    def _select_default_live_camera(self) -> bool:
        if self.camera_combo.currentData() is not None:
            return True
        physical = [
            cid for cid, dev in self._camera_devices.items() if not is_virtual_camera_device(dev)
        ]
        candidate = physical[0] if physical else None
        if candidate is None:
            return False
        idx = self.camera_combo.findData(candidate)
        if idx < 0:
            return False
        self.camera_combo.blockSignals(True)
        self.camera_combo.setCurrentIndex(idx)
        self.camera_combo.blockSignals(False)
        self.preferences.save_camera(candidate)
        self._load_camera_settings()
        return True

    def _toggle_camera(self):
        if self.worker is None:
            if not self._select_default_live_camera():
                self.status_bar.showMessage("Hãy chọn nguồn camera hoặc Cảnh kiểm thử.", 5000)
                return
            self.start_camera()
        else:
            self._restart_pending = False
            self._resume_publish_on_restart = False
            self._stop_camera()

    def _update_enroll_tooltip(self):
        if not self._verification_enabled:
            self.enroll_button.setToolTip("")
        elif self.worker is None:
            self.enroll_button.setToolTip("Mở camera thật để đăng ký mẫu khuôn mặt trên máy.")
        elif self.worker.device_index == DEMO_DEVICE:
            self.enroll_button.setToolTip("Cảnh kiểm thử không hỗ trợ đăng ký khuôn mặt. Hãy chọn camera thật.")
        else:
            self.enroll_button.setToolTip("Quét 3 góc khuôn mặt để nhận diện chủ sở hữu trên máy.")

    @Slot()
    def _on_worker_finished(self):
        worker = self.sender()
        if self.worker is not worker:
            return
        # Qt can deliver finished while the thread is still releasing native TLS.
        worker.wait()
        self._sync_output_status()
        self.output_timer.stop()
        self.worker = None
        if worker.source is not None:
            worker.source.stop()
            worker.source.deleteLater()
        worker.deleteLater()
        self.camera_button.setEnabled(True)
        self.camera_button.setText("Mở camera")
        self.enroll_button.setEnabled(False)
        self._update_enroll_tooltip()
        self.draw_button.setEnabled(False)
        if not self._restart_pending:
            self._reset_cover_button()
        if self.status_banner.text() != PREVIEW_LABELS["error"][0]:
            self._update_status_banner("stopped")
        if self._output_state == "stopping":
            self._render_output("error", "Chưa xác nhận đầu ra đã dừng. Hãy tắt video trong ứng dụng nhận.")
        elif self._output_state != "error":
            self._render_output("stopped")
        if self._closing:
            QTimer.singleShot(0, self.close)
        elif self._restart_pending:
            self._restart_pending = False
            self.start_camera()

    @Slot()
    def on_frame_ready(self):
        worker = self.sender()
        if worker is None or worker is not self.worker or not worker.running:
            return
        pending = worker.take_frame()
        if pending is None:
            return
        image, metrics = pending
        if metrics.get("policy_revision") != worker.policy_revision:
            return
        state = metrics["state"]
        if state == "protected":
            deadline = metrics.get("preview_deadline")
            if deadline is None or deadline <= time.perf_counter() or image.isNull():
                self._update_status_banner("degraded")
                return
            rotation = metrics.get("source_rotation", 0)
            flipped = metrics.get("source_flipped", False)
            if (rotation, flipped) != (self._source_rotation, self._source_flipped):
                self.draw_button.setChecked(False)
                self._source_rotation, self._source_flipped = rotation, flipped
                self.video_label.set_saved_zone(self.zone)
            self._preview_deadline = deadline
            self._arm_preview_timer()
        else:
            self._clear_preview_deadline()
        self.last_frame_state = state
        if state == "protected":
            self.video_label.set_frame(image)
        elif state == "paused_safe":
            self.video_label.set_message(*PREVIEW_LABELS[state])
        else:
            self.video_label.set_message(PREVIEW_LABELS[state][0], metrics.get("error", PREVIEW_LABELS[state][1]))
        self.status_banner.setText(PREVIEW_LABELS[state][0])
        self.draw_button.setEnabled(state == "protected")
        self.enroll_button.setEnabled(
            state in {"protected", "paused_safe"} and worker.device_index != DEMO_DEVICE
            and self._verification_enabled
            and getattr(self.pipeline, "face_rec_enabled", True)
        )
        self._update_enroll_tooltip()
        count = metrics.get("detected_count", 0)
        zones = metrics.get("fixed_zone_count", 0)
        self.live_detection_pill.setText(f"{count} vùng phát hiện  ·  {zones} vùng cố định" if state == "protected" else "")
        classes = {item["class_name"] for item in metrics.get("detections", ())}
        mask_labels = sorted("Khuôn mặt" if name == "face" else CLASS_NAMES.get(name, name) for name in classes)
        if zones:
            mask_labels.append("Vùng che cố định")
        active_masks = f"\nĐang che: {', '.join(mask_labels)}" if state == "protected" and mask_labels else ""
        self.metrics_label.setText(
            f"{metrics.get('fps', 0):.1f} FPS xử lý\n"
            f"{metrics.get('latency_ms', 0):.1f} ms xử lý mỗi khung\n"
            f"{metrics.get('capture_to_preview_ms', 0):.1f} ms từ nhận khung đến xử lý xong{active_masks}"
        )

    @Slot(str)
    def on_camera_error(self, message):
        if self.sender() is not None and self.sender() is not self.worker:
            return
        self._update_status_banner("error")
        self.status_bar.showMessage(message, 8000)

    @Slot(QCamera.Error, str)
    def _on_native_camera_error(self, _error, _detail):
        worker = self.worker
        if worker is None or not worker.running or worker.source is None or self.sender() is not worker.source.camera:
            return
        self._restart_pending = False
        self._stop_camera()
        self._update_status_banner("error")
        self.status_bar.showMessage("Không nhận được hình từ camera. Kiểm tra thiết bị và quyền truy cập.", 8000)

    def on_camera_changed(self, _index):
        self.draw_button.setChecked(False)
        self.preferences.save_camera(self.camera_combo.currentData())
        self._load_camera_settings()
        if self.worker is not None:
            self.start_camera()

    def _on_flip_changed(self, enabled):
        device = self.camera_combo.currentData()
        if not isinstance(device, str):
            return
        self.preferences.save_horizontal_flip(device, enabled)
        self._source_flipped = enabled
        self.video_label.set_saved_zone(self.zone)
        if self.worker is not None and self.worker.running and self.worker.device_index == device:
            self._apply_live_rules(flip_horizontal=enabled)

    def _update_status_banner(self, state):
        self._clear_preview_deadline()
        self.last_frame_state = None
        title, description = PREVIEW_LABELS[state]
        self.status_banner.setText(title)
        self.video_label.set_message(title, description)
        self.live_detection_pill.clear()
        self.draw_button.setChecked(False)
        self.draw_button.setEnabled(False)
        self.metrics_label.setText("Đang chờ khung hình")
        if state != "paused_safe":
            self.enroll_button.setEnabled(False)
            self._update_enroll_tooltip()

    def _clear_preview_deadline(self):
        self._preview_deadline = None
        self.preview_timer.stop()

    def _arm_preview_timer(self):
        if self._preview_deadline is None:
            return
        remaining = self._preview_deadline - time.perf_counter()
        self.preview_timer.start(max(1, math.ceil(remaining * 1000)))

    def _expire_preview(self):
        if self._preview_deadline is not None:
            if time.perf_counter() >= self._preview_deadline:
                self._update_status_banner("degraded")
            else:
                self._arm_preview_timer()

    def _apply_live_rules(self, **changes):
        if self.worker is not None and self.worker.running:
            self.worker.update_config(**changes)
            self._update_status_banner("paused_safe" if self.cover_button.isChecked() else "starting")

    def _cover_toggled(self, covered):
        self.cover_button.setText("Tiếp tục" if covered else "Che ngay")
        self.on_protection_toggled(not covered)

    def on_protection_toggled(self, enabled):
        if self.worker:
            self.worker.update_config(safe_mode=enabled)
            self._sync_output_status()
        state = "paused_safe" if not enabled else "starting" if self.worker else "stopped"
        self._update_status_banner(state)

    def _mask_override(self):
        if self.preset_combo.currentIndex() == PRESETS.index("high"):
            return "solid_mask"
        return {1: "solid_mask", 2: "gaussian_blur", 3: "mosaic"}.get(self.mask_mode_combo.currentIndex())

    def on_mask_mode_changed(self, _index):
        self._apply_live_rules(override_mask=self._mask_override(), reset_tracking=True)

    def _preset_changes(self) -> dict[str, object]:
        index = self.preset_combo.currentIndex()
        if not 0 <= index < len(PRESETS):
            return {}
        preset = self.config.get(f"privacy_presets.{PRESETS[index]}", {})
        mapping = (
            ("mask_mode", "default_mask_mode"),
            ("expand_bbox_ratio", "expand_ratio"),
            ("hold_frames", "hold_frames"),
        )
        return {arg: preset[cfg_key] for cfg_key, arg in mapping if cfg_key in preset}

    def on_preset_changed(self, index):
        if not 0 <= index < len(PRESETS):
            return
        strict = PRESETS[index] == "high"
        self.mask_mode_combo.setEnabled(not strict)
        self.phone_mask_note.setVisible(strict)
        self.mask_mode_combo.setToolTip(
            "Mức Rộng luôn phủ kín điện thoại để bảo vệ thông tin trên màn hình." if strict else ""
        )
        changes = self._preset_changes()
        if self.worker and self.worker.running:
            self._apply_live_rules(**changes, override_mask=self._mask_override(), reset_tracking=True)
        else:
            masker = self.pipeline.masker
            for key in ("default_mask_mode", "expand_ratio"):
                if key in changes:
                    setattr(masker, key, changes[key])
            if "hold_frames" in changes and hasattr(self.pipeline, "smoothing"):
                self.pipeline.smoothing.hold_frames = changes["hold_frames"]
            if hasattr(self.pipeline, "reset_tracking"):
                self.pipeline.reset_tracking()

    def on_confidence_changed(self, value):
        ratio = value / 100
        if value > 60:
            text = f"{ratio:.2f} · Ngưỡng cao dễ bỏ sót vật nhạy cảm"
        elif value < 12:
            text = f"{ratio:.2f} · Ngưỡng thấp dễ che nhầm nền"
        else:
            text = f"{ratio:.2f}"
        self.conf_val_label.setText(text)
        if hasattr(self, "reset_conf_button"):
            self.reset_conf_button.setEnabled(value != getattr(self, "_default_conf", 25))
        if self.conf_slider.isSliderDown():
            self._slider_conf_dirty = True
        else:
            self._slider_conf_dirty = False
            self._apply_live_rules(confidence=ratio)

    def _commit_slider_confidence(self):
        if getattr(self, "_slider_conf_dirty", False):
            self._slider_conf_dirty = False
            self._apply_live_rules(confidence=self.conf_slider.value() / 100)

    def on_vcam_toggled(self, checked):
        if self.worker and self.worker.running:
            self.worker.update_config(virtual_camera_enabled=checked)
            self._sync_output_status()
        elif checked:
            if not self._select_default_live_camera():
                self._render_output("stopped", "Hãy chọn nguồn camera trước khi phát.")
                return
            self.start_camera()
            if self.worker is None and not self._restart_pending:
                self._render_output("stopped")
        else:
            self._render_output("stopped")

    def _sync_output_status(self):
        if self.worker is not None:
            state, detail = self.worker.output_status
            if (state, detail) != (self._output_state, self._output_detail):
                self._render_output(state, detail)

    def _render_output(self, state, detail=""):
        self._output_state = state
        self._output_detail = detail
        title, help_text = OUTPUT_LABELS[state]
        self.vcam_status_lbl.setText(title)
        self.vcam_status_lbl.setProperty("state", state)
        style = self.vcam_status_lbl.style()
        style.unpolish(self.vcam_status_lbl)
        style.polish(self.vcam_status_lbl)
        self.output_detail.setText(detail or help_text)
        active = state in {"opening", "sending", "cover_pending", "covering", "stopping"}
        self.vcam_switch.blockSignals(True)
        self.vcam_switch.setChecked(active)
        self.vcam_switch.blockSignals(False)
        self.vcam_switch.setEnabled(state not in {"opening", "stopping"})
        self.vcam_switch.setText("Ngừng phát" if active else "Bắt đầu phát")

    def on_classes_changed(self):
        self.selected_classes = [name for name, box in self.class_checkboxes.items() if box.isChecked()]
        self._apply_live_rules(selected_classes=self.selected_classes, reset_tracking=True)

    def _face_policy(self):
        policy = self.face_combo.currentData()
        if policy is None:
            return True, True
        if policy in {(True, False), (False, True)} and not self._has_registered_face:
            return True, True
        return policy

    def on_face_config_changed(self, _index=None):
        self.update_face_status_label()
        if self.worker:
            owner, stranger = self._face_policy()
            self._apply_live_rules(mask_owner_face=owner, mask_strangers_face=stranger)

    def update_face_status_label(self):
        samples = self.pipeline.face_recognizer.registered_embeddings
        self._has_registered_face = any(sample is not None for sample in samples)
        message = "Đã lưu mẫu trên máy" if self._has_registered_face else "Chưa có mẫu khuôn mặt"
        if not self._verification_enabled:
            message = "Gói này hỗ trợ che mọi khuôn mặt bằng YuNet."
        elif not self._has_registered_face and self.face_combo.currentData() in {(True, False), (False, True)}:
            message = "Chưa có mẫu. Đang dùng quy tắc che mọi khuôn mặt."
        self.face_status_lbl.setText(message)
        if hasattr(self, "remove_face_button"):
            can_delete = (
                hasattr(self.pipeline.face_recognizer, "delete_registered_faces")
                and self._has_registered_face
            )
            self.remove_face_button.setEnabled(can_delete)
            self.remove_face_button.setToolTip(
                "Xóa mẫu khuôn mặt đã mã hóa khỏi máy này."
                if self._has_registered_face
                else "Chưa có mẫu khuôn mặt được lưu trên máy."
            )

    def _confirm_action(self, title: str, text: str, confirm_label: str = "Đồng ý") -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(title)
        box.setText(text)
        accept_btn = QPushButton(confirm_label)
        accept_btn.setObjectName("primary_action")
        box.addButton(accept_btn, QMessageBox.ButtonRole.AcceptRole)
        cancel_btn = box.addButton("Hủy", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(accept_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()
        return box.clickedButton() is accept_btn

    @contextmanager
    def _temporary_cover(self):
        was_covered = self.cover_button.isChecked()
        try:
            if not was_covered and self.worker is not None:
                self.cover_button.setChecked(True)
            yield
        finally:
            if not was_covered and self.worker is not None and self.worker.running:
                self.cover_button.setChecked(False)

    def on_enroll_clicked(self):
        if not self._verification_enabled or self.worker is None or not self.worker.running:
            return
        if not self._confirm_action(
            "Đăng ký khuôn mặt",
            "Ứng dụng sẽ lưu mẫu đặc trưng khuôn mặt đã mã hóa trên máy. "
            "Bạn có thể xóa mẫu bất cứ lúc nào. Bạn đồng ý đăng ký?",
        ):
            return
        worker = self.worker
        if worker is None or not worker.running:
            return
        dialog = None
        connected = False
        try:
            with self._temporary_cover():
                dialog = FaceEnrollmentDialog(worker, self)
                worker.enroll_result.connect(dialog.on_enroll_result)
                if hasattr(worker, "enroll_preview"):
                    worker.enroll_preview.connect(dialog.on_preview_frame)
                worker.finished.connect(dialog.reject)
                connected = True
                if worker.running:
                    dialog.exec()
                else:
                    dialog.reject()
        finally:
            if connected and dialog is not None:
                pairs = [
                    (worker.enroll_result, dialog.on_enroll_result),
                    (worker.finished, dialog.reject),
                ]
                if hasattr(worker, "enroll_preview"):
                    pairs.append((worker.enroll_preview, dialog.on_preview_frame))
                for sig, slot in pairs:
                    try:
                        sig.disconnect(slot)
                    except (RuntimeError, TypeError):
                        pass
            if dialog is not None:
                dialog.close()
                dialog.deleteLater()
            self.on_face_config_changed()

    def on_reset_face_clicked(self):
        if not self._confirm_action("Xóa mẫu khuôn mặt", "Xóa mẫu đã lưu trên máy này?", "Xóa mẫu"):
            return
        try:
            with self._temporary_cover():
                removed = (
                    self.worker.delete_face_template() if self.worker
                    else self.pipeline.face_recognizer.delete_registered_faces()
                )
        except OSError:
            logger.exception("Cannot delete local face template")
            self.status_bar.showMessage("Không xóa được tệp mẫu. Hãy kiểm tra quyền truy cập.", 5000)
            return
        self.on_face_config_changed()
        self.status_bar.showMessage("Đã xóa mẫu" if removed else "Chưa có mẫu để xóa", 5000)

    @property
    def zone(self):
        if self._source_zone is not None:
            zone = rotate_zone(self._source_zone, self._source_rotation)
            return mirror_zone(zone) if self._source_flipped else zone
        return None

    def _load_camera_settings(self):
        device = self.camera_combo.currentData()
        self._source_zone = self.preferences.load_zone(device)
        self._source_rotation = 0
        self._source_flipped = self.preferences.load_horizontal_flip(
            device, default=default_horizontal_flip(self._camera_devices.get(device)),
        )
        self.flip_checkbox.blockSignals(True)
        self.flip_checkbox.setChecked(self._source_flipped)
        self.flip_checkbox.blockSignals(False)
        self.flip_checkbox.setEnabled(isinstance(device, str))
        self._update_zone_label()

    def _update_zone_label(self):
        current = self.zone
        self.video_label.set_saved_zone(current)
        if current:
            status = "Đã lưu cho nguồn này"
        elif isinstance(self.camera_combo.currentData(), str) and self.preferences.has_legacy_camera_zones():
            status = "Hãy đặt lại vùng che từng lưu theo số thứ tự camera ở bản cũ."
        else:
            status = "Chưa đặt vùng che"
        self.zone_status.setText(status)
        self.clear_zone_button.setEnabled(current is not None)

    def _on_draw_toggled(self, drawing: bool):
        self.draw_button.setText("Hủy vẽ" if drawing else "Vẽ vùng che")
        self.video_label.set_drawing(drawing)

    def _set_zone(self, box, *, preview_orientation=None):
        was_set = self._source_zone is not None
        self.draw_button.setChecked(False)
        rotation, flipped = preview_orientation or (self._source_rotation, self._source_flipped)
        if box is not None:
            box = rotate_zone(mirror_zone(box) if flipped else tuple(box), -rotation % 360)
        self._source_zone = box
        self.preferences.save_zone(self.camera_combo.currentData(), self._source_zone)
        self._update_zone_label()
        if self.worker and self.worker.device_index == self.camera_combo.currentData():
            self._apply_live_rules(fixed_zones=[self._source_zone] if self._source_zone else [])
        if hasattr(self, "status_bar"):
            if box is not None:
                self.status_bar.showMessage("Đã lưu vùng che cố định", 4000)
            elif was_set:
                self.status_bar.showMessage("Đã xóa vùng che cố định", 4000)

    def _create_zone_dialog(self):
        device = self.camera_combo.currentData()
        orientation = (self._source_rotation, self._source_flipped)
        dialog = QDialog(self)
        dialog.setWindowTitle("Tọa độ vùng che")
        dialog.setMinimumWidth(300)
        form = QFormLayout(dialog)
        form.setContentsMargins(18, 16, 18, 16)
        form.setSpacing(10)
        fields = []
        for title, value in zip(("Trái", "Trên", "Phải", "Dưới"), self.zone or (0.2, 0.2, 0.8, 0.8), strict=True):
            field = QSpinBox()
            field.setRange(0, 100)
            field.setSuffix(" %")
            field.setValue(round(100 * value))
            fields.append(field)
            form.addRow(title, field)
        message = label("", "muted", wrap=True)
        form.addRow(message)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        save_btn = buttons.button(QDialogButtonBox.StandardButton.Save)
        save_btn.setText("Lưu")
        save_btn.setObjectName("primary_action")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Hủy")
        form.addRow(buttons)

        def save():
            if self.camera_combo.currentData() != device:
                dialog.reject()
                return
            left, top, right, bottom = (field.value() / 100 for field in fields)
            if left >= right or top >= bottom:
                message.setText("Cạnh trái và trên phải nhỏ hơn cạnh phải và dưới.")
                return
            self._set_zone((left, top, right, bottom), preview_orientation=orientation)
            dialog.accept()

        buttons.accepted.connect(save)
        buttons.rejected.connect(dialog.reject)
        return dialog

    def _edit_zone(self):
        self._create_zone_dialog().exec()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self.draw_button.isChecked():
            self.draw_button.setChecked(False)
            event.accept()
            return
        super().keyPressEvent(event)

    _CANONICAL_FACE_POLICIES = ((True, True), (False, True), (True, False), (False, False))

    def _find_face_policy_index(self, target_policy) -> int:
        for idx in range(self.face_combo.count()):
            if self.face_combo.itemData(idx) == target_policy:
                return idx
        return -1

    def _current_profile(self):
        policy = self.face_combo.currentData()
        face_idx = (
            self._CANONICAL_FACE_POLICIES.index(policy)
            if policy in self._CANONICAL_FACE_POLICIES
            else 0
        )
        return DesktopProfile(
            confidence=self.conf_slider.value(),
            mask_mode=self.mask_mode_combo.currentIndex(),
            preset=self.preset_combo.currentIndex(),
            face_mode=face_idx,
            selected_classes=tuple(self.selected_classes),
        )

    def _load_settings(self):
        profile = self.preferences.load_profile(self._current_profile())
        self.conf_slider.setValue(profile.confidence)
        self.mask_mode_combo.setCurrentIndex(profile.mask_mode)
        self.preset_combo.setCurrentIndex(profile.preset)
        desired_policy = (
            self._CANONICAL_FACE_POLICIES[profile.face_mode]
            if 0 <= profile.face_mode < len(self._CANONICAL_FACE_POLICIES)
            else (True, True)
        )
        combo_idx = self._find_face_policy_index(desired_policy)
        if combo_idx < 0:
            combo_idx = max(0, self._find_face_policy_index((True, True)))
        self.face_combo.setCurrentIndex(combo_idx)
        if profile.selected_classes is not None:
            for name, box in self.class_checkboxes.items():
                if box.isEnabled():
                    box.setChecked(name in profile.selected_classes)
        self.on_preset_changed(self.preset_combo.currentIndex())

    def _save_settings(self):
        self.preferences.save_profile(self._current_profile())

    def closeEvent(self, event):
        if self.worker is not None:
            self._closing = True
            self._stop_camera()
            event.ignore()
            return
        self._save_settings()
        event.accept()
