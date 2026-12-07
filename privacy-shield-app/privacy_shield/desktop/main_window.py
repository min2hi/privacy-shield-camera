"""Privacy Shield Camera desktop studio."""

from __future__ import annotations

import math
import time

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
from privacy_shield.desktop.camera_source import QtCameraSource, camera_id, default_horizontal_flip
from privacy_shield.desktop.camera_worker import CameraWorker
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
    "stopped": ("Chưa phát", "Chọn Bắt đầu phát để mở camera ảo."),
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
        outer.setContentsMargins(24, 20, 24, 18)
        outer.setSpacing(18)

        brand = QHBoxLayout()
        brand.addWidget(label("◆", "brand_mark"))
        brand.addWidget(label("Privacy Shield Camera", "brand"))
        brand.addStretch()
        brand.addWidget(label("Xử lý tại máy", "local_badge"))
        outer.addLayout(brand)

        body = QHBoxLayout()
        body.setSpacing(18)
        outer.addLayout(body, 1)
        left = QVBoxLayout()
        left.setSpacing(12)
        body.addLayout(left, 1)

        toolbar = QHBoxLayout()
        toolbar.addWidget(label("Camera", "page_title"))
        toolbar.addStretch()
        self.camera_combo = QComboBox()
        self.camera_combo.setAccessibleName("Nguồn camera")
        toolbar.addWidget(self.camera_combo)
        self.camera_button = QPushButton("Mở camera")
        self.camera_button.clicked.connect(self._toggle_camera)
        toolbar.addWidget(self.camera_button)
        left.addLayout(toolbar)

        monitor, monitor_layout = panel("monitor")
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
        self.cover_button.setToolTip("Che toàn bộ hình ảnh · Ctrl+Shift+P")
        self.cover_button.toggled.connect(self._cover_toggled)
        footer.addWidget(self.cover_button)
        monitor_layout.addLayout(footer)
        left.addWidget(monitor, 1)
        shortcut = QShortcut(QKeySequence("Ctrl+Shift+P"), self)
        shortcut.activated.connect(self.cover_button.click)

        right = QVBoxLayout()
        right.setSpacing(12)
        body.addLayout(right)
        output_panel, output = panel()
        output_panel.setFixedWidth(306)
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
        tabs.setFixedWidth(306)
        tabs.addTab(self._build_rules(), "Quy tắc")
        tabs.addTab(self._build_diagnostics(), "Chẩn đoán")
        right.addWidget(tabs, 1)
        self.status_bar = self.statusBar()
        self.status_bar.setSizeGripEnabled(False)
        self.status_bar.showMessage("Sẵn sàng")

    def _build_rules(self):
        contents = QWidget()
        contents.setObjectName("tab_contents")
        layout = QVBoxLayout(contents)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(9)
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
        self.face_combo.setCurrentIndex(max(0, self.face_combo.findData(desired)))
        face_available = getattr(self.pipeline, "face_rec_enabled", True)
        self.face_combo.setEnabled(face_available)
        self.face_combo.currentIndexChanged.connect(self.on_face_config_changed)
        layout.addWidget(self.face_combo)
        self.face_status_lbl = label("", "muted", wrap=True)
        layout.addWidget(self.face_status_lbl)
        self.update_face_status_label()
        face_buttons = QHBoxLayout()
        self.enroll_button = QPushButton("Đăng ký mẫu")
        self.enroll_button.setEnabled(False)
        self.enroll_button.setVisible(self._verification_enabled)
        self.enroll_button.clicked.connect(self.on_enroll_clicked)
        face_buttons.addWidget(self.enroll_button)
        remove = QPushButton("Xóa mẫu")
        remove.clicked.connect(self.on_reset_face_clicked)
        remove.setEnabled(hasattr(self.pipeline.face_recognizer, "delete_registered_faces"))
        face_buttons.addWidget(remove)
        layout.addLayout(face_buttons)

        layout.addSpacing(8)
        layout.addWidget(label("Đối tượng nhạy cảm", "section_title"))
        supported = self.pipeline.detector.supported_class_names
        experimental = getattr(self.pipeline.detector, "experimental_class_names", ())
        self.class_checkboxes = {}
        for name, title in CLASS_NAMES.items():
            if name not in self.config.get("model.class_mask_presets", {}):
                continue
            suffix = " · Chưa khả dụng" if name not in supported else " · Thử nghiệm" if name in experimental else ""
            box = QCheckBox(title + suffix)
            box.setEnabled(name in supported)
            box.setChecked(name in supported)
            box.toggled.connect(self.on_classes_changed)
            layout.addWidget(box)
            self.class_checkboxes[name] = box
        self.on_classes_changed()

        layout.addSpacing(8)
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
        self.draw_button = QPushButton("Vẽ vùng che")
        self.draw_button.setToolTip("Kéo trên hình xem trước để đặt vùng che cho camera đang chọn.")
        self.draw_button.setCheckable(True)
        self.draw_button.setEnabled(False)
        self.draw_button.toggled.connect(self.video_label.set_drawing)
        zone_buttons.addWidget(self.draw_button)
        coordinates = QPushButton("Tọa độ…")
        coordinates.clicked.connect(self._edit_zone)
        zone_buttons.addWidget(coordinates)
        self.clear_zone_button = QPushButton("Xóa")
        self.clear_zone_button.clicked.connect(lambda: self._set_zone(None))
        zone_buttons.addWidget(self.clear_zone_button)
        layout.addLayout(zone_buttons)
        layout.addStretch()

        return scroll_panel(contents)

    def _build_diagnostics(self):
        contents = QWidget()
        contents.setObjectName("tab_contents")
        layout = QVBoxLayout(contents)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        self.metrics_label = label("Đang chờ khung hình", "metrics", wrap=True)
        layout.addWidget(self.metrics_label)
        self.flip_checkbox = QCheckBox("Sửa ảnh bị lật trái–phải")
        self.flip_checkbox.setToolTip("Áp dụng cho ảnh xem trước và camera ảo. Dùng chữ in để kiểm tra chiều ảnh.")
        self.flip_checkbox.toggled.connect(self._on_flip_changed)
        layout.addWidget(self.flip_checkbox)
        manifest = getattr(self.pipeline.detector, "manifest", None)
        if manifest is not None:
            bundle = "Model đã đánh giá" if manifest.status == "validated" else "Model phát triển"
            layout.addWidget(label(bundle, "section_title"))
            layout.addWidget(label(manifest.source, "muted", wrap=True))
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
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(1, 99)
        self.conf_slider.setAccessibleName("Ngưỡng phát hiện vật thể")
        self.conf_slider.setValue(round(self.config.get("model.confidence", 0.25) * 100))
        self.conf_val_label = label("", "muted")
        self.conf_slider.valueChanged.connect(self.on_confidence_changed)
        self.on_confidence_changed(self.conf_slider.value())
        layout.addWidget(self.conf_slider)
        layout.addWidget(self.conf_val_label)
        layout.addStretch()
        return scroll_panel(contents)

    def _refresh_cameras(self, *, initial=False, demo=False):
        devices = QMediaDevices.videoInputs()
        self._camera_devices = {camera_id(device): device for device in devices if bytes(device.id())}
        selected = self.camera_combo.currentData()
        if initial:
            selected = self.preferences.load_camera()
            configured = int(self.config.get("camera.device_index", 0))
            if demo or configured == DEMO_DEVICE:
                selected = DEMO_DEVICE
            elif selected is None and 0 <= configured < len(devices):
                selected = camera_id(devices[configured])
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

    def start_camera(self):
        if self._closing:
            return
        if self.worker is not None:
            self._restart_pending = True
            self._stop_camera()
            return
        device = self.camera_combo.currentData()
        if device is None:
            return
        source = None
        if device != DEMO_DEVICE:
            camera = self._camera_devices.get(device)
            if camera is None:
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
        publish = self._auto_publish or self.vcam_switch.isChecked()
        self._auto_publish = False
        worker.update_config(
            safe_mode=not self.cover_button.isChecked(),
            override_mask=self._mask_override(),
            confidence=self.conf_slider.value() / 100,
            mask_owner_face=owner,
            mask_strangers_face=stranger,
            virtual_camera_enabled=publish,
            fixed_zones=[self._source_zone] if self._source_zone else [],
            flip_horizontal=self._source_flipped,
        )
        self.camera_button.setText("Tắt camera")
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

    def _toggle_camera(self):
        if self.worker is None:
            self.start_camera()
        else:
            self._restart_pending = False
            self._stop_camera()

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
        self.draw_button.setEnabled(False)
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
        if self.worker is not None and self.worker.running and self.worker.device_index == device:
            self._apply_live_rules(flip_horizontal=enabled)
        else:
            self._source_flipped = enabled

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

    def _clear_preview_deadline(self):
        self._preview_deadline = None
        self.preview_timer.stop()

    def _arm_preview_timer(self):
        remaining = self._preview_deadline - time.perf_counter()
        self.preview_timer.start(max(1, math.ceil(remaining * 1000)))

    def _expire_preview(self):
        if self._preview_deadline is not None:
            if time.perf_counter() >= self._preview_deadline:
                self._update_status_banner("degraded")
            else:
                self._arm_preview_timer()

    def _apply_live_rules(self, **changes):
        if self.worker:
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

    def on_preset_changed(self, index):
        if not 0 <= index < len(PRESETS):
            return
        preset = self.config.get(f"privacy_presets.{PRESETS[index]}", {})
        strict = PRESETS[index] == "high"
        self.mask_mode_combo.setEnabled(not strict)
        self.phone_mask_note.setVisible(strict)
        self.mask_mode_combo.setToolTip(
            "Mức Rộng luôn phủ kín điện thoại để bảo vệ thông tin trên màn hình." if strict else ""
        )
        changes = {}
        for config_name, argument in (
            ("mask_mode", "default_mask_mode"),
            ("expand_bbox_ratio", "expand_ratio"),
            ("hold_frames", "hold_frames"),
        ):
            if config_name in preset:
                changes[argument] = preset[config_name]
        if self.worker:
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
        self.conf_val_label.setText(f"{value / 100:.2f}")
        self._apply_live_rules(confidence=value / 100)

    def on_vcam_toggled(self, checked):
        if self.worker and self.worker.running:
            self.worker.update_config(virtual_camera_enabled=checked)
            self._sync_output_status()
        elif checked:
            self.start_camera()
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

    def on_enroll_clicked(self):
        from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog

        if not self._verification_enabled or self.worker is None or not self.worker.running:
            return
        answer = QMessageBox.question(
            self, "Đăng ký khuôn mặt",
            "Ứng dụng sẽ lưu mẫu đặc trưng khuôn mặt đã mã hóa trên máy. Bạn có thể xóa mẫu bất cứ lúc nào. Bạn đồng ý đăng ký?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.cover_button.setChecked(True)
        worker = self.worker
        if worker is None or not worker.running:
            return
        dialog = FaceEnrollmentDialog(worker, self)
        worker.enroll_result.connect(dialog.on_enroll_result)
        worker.finished.connect(dialog.reject)
        dialog.exec()
        if worker is self.worker:
            worker.enroll_result.disconnect(dialog.on_enroll_result)
            worker.finished.disconnect(dialog.reject)
        dialog.deleteLater()
        self.on_face_config_changed()

    def on_reset_face_clicked(self):
        answer = QMessageBox.question(self, "Xóa mẫu khuôn mặt", "Xóa mẫu đã lưu trên máy này?")
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.cover_button.setChecked(True)
        try:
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
        if self.zone:
            status = "Đã lưu cho nguồn này"
        elif isinstance(self.camera_combo.currentData(), str) and self.preferences.has_legacy_camera_zones():
            status = "Hãy đặt lại vùng che từng lưu theo số thứ tự camera ở bản cũ."
        else:
            status = "Chưa đặt vùng che"
        self.zone_status.setText(status)
        self.clear_zone_button.setEnabled(self.zone is not None)

    def _set_zone(self, box, *, preview_orientation=None):
        self.draw_button.setChecked(False)
        rotation, flipped = preview_orientation or (self._source_rotation, self._source_flipped)
        if box is not None:
            box = rotate_zone(mirror_zone(box) if flipped else tuple(box), -rotation % 360)
        self._source_zone = box
        self.preferences.save_zone(self.camera_combo.currentData(), self._source_zone)
        self._update_zone_label()
        if self.worker and self.worker.device_index == self.camera_combo.currentData():
            self._apply_live_rules(fixed_zones=[self._source_zone] if self._source_zone else [])

    def _edit_zone(self):
        device = self.camera_combo.currentData()
        orientation = (self._source_rotation, self._source_flipped)
        dialog = QDialog(self)
        dialog.setWindowTitle("Tọa độ vùng che")
        form = QFormLayout(dialog)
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
        dialog.exec()

    def _current_profile(self):
        return DesktopProfile(
            confidence=self.conf_slider.value(),
            mask_mode=self.mask_mode_combo.currentIndex(),
            preset=self.preset_combo.currentIndex(),
            face_mode=self.face_combo.currentIndex(),
            selected_classes=tuple(self.selected_classes),
        )

    def _load_settings(self):
        profile = self.preferences.load_profile(self._current_profile())
        self.conf_slider.setValue(profile.confidence)
        self.mask_mode_combo.setCurrentIndex(profile.mask_mode)
        self.preset_combo.setCurrentIndex(profile.preset)
        self.face_combo.setCurrentIndex(profile.face_mode)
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
