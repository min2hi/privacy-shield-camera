"""Presentation logic for the desktop studio, free of Qt so it can be unit-tested.

``MainWindow`` is the controller; it asks these functions what to show and which
pipeline changes a control implies, then applies the answer to widgets.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CLASS_NAMES: dict[str, str] = {
    "cell phone": "Điện thoại",
    "qr_code": "Mã QR",
    "id_card": "Giấy tờ định danh",
    "credit_card": "Thẻ thanh toán",
    "receipt": "Hóa đơn",
    "document": "Tài liệu",
    "smartphone_screen": "Màn hình điện thoại",
}
OUTPUT_LABELS: dict[str, tuple[str, str]] = {
    "stopped": ("Chưa phát", "Bấm Bắt đầu phát để truyền hình đã xử lý sang camera ảo."),
    "opening": ("Đang mở camera ảo", "Đang chờ backend nhận khung hình đầu tiên."),
    "sending": ("Đang gửi hình đã xử lý", "Chọn camera ảo của backend trong Zoom, Teams hoặc OBS."),
    "cover_pending": ("Đang yêu cầu che", "Chờ camera ảo xác nhận đã nhận màn hình che."),
    "covering": ("Đang gửi màn hình che", "Camera ảo đã nhận màn hình che."),
    "stopping": ("Đang dừng camera ảo", "Đang gửi màn hình che trước khi đóng."),
    "error": ("Camera ảo gặp lỗi", "Kiểm tra cấu hình backend."),
}
OUTPUT_ACTIVE_STATES = frozenset({"opening", "sending", "cover_pending", "covering", "stopping"})
PREVIEW_LABELS: dict[str, tuple[str, str]] = {
    "stopped": ("Camera đang tắt", "Mở camera hoặc chọn Cảnh kiểm thử."),
    "starting": ("Đang chuẩn bị hình ảnh", "Chờ khung hình đầu tiên theo quy tắc mới."),
    "protected": ("Đang xử lý", ""),
    "paused_safe": ("Màn hình che đang bật", "Chọn Tiếp tục để trở lại hình ảnh đã xử lý."),
    "degraded": ("Đang hiển thị màn hình che", "Khung hình vượt thời gian chờ hoặc thiếu quy tắc."),
    "error": ("Nguồn hình gặp lỗi", "Kiểm tra camera rồi thử mở lại."),
}
PRESETS: tuple[str, ...] = ("low", "medium", "high")
PRESET_TITLES: tuple[str, ...] = ("Hẹp", "Tiêu chuẩn", "Rộng")
MASK_MODE_TITLES: tuple[str, ...] = ("Theo cấu hình", "Phủ kín", "Làm mờ", "Mosaic")
# (combo title, (mask_owner, mask_strangers), needs face verification) in persisted profile order.
FACE_POLICY_ITEMS: tuple[tuple[str, tuple[bool, bool], bool], ...] = (
    ("Che mọi khuôn mặt", (True, True), False),
    ("Chỉ hiện người đã đăng ký", (False, True), True),
    ("Che người đã đăng ký", (True, False), True),
    ("Tắt che khuôn mặt", (False, False), False),
)
CANONICAL_FACE_POLICIES: tuple[tuple[bool, bool], ...] = tuple(policy for _, policy, _ in FACE_POLICY_ITEMS)
_MASK_MODE_BY_INDEX = {1: "solid_mask", 2: "gaussian_blur", 3: "mosaic"}
_PRESET_KEYS = (("mask_mode", "default_mask_mode"), ("expand_bbox_ratio", "expand_ratio"), ("hold_frames", "hold_frames"))


def mask_override(preset_index: int, mask_mode_index: int) -> str | None:
    """The "Rộng" preset always fully covers phones; otherwise honour the user's choice."""
    if preset_index == PRESETS.index("high"):
        return "solid_mask"
    return _MASK_MODE_BY_INDEX.get(mask_mode_index)


def preset_changes(presets: Mapping[str, Any], preset_index: int) -> dict[str, object]:
    """Translate a preset combo index into pipeline keyword changes."""
    if not 0 <= preset_index < len(PRESETS):
        return {}
    preset = presets.get(PRESETS[preset_index], {}) or {}
    return {arg: preset[key] for key, arg in _PRESET_KEYS if key in preset}


def confidence_hint(value: int) -> str:
    ratio = value / 100
    if value > 60:
        return f"{ratio:.2f} · Ngưỡng cao dễ bỏ sót vật nhạy cảm"
    if value < 12:
        return f"{ratio:.2f} · Ngưỡng thấp dễ che nhầm nền"
    return f"{ratio:.2f}"


def effective_face_policy(policy: tuple[bool, bool] | None, has_registered_face: bool) -> tuple[bool, bool]:
    """Owner-dependent policies fall back to masking everyone until a template exists."""
    if policy is None:
        return True, True
    if policy in {(True, False), (False, True)} and not has_registered_face:
        return True, True
    return policy


def face_status_text(*, verification_enabled: bool, has_registered_face: bool, policy: Any) -> str:
    if not verification_enabled:
        return "Gói này hỗ trợ che mọi khuôn mặt bằng YuNet."
    if not has_registered_face and policy in {(True, False), (False, True)}:
        return "Chưa có mẫu. Đang dùng quy tắc che mọi khuôn mặt."
    return "Đã lưu mẫu trên máy" if has_registered_face else "Chưa có mẫu khuôn mặt"


def detection_summary(metrics: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(pill_text, metrics_text)`` for a processed frame."""
    protected = metrics.get("state") == "protected"
    count = metrics.get("detected_count", 0)
    zones = metrics.get("fixed_zone_count", 0)
    pill = f"{count} vùng phát hiện  ·  {zones} vùng cố định" if protected else ""
    classes = {item["class_name"] for item in metrics.get("detections", ())}
    labels = sorted("Khuôn mặt" if name == "face" else CLASS_NAMES.get(name, name) for name in classes)
    if zones:
        labels.append("Vùng che cố định")
    active = f"\nĐang che: {', '.join(labels)}" if protected and labels else ""
    text = (
        f"{metrics.get('fps', 0):.1f} FPS xử lý\n"
        f"{metrics.get('latency_ms', 0):.1f} ms xử lý mỗi khung\n"
        f"{metrics.get('capture_to_preview_ms', 0):.1f} ms từ nhận khung đến xử lý xong{active}"
    )
    return pill, text


def class_checkbox_title(name: str, *, supported: bool, experimental: bool) -> str:
    suffix = " · Chưa khả dụng" if not supported else " · Thử nghiệm" if experimental else ""
    return CLASS_NAMES.get(name, name) + suffix


def zone_from_percent(values: tuple[int, int, int, int]) -> tuple[float, float, float, float] | None:
    """Validate spin-box percentages; ``None`` when the rectangle is empty or inverted."""
    left, top, right, bottom = (value / 100 for value in values)
    if left >= right or top >= bottom:
        return None
    return left, top, right, bottom
