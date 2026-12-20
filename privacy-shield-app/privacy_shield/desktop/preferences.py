"""Persist the desktop profile while keeping the existing settings keys."""

import json
from dataclasses import dataclass

from PySide6.QtCore import QSettings


@dataclass(frozen=True)
class DesktopProfile:
    confidence: int
    mask_mode: int
    preset: int
    face_mode: int
    selected_classes: tuple[str, ...] | None


class DesktopPreferences:
    def __init__(self, settings: QSettings):
        self.settings = settings

    def _number(self, key: str, default: int, maximum: int, minimum: int = 0) -> int:
        try:
            value = int(self.settings.value(key, default))  # type: ignore[call-overload]
        except (TypeError, ValueError):
            return default
        return value if minimum <= value <= maximum else default

    def load_profile(self, defaults: DesktopProfile) -> DesktopProfile:
        classes = self.settings.value("policy/v2/selected_classes")
        return DesktopProfile(
            confidence=self._number("confidence", defaults.confidence, 99, minimum=1),
            mask_mode=self._number("mask_mode_index", defaults.mask_mode, 3),
            preset=self._number("preset_index", defaults.preset, 2),
            face_mode=self._number("policy/v2/face_mode_index", defaults.face_mode, 3),
            selected_classes=tuple(classes) if isinstance(classes, list) else defaults.selected_classes,
        )

    def save_profile(self, profile: DesktopProfile) -> None:
        self.settings.setValue("confidence", profile.confidence)
        self.settings.setValue("mask_mode_index", profile.mask_mode)
        self.settings.setValue("preset_index", profile.preset)
        self.settings.setValue("policy/v2/face_mode_index", profile.face_mode)
        if profile.selected_classes is not None:
            self.settings.setValue("policy/v2/selected_classes", list(profile.selected_classes))
        self.settings.sync()

    def load_camera(self) -> str | None:
        identifier = self.settings.value("camera/device_id")
        return identifier if isinstance(identifier, str) else None

    def save_camera(self, identifier: str | int | None):
        if isinstance(identifier, str):
            self.settings.setValue("camera/device_id", identifier)

    def load_horizontal_flip(self, identifier: str | int | None, default: bool = False) -> bool:
        if isinstance(identifier, str):
            return bool(self.settings.value(f"camera/flip_horizontal/{identifier}", default, type=bool))
        return False

    def save_horizontal_flip(self, identifier: str, enabled: bool):
        self.settings.setValue(f"camera/flip_horizontal/{identifier}", enabled)
        self.settings.sync()

    def has_legacy_camera_zones(self) -> bool:
        for key in self.settings.allKeys():
            if key.startswith("zones/") and key.removeprefix("zones/").isdigit():
                if self.settings.value(key, "null", type=str) != "null":
                    return True
        return False

    @staticmethod
    def _zone_key(identifier: str | int | None) -> str | None:
        if identifier == -1:
            return "zones/-1"
        if isinstance(identifier, str):
            return f"zones/by_device/{identifier}"
        return None

    def load_zone(self, identifier: str | int | None) -> tuple[float, float, float, float] | None:
        key = self._zone_key(identifier)
        if key is None:
            return None
        try:
            value = json.loads(str(self.settings.value(key, "null", type=str)))
            if not isinstance(value, list):
                return None
            left, top, right, bottom = map(float, value)
        except (TypeError, ValueError):
            return None
        if 0 <= left < right <= 1 and 0 <= top < bottom <= 1:
            return left, top, right, bottom
        return None

    def save_zone(self, identifier: str | int | None, zone: tuple[float, float, float, float] | None) -> None:
        key = self._zone_key(identifier)
        if key is not None:
            self.settings.setValue(key, json.dumps(zone))
            self.settings.sync()
