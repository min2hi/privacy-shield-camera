"""Application brand icon loading and Windows Taskbar identity helpers."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap

APP_USER_MODEL_ID = "PrivacyShield.PrivacyShieldCamera.Desktop.1"


def configure_windows_app_id() -> None:
    """Assign an explicit AppUserModelID so Windows Taskbar uses our icon instead of python.exe."""
    if sys.platform != "win32":
        return
    try:
        shell32 = getattr(ctypes, "windll", None)
        if shell32 is not None:
            shell32.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except (AttributeError, OSError):
        pass


def resolve_assets_dir() -> Path:
    """Locate the bundled assets directory across source checkouts and PyInstaller builds."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets")
    exe_dir = Path(sys.executable).resolve().parent
    candidates.extend((
        exe_dir / "_internal" / "assets",
        exe_dir / "assets",
        Path(__file__).resolve().parents[2] / "assets",
    ))
    for folder in candidates:
        if (folder / "app_icon.ico").is_file() or (folder / "app_icon.svg").is_file():
            return folder
    return candidates[-1]


def app_icon_ico_path() -> Path:
    return resolve_assets_dir() / "app_icon.ico"


def app_icon_svg_path() -> Path:
    return resolve_assets_dir() / "app_icon.svg"


def load_app_icon() -> QIcon:
    """Load the multi-resolution Windows application icon with SVG fallback."""
    ico_path = app_icon_ico_path()
    if ico_path.is_file():
        icon = QIcon(str(ico_path))
        if not icon.isNull():
            return icon
    svg_path = app_icon_svg_path()
    if svg_path.is_file():
        return QIcon(str(svg_path))
    return QIcon()


def brand_header_pixmap(size_px: int = 26, device_pixel_ratio: float = 2.0) -> QPixmap:
    """Render a crisp High-DPI brand mark pixmap for the top-left studio header."""
    dpr = max(1.0, float(device_pixel_ratio))
    target_px = max(16, round(size_px * dpr))
    svg_path = app_icon_svg_path()
    if svg_path.is_file():
        try:
            from PySide6.QtSvg import QSvgRenderer

            renderer = QSvgRenderer(str(svg_path))
            if renderer.isValid():
                image = QImage(target_px, target_px, QImage.Format.Format_ARGB32_Premultiplied)
                image.fill(Qt.GlobalColor.transparent)
                painter = QPainter(image)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                renderer.render(painter, QRectF(0, 0, target_px, target_px))
                painter.end()
                pixmap = QPixmap.fromImage(image)
                pixmap.setDevicePixelRatio(dpr)
                return pixmap
        except ImportError:
            pass

    icon = load_app_icon()
    if not icon.isNull():
        return icon.pixmap(QSize(size_px, size_px), dpr)
    return QPixmap()
