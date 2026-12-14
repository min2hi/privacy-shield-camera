"""Visual styles shared by the desktop camera workspace."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np


def _ensure_ui_icons() -> tuple[str, str, str]:
    icon_dir = Path(tempfile.gettempdir()) / "privacy_shield_ui_icons"
    icon_dir.mkdir(parents=True, exist_ok=True)
    check_path = icon_dir / "check_v2.png"
    chevron_path = icon_dir / "chevron_v2.png"
    chevron_up_path = icon_dir / "chevron_up_v2.png"

    if not check_path.is_file():
        canvas = np.zeros((32, 32, 4), dtype=np.uint8)
        pts = np.array([[7, 17], [13, 23], [25, 10]], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=False, color=(18, 36, 26, 255), thickness=4, lineType=cv2.LINE_AA)
        cv2.imwrite(str(check_path), canvas)

    if not chevron_path.is_file():
        canvas = np.zeros((28, 28, 4), dtype=np.uint8)
        pts = np.array([[7, 11], [14, 18], [21, 11]], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=False, color=(198, 224, 210, 240), thickness=3, lineType=cv2.LINE_AA)
        cv2.imwrite(str(chevron_path), canvas)

    if not chevron_up_path.is_file():
        canvas = np.zeros((28, 28, 4), dtype=np.uint8)
        pts = np.array([[7, 17], [14, 10], [21, 17]], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=False, color=(198, 224, 210, 240), thickness=3, lineType=cv2.LINE_AA)
        cv2.imwrite(str(chevron_up_path), canvas)

    return check_path.as_posix(), chevron_path.as_posix(), chevron_up_path.as_posix()


_CHECK_ICON, _CHEVRON_ICON, _CHEVRON_UP_ICON = _ensure_ui_icons()

APP_STYLE = f"""
QWidget {{ color: #e9f2ee; font-family: "Segoe UI"; font-size: 10pt; }}
QWidget#workspace, QMainWindow, QDialog {{ background: #111b18; }}
QFrame#panel, QFrame#monitor {{
    background: #172420; border: 1px solid #2e433a; border-radius: 14px;
}}
QWidget#tab_contents, QScrollArea {{ background: transparent; border: none; }}
QLabel {{ background: transparent; }}
QLabel#brand_mark {{ color: #9fe0bc; font-size: 15pt; padding-right: 4px; }}
QLabel#brand {{ font-size: 13.5pt; font-weight: 650; letter-spacing: 0.2px; }}
QLabel#section_title {{ font-size: 10.5pt; font-weight: 650; color: #eef6f2; }}
QLabel#local_badge, QLabel#preview_state {{
    color: #c6ded2; background: #22362e; border: 1px solid #355043; border-radius: 9px;
    padding: 4px 11px; font-size: 9.5pt; font-weight: 600;
}}
QLabel#muted {{ color: #a7beb3; font-size: 9.5pt; }}
QLabel#metrics {{
    color: #bed6c9; padding: 10px 12px; background: #121e1a;
    border: 1px solid #263a31; border-radius: 10px;
}}
QLabel#output_state {{
    background: #22362e; border: 1px solid #334c40; padding: 7px 11px;
    border-radius: 9px; font-weight: 650;
}}
QLabel#output_state[state="sending"] {{
    color: #c2f4d7; background: #214434; border-color: #3a6e54;
}}
QLabel#output_state[state="cover_pending"], QLabel#output_state[state="covering"],
QLabel#output_state[state="opening"], QLabel#output_state[state="stopping"] {{
    color: #ffe0a6; background: #3b3223; border-color: #665336;
}}
QLabel#output_state[state="error"] {{
    color: #ffc8cc; background: #482a2f; border-color: #75424a;
}}
QPushButton, QComboBox, QSpinBox {{
    background: #1f312a; border: 1px solid #3c5649; border-radius: 9px;
    padding: 6px 12px; min-height: 21px; font-weight: 500;
}}
QComboBox {{ padding-right: 30px; }}
QComboBox::drop-down {{
    subcontrol-origin: padding; subcontrol-position: top right; width: 28px;
    border: none; background: transparent;
    border-top-right-radius: 9px; border-bottom-right-radius: 9px;
}}
QComboBox::down-arrow {{
    image: url({_CHEVRON_ICON}); width: 13px; height: 13px; margin-right: 6px;
}}
QSpinBox {{ padding-right: 28px; }}
QSpinBox::up-button {{
    subcontrol-origin: border; subcontrol-position: top right; width: 24px;
    border: none; background: transparent; margin-top: 2px;
}}
QSpinBox::down-button {{
    subcontrol-origin: border; subcontrol-position: bottom right; width: 24px;
    border: none; background: transparent; margin-bottom: 2px;
}}
QSpinBox::up-arrow {{ image: url({_CHEVRON_UP_ICON}); width: 11px; height: 11px; }}
QSpinBox::down-arrow {{ image: url({_CHEVRON_ICON}); width: 11px; height: 11px; }}
QPushButton:hover, QComboBox:hover, QSpinBox:hover {{
    background: #294036; border-color: #7ab998;
}}
QPushButton:pressed {{ background: #1a2a24; }}
QPushButton:checked {{
    background: #254236; color: #e2faf0; border-color: #7ab998; font-weight: 600;
}}
QPushButton#primary_action {{
    background: #a4dec0; border-color: #a4dec0; color: #10251a;
    font-weight: 650; padding: 6px 16px; border-radius: 9px;
}}
QPushButton#primary_action:hover {{ background: #b7e7ce; border-color: #b7e7ce; }}
QPushButton#primary_action:pressed {{ background: #8ecfae; border-color: #8ecfae; }}
QPushButton#primary_action:focus {{ border: 1.5px solid #e6faf0; }}
QPushButton:focus, QComboBox:focus, QSpinBox:focus, QTabBar::tab:focus {{
    border: 1px solid #7ab998;
}}
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled {{
    color: #7d9187; background: #182520; border-color: #293a33;
}}
QCheckBox:disabled {{
    color: #7d9187; background: transparent;
}}
QPushButton#camera_button {{ min-width: 96px; font-weight: 600; }}
QPushButton#cover_button {{
    background: #f2dbb3; border-color: #f2dbb3; color: #2b2416;
    font-weight: 650; padding: 6px 18px; min-width: 88px; border-radius: 9px;
}}
QPushButton#cover_button:hover {{ background: #f8e5c4; border-color: #f8e5c4; }}
QPushButton#cover_button:checked {{
    background: #543f29; color: #ffdfac; border-color: #ba9260;
}}
QPushButton#cover_button:disabled {{
    background: #24332c; color: #82968c; border-color: #33463d;
}}
QPushButton#publish_button {{
    background: #a4dec0; border-color: #a4dec0; color: #10251a;
    font-weight: 650; padding: 6px 14px; border-radius: 9px;
}}
QPushButton#publish_button:hover {{ background: #b7e7ce; border-color: #b7e7ce; }}
QPushButton#publish_button:checked {{
    background: #233b30; color: #daf2e5; border-color: #56826a;
}}
QPushButton#publish_button:checked:hover {{
    background: #2c483b; border-color: #74ab8d;
}}
QPushButton#publish_button:disabled {{
    background: #314139; color: #a8bab1; border-color: #45594f;
}}
QComboBox QAbstractItemView {{
    background: #1c2c26; border: 1px solid #436253; border-radius: 8px;
    padding: 4px; selection-background-color: #2f4f40; color: #edf5f1; outline: 0;
}}
QTabWidget::pane {{
    border: 1px solid #2e433a; border-radius: 14px; background: #172420; top: 2px;
}}
QTabBar::tab {{
    background: #15211d; color: #a8bfb4; border: 1px solid #2a3d35;
    border-radius: 9px; padding: 6px 18px; margin-right: 6px; margin-bottom: 4px;
    font-weight: 600;
}}
QTabBar::tab:hover {{ background: #1e3029; color: #dcefe5; border-color: #466657; }}
QTabBar::tab:selected {{
    color: #e6faf0; background: #264135; border-color: #659f82;
}}
QCheckBox {{ spacing: 8px; padding: 1px 0px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border-radius: 5px;
    border: 1.5px solid #476657; background: #13201b;
}}
QCheckBox::indicator:hover {{ border-color: #84c7a4; background: #1b2d26; }}
QCheckBox::indicator:checked {{
    background: #84d6ab; border-color: #9be4be; image: url({_CHECK_ICON});
}}
QCheckBox::indicator:disabled {{
    background: #17231e; border-color: #2b3c35;
}}
QSlider::groove:horizontal {{
    height: 6px; background: #22352d; border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: #78c99f; border-radius: 3px;
}}
QSlider::add-page:horizontal {{
    background: #22352d; border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 16px; height: 16px; margin: -5px 0; border-radius: 8px;
    background: #e9f8f0; border: 2px solid #295640;
}}
QSlider::handle:horizontal:hover {{
    background: #ffffff; border-color: #8ad6af;
}}
QScrollBar:vertical {{
    width: 8px; background: transparent; margin: 6px 2px 6px 0px;
}}
QScrollBar::handle:vertical {{
    background: #446355; min-height: 28px; border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{ background: #5b8270; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QStatusBar {{
    color: #9cb3a8; background: #111b18; font-size: 9pt;
    margin-left: 14px; padding-bottom: 3px; border: none;
}}
QToolTip {{
    background: #22372d; color: #f0f6f3; border: 1px solid #4f705d;
    border-radius: 6px; padding: 5px 8px;
}}
"""
