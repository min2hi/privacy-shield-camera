"""Visual styles shared by the desktop camera workspace."""

APP_STYLE = """
QWidget { color: #e9f2ee; font-family: "Segoe UI"; font-size: 10pt; }
QFrame#panel, QFrame#monitor { background: #182522; border: 1px solid #30423a; border-radius: 12px; }
QWidget#workspace, QMainWindow, QDialog { background: #111b18; }
QWidget#tab_contents { background: #182522; }
QLabel { background: transparent; }
QLabel#brand_mark { color: #a3dfbc; font-size: 16pt; padding-right: 6px; }
QLabel#brand { font-size: 14pt; font-weight: 650; }
QLabel#page_title { font-size: 24pt; font-weight: 650; }
QLabel#section_title { font-size: 11pt; font-weight: 650; }
QLabel#local_badge, QLabel#preview_state {
    color: #b8ccc2; background: #263a31; border: 1px solid #354e42; border-radius: 6px;
    padding: 4px 8px;
}
QLabel#muted { color: #acc1b7; }
QLabel#metrics { color: #b5cdc0; padding: 9px; background: #14221d; border-radius: 6px; }
QLabel#output_state { background: #263a31; padding: 7px 10px; border-radius: 6px; font-weight: 650; }
QLabel#output_state[state="sending"] { color: #b8efcf; background: #244736; }
QLabel#output_state[state="cover_pending"], QLabel#output_state[state="covering"],
QLabel#output_state[state="opening"], QLabel#output_state[state="stopping"] {
    color: #ffdd9e; background: #3d3425;
}
QLabel#output_state[state="error"] { color: #ffc4c8; background: #4a2c31; }
QPushButton, QComboBox, QSpinBox {
    background: #20302a; border: 1px solid #3b5145; border-radius: 6px;
    padding: 6px 10px; min-height: 23px;
}
QPushButton:hover, QComboBox:hover, QSpinBox:hover { background: #2b4036; border-color: #7ab998; }
QPushButton:focus, QComboBox:focus, QSpinBox:focus, QTabBar::tab:focus { border: 2px solid #9cd6ba; }
QPushButton:disabled, QComboBox:disabled, QCheckBox:disabled { color: #879a90; }
QPushButton#cover_button { background: #f2dbb3; border-color: #f2dbb3; color: #2e2719; font-weight: 650; padding: 7px 14px; }
QPushButton#cover_button:checked { background: #543f29; color: #ffdfac; border-color: #ba9260; }
QPushButton#publish_button { background: #a9dfc2; border-color: #a9dfc2; color: #11261b; font-weight: 650; }
QPushButton#publish_button:checked { background: #243a30; color: #d7eee2; border-color: #527963; }
QPushButton#publish_button:disabled { background: #36463e; color: #bac9c2; border-color: #4d6257; }
QComboBox QAbstractItemView { background: #20302a; selection-background-color: #375a48; color: #edf5f1; }
QTabWidget::pane { border: 1px solid #30423a; border-radius: 8px; background: #182522; }
QTabBar::tab { padding: 8px 14px; border: 1px solid transparent; color: #b4c9be; }
QTabBar::tab:selected { color: #d6f2e2; background: #253b30; border-color: #3d584a; }
QScrollArea { background: transparent; }
QScrollBar:vertical { width: 10px; background: #182522; }
QScrollBar::handle:vertical { background: #4a685b; min-height: 24px; border-radius: 4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QStatusBar { color: #a9bfb4; background: #111b18; }
QToolTip { background: #253b30; color: #f0f6f3; border: 1px solid #4f6f5b; padding: 4px; }
"""
