"""Dialog for entering a fixed privacy zone as edge percentages."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QSpinBox, QWidget

from privacy_shield.desktop.presenter import zone_from_percent
from privacy_shield.desktop.widgets import label

Zone = tuple[float, float, float, float]


class ZoneDialog(QDialog):
    """Collect a zone; closes without saving once ``is_current`` reports a stale source."""

    def __init__(
        self,
        parent: QWidget | None,
        initial: Sequence[float] | None,
        *,
        is_current: Callable[[], bool],
        on_save: Callable[[Zone], None],
    ) -> None:
        super().__init__(parent)
        self._is_current = is_current
        self._on_save = on_save
        self.setWindowTitle("Tọa độ vùng che")
        self.setMinimumWidth(300)
        form = QFormLayout(self)
        form.setContentsMargins(18, 16, 18, 16)
        form.setSpacing(10)
        self.fields: list[QSpinBox] = []
        for title, value in zip(("Trái", "Trên", "Phải", "Dưới"), initial or (0.2, 0.2, 0.8, 0.8), strict=True):
            field = QSpinBox()
            field.setRange(0, 100)
            field.setSuffix(" %")
            field.setValue(round(100 * value))
            self.fields.append(field)
            form.addRow(title, field)
        self.message = label("", "muted", wrap=True)
        form.addRow(self.message)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        save_button.setText("Lưu")
        save_button.setObjectName("primary_action")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Hủy")
        form.addRow(buttons)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)

    def _save(self) -> None:
        if not self._is_current():
            self.reject()
            return
        values = tuple(field.value() for field in self.fields)
        zone = zone_from_percent((values[0], values[1], values[2], values[3]))
        if zone is None:
            self.message.setText("Cạnh trái và trên phải nhỏ hơn cạnh phải và dưới.")
            return
        self._on_save(zone)
        self.accept()
