"""Video preview with frame-relative fixed-zone selection."""

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget


class VideoPreview(QWidget):
    zone_drawn = Signal(tuple)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(280, 200)
        self.setAccessibleName("Xem trước đầu ra camera")
        self._image = QImage()
        self._title = ""
        self._description = ""
        self._drawing = False
        self._anchor = None
        self._pointer = None

    def set_frame(self, image):
        self._image = image
        self.update()

    def set_message(self, title, description):
        if self._image.isNull() and (title, description) == (self._title, self._description):
            return
        self._image = QImage()
        self._title = title
        self._description = description
        self._anchor = self._pointer = None
        self.update()

    def set_drawing(self, enabled):
        self._drawing = enabled
        self._anchor = self._pointer = None
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.update()

    def _frame_rect(self):
        size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF(
            (self.width() - size.width()) / 2,
            (self.height() - size.height()) / 2,
            size.width(),
            size.height(),
        )

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#0d1512"))
        painter.drawRoundedRect(QRectF(self.rect()), 8, 8)
        if self._image.isNull():
            painter.setPen(QColor("#dceae3"))
            font = self.font()
            font.setPointSize(15)
            font.setBold(True)
            painter.setFont(font)
            y = self.height() / 2 - 28
            painter.drawText(QRectF(12, y, self.width() - 24, 32), Qt.AlignmentFlag.AlignCenter, self._title)
            painter.setFont(self.font())
            painter.setPen(QColor("#a9bfb4"))
            painter.drawText(
                QRectF(24, y + 36, self.width() - 48, 46),
                Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap,
                self._description,
            )
            return

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self._frame_rect(), self._image)
        if self._anchor is not None and self._pointer is not None:
            painter.setPen(QPen(QColor("#bbf0d2"), 2))
            painter.setBrush(QColor(141, 216, 176, 72))
            painter.drawRect(QRectF(self._anchor, self._pointer).normalized())

    def mousePressEvent(self, event):
        if (
            self._drawing and not self._image.isNull()
            and event.button() == Qt.MouseButton.LeftButton and self._frame_rect().contains(event.position())
        ):
            self._anchor = self._pointer = event.position()
            self.update()

    def mouseMoveEvent(self, event):
        if self._anchor is not None:
            frame = self._frame_rect()
            self._pointer = QPointF(
                min(max(event.position().x(), frame.left()), frame.right()),
                min(max(event.position().y(), frame.top()), frame.bottom()),
            )
            self.update()

    def mouseReleaseEvent(self, event):
        if self._anchor is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self.mouseMoveEvent(event)
        rect = QRectF(self._anchor, self._pointer).normalized()
        self._anchor = self._pointer = None
        self.update()
        if rect.width() < 6 or rect.height() < 6:
            return
        frame = self._frame_rect()
        self.zone_drawn.emit((
            (rect.left() - frame.left()) / frame.width(),
            (rect.top() - frame.top()) / frame.height(),
            (rect.right() - frame.left()) / frame.width(),
            (rect.bottom() - frame.top()) / frame.height(),
        ))
