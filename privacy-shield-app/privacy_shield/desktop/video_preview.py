"""Video preview with frame-relative fixed-zone selection."""

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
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
        self._saved_zone = None
        self._anchor = None
        self._pointer = None
        self._cached_key = 0
        self._cached_size = QSize()
        self._cached_pixmap = QPixmap()

    def set_frame(self, image):
        self._image = image
        self._cached_key = 0
        self.update()

    def set_message(self, title, description):
        if self._image.isNull() and (title, description) == (self._title, self._description):
            return
        self._image = QImage()
        self._cached_key = 0
        self._cached_pixmap = QPixmap()
        self._title = title
        self._description = description
        self._anchor = self._pointer = None
        self.update()

    def set_drawing(self, enabled):
        self._drawing = enabled
        self._anchor = self._pointer = None
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.update()

    def set_saved_zone(self, zone):
        self._saved_zone = zone
        if self._drawing:
            self.update()

    def _frame_rect(self):
        size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF(
            (self.width() - size.width()) / 2,
            (self.height() - size.height()) / 2,
            size.width(),
            size.height(),
        )

    def _scaled_pixmap(self, target_size: QSize) -> QPixmap:
        key = self._image.cacheKey()
        if key != self._cached_key or target_size != self._cached_size or self._cached_pixmap.isNull():
            dpr = self.devicePixelRatioF()
            pixel_size = QSize(max(1, round(target_size.width() * dpr)), max(1, round(target_size.height() * dpr)))
            scaled = QPixmap.fromImage(self._image).scaled(
                pixel_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            scaled.setDevicePixelRatio(dpr)
            self._cached_key = key
            self._cached_size = QSize(target_size)
            self._cached_pixmap = scaled
        return self._cached_pixmap

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        viewport = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor("#263931"), 1.0))
        painter.setBrush(QColor("#0d1512"))
        painter.drawRoundedRect(viewport, 10, 10)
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

        frame = self._frame_rect()
        pixmap = self._scaled_pixmap(frame.size().toSize())
        painter.save()
        clip = QPainterPath()
        clip.addRoundedRect(frame, 10, 10)
        painter.setClipPath(clip)
        painter.drawPixmap(frame.topLeft(), pixmap)
        painter.restore()
        if self._drawing:
            outline = QPen(QColor("#7ab998"), 1.5, Qt.PenStyle.DashLine)
            painter.setPen(outline)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(frame.adjusted(1, 1, -1, -1))
            if self._saved_zone is not None and self._anchor is None:
                zx1, zy1, zx2, zy2 = self._saved_zone
                existing = QRectF(
                    frame.left() + zx1 * frame.width(),
                    frame.top() + zy1 * frame.height(),
                    (zx2 - zx1) * frame.width(),
                    (zy2 - zy1) * frame.height(),
                )
                painter.setPen(QPen(QColor("#ffdd9e"), 1.5, Qt.PenStyle.DashLine))
                painter.drawRect(existing)
            if frame.width() >= 140:
                banner = QRectF(frame.left() + 10, frame.top() + 10, min(frame.width() - 20, 420), 28)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(17, 27, 24, 215))
                painter.drawRoundedRect(banner, 5, 5)
                painter.setPen(QColor("#dceae3"))
                hint = self.fontMetrics().elidedText(
                    "Kéo chuột trên khung hình để đặt vùng che · Nhấn Esc để hủy",
                    Qt.TextElideMode.ElideRight,
                    max(0, int(banner.width()) - 20),
                )
                painter.drawText(banner, Qt.AlignmentFlag.AlignCenter, hint)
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

    def resizeEvent(self, event):
        if self._anchor is not None:
            self._anchor = self._pointer = None
            self.update()
        super().resizeEvent(event)

    def mouseReleaseEvent(self, event):
        if self._anchor is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self.mouseMoveEvent(event)
        if self._anchor is None or self._pointer is None:
            return
        rect = QRectF(self._anchor, self._pointer).normalized()
        self._anchor = self._pointer = None
        self.update()
        frame = self._frame_rect()
        if frame.width() <= 0 or frame.height() <= 0:
            return
        rect = rect.intersected(frame)
        if rect.width() < 6 or rect.height() < 6:
            return
        left = min(max((rect.left() - frame.left()) / frame.width(), 0.0), 1.0)
        top = min(max((rect.top() - frame.top()) / frame.height(), 0.0), 1.0)
        right = min(max((rect.right() - frame.left()) / frame.width(), 0.0), 1.0)
        bottom = min(max((rect.bottom() - frame.top()) / frame.height(), 0.0), 1.0)
        if left < right and top < bottom:
            self.zone_drawn.emit((left, top, right, bottom))
