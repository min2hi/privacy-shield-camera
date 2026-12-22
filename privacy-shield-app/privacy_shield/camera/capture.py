"""OpenCV camera adapters and the repeatable synthetic camera."""

import math
import os
import time

import cv2
import numpy as np

DEMO_DEVICE = -1


def open_capture(device_index):
    if device_index == DEMO_DEVICE:
        return DemoVideoCapture()
    if os.name == "nt":
        capture = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        if capture.isOpened():
            return capture
        capture.release()
    return cv2.VideoCapture(device_index)



class DemoVideoCapture:
    """Bộ phát khung hình mô phỏng trực quan (30 FPS) chứa CCCD, Thẻ Ngân hàng, QR Code, Hóa đơn để demo trực tiếp trên giao diện."""

    def __init__(self, width=640, height=480, pace=True):
        self.width = width
        self.height = height
        self._opened = True
        self._tick = 0
        self._last_read_time = 0.0
        self.pace = pace
        self.regions = {}

    def isOpened(self):
        return self._opened

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self.width = int(value)
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.height = int(value)
        return True

    def read(self):
        if not self._opened:
            return False, None

        # Điều nhịp thông minh (Adaptive Frame Pacing): trừ thời gian xử lý AI của frame trước
        # để giữ chuẩn 30 FPS thay vì sleep cứng 30ms gây cộng dồn độ trễ.
        now = time.perf_counter()
        if self.pace and self._last_read_time > 0.0:
            elapsed = now - self._last_read_time
            target_interval = 1.0 / 30.0
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)
        self._last_read_time = time.perf_counter()

        self._tick += 1
        t = self._tick * 0.06
        h = 480
        w = max(640, round(h * self.width / self.height))
        frame = np.full((h, w, 3), (34, 38, 46), dtype=np.uint8)

        # Nền phòng làm việc giả lập nhẹ nhàng
        cv2.rectangle(frame, (0, 0), (w, int(h * 0.72)), (44, 50, 62), -1)
        cv2.rectangle(frame, (0, int(h * 0.72)), (w, h), (28, 31, 38), -1)

        dx = int(math.sin(t) * 10)
        dy = int(math.cos(t * 0.8) * 6)

        # 1. Thẻ Căn Cước Công Dân giả lập (id_card: tỷ lệ ~ 1.58, độ bão hòa màu thấp)
        ix1, iy1 = 36 + dx, 55 + dy
        ix2, iy2 = ix1 + 210, iy1 + 132
        cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (232, 236, 240), -1)
        cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (90, 100, 115), 2)
        cv2.rectangle(frame, (ix1 + 12, iy1 + 34), (ix1 + 64, iy1 + 108), (160, 165, 175), -1)
        cv2.putText(frame, "CAN CUOC CONG DAN", (ix1 + 14, iy1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 50, 70), 2)
        cv2.putText(frame, "ID: 048204001234", (ix1 + 74, iy1 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1)
        cv2.putText(frame, "NGUYEN VAN A", (ix1 + 74, iy1 + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (35, 35, 35), 1)
        cv2.putText(frame, "DOB: 15/08/2004", (ix1 + 74, iy1 + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (50, 50, 50), 1)

        # 2. Thẻ Ngân Hàng giả lập (credit_card: tỷ lệ ~ 1.58, độ bão hòa màu cao)
        cx1, cy1 = 38 + dx, 235 - dy
        cx2, cy2 = cx1 + 215, cy1 + 135
        cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (185, 95, 20), -1)
        cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (240, 180, 70), 2)
        cv2.rectangle(frame, (cx1 + 18, cy1 + 42), (cx1 + 52, cy1 + 68), (60, 215, 255), -1)
        cv2.putText(frame, "BANK PLATINUM VISA", (cx1 + 16, cy1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 245, 220), 2)
        cv2.putText(frame, "4532 8910 2345 6789", (cx1 + 16, cy1 + 94), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
        cv2.putText(frame, "VALID 08/29  CVV 889", (cx1 + 16, cy1 + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 230, 210), 1)

        # 3. Hóa đơn mua hàng giả lập (receipt: hẹp & cao, nền sáng, có chữ mặt hàng rõ ràng)
        rx1, ry1 = w - 195 - dx, 55 + dy
        rx2, ry2 = rx1 + 145, ry1 + 265
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (245, 245, 245), -1)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (110, 110, 110), 2)
        cv2.putText(frame, "HOA DON BAN LE", (rx1 + 10, ry1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1)
        cv2.line(frame, (rx1 + 8, ry1 + 34), (rx2 - 8, ry1 + 34), (95, 95, 95), 1)
        for line_idx in range(7):
            ly = ry1 + 56 + line_idx * 25
            cv2.putText(
                frame,
                f"MUC {line_idx + 1}  {120 + line_idx * 35}K",
                (rx1 + 10, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (32, 36, 44),
                1,
            )
            cv2.line(frame, (rx1 + 88, ly - 3), (rx2 - 10, ly - 3), (85, 90, 98), 1)
        cv2.putText(frame, "TONG: 1.250.000", (rx1 + 10, ry2 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (15, 15, 15), 1)

        if not hasattr(self, "_qr"):
            code = cv2.QRCodeEncoder_create().encode("Privacy Shield Camera demo")  # type: ignore[attr-defined]
            self._qr = cv2.resize(code, (102, 102), interpolation=cv2.INTER_NEAREST)
        qr_left = w - 182
        frame[335:437, qr_left:qr_left + 102] = self._qr[:, :, None]
        regions = {
            "id_card": (ix1, iy1, ix2, iy2),
            "credit_card": (cx1, cy1, cx2, cy2),
            "receipt": (rx1, ry1, rx2, ry2),
            "qr_code": (qr_left, 335, qr_left + 102, 437),
        }
        self.regions = {
            name: (
                x1 * self.width // w, y1 * self.height // h,
                x2 * self.width // w, y2 * self.height // h,
            )
            for name, (x1, y1, x2, y2) in regions.items()
        }
        if (self.width, self.height) != (w, h):
            frame = cv2.resize(frame, (self.width, self.height))
        return True, frame

    def release(self):
        self._opened = False
