"""Schedule fresh processed frames and privacy covers independently of capture."""

from __future__ import annotations

import logging
import multiprocessing
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)


class OutputPublisher:
    def __init__(self, factory, cover: np.ndarray, fps: float, max_age: float):
        self._factory = factory
        self._cover = cover
        self._interval = 1 / fps
        self._max_age = max_age
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._enabled = False
        self._shutdown = False
        self._revision = 0
        # Only the publisher writes this aligned shared value, under _condition.
        # The child reads it without a lock that could be held when it is killed.
        self._generation = multiprocessing.get_context("spawn").RawValue("Q", 0)
        self._latest: tuple[np.ndarray, float] | None = None
        self._cover_required = False
        self._urgent = False
        self._status = ("stopped", "")
        self._opening: object | None = None

    @property
    def status(self) -> tuple[str, str]:
        with self._condition:
            return self._status

    def configure(self, revision: int, *, enabled=None, cover=False):
        abort_target = None
        with self._condition:
            if self._shutdown:
                return
            self._generation.value += 1
            self._revision = revision
            self._latest = None
            self._urgent = True
            if enabled is not None and enabled != self._enabled:
                self._enabled = enabled
                self._status = ("opening" if enabled else "stopping", "")
                if not enabled:
                    abort_target, self._opening = self._opening, None
            if self._enabled and cover:
                self._cover_required = True
                self._status = ("cover_pending", "")
            if self._enabled and self._thread is None:
                self._thread = threading.Thread(target=self._run, name="virtual-camera-output", daemon=True)
                self._thread.start()
            self._condition.notify()
        if abort_target is not None:
            self._abort_opening(abort_target)

    def submit(self, frame, revision: int, captured_at: float):
        with self._condition:
            if self._enabled and revision == self._revision:
                if frame is None and self._latest is not None:
                    self._generation.value += 1
                if (frame is None) != (self._latest is None):
                    self._urgent = True
                self._latest = None if frame is None else (frame, captured_at + self._max_age)
                self._condition.notify()

    def shutdown(self):
        with self._condition:
            self._generation.value += 1
            self._shutdown = True
            if self._enabled:
                self._status = ("stopping", "")
            self._enabled = False
            self._latest = None
            abort_target, self._opening = self._opening, None
            self._condition.notify()
        if abort_target is not None:
            self._abort_opening(abort_target)

    def wait_closed(self, timeout: float):
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self):
        output = None
        due = 0.0
        try:
            while True:
                with self._condition:
                    enabled, shutdown = self._enabled, self._shutdown
                    if not enabled and output is None:
                        if self._status[0] == "stopping":
                            self._status = ("stopped", "")
                        if shutdown:
                            return
                        self._condition.wait()
                        continue
                    if enabled and output is not None:
                        now = time.perf_counter()
                        if self._latest is not None and self._latest[1] <= now:
                            self._latest = None
                            self._urgent = True
                        if not self._urgent and now < due:
                            expiry = self._latest[1] if self._latest is not None else due
                            self._condition.wait(min(due, expiry) - now)
                            continue
                        generation = self._generation.value
                        latest = self._latest
                        frame, deadline = (
                            latest if latest is not None and not self._cover_required else (self._cover, None)
                        )
                        if self._urgent:
                            due = now + self._interval
                        else:
                            # Keep the frame cadence after an ordinary late wakeup.
                            # Limit catch-up after a slow send or a delayed thread.
                            due = max(due + self._interval, now + self._interval / 2)
                        self._urgent = False

                if not enabled:
                    try:
                        self._close_with_cover(output)
                    except Exception as exc:
                        self._fail("Không xác nhận được màn che trước khi đóng camera ảo.", exc)
                    else:
                        with self._condition:
                            if not self._enabled:
                                self._status = ("stopped", "")
                    output = None
                    continue

                if output is None:
                    candidate = None
                    try:
                        candidate = self._factory()
                        with self._condition:
                            if not self._enabled or self._shutdown:
                                self._close(candidate)
                                continue
                            self._opening = candidate
                        bind_generation = getattr(candidate, "bind_generation", None)
                        if bind_generation is not None:
                            bind_generation(self._generation)
                        candidate.open()
                        with self._condition:
                            self._opening = None
                            if not self._enabled or self._shutdown:
                                self._close(candidate)
                                continue
                        output = candidate
                        due = 0.0
                    except Exception as exc:
                        with self._condition:
                            self._opening = None
                            cancelled = not self._enabled or self._shutdown
                        if not cancelled:
                            self._fail("Không mở được camera ảo. Kiểm tra driver và ứng dụng đang giữ thiết bị.", exc)
                        self._close(candidate)
                        output = None
                    continue

                try:
                    if deadline is None:
                        output.send_bgr(frame)
                    elif not self._send_live(output, frame, deadline, generation):
                        frame = self._cover
                        output.send_bgr(frame)
                except Exception as exc:
                    self._fail("Mất kết nối với camera ảo. Hãy tắt video trong ứng dụng nhận.", exc)
                    self._close(output)
                    output = None
                    continue

                with self._condition:
                    if self._enabled and generation == self._generation.value:
                        if frame is self._cover:
                            self._cover_required = False
                        device = getattr(output, "device_name", None)
                        detail = f"Chọn {device} trong ứng dụng nhận." if device else ""
                        self._status = ("covering", "") if frame is self._cover else ("sending", detail)
        finally:
            self._close(output)

    def _fail(self, detail: str, exc: Exception):
        logger.warning("%s %s", detail, exc)
        with self._condition:
            self._enabled = False
            self._latest = None
            self._status = ("error", detail)

    def _close_with_cover(self, output):
        try:
            output.send_bgr(self._cover)
            time.sleep(min(0.2, 2 * self._interval))
        finally:
            output.close()

    def _send_live(self, output, frame, deadline, generation):
        if generation != self._generation.value or time.perf_counter() >= deadline:
            return False
        send_current = getattr(output, "send_current", None)
        if send_current is not None:
            return send_current(frame, deadline, generation)
        send_before = getattr(output, "send_before", None)
        if send_before is not None:
            return send_before(frame, deadline)
        output.send_bgr(frame)
        return True

    @staticmethod
    def _abort_opening(output) -> None:
        abort = getattr(output, "abort", None)
        if callable(abort):
            try:
                abort()
                return
            except Exception:
                logger.exception("Could not abort opening virtual-camera backend")
        OutputPublisher._close(output)

    @staticmethod
    def _close(output):
        if output is not None:
            try:
                output.close()
            except Exception:
                logger.exception("Could not close the virtual-camera backend")
