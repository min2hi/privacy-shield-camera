"""Run the native virtual-camera backend beyond the desktop's Python GIL."""

from __future__ import annotations

import contextlib
import ctypes
import multiprocessing
import os
import time
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any

import numpy as np

from privacy_shield.camera.virtual_output import VirtualCameraOutput, fit_processed_frame

START_TIMEOUT = 15.0
IO_TIMEOUT = 0.5


class _ProcessPowerThrottlingState(ctypes.Structure):
    _fields_ = [
        ("Version", ctypes.c_ulong),
        ("ControlMask", ctypes.c_ulong),
        ("StateMask", ctypes.c_ulong),
    ]


def disable_background_throttling() -> bool:
    """Prevent Windows 11 EcoQoS and timer coalescing when minimized behind video calls."""
    if os.name != "nt":
        return False
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        set_info = getattr(kernel32, "SetProcessInformation", None)
        if set_info is None:
            return False
        get_proc = kernel32.GetCurrentProcess
        get_proc.argtypes = []
        get_proc.restype = ctypes.c_void_p
        # ProcessPowerThrottling = 4; 0x1 = ExecutionSpeed, 0x4 = IgnoreTimerResolution
        state = _ProcessPowerThrottlingState(Version=1, ControlMask=0x1 | 0x4, StateMask=0)
        set_info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        set_info.restype = ctypes.c_int
        handle = get_proc()
        ok = bool(set_info(handle, 4, ctypes.byref(state), ctypes.sizeof(state)))
        if not ok:
            state = _ProcessPowerThrottlingState(Version=1, ControlMask=0x1, StateMask=0)
            ok = bool(set_info(handle, 4, ctypes.byref(state), ctypes.sizeof(state)))
        return ok
    except Exception:
        return False


class CameraBackendError(RuntimeError):
    """The child reached the native backend, which reported a failure."""


def _camera_process(connection, buffer, width, height, fps, backend, generation_source):
    disable_background_throttling()
    output = VirtualCameraOutput(width, height, fps, backend_name=backend)
    frame = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width, 3))
    try:
        output.open()
        connection.send((True, output.device_name))
        while True:
            command, deadline, generation = connection.recv()
            if command == "close":
                break
            if command != "frame":
                raise ValueError(f"Unexpected camera worker command: {command!r}")
            if deadline is None:
                output.send_bgr(frame)
                sent = True
            else:
                def is_current(expected=generation):
                    return expected is None or generation_source.value == expected

                sent = output.send_before(frame, deadline, is_current=is_current)
            connection.send((True, sent))
        output.close()
        connection.send((True, None))
    except (BrokenPipeError, EOFError):
        pass
    except Exception as exc:
        with contextlib.suppress(BrokenPipeError, EOFError, OSError):
            connection.send((False, str(exc)))
    finally:
        try:
            output.close()
        finally:
            connection.close()


class ProcessVirtualCameraOutput:
    def __init__(self, width: int, height: int, fps: float, *, backend_name=None):
        self.width = width
        self.height = height
        self.fps = fps
        self.backend_name = backend_name
        self.device_name = None
        self._process: BaseProcess | None = None
        # Connection on POSIX, PipeConnection on Windows.
        self._connection: Connection | Any | None = None
        self._frame: np.ndarray | None = None
        self._generation_source = None
        self._cancelled = False

    def bind_generation(self, source):
        self._generation_source = source

    def abort(self) -> None:
        self._cancelled = True
        self._dispose()

    def _receive(self, timeout: float):
        deadline = time.perf_counter() + timeout
        while True:
            if self._cancelled:
                raise RuntimeError("Virtual-camera worker cancelled")
            connection = self._connection
            if connection is None:
                raise RuntimeError("Virtual-camera worker is not open")
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError("Virtual-camera worker did not respond in time")
            try:
                if connection.poll(min(0.2, remaining)):
                    break
            except (OSError, EOFError) as exc:
                raise RuntimeError("Virtual-camera worker pipe closed") from exc
        try:
            success, detail = connection.recv()
        except (OSError, EOFError) as exc:
            raise RuntimeError("Virtual-camera worker exited unexpectedly") from exc
        if not success:
            raise CameraBackendError(detail)
        return detail

    def open(self):
        self._cancelled = False
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        buffer = context.RawArray("B", self.height * self.width * 3)
        self._frame = np.frombuffer(buffer, dtype=np.uint8).reshape((self.height, self.width, 3))
        process = context.Process(
            target=_camera_process, daemon=True,
            args=(child, buffer, self.width, self.height, self.fps, self.backend_name, self._generation_source),
        )
        self._connection = parent
        try:
            try:
                process.start()
                self._process = process
            finally:
                child.close()
            self.device_name = self._receive(START_TIMEOUT)
        except Exception:
            self._dispose()
            raise

    def send_bgr(self, frame: np.ndarray):
        self._send_frame(frame)

    def send_before(self, frame: np.ndarray, deadline: float) -> bool:
        return self._send_frame(frame, deadline)

    def send_current(self, frame: np.ndarray, deadline: float, generation: int) -> bool:
        return self._send_frame(frame, deadline, generation)

    def _send_frame(self, frame: np.ndarray, deadline: float | None = None, generation: int | None = None) -> bool:
        if deadline is not None and time.perf_counter() >= deadline:
            return False
        shared_frame, connection = self._frame, self._connection
        if shared_frame is None or connection is None:
            raise RuntimeError("Virtual-camera worker is not open")
        np.copyto(shared_frame, fit_processed_frame(frame, self.width, self.height))
        try:
            connection.send(("frame", deadline, generation))
            return bool(self._receive(IO_TIMEOUT))
        except (OSError, EOFError, RuntimeError):
            self._dispose()
            raise

    def close(self):
        if self._connection is None:
            return
        try:
            self._connection.send(("close", None, None))
            self._receive(IO_TIMEOUT)
        finally:
            self._dispose()

    def _dispose(self):
        connection, self._connection = self._connection, None
        process, self._process = self._process, None
        self._frame = None
        self.device_name = None
        if connection is not None:
            connection.close()
        if process is not None:
            process.join(0.1)
            if process.is_alive():
                process.kill()
                process.join(0.5)
            if not process.is_alive():
                process.close()
