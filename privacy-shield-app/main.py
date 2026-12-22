"""GUI entry point for Privacy Shield Camera."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from privacy_shield.desktop.main_window import MainWindow


def verify_demo(window: MainWindow):
    """Require real processed, covered and resumed frames before exiting."""
    from PySide6.QtCore import QTimer

    states = ("protected", "paused_safe", "protected")
    stage = 0
    timer = QTimer(window)
    timer.setInterval(50)
    deadline = QTimer(window)
    deadline.setSingleShot(True)
    deadline.timeout.connect(window.close)

    def observe():
        nonlocal stage
        if window.last_frame_state != states[stage]:
            return
        stage += 1
        if stage == len(states):
            timer.stop()
            deadline.stop()
            window.close()
        else:
            window.cover_button.click()

    timer.timeout.connect(observe)
    timer.start()
    deadline.start(15_000)
    return lambda: stage == len(states)


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def check_camera_output(config_path: str) -> int:
    import numpy as np
    from privacy_shield.camera.output_process import CameraBackendError, ProcessVirtualCameraOutput
    from privacy_shield.storage.config import ConfigLoader

    config = ConfigLoader(config_path)
    width, height = config.get("camera.width"), config.get("camera.height")
    output = ProcessVirtualCameraOutput(
        width, height, config.get("camera.fps"), backend_name=config.get("output.virtual_camera.backend"),
    )
    try:
        output.open()
        print(f"Camera ảo: {output.device_name}")
        output.send_bgr(np.zeros((height, width, 3), dtype=np.uint8))
    except CameraBackendError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 3
    finally:
        output.close()
    return 0


def main() -> int:
    _configure_utf8_stdio()
    from privacy_shield.bootstrap import build_pipeline
    from privacy_shield.desktop.app_icon import configure_windows_app_id, load_app_icon
    from privacy_shield.desktop.main_window import MainWindow
    from privacy_shield.logging_config import setup_logging
    from privacy_shield.storage.config import ConfigLoader
    from PySide6.QtCore import QCoreApplication, QEvent, QSettings, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    parser = argparse.ArgumentParser(description="Privacy Shield Camera")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override model inference device for this session.")
    parser.add_argument("--demo", action="store_true", help="Start with the synthetic demo")
    parser.add_argument("--verify-demo", action="store_true", help="Verify synthetic preview, cover and resume")
    parser.add_argument("--check-camera-output", action="store_true", help="Send a black frame via the virtual-camera worker")
    parser.add_argument("--quit-after-ms", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_camera_output:
        return check_camera_output(args.config)

    log_file: Path | None = None
    if not args.verify_demo:
        base_dir = Path(os.environ["LOCALAPPDATA"]) if os.environ.get("LOCALAPPDATA") else Path.home() / ".local" / "share"
        log_file = base_dir / "PrivacyShieldCamera" / "logs" / "privacy_shield.log"
    setup_logging(log_file=log_file)
    configure_windows_app_id()
    app = QApplication(sys.argv)
    app.setWindowIcon(load_app_icon())
    window = None
    settings = None
    with TemporaryDirectory() if args.verify_demo else nullcontext(None) as scratch:
        try:
            try:
                config = ConfigLoader(args.config)
                if args.device:
                    config.set("model.device", args.device)
                if scratch is not None:
                    settings = QSettings(str(Path(scratch) / "settings.ini"), QSettings.Format.IniFormat)
                    config.set("face_recognition.template_path", str(Path(scratch) / "face.npy"))
                window = MainWindow(
                    config, build_pipeline(config), demo=args.demo or args.verify_demo, settings=settings
                )
            except Exception as exc:
                if args.quit_after_ms or args.verify_demo:
                    print(f"Không khởi động được Privacy Shield Camera: {exc}", file=sys.stderr)
                else:
                    QMessageBox.critical(None, "Không khởi động được Privacy Shield Camera", str(exc))
                return 1

            verification = verify_demo(window) if args.verify_demo else None
            window.show()
            if args.quit_after_ms > 0 and verification is None:
                QTimer.singleShot(args.quit_after_ms, window.close)
            result = app.exec()
            return result if verification is None or verification() else 2
        finally:
            if window is not None:
                window._save_settings()
                if window.worker is not None:
                    window._restart_pending = False
                    window._stop_camera()
                    window.worker.wait(5000)
                window.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            app.shutdown()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())

