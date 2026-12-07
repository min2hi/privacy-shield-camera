"""Tests for FaceEnrollmentDialog UI logic."""
from types import SimpleNamespace


def _make_mock_worker():
    requests = []
    worker = SimpleNamespace(
        begin_enrollment=lambda: requests.append("begin"),
        request_pose_enrollment=lambda idx: None,
        finish_enrollment=lambda *, save: requests.append(save) or True,
    )
    return worker, requests


def test_dialog_initializes_at_step_0(qt_app):
    worker, _ = _make_mock_worker()
    from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog

    dialog = FaceEnrollmentDialog(worker)
    assert dialog.current_step == 0
    assert dialog.capture_btn.text() == "CHỤP GÓC 1/3"
    dialog.close()


def test_dialog_begins_enrollment_on_init(qt_app):
    worker, requests = _make_mock_worker()
    from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog

    dialog = FaceEnrollmentDialog(worker)
    assert requests == ["begin"]
    dialog.close()


def test_dialog_advances_step_on_success(qt_app):
    worker, _ = _make_mock_worker()
    from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog

    dialog = FaceEnrollmentDialog(worker)
    dialog.on_enroll_result(True, "Đã quét thành công góc mặt 1/3!")
    assert dialog.current_step == 1
    dialog.on_enroll_result(True, "Đã quét thành công góc mặt 2/3!")
    assert dialog.current_step == 2
    dialog.close()


def test_dialog_shows_completion_on_final_step(qt_app):
    worker, _ = _make_mock_worker()
    from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog

    dialog = FaceEnrollmentDialog(worker)
    dialog.current_step = 2
    dialog.on_enroll_result(True, "Đã quét thành công góc mặt 3/3!")
    assert "HOÀN THÀNH" in dialog.capture_btn.text()
    dialog.close()


def test_dialog_reject_cancels_enrollment(qt_app):
    worker, requests = _make_mock_worker()
    from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog

    dialog = FaceEnrollmentDialog(worker)
    dialog.reject()
    assert requests == ["begin", False]


def test_dialog_accept_saves_to_disk(qt_app):
    worker, requests = _make_mock_worker()
    from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog

    dialog = FaceEnrollmentDialog(worker)
    dialog.accept()
    assert requests == ["begin", True]


def test_dialog_failure_allows_retry(qt_app):
    worker, _ = _make_mock_worker()
    from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog

    dialog = FaceEnrollmentDialog(worker)
    dialog.on_enroll_result(False, "Đăng ký thất bại: timeout")
    assert dialog.capture_btn.isEnabled()
    assert "THỬ LẠI" in dialog.capture_btn.text()
    dialog.close()


def test_dialog_capture_button_triggers_worker(qt_app):
    requested_steps = []
    worker, _ = _make_mock_worker()
    worker.request_pose_enrollment = lambda idx: requested_steps.append(idx)
    from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog

    dialog = FaceEnrollmentDialog(worker)
    dialog.on_capture_clicked()
    assert requested_steps == [0]
    assert not dialog.capture_btn.isEnabled()
    dialog.close()
