"""The privacy evaluation tooling must exercise the real pipeline without errors.

Guards against tooling drifting from the runtime contracts (for example a wrapper
around ``Detector.detect`` that drops a new keyword argument, which makes the
fail-closed pipeline cover every frame and the quality gate meaningless).
"""

import pytest


@pytest.mark.slow
def test_quality_gate_tooling_runs_the_pipeline_without_errors(tmp_path):
    from privacy_shield.storage.config import APP_ROOT, ConfigLoader

    from scripts.evaluate_privacy_video import assess, generate

    manifest = generate(tmp_path / "fixture", 2)
    report = assess(manifest, ConfigLoader(APP_ROOT / "configs" / "default.yaml"), 0.98)
    assert report["frames"] > 0
    assert report["pipeline_errors"] == 0
