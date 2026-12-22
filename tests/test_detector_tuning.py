"""Detector tuning is typed, validated and defaults to the historical behaviour."""

import pytest
from privacy_shield.inference.detection.tuning import DetectorTuning


def test_empty_tuning_keeps_historical_defaults():
    tuning = DetectorTuning.from_mapping(None)
    assert tuning == DetectorTuning.from_mapping({})
    assert tuning.qr.refresh_interval == 45
    assert tuning.semantic.unselected_suppression_confidence == pytest.approx(0.72)
    assert tuning.documents.cluster_confidence == pytest.approx(0.82)


def test_partial_override_only_changes_named_keys():
    tuning = DetectorTuning.from_mapping({"documents": {"refresh_interval": 30}})
    assert tuning.documents.refresh_interval == 30
    assert tuning.documents.known_iou == pytest.approx(0.30)
    assert tuning.qr == DetectorTuning().qr


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown": {}},
        {"qr": {"refresh_intervall": 10}},
        {"qr": {"refresh_interval": 1.5}},
        {"qr": {"refresh_interval": True}},
        {"qr": {"refresh_interval": 0}},
        {"documents": {"max_side": 0}},
        {"qr": {"confidence": 1.5}},
        {"semantic": {"large_box_area": 1.2}},
        {"scene": {"qr_mean_delta": float("nan")}},
        {"semantic": {"large_box_area": -0.1}},
        {"semantic": "loose"},
        ["qr"],
    ],
)
def test_invalid_tuning_is_rejected(raw):
    with pytest.raises(ValueError, match="model.tuning"):
        DetectorTuning.from_mapping(raw)


def test_every_default_passes_its_own_validation():
    from dataclasses import asdict

    defaults = asdict(DetectorTuning())
    assert DetectorTuning.from_mapping(defaults) == DetectorTuning()


def test_config_loader_rejects_invalid_tuning(tmp_path):
    import yaml
    from privacy_shield.storage.config import APP_ROOT, ConfigLoader

    payload = yaml.safe_load((APP_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    payload["model"]["tuning"] = {"qr": {"refresh_interval": 0}}
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="refresh_interval"):
        ConfigLoader(path)


def test_detector_stages_receive_configured_tuning():
    from privacy_shield.inference.object_detector import Detector

    tuning = DetectorTuning.from_mapping({"qr": {"confidence": 0.9}, "documents": {"refresh_interval": 7}})
    detector = Detector.from_backend(None, tuning=tuning)
    assert detector.qr_stage.tuning.confidence == pytest.approx(0.9)
    assert detector.documents.tuning.refresh_interval == 7
    assert detector.documents.verifier is detector.verifier
