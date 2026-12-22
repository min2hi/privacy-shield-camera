"""Composable stages of the hybrid privacy detector.

``Detector`` (``privacy_shield.inference.object_detector``) is a thin façade that
runs, in order:

1. the primary learned model (ONNX YOLO) and an optional phone reference model,
2. :class:`SemanticVerifier` – text-evidence checks on card/document proposals,
3. :class:`QRStage` – ZXing-C++ (or OpenCV) QR localisation,
4. :class:`DocumentRecoveryStage` – DBNet text clusters and rotated re-detection.

Each stage owns its own caches and cadence state, so it can be reset, unit-tested
and replaced independently. Thresholds come from :mod:`.tuning`.
"""

from privacy_shield.inference.detection.documents import DocumentRecoveryStage, PrimaryModel
from privacy_shield.inference.detection.qr import QRStage
from privacy_shield.inference.detection.scene import SceneChangeMonitor
from privacy_shield.inference.detection.semantic import TEXT_VERIFIED_CLASSES, SemanticVerifier
from privacy_shield.inference.detection.tuning import DetectorTuning

__all__ = [
    "TEXT_VERIFIED_CLASSES",
    "DetectorTuning",
    "DocumentRecoveryStage",
    "PrimaryModel",
    "QRStage",
    "SceneChangeMonitor",
    "SemanticVerifier",
]
