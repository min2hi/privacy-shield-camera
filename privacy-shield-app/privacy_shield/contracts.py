"""Typed contracts shared by inference, privacy policy and the camera session.

Detections still travel as plain ``dict`` objects at runtime so existing callers keep
working, but every producer and consumer is now checked against one schema by mypy.

Coordinate conventions (a frequent source of bugs, so they are explicit here):

* ``BBox`` is ``(x1, y1, x2, y2)`` in pixels, used by every :class:`Detection`.
* Face observations from :class:`FaceDetector` use ``(x, y, width, height)`` as returned by YuNet.
  :func:`privacy_shield.privacy.face_policy.face_masks` converts it to ``BBox``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal, NotRequired, Protocol, TypedDict, runtime_checkable

import numpy as np

BBox = tuple[int, int, int, int]
"""Pixel box ``(x1, y1, x2, y2)``."""

DetectionSource = Literal["model", "heuristic", "text_cluster"]
MaskMode = Literal["solid_mask", "mosaic", "gaussian_blur"]
PipelineState = Literal["protected", "degraded", "error", "paused_safe"]


class Detection(TypedDict):
    """A region the privacy policy may mask."""

    class_name: str
    confidence: float
    bbox: BBox
    source: NotRequired[DetectionSource]
    mask_mode: NotRequired[MaskMode]
    class_id: NotRequired[int]
    # Set by temporal smoothing.
    ttl: NotRequired[int]
    observed_bbox: NotRequired[BBox]


class FrameMetrics(TypedDict):
    """Per-frame result returned next to the processed image."""

    state: PipelineState
    fps: float
    latency_ms: float
    detected_count: int
    detections: list[Detection]
    unsupported_classes: list[str]
    error: NotRequired[str]
    fixed_zone_count: NotRequired[int]
    source_rotation: NotRequired[int]
    source_flipped: NotRequired[bool]


@runtime_checkable
class ObjectDetector(Protocol):
    """What :class:`~privacy_shield.privacy.pipeline.PrivacyPipeline` needs from a detector.

    Request-scoped context (such as ``excluded_zones``) is passed as arguments;
    callers must never mutate detector attributes to smuggle it in.
    """

    @property
    def supported_class_names(self) -> set[str]: ...

    def detect(
        self,
        frame: np.ndarray | None,
        selected_classes: Collection[str] | None = None,
        *,
        excluded_zones: Sequence[BBox] | None = None,
    ) -> list[Detection]: ...


class FaceDetector(Protocol):
    """Face source used by the pipeline.

    ``detect_faces`` returns mappings whose ``bbox`` is ``(x, y, width, height)``
    (YuNet convention) and optional ``face_object`` landmarks/score array.
    """

    @property
    def registered_embeddings(self) -> Sequence[Any]: ...

    def detect_faces(self, frame: np.ndarray) -> Sequence[Mapping[str, Any]]: ...
