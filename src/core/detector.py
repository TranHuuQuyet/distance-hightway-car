"""Ultralytics YOLO11s + BoT-SORT detection and tracking wrapper."""

from __future__ import annotations

import math
from typing import Optional, Protocol, Sequence

import numpy as np

from src.core.config import RESOLVED_DEVICES, ConfigValidationError, PipelineConfig, resolve_device
from src.core.models import (
    COCO_VEHICLE_CLASSES,
    BoundingBox,
    TrackedVehicle,
)
from src.core.video_io import validate_bgr_frame


class _TensorLike(Protocol):
    def detach(self) -> _TensorLike: ...

    def cpu(self) -> _TensorLike: ...

    def numpy(self) -> np.ndarray: ...


class _BoxesLike(Protocol):
    xyxy: _TensorLike
    cls: _TensorLike
    conf: _TensorLike
    id: Optional[_TensorLike]


class _ResultLike(Protocol):
    boxes: Optional[_BoxesLike]


class _YoloTrackModelProtocol(Protocol):
    def track(
        self,
        source: np.ndarray,
        *,
        persist: bool,
        tracker: str,
        conf: float,
        iou: float,
        imgsz: int,
        classes: list[int],
        device: str,
        verbose: bool,
    ) -> Sequence[_ResultLike]: ...


def _to_numpy_array(value: object) -> np.ndarray:
    """Convert a PyTorch-like tensor or array into a NumPy ndarray safely."""
    if isinstance(value, np.ndarray):
        return value
    detach_fn = getattr(value, "detach", None)
    if callable(detach_fn):
        value = detach_fn()
    cpu_fn = getattr(value, "cpu", None)
    if callable(cpu_fn):
        value = cpu_fn()
    numpy_fn = getattr(value, "numpy", None)
    if callable(numpy_fn):
        arr = numpy_fn()
        if isinstance(arr, np.ndarray):
            return arr
    return np.asarray(value)


class YoloBotSortDetector:
    """Vehicle detector and multi-object tracker backed by Ultralytics YOLO + BoT-SORT."""

    def __init__(
        self,
        config: PipelineConfig,
        model: Optional[_YoloTrackModelProtocol] = None,
        resolved_device: Optional[str] = None,
    ) -> None:
        self._config = config
        if resolved_device is not None:
            if not isinstance(resolved_device, str):
                raise ConfigValidationError(
                    f"resolved_device must be a string, got {resolved_device!r}."
                )
            normalized = resolved_device.strip().lower()
            if normalized not in RESOLVED_DEVICES:
                raise ConfigValidationError(
                    f"Invalid resolved_device '{resolved_device}'. Expected one of {RESOLVED_DEVICES}."
                )
            self._device = normalized
        else:
            self._device = resolve_device(config.device)

        if model is not None:
            self._model = model
        else:
            from ultralytics import YOLO  # noqa: PLC0415

            self._model = YOLO(config.model_path)

    @property
    def device(self) -> str:
        return self._device

    def reset(self) -> None:
        """Reset Ultralytics persistent tracker state so tracks never leak across videos."""
        predictor = getattr(self._model, "predictor", None)
        if predictor is None:
            return
        trackers = getattr(predictor, "trackers", None)
        if not trackers:
            return
        for tracker in trackers:
            reset_fn = getattr(tracker, "reset", None)
            if callable(reset_fn):
                reset_fn()

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[TrackedVehicle]:
        """Run YOLO11s + BoT-SORT on a BGR frame and return filtered, clamped TrackedVehicles."""
        validated = validate_bgr_frame(frame_bgr, error_cls=ValueError)
        frame_height, frame_width = validated.shape[:2]
        target_classes = list(COCO_VEHICLE_CLASSES.keys())

        results = self._model.track(
            source=validated,
            persist=True,
            tracker=self._config.tracker_config,
            conf=self._config.conf_threshold,
            iou=self._config.iou_threshold,
            imgsz=self._config.imgsz,
            classes=target_classes,
            device=self._device,
            verbose=False,
        )
        if not results:
            return []

        boxes = getattr(results[0], "boxes", None)
        if boxes is None or getattr(boxes, "id", None) is None:
            return []

        xyxy_arr = _to_numpy_array(boxes.xyxy)
        cls_arr = _to_numpy_array(boxes.cls)
        conf_arr = _to_numpy_array(boxes.conf)
        ids_arr = _to_numpy_array(boxes.id)

        if xyxy_arr.size == 0:
            return []
        if xyxy_arr.ndim != 2 or xyxy_arr.shape[1] < 4:
            raise ValueError(f"Expected 2D xyxy array of shape (N, >=4), got {xyxy_arr.shape}.")
        if cls_arr.ndim != 1 or conf_arr.ndim != 1 or ids_arr.ndim != 1:
            raise ValueError("Expected 1D cls, conf, and id arrays from tracker output.")
        if not (len(xyxy_arr) == len(cls_arr) == len(conf_arr) == len(ids_arr)):
            raise ValueError(
                "Mismatched tensor lengths from tracker output: "
                f"xyxy={len(xyxy_arr)}, cls={len(cls_arr)}, conf={len(conf_arr)}, id={len(ids_arr)}."
            )

        tracked: list[TrackedVehicle] = []
        for idx in range(len(xyxy_arr)):
            raw_cls_f = float(cls_arr[idx])
            if not math.isfinite(raw_cls_f):
                continue
            vehicle_class = COCO_VEHICLE_CLASSES.get(int(raw_cls_f))
            if vehicle_class is None:
                continue

            raw_id = float(ids_arr[idx])
            if not math.isfinite(raw_id) or raw_id < 0.0:
                continue
            track_id = int(raw_id)

            raw_conf = float(conf_arr[idx])
            if not math.isfinite(raw_conf) or not (0.0 <= raw_conf <= 1.0):
                continue

            row = xyxy_arr[idx]
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
                continue
            if x2 <= x1 or y2 <= y1:
                continue

            clamped_bbox = BoundingBox(x1, y1, x2, y2).clamped(
                frame_width=frame_width,
                frame_height=frame_height,
            )
            if clamped_bbox.width <= 0.0 or clamped_bbox.height <= 0.0:
                continue

            tracked.append(
                TrackedVehicle(
                    track_id=track_id,
                    vehicle_class=vehicle_class,
                    confidence=raw_conf,
                    bbox=clamped_bbox,
                )
            )

        return tracked
