"""Optional Depth Anything V2 Small monocular depth backend and vehicle distance estimator."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from typing import Mapping, Optional, Protocol, Sequence, Union, runtime_checkable

import cv2
import numpy as np

from src.core.config import (
    ALLOWED_DEPTH_MODELS,
    DEFAULT_DEPTH_MODEL_ID,
    RELATIVE_DEPTH_MODELS,
    ConfigValidationError,
    is_relative_depth_model,
    resolve_device,
    validate_depth_model_id,
)
from src.core.distance import MAX_DISTANCE_M, MIN_DISTANCE_M
from src.core.models import TrackedVehicle
from src.core.video_io import validate_bgr_frame

_MIN_RAW_DEPTH: float = 1e-6


def _is_real_number(value: object) -> bool:
    """Return True for finite-capable Python/NumPy real numeric scalars (excluding bool/np.bool_)."""
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, float, np.integer, np.floating)
    )


def _validate_depth_map_array(depth_map: object) -> np.ndarray:
    """Ensure depth_map is a 2D numeric (floating or integer, never bool/complex/object) ndarray."""
    if not isinstance(depth_map, np.ndarray) or depth_map.ndim != 2:
        raise ValueError(
            f"depth_map must be a 2D numpy.ndarray, got {type(depth_map).__name__} "
            f"with ndim={getattr(depth_map, 'ndim', None)}."
        )
    if not (
        np.issubdtype(depth_map.dtype, np.floating)
        or np.issubdtype(depth_map.dtype, np.integer)
    ):
        raise ValueError(
            f"depth_map must have a floating or integer dtype, got {depth_map.dtype}."
        )
    return depth_map


def _extract_2d_depth_array(depth_np: np.ndarray) -> np.ndarray:
    """Unwrap only leading batch/channel singleton dims without collapsing spatial (H, W) dims."""
    if depth_np.ndim == 4 and depth_np.shape[0] == 1 and depth_np.shape[1] == 1:
        depth_2d = depth_np[0, 0]
    elif depth_np.ndim == 3 and depth_np.shape[0] == 1:
        depth_2d = depth_np[0]
    elif depth_np.ndim == 2:
        depth_2d = depth_np
    else:
        raise RuntimeError(
            f"Expected predicted_depth with shape (H, W), (1, H, W), or (1, 1, H, W), got {depth_np.shape}."
        )
    if depth_2d.shape[0] <= 0 or depth_2d.shape[1] <= 0:
        raise RuntimeError(f"Predicted depth map has empty spatial dimensions: {depth_2d.shape}.")
    return depth_2d


@runtime_checkable
class DepthBackendProtocol(Protocol):
    """Minimal protocol implemented by monocular depth estimation backends."""

    @property
    def device(self) -> str:
        ...

    def predict_depth_map(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return a 2D float32 depth map matching `frame_bgr.shape[:2]`."""
        ...


@dataclass(frozen=True)
class DepthScaleCalibration:
    """Linear or inverse-depth calibration mapping raw depth-map values to meters."""

    scale: float = 1.0
    shift: float = 0.0
    is_inverse_depth: bool = False

    def __post_init__(self) -> None:
        if not _is_real_number(self.scale) or not math.isfinite(float(self.scale)) or float(self.scale) <= 0.0:
            raise ValueError(f"DepthScaleCalibration.scale must be finite and > 0, got {self.scale!r}.")
        if not _is_real_number(self.shift) or not math.isfinite(float(self.shift)):
            raise ValueError(f"DepthScaleCalibration.shift must be finite, got {self.shift!r}.")
        if not isinstance(self.is_inverse_depth, bool):
            raise ValueError(
                f"DepthScaleCalibration.is_inverse_depth must be a bool, got {self.is_inverse_depth!r}."
            )
        object.__setattr__(self, "scale", float(self.scale))
        object.__setattr__(self, "shift", float(self.shift))

    def apply(self, raw_depth: float) -> Optional[float]:
        """Convert a single raw depth/disparity value to metric meters, or None if invalid."""
        if not _is_real_number(raw_depth):
            return None
        val = float(raw_depth)
        if not math.isfinite(val) or val <= _MIN_RAW_DEPTH:
            return None
        calibrated = (self.scale / val + self.shift) if self.is_inverse_depth else (self.scale * val + self.shift)
        if not math.isfinite(calibrated) or calibrated <= 0.0:
            return None
        return calibrated


def _coerce_1d_numeric_sequence(values: object, name: str) -> list[object]:
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be a 1D numpy.ndarray, got ndim={values.ndim}.")
        return list(values)
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
        return list(values)
    raise ValueError(f"{name} must be a numeric sequence or 1D numpy.ndarray.")


def fit_depth_scale_calibration(
    raw_values: Union[Sequence[float], np.ndarray],
    gt_distances_m: Union[Sequence[float], np.ndarray],
    *,
    is_inverse_depth: bool = False,
) -> DepthScaleCalibration:
    """Fit least-squares scale/shift calibration mapping raw depth samples to metric ground truth."""
    if not isinstance(is_inverse_depth, bool):
        raise ValueError(f"is_inverse_depth must be a bool, got {is_inverse_depth!r}.")
    raw_seq = _coerce_1d_numeric_sequence(raw_values, "raw_values")
    gt_seq = _coerce_1d_numeric_sequence(gt_distances_m, "gt_distances_m")

    if len(raw_seq) != len(gt_seq) or len(raw_seq) < 2:
        raise ValueError(
            f"Need equal-length sequences with >= 2 samples, got {len(raw_seq)} and {len(gt_seq)}."
        )

    xs: list[float] = []
    ys: list[float] = []
    for idx, (raw, gt) in enumerate(zip(raw_seq, gt_seq)):
        if not _is_real_number(raw) or not math.isfinite(float(raw)):
            raise ValueError(f"raw_values[{idx}] must be a finite number, got {raw!r}.")
        if not _is_real_number(gt) or not math.isfinite(float(gt)):
            raise ValueError(f"gt_distances_m[{idx}] must be a finite number, got {gt!r}.")
        r_f = float(raw)
        g_f = float(gt)
        if r_f <= _MIN_RAW_DEPTH:
            raise ValueError(f"raw_values[{idx}] must be > {_MIN_RAW_DEPTH}, got {r_f}.")
        if g_f <= 0.0:
            raise ValueError(f"gt_distances_m[{idx}] must be > 0, got {g_f}.")
        xs.append((1.0 / r_f) if is_inverse_depth else r_f)
        ys.append(g_f)

    n = float(len(xs))
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    if var_x <= 1e-12:
        raise ValueError("Cannot fit depth calibration from constant raw_values.")
    cov_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    scale = cov_xy / var_x
    shift = mean_y - scale * mean_x
    if not math.isfinite(scale) or scale <= 0.0 or not math.isfinite(shift):
        raise ValueError(
            f"Degenerate calibration fit (scale={scale}, shift={shift}); check input polarity/is_inverse_depth."
        )
    return DepthScaleCalibration(scale=scale, shift=shift, is_inverse_depth=is_inverse_depth)


class DepthAnythingV2Backend:
    """Lazy HuggingFace Depth Anything V2 wrapper with CUDA FP16 support and strict allowlist."""

    def __init__(
        self,
        model_id: str = DEFAULT_DEPTH_MODEL_ID,
        device: str = "auto",
        *,
        processor: Optional[object] = None,
        model: Optional[object] = None,
    ) -> None:
        self._model_id = validate_depth_model_id(model_id)
        self._device = resolve_device(device)

        if (processor is None) != (model is None):
            raise ConfigValidationError(
                "Both `processor` and `model` must be supplied together for dependency injection."
            )
        if processor is not None and model is not None:
            if not callable(processor):
                raise ConfigValidationError("Injected `processor` must be callable.")
            if not callable(model):
                raise ConfigValidationError("Injected `model` must be callable.")
            self._processor = processor
            self._model = model
            return

        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as exc:
            raise ImportError(
                "Depth Anything V2 requires optional HuggingFace dependencies. "
                "Install via: pip install 'transformers>=4.45.0' 'pillow>=10.0.0'"
            ) from exc

        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Depth Anything V2 requires PyTorch. Install via: pip install torch"
            ) from exc

        self._processor = AutoImageProcessor.from_pretrained(
            self._model_id,
            trust_remote_code=False,
        )
        loaded_model = AutoModelForDepthEstimation.from_pretrained(
            self._model_id,
            trust_remote_code=False,
        )
        loaded_model = loaded_model.to(self._device)
        loaded_model.eval()
        self._model = loaded_model

    @property
    def device(self) -> str:
        return self._device

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_relative_depth(self) -> bool:
        """True when this checkpoint outputs affine-invariant inverse disparity instead of meters."""
        return is_relative_depth_model(self._model_id)

    def predict_depth_map(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Predict a 2D float32 depth map aligned to the input BGR frame's `(H, W)` shape."""
        validated = validate_bgr_frame(frame_bgr, error_cls=ValueError)
        frame_h, frame_w = int(validated.shape[0]), int(validated.shape[1])
        frame_rgb = cv2.cvtColor(validated, cv2.COLOR_BGR2RGB)

        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError("PyTorch is required to run DepthAnythingV2Backend inference.") from exc

        try:
            from PIL import Image

            image_input: object = Image.fromarray(frame_rgb)
        except ImportError:
            image_input = frame_rgb

        processor_fn = self._processor
        if not callable(processor_fn):
            raise RuntimeError("Depth image processor is not callable.")
        raw_inputs = processor_fn(images=image_input, return_tensors="pt")
        if not isinstance(raw_inputs, Mapping):
            raise RuntimeError(
                f"Depth image processor must return a Mapping, got {type(raw_inputs).__name__}."
            )
        to_method = getattr(raw_inputs, "to", None)
        if callable(to_method):
            inputs: Mapping[str, object] = to_method(self._device)
        else:
            inputs = {
                str(k): (v.to(self._device) if callable(getattr(v, "to", None)) else v)
                for k, v in raw_inputs.items()
            }

        amp_ctx: contextlib.AbstractContextManager[object] = contextlib.nullcontext()
        if self._device == "cuda":
            amp_mod = getattr(torch, "amp", None)
            autocast_fn = getattr(amp_mod, "autocast", None) if amp_mod is not None else None
            if callable(autocast_fn):
                amp_ctx = autocast_fn("cuda", dtype=torch.float16)

        model_fn = self._model
        if not callable(model_fn):
            raise RuntimeError("Depth estimation model is not callable.")

        with torch.no_grad():
            with amp_ctx:
                outputs = model_fn(**inputs)

        predicted = getattr(outputs, "predicted_depth", None)
        if predicted is None:
            raise RuntimeError("Depth model output is missing `predicted_depth` tensor.")

        depth_np = np.asarray(predicted.detach().float().cpu().numpy())
        depth_2d = _extract_2d_depth_array(depth_np)

        if depth_2d.shape != (frame_h, frame_w):
            depth_2d = cv2.resize(
                np.ascontiguousarray(depth_2d, dtype=np.float32),
                (frame_w, frame_h),
                interpolation=cv2.INTER_LINEAR,
            )
        return np.ascontiguousarray(depth_2d, dtype=np.float32)


class DepthAnythingDistanceEstimator:
    """Estimates vehicle metric distance using centered bbox core-crop median on a depth map."""

    def __init__(
        self,
        backend: DepthBackendProtocol,
        *,
        calibration: DepthScaleCalibration = DepthScaleCalibration(),
        core_crop_ratio: float = 0.50,
    ) -> None:
        if not isinstance(backend, DepthBackendProtocol):
            raise ConfigValidationError(
                f"backend must implement DepthBackendProtocol, got {type(backend).__name__}."
            )
        if not isinstance(calibration, DepthScaleCalibration):
            raise ConfigValidationError(
                f"calibration must be a DepthScaleCalibration instance, got {calibration!r}."
            )
        if (
            not _is_real_number(core_crop_ratio)
            or not math.isfinite(float(core_crop_ratio))
            or not (0.0 < float(core_crop_ratio) <= 1.0)
        ):
            raise ConfigValidationError(
                f"core_crop_ratio must be finite and in (0.0, 1.0], got {core_crop_ratio!r}."
            )

        # Safety polarity guards in both directions:
        # 1) Relative checkpoints output inverse disparity (larger = closer) -> require is_inverse_depth=True
        # 2) Metric checkpoints output direct meters (larger = farther) -> reject is_inverse_depth=True
        raw_backend_model_id = getattr(backend, "model_id", None)
        backend_model_id = (
            raw_backend_model_id.strip() if isinstance(raw_backend_model_id, str) else None
        )
        backend_is_relative = bool(getattr(backend, "is_relative_depth", False)) or (
            backend_model_id in RELATIVE_DEPTH_MODELS
        )
        if backend_is_relative and not calibration.is_inverse_depth:
            raise ConfigValidationError(
                "Relative Depth Anything V2 checkpoints output inverse disparity (larger = closer) "
                "and require DepthScaleCalibration(..., is_inverse_depth=True) fitted via "
                "fit_depth_scale_calibration(). Use a '*-Metric-Outdoor-*' checkpoint for direct metric depth."
            )
        if (
            backend_model_id in ALLOWED_DEPTH_MODELS
            and not backend_is_relative
            and calibration.is_inverse_depth
        ):
            raise ConfigValidationError(
                f"Metric checkpoint '{backend_model_id}' already outputs direct metric depth (larger = farther) "
                "and must not be paired with is_inverse_depth=True."
            )

        self._backend = backend
        self._calibration = calibration
        self._core_crop_ratio = float(core_crop_ratio)

    @property
    def backend(self) -> DepthBackendProtocol:
        return self._backend

    @property
    def calibration(self) -> DepthScaleCalibration:
        return self._calibration

    @property
    def core_crop_ratio(self) -> float:
        return self._core_crop_ratio

    def predict_depth_map(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Predict and validate a 2D numeric depth map aligned with `frame_bgr.shape[:2]`."""
        validated = validate_bgr_frame(frame_bgr, error_cls=ValueError)
        expected_shape = (int(validated.shape[0]), int(validated.shape[1]))
        depth_map = _validate_depth_map_array(self._backend.predict_depth_map(validated))
        if depth_map.shape != expected_shape:
            raise ValueError(
                f"Depth map shape {depth_map.shape} does not match frame shape {expected_shape}."
            )
        return depth_map

    def estimate_from_depth_map(
        self,
        depth_map: np.ndarray,
        vehicle: TrackedVehicle,
    ) -> Optional[float]:
        """Extract calibrated metric distance [0.5, 200.0] m from the centered core crop of `vehicle.bbox`."""
        valid_map = _validate_depth_map_array(depth_map)
        frame_h, frame_w = int(valid_map.shape[0]), int(valid_map.shape[1])
        if frame_h <= 0 or frame_w <= 0:
            raise ValueError(f"depth_map must have positive dimensions, got {valid_map.shape}.")
        if not isinstance(vehicle, TrackedVehicle):
            raise ValueError(f"vehicle must be a TrackedVehicle instance, got {vehicle!r}.")

        clamped = vehicle.bbox.clamped(frame_w, frame_h)
        if clamped.width < 1.0 or clamped.height < 1.0:
            return None

        cx = (clamped.x1 + clamped.x2) / 2.0
        cy = (clamped.y1 + clamped.y2) / 2.0
        half_w = max(0.5, (clamped.width * self._core_crop_ratio) / 2.0)
        half_h = max(0.5, (clamped.height * self._core_crop_ratio) / 2.0)

        ix1 = max(0, min(frame_w - 1, int(math.floor(cx - half_w))))
        iy1 = max(0, min(frame_h - 1, int(math.floor(cy - half_h))))
        ix2 = max(ix1 + 1, min(frame_w, int(math.ceil(cx + half_w))))
        iy2 = max(iy1 + 1, min(frame_h, int(math.ceil(cy + half_h))))

        crop = valid_map[iy1:iy2, ix1:ix2]
        valid = crop[np.isfinite(crop) & (crop > _MIN_RAW_DEPTH)]
        if valid.size == 0:
            return None

        raw_median = float(np.median(valid))
        calibrated = self._calibration.apply(raw_median)
        if calibrated is None:
            return None
        return min(max(calibrated, MIN_DISTANCE_M), MAX_DISTANCE_M)

    def estimate(self, frame_bgr: np.ndarray, vehicle: TrackedVehicle) -> Optional[float]:
        """Predict frame depth map and estimate metric distance for a single vehicle."""
        depth_map = self.predict_depth_map(frame_bgr)
        return self.estimate_from_depth_map(depth_map, vehicle)


__all__ = [
    "ALLOWED_DEPTH_MODELS",
    "DEFAULT_DEPTH_MODEL_ID",
    "RELATIVE_DEPTH_MODELS",
    "DepthAnythingDistanceEstimator",
    "DepthAnythingV2Backend",
    "DepthBackendProtocol",
    "DepthScaleCalibration",
    "fit_depth_scale_calibration",
    "is_relative_depth_model",
    "validate_depth_model_id",
]
