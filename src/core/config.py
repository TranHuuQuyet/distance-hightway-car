"""Centralized configuration, validation helpers, and device resolution for HighwayGuard AI."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Mapping, Optional, Sequence

from src.core.models import DistanceMethod, PinholeMode, SmootherMode, VehicleClass, VehicleDimensions

VALID_DEVICES: tuple[str, ...] = ("auto", "cuda", "mps", "cpu")
RESOLVED_DEVICES: tuple[str, ...] = ("cuda", "mps", "cpu")
DEFAULT_DEPTH_MODEL_ID: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
RELATIVE_DEPTH_MODELS: tuple[str, ...] = (
    "depth-anything/Depth-Anything-V2-Small-hf",
)
ALLOWED_DEPTH_MODELS: tuple[str, ...] = (
    "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "depth-anything/Depth-Anything-V2-Small-hf",
    "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
)
METRIC_DEPTH_MODELS: tuple[str, ...] = tuple(
    model_id for model_id in ALLOWED_DEPTH_MODELS if model_id not in RELATIVE_DEPTH_MODELS
)

DEFAULT_VEHICLE_DIMENSIONS: Mapping[VehicleClass, VehicleDimensions] = MappingProxyType(
    {
        VehicleClass.CAR: VehicleDimensions(height_m=1.50, width_m=1.80),
        VehicleClass.MOTORCYCLE: VehicleDimensions(height_m=1.10, width_m=0.80),
        VehicleClass.BUS: VehicleDimensions(height_m=3.10, width_m=2.50),
        VehicleClass.TRUCK: VehicleDimensions(height_m=3.30, width_m=2.50),
    }
)


class ConfigValidationError(ValueError):
    """Raised when pipeline configuration or device settings are invalid."""


def validate_depth_model_id(model_id: object) -> str:
    """Validate a HuggingFace Depth Anything V2 checkpoint ID against the strict allowlist."""
    if not isinstance(model_id, str):
        raise ConfigValidationError(f"depth_model_id must be a string, got {type(model_id).__name__}.")
    stripped = model_id.strip()
    if not stripped or "\x00" in stripped or "://" in stripped or ".." in stripped:
        raise ConfigValidationError(f"Invalid or unsafe depth_model_id: {model_id!r}.")
    if stripped not in ALLOWED_DEPTH_MODELS:
        raise ConfigValidationError(
            f"Unsupported depth_model_id {model_id!r}. Allowed: {ALLOWED_DEPTH_MODELS}."
        )
    return stripped


def is_relative_depth_model(model_id: object) -> bool:
    """Return True if an allowlisted Depth Anything V2 checkpoint outputs relative inverse disparity."""
    return validate_depth_model_id(model_id) in RELATIVE_DEPTH_MODELS


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigValidationError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"{name} must be a finite number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num):
        raise ConfigValidationError(f"{name} must be finite, got {value!r}.")
    return num


def _polygon_area_2d(vertices: Sequence[tuple[float, float]]) -> float:
    total = 0.0
    count = len(vertices)
    for idx in range(count):
        x1, y1 = vertices[idx]
        x2, y2 = vertices[(idx + 1) % count]
        total += (x1 * y2) - (x2 * y1)
    return 0.5 * abs(total)


def _orientation(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> int:
    val = (b[1] - a[1]) * (c[0] - b[0]) - (b[0] - a[0]) * (c[1] - b[1])
    if abs(val) <= 1e-12:
        return 0
    return 1 if val > 0 else 2


def _on_segment(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
    return (
        min(a[0], c[0]) - 1e-12 <= b[0] <= max(a[0], c[0]) + 1e-12
        and min(a[1], c[1]) - 1e-12 <= b[1] <= max(a[1], c[1]) + 1e-12
    )


def _segments_intersect(
    p1: tuple[float, float],
    q1: tuple[float, float],
    p2: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    o1 = _orientation(p1, q1, p2)
    o2 = _orientation(p1, q1, q2)
    o3 = _orientation(p2, q2, p1)
    o4 = _orientation(p2, q2, q1)

    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and _on_segment(p1, p2, q1):
        return True
    if o2 == 0 and _on_segment(p1, q2, q1):
        return True
    if o3 == 0 and _on_segment(p2, p1, q2):
        return True
    if o4 == 0 and _on_segment(p2, q1, q2):
        return True
    return False


def _is_self_intersecting(vertices: Sequence[tuple[float, float]]) -> bool:
    count = len(vertices)
    if count < 4:
        return False
    edges = [(vertices[i], vertices[(i + 1) % count]) for i in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            if abs(i - j) <= 1 or (i == 0 and j == count - 1):
                continue
            if _segments_intersect(edges[i][0], edges[i][1], edges[j][0], edges[j][1]):
                return True
    return False


def validate_roi_polygon_ratios(
    roi_polygon_ratios: Sequence[Sequence[float]],
) -> tuple[tuple[float, float], ...]:
    """Validate normalized ROI polygon vertices and return an immutable tuple of pairs."""
    if isinstance(roi_polygon_ratios, (str, bytes)) or not isinstance(roi_polygon_ratios, Sequence):
        raise ConfigValidationError("roi_polygon_ratios must be a sequence of (x, y) pairs.")
    if len(roi_polygon_ratios) < 3:
        raise ConfigValidationError(
            f"roi_polygon_ratios must contain at least 3 vertices, got {len(roi_polygon_ratios)}."
        )

    normalized: list[tuple[float, float]] = []
    for idx, vertex in enumerate(roi_polygon_ratios):
        if isinstance(vertex, (str, bytes)) or not isinstance(vertex, Sequence) or len(vertex) != 2:
            raise ConfigValidationError(f"ROI vertex {idx} must be a 2-element (x, y) pair, got {vertex!r}.")
        x = _require_finite_float(vertex[0], f"ROI vertex {idx}.x")
        y = _require_finite_float(vertex[1], f"ROI vertex {idx}.y")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ConfigValidationError(
                f"ROI vertex {idx} coordinates must be in [0.0, 1.0], got ({x}, {y})."
            )
        normalized.append((x, y))

    if _polygon_area_2d(normalized) <= 1e-6:
        raise ConfigValidationError("roi_polygon_ratios must form a non-degenerate polygon with positive area.")
    if _is_self_intersecting(normalized):
        raise ConfigValidationError("roi_polygon_ratios must not form a self-intersecting polygon.")

    return tuple(normalized)


def validate_region_split_ratios(
    region_split_ratios: Sequence[float],
) -> tuple[float, float]:
    """Validate horizontal Left|Center|Right split ratios and return a 2-float tuple."""
    if isinstance(region_split_ratios, (str, bytes)) or not isinstance(region_split_ratios, Sequence):
        raise ConfigValidationError("region_split_ratios must be a 2-element sequence.")
    if len(region_split_ratios) != 2:
        raise ConfigValidationError("region_split_ratios must contain exactly 2 split ratios.")
    left_split = _require_finite_float(region_split_ratios[0], "region_split_ratios[0]")
    right_split = _require_finite_float(region_split_ratios[1], "region_split_ratios[1]")
    if not (0.0 < left_split < right_split < 1.0):
        raise ConfigValidationError(
            f"region_split_ratios must satisfy 0 < left < right < 1, got ({left_split}, {right_split})."
        )
    return (left_split, right_split)


def _detect_torch_accelerators() -> tuple[bool, bool]:
    """Safely query PyTorch CUDA and Apple MPS availability without hard failing if absent."""
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return (False, False)

    cuda_ok = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    mps_ok = bool(mps_backend and mps_backend.is_available())
    return (cuda_ok, mps_ok)


def resolve_device(
    requested: str,
    *,
    cuda_available: Optional[bool] = None,
    mps_available: Optional[bool] = None,
) -> str:
    """Resolve runtime device in strict priority order: cuda -> mps -> cpu."""
    if not isinstance(requested, str):
        raise ConfigValidationError(f"device must be a string, got {requested!r}.")
    normalized = requested.strip().lower()
    if normalized not in VALID_DEVICES:
        raise ConfigValidationError(
            f"Unsupported device '{requested}'. Expected one of {VALID_DEVICES}."
        )

    if cuda_available is None or mps_available is None:
        detected_cuda, detected_mps = _detect_torch_accelerators()
        if cuda_available is None:
            cuda_available = detected_cuda
        if mps_available is None:
            mps_available = detected_mps

    if normalized == "auto":
        if cuda_available:
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"

    if normalized == "cuda" and not cuda_available:
        raise ConfigValidationError("Requested device 'cuda' is not available on this host.")
    if normalized == "mps" and not mps_available:
        raise ConfigValidationError("Requested device 'mps' is not available on this host.")

    return normalized


@dataclass(frozen=True)
class CameraConfig:
    """Camera optical parameters for Pinhole distance estimation."""

    focal_length_px: Optional[float] = None
    fov_deg: float = 70.0
    pinhole_mode: PinholeMode = PinholeMode.HEIGHT

    def __post_init__(self) -> None:
        if self.focal_length_px is not None:
            f_px = _require_finite_float(self.focal_length_px, "focal_length_px")
            if f_px <= 0.0:
                raise ConfigValidationError(f"focal_length_px must be > 0, got {f_px}.")
            object.__setattr__(self, "focal_length_px", f_px)

        fov = _require_finite_float(self.fov_deg, "fov_deg")
        if not (0.1 <= fov <= 179.9):
            raise ConfigValidationError(f"fov_deg must be in [0.1, 179.9], got {fov}.")
        object.__setattr__(self, "fov_deg", fov)

        if not isinstance(self.pinhole_mode, PinholeMode):
            raise ConfigValidationError(
                f"pinhole_mode must be a PinholeMode enum, got {self.pinhole_mode!r}."
            )


@dataclass(frozen=True)
class AlertThresholds:
    """Distance, TTC, hysteresis, sliding window, and cooldown thresholds for collision warning."""

    warning_distance_m: float = 25.0
    danger_distance_m: float = 12.0
    warning_ttc_sec: float = 4.0
    danger_ttc_sec: float = 2.2
    min_closing_speed_mps: float = 0.5
    debounce_frames: int = 3
    cooldown_sec: float = 4.0
    window_size: int = 5

    def __post_init__(self) -> None:
        w_dist = _require_finite_float(self.warning_distance_m, "warning_distance_m")
        d_dist = _require_finite_float(self.danger_distance_m, "danger_distance_m")
        if not (0.0 < d_dist < w_dist):
            raise ConfigValidationError(
                f"Distance thresholds must satisfy 0 < danger ({d_dist}) < warning ({w_dist})."
            )
        object.__setattr__(self, "warning_distance_m", w_dist)
        object.__setattr__(self, "danger_distance_m", d_dist)

        w_ttc = _require_finite_float(self.warning_ttc_sec, "warning_ttc_sec")
        d_ttc = _require_finite_float(self.danger_ttc_sec, "danger_ttc_sec")
        if not (0.0 < d_ttc < w_ttc):
            raise ConfigValidationError(
                f"TTC thresholds must satisfy 0 < danger ({d_ttc}) < warning ({w_ttc})."
            )
        object.__setattr__(self, "warning_ttc_sec", w_ttc)
        object.__setattr__(self, "danger_ttc_sec", d_ttc)

        min_v = _require_finite_float(self.min_closing_speed_mps, "min_closing_speed_mps")
        if min_v < 0.0:
            raise ConfigValidationError(f"min_closing_speed_mps must be >= 0, got {min_v}.")
        object.__setattr__(self, "min_closing_speed_mps", min_v)

        _require_positive_int(self.debounce_frames, "debounce_frames")

        cooldown = _require_finite_float(self.cooldown_sec, "cooldown_sec")
        if cooldown < 0.0:
            raise ConfigValidationError(f"cooldown_sec must be >= 0, got {cooldown}.")
        object.__setattr__(self, "cooldown_sec", cooldown)

        if isinstance(self.window_size, bool) or not isinstance(self.window_size, int) or self.window_size < 2:
            raise ConfigValidationError(f"window_size must be an integer >= 2, got {self.window_size!r}.")


@dataclass(frozen=True)
class PipelineConfig:
    """Validated configuration parameters for detection, tracking, ROI, kinematics, and resizing."""

    model_path: str = "yolo11s.pt"
    tracker_config: str = "botsort.yaml"
    device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"
    imgsz: int = 640
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    target_width: int = 1280
    target_height: int = 720
    # Normalized (x, y) vertices in [0.0, 1.0]: bottom-left, top-left, top-right, bottom-right
    roi_polygon_ratios: tuple[tuple[float, float], ...] = (
        (0.15, 0.95),
        (0.42, 0.58),
        (0.58, 0.58),
        (0.85, 0.95),
    )
    # Horizontal split boundaries (normalized x) for Left | Center | Right density
    region_split_ratios: tuple[float, float] = (0.33, 0.67)
    camera: CameraConfig = field(default_factory=CameraConfig)
    smoother_mode: SmootherMode = SmootherMode.KALMAN
    ema_alpha: float = 0.35
    max_stale_frames: int = 30
    alert_thresholds: AlertThresholds = field(default_factory=AlertThresholds)
    distance_method: DistanceMethod = DistanceMethod.PINHOLE
    depth_model_id: str = DEFAULT_DEPTH_MODEL_ID
    depth_core_crop_ratio: float = 0.50
    depth_stride: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.model_path, str) or not self.model_path.strip():
            raise ConfigValidationError("model_path must be a non-empty string.")
        if not isinstance(self.tracker_config, str) or not self.tracker_config.strip():
            raise ConfigValidationError("tracker_config must be a non-empty string.")
        if not isinstance(self.device, str):
            raise ConfigValidationError(f"device must be a string, got {self.device!r}.")

        normalized_device = self.device.strip().lower()
        if normalized_device not in VALID_DEVICES:
            raise ConfigValidationError(
                f"Unsupported device '{self.device}'. Expected one of {VALID_DEVICES}."
            )
        object.__setattr__(self, "device", normalized_device)

        _require_positive_int(self.imgsz, "imgsz")
        _require_positive_int(self.target_width, "target_width")
        _require_positive_int(self.target_height, "target_height")

        conf = _require_finite_float(self.conf_threshold, "conf_threshold")
        if not (0.0 < conf <= 1.0):
            raise ConfigValidationError(f"conf_threshold must be in (0.0, 1.0], got {conf}.")
        object.__setattr__(self, "conf_threshold", conf)

        iou = _require_finite_float(self.iou_threshold, "iou_threshold")
        if not (0.0 <= iou <= 1.0):
            raise ConfigValidationError(f"iou_threshold must be in [0.0, 1.0], got {iou}.")
        object.__setattr__(self, "iou_threshold", iou)

        object.__setattr__(
            self,
            "roi_polygon_ratios",
            validate_roi_polygon_ratios(self.roi_polygon_ratios),
        )
        object.__setattr__(
            self,
            "region_split_ratios",
            validate_region_split_ratios(self.region_split_ratios),
        )

        if not isinstance(self.camera, CameraConfig):
            raise ConfigValidationError("camera must be a CameraConfig instance.")
        if not isinstance(self.smoother_mode, SmootherMode):
            raise ConfigValidationError(
                f"smoother_mode must be a SmootherMode enum, got {self.smoother_mode!r}."
            )
        alpha = _require_finite_float(self.ema_alpha, "ema_alpha")
        if not (0.0 < alpha <= 1.0):
            raise ConfigValidationError(f"ema_alpha must be in (0.0, 1.0], got {alpha}.")
        object.__setattr__(self, "ema_alpha", alpha)

        _require_positive_int(self.max_stale_frames, "max_stale_frames")
        if not isinstance(self.alert_thresholds, AlertThresholds):
            raise ConfigValidationError("alert_thresholds must be an AlertThresholds instance.")
        if not isinstance(self.distance_method, DistanceMethod):
            raise ConfigValidationError(
                f"distance_method must be a DistanceMethod enum, got {self.distance_method!r}."
            )
        object.__setattr__(self, "depth_model_id", validate_depth_model_id(self.depth_model_id))
        crop_ratio = _require_finite_float(self.depth_core_crop_ratio, "depth_core_crop_ratio")
        if not (0.0 < crop_ratio <= 1.0):
            raise ConfigValidationError(
                f"depth_core_crop_ratio must be in (0.0, 1.0], got {crop_ratio}."
            )
        object.__setattr__(self, "depth_core_crop_ratio", crop_ratio)
        _require_positive_int(self.depth_stride, "depth_stride")
