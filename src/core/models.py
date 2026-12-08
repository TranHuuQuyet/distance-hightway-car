"""Typed domain models and detector protocol for HighwayGuard AI."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional, Protocol, runtime_checkable

import numpy as np


class VehicleClass(str, Enum):
    """Supported highway vehicle categories mapped from COCO classes."""

    CAR = "car"
    MOTORCYCLE = "motorcycle"
    BUS = "bus"
    TRUCK = "truck"


class AlertLevel(str, Enum):
    """Forward collision risk classification levels."""

    SAFE = "SAFE"
    WARNING = "WARNING"
    DANGER = "DANGER"


class PinholeMode(str, Enum):
    """Bounding-box dimension used by the Pinhole distance model."""

    HEIGHT = "height"
    WIDTH = "width"


class SmootherMode(str, Enum):
    """Temporal filtering strategy for per-track distance smoothing."""

    KALMAN = "kalman"
    EMA = "ema"


class DistanceMethod(str, Enum):
    """Monocular vehicle distance estimation strategy."""

    PINHOLE = "pinhole"
    DEPTH_ANYTHING = "depth_anything"


# COCO class ID -> VehicleClass mapping
COCO_VEHICLE_CLASSES: dict[int, VehicleClass] = {
    2: VehicleClass.CAR,
    3: VehicleClass.MOTORCYCLE,
    5: VehicleClass.BUS,
    7: VehicleClass.TRUCK,
}


@dataclass(frozen=True)
class VehicleDimensions:
    """Reference physical dimensions (meters) for a vehicle class."""

    height_m: float
    width_m: float

    def __post_init__(self) -> None:
        for name, val in (("height_m", self.height_m), ("width_m", self.width_m)):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise ValueError(f"VehicleDimensions.{name} must be finite and > 0, got {val!r}.")


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned 2D bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name, val in (("x1", self.x1), ("y1", self.y1), ("x2", self.x2), ("y2", self.y2)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"BoundingBox.{name} must be a finite number, got {val!r}.")
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"BoundingBox requires x2 >= x1 and y2 >= y1, got ({self.x1}, {self.y1}, {self.x2}, {self.y2})."
            )

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def clamped(self, frame_width: int, frame_height: int) -> BoundingBox:
        """Return a copy clamped to frame pixel boundaries [0, frame_width] x [0, frame_height]."""
        if (
            isinstance(frame_width, bool)
            or isinstance(frame_height, bool)
            or not isinstance(frame_width, int)
            or not isinstance(frame_height, int)
            or frame_width <= 0
            or frame_height <= 0
        ):
            raise ValueError(f"Frame dimensions must be positive integers, got {frame_width}x{frame_height}.")
        max_x = float(frame_width)
        max_y = float(frame_height)
        cx1 = min(max(float(self.x1), 0.0), max_x)
        cy1 = min(max(float(self.y1), 0.0), max_y)
        cx2 = min(max(float(self.x2), 0.0), max_x)
        cy2 = min(max(float(self.y2), 0.0), max_y)
        return BoundingBox(x1=cx1, y1=cy1, x2=cx2, y2=cy2)


@dataclass(frozen=True)
class TrackedVehicle:
    """Single tracked vehicle detection within a frame."""

    track_id: int
    vehicle_class: VehicleClass
    confidence: float
    bbox: BoundingBox
    in_roi: bool = False
    is_lead: bool = False
    distance_m: Optional[float] = None

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int) or self.track_id < 0:
            raise ValueError(f"track_id must be a non-negative integer, got {self.track_id!r}.")
        if not isinstance(self.vehicle_class, VehicleClass):
            raise ValueError(
                f"vehicle_class must be a VehicleClass enum member, got {self.vehicle_class!r}."
            )
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(float(self.confidence))
            or not (0.0 <= float(self.confidence) <= 1.0)
        ):
            raise ValueError(f"confidence must be finite in [0.0, 1.0], got {self.confidence!r}.")
        if self.distance_m is not None:
            if (
                isinstance(self.distance_m, bool)
                or not isinstance(self.distance_m, (int, float))
                or not math.isfinite(float(self.distance_m))
                or float(self.distance_m) <= 0.0
            ):
                raise ValueError(f"distance_m must be finite and > 0, got {self.distance_m!r}.")


@dataclass(frozen=True)
class ZoneDensity:
    """Vehicle counts distributed across left, center, and right horizontal frame regions."""

    left: int
    center: int
    right: int

    def __post_init__(self) -> None:
        for name, count in (("left", self.left), ("center", self.center), ("right", self.right)):
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"ZoneDensity.{name} must be a non-negative integer, got {count!r}.")

    @property
    def total(self) -> int:
        return self.left + self.center + self.right


@dataclass(frozen=True)
class LeadKinematics:
    """Smoothed distance, closing velocity, TTC, and debounced risk state for the lead vehicle."""

    track_id: int
    raw_distance_m: float
    smoothed_distance_m: float
    relative_velocity_mps: float
    ttc_sec: Optional[float]
    alert_level: AlertLevel

    def __post_init__(self) -> None:
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int) or self.track_id < 0:
            raise ValueError(f"track_id must be a non-negative integer, got {self.track_id!r}.")
        for name, val in (
            ("raw_distance_m", self.raw_distance_m),
            ("smoothed_distance_m", self.smoothed_distance_m),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise ValueError(f"LeadKinematics.{name} must be finite and > 0, got {val!r}.")
        if (
            isinstance(self.relative_velocity_mps, bool)
            or not isinstance(self.relative_velocity_mps, (int, float))
            or not math.isfinite(float(self.relative_velocity_mps))
        ):
            raise ValueError(
                f"LeadKinematics.relative_velocity_mps must be finite, got {self.relative_velocity_mps!r}."
            )
        if self.ttc_sec is not None:
            if (
                isinstance(self.ttc_sec, bool)
                or not isinstance(self.ttc_sec, (int, float))
                or not math.isfinite(float(self.ttc_sec))
                or float(self.ttc_sec) <= 0.0
            ):
                raise ValueError(f"LeadKinematics.ttc_sec must be finite and > 0, got {self.ttc_sec!r}.")
        if not isinstance(self.alert_level, AlertLevel):
            raise ValueError(f"alert_level must be an AlertLevel enum, got {self.alert_level!r}.")


@dataclass(frozen=True)
class AlertEvent:
    """Deduplicated collision warning event emitted on escalation or cooldown expiry."""

    frame_index: int
    timestamp_sec: float
    track_id: int
    vehicle_class: VehicleClass
    alert_level: AlertLevel
    distance_m: float
    relative_velocity_mps: float
    ttc_sec: Optional[float]

    def __post_init__(self) -> None:
        if isinstance(self.frame_index, bool) or not isinstance(self.frame_index, int) or self.frame_index < 0:
            raise ValueError(f"frame_index must be a non-negative integer, got {self.frame_index!r}.")
        if (
            isinstance(self.timestamp_sec, bool)
            or not isinstance(self.timestamp_sec, (int, float))
            or not math.isfinite(float(self.timestamp_sec))
            or float(self.timestamp_sec) < 0.0
        ):
            raise ValueError(f"timestamp_sec must be finite and >= 0, got {self.timestamp_sec!r}.")
        if isinstance(self.track_id, bool) or not isinstance(self.track_id, int) or self.track_id < 0:
            raise ValueError(f"track_id must be a non-negative integer, got {self.track_id!r}.")
        if not isinstance(self.vehicle_class, VehicleClass):
            raise ValueError(f"vehicle_class must be a VehicleClass enum, got {self.vehicle_class!r}.")
        if not isinstance(self.alert_level, AlertLevel):
            raise ValueError(f"alert_level must be an AlertLevel enum, got {self.alert_level!r}.")
        if (
            isinstance(self.distance_m, bool)
            or not isinstance(self.distance_m, (int, float))
            or not math.isfinite(float(self.distance_m))
            or float(self.distance_m) <= 0.0
        ):
            raise ValueError(f"distance_m must be finite and > 0, got {self.distance_m!r}.")
        if (
            isinstance(self.relative_velocity_mps, bool)
            or not isinstance(self.relative_velocity_mps, (int, float))
            or not math.isfinite(float(self.relative_velocity_mps))
        ):
            raise ValueError(
                f"relative_velocity_mps must be finite, got {self.relative_velocity_mps!r}."
            )
        if self.ttc_sec is not None:
            if (
                isinstance(self.ttc_sec, bool)
                or not isinstance(self.ttc_sec, (int, float))
                or not math.isfinite(float(self.ttc_sec))
                or float(self.ttc_sec) <= 0.0
            ):
                raise ValueError(f"ttc_sec must be finite and > 0, got {self.ttc_sec!r}.")


@dataclass(frozen=True)
class FrameAnalysisResult:
    """Structured analysis result for a single processed video frame.

    Note: `inference_ms` and `fps` measure per-frame detection, tracking, ROI, and
    kinematics execution time (excluding video decode, resize, annotation, and encode).
    """

    frame_index: int
    timestamp_sec: float
    frame_width: int
    frame_height: int
    vehicles: tuple[TrackedVehicle, ...]
    lead_vehicle: Optional[TrackedVehicle]
    density: ZoneDensity
    inference_ms: float
    fps: float
    lead_kinematics: Optional[LeadKinematics] = None
    alert_event: Optional[AlertEvent] = None


@dataclass(frozen=True)
class VideoRunSummary:
    """Aggregate execution summary returned after processing a video.

    Note: `avg_fps` reflects end-to-end wall-clock throughput across the full video run,
    while `avg_inference_ms` averages per-frame `FrameAnalysisResult.inference_ms`.
    """

    input_path: str
    output_path: Optional[str]
    device_used: str
    total_frames: int
    avg_fps: float
    avg_inference_ms: float
    unique_track_ids: int
    frames_with_lead_vehicle: int
    warning_frames: int = 0
    danger_frames: int = 0
    alert_events_count: int = 0


@runtime_checkable
class DetectorProtocol(Protocol):
    """Protocol for vehicle detection and multi-object tracking backends."""

    @property
    def device(self) -> str:
        """Resolved execution device ('cuda', 'mps', or 'cpu')."""
        ...

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[TrackedVehicle]:
        """Run detection and tracking on a BGR frame and return tracked vehicles."""
        ...
