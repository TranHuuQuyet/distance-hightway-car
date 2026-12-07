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


# COCO class ID -> VehicleClass mapping
COCO_VEHICLE_CLASSES: dict[int, VehicleClass] = {
    2: VehicleClass.CAR,
    3: VehicleClass.MOTORCYCLE,
    5: VehicleClass.BUS,
    7: VehicleClass.TRUCK,
}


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
class FrameAnalysisResult:
    """Structured analysis result for a single processed video frame.

    Note: `inference_ms` and `fps` measure per-frame detection, tracking, and ROI
    analysis execution time (excluding video decode, resize, annotation, and encode).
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
