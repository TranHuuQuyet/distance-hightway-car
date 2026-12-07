"""Monocular Pinhole distance estimation for HighwayGuard AI."""

from __future__ import annotations

import math
from typing import Mapping, Optional

from src.core.config import DEFAULT_VEHICLE_DIMENSIONS, CameraConfig, ConfigValidationError
from src.core.models import PinholeMode, TrackedVehicle, VehicleClass, VehicleDimensions

MIN_DISTANCE_M: float = 0.5
MAX_DISTANCE_M: float = 200.0
MIN_PIXEL_EXTENT: float = 1.0


class PinholeDistanceEstimator:
    """Estimates metric distance (meters) from bounding-box dimensions and camera optics."""

    def __init__(
        self,
        camera: CameraConfig = CameraConfig(),
        vehicle_dimensions: Optional[Mapping[VehicleClass, VehicleDimensions]] = None,
    ) -> None:
        if not isinstance(camera, CameraConfig):
            raise ConfigValidationError("camera must be a CameraConfig instance.")
        self._camera = camera
        source_dims = vehicle_dimensions if vehicle_dimensions is not None else DEFAULT_VEHICLE_DIMENSIONS
        validated_dims: dict[VehicleClass, VehicleDimensions] = {}
        for cls_key, dim_val in source_dims.items():
            if not isinstance(cls_key, VehicleClass) or not isinstance(dim_val, VehicleDimensions):
                raise ConfigValidationError(
                    f"vehicle_dimensions must map VehicleClass -> VehicleDimensions, got {cls_key!r}: {dim_val!r}."
                )
            validated_dims[cls_key] = dim_val
        self._dimensions = validated_dims

    @property
    def camera(self) -> CameraConfig:
        return self._camera

    def effective_focal_length_px(self, frame_width: int, frame_height: int) -> float:
        """Return explicit focal_length_px or derive it from fov_deg and frame size."""
        if (
            isinstance(frame_width, bool)
            or isinstance(frame_height, bool)
            or not isinstance(frame_width, int)
            or not isinstance(frame_height, int)
            or frame_width <= 0
            or frame_height <= 0
        ):
            raise ConfigValidationError(
                f"Frame dimensions must be positive integers, got {frame_width}x{frame_height}."
            )

        if self._camera.focal_length_px is not None:
            return self._camera.focal_length_px

        dim_px = (
            float(frame_height)
            if self._camera.pinhole_mode == PinholeMode.HEIGHT
            else float(frame_width)
        )
        half_fov_rad = math.radians(self._camera.fov_deg) / 2.0
        return dim_px / (2.0 * math.tan(half_fov_rad))

    def estimate(
        self,
        vehicle: TrackedVehicle,
        frame_width: int,
        frame_height: int,
    ) -> Optional[float]:
        """Estimate clamped metric distance [0.5, 200.0] m, or None if bbox extent < 1 px."""
        focal_px = self.effective_focal_length_px(frame_width, frame_height)
        dims = self._dimensions.get(vehicle.vehicle_class)
        if dims is None:
            return None

        if self._camera.pinhole_mode == PinholeMode.HEIGHT:
            ref_m = dims.height_m
            px_extent = vehicle.bbox.height
        else:
            ref_m = dims.width_m
            px_extent = vehicle.bbox.width

        if not math.isfinite(px_extent) or px_extent < MIN_PIXEL_EXTENT:
            return None

        raw_distance = (ref_m * focal_px) / px_extent
        return min(max(raw_distance, MIN_DISTANCE_M), MAX_DISTANCE_M)
