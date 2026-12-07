"""Trapezoid ROI filtering, lead-vehicle selection, and 3-region density analytics."""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np
import supervision as sv

from src.core.config import (
    ConfigValidationError,
    validate_region_split_ratios,
    validate_roi_polygon_ratios,
)
from src.core.models import BoundingBox, TrackedVehicle, ZoneDensity


class RoiTargetAnalyzer:
    """Evaluates vehicles against a normalized Trapezoid ROI and horizontal density zones."""

    def __init__(
        self,
        roi_polygon_ratios: Sequence[Sequence[float]],
        region_split_ratios: Sequence[float],
        frame_width: int,
        frame_height: int,
    ) -> None:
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

        validated_roi = validate_roi_polygon_ratios(roi_polygon_ratios)
        self._left_split, self._right_split = validate_region_split_ratios(region_split_ratios)
        self._frame_width = frame_width
        self._frame_height = frame_height

        polygon_pts = np.array(
            [
                [
                    min(int(round(x * frame_width)), frame_width - 1),
                    min(int(round(y * frame_height)), frame_height - 1),
                ]
                for x, y in validated_roi
            ],
            dtype=np.int32,
        )
        if cv2.contourArea(polygon_pts) <= 0.0:
            raise ConfigValidationError("Scaled ROI polygon has zero pixel area at target resolution.")

        polygon_pts.setflags(write=False)
        self._polygon = polygon_pts
        self._zone = sv.PolygonZone(
            polygon=self._polygon,
            triggering_anchors=(sv.Position.BOTTOM_CENTER,),
        )

    @property
    def polygon_points(self) -> np.ndarray:
        """Read-only copy of pixel-space ROI polygon vertices of shape (N, 2)."""
        return self._polygon.copy()

    def analyze(
        self,
        vehicles: Sequence[TrackedVehicle],
    ) -> tuple[tuple[TrackedVehicle, ...], Optional[TrackedVehicle], ZoneDensity]:
        """Classify ROI membership, pick closest lead vehicle, and count 3-region density."""
        if not vehicles:
            return (), None, ZoneDensity(left=0, center=0, right=0)

        visible_items: list[tuple[TrackedVehicle, BoundingBox]] = []
        for vehicle in vehicles:
            clamped = vehicle.bbox.clamped(self._frame_width, self._frame_height)
            if clamped.width <= 0.0 or clamped.height <= 0.0:
                continue
            visible_items.append((vehicle, clamped))

        if not visible_items:
            return (), None, ZoneDensity(left=0, center=0, right=0)

        # Clamp query coordinates into [0, W-1] x [0, H-1] so bottom/right edge boxes align
        # with the pixel mask generated from [0, W-1] x [0, H-1] polygon vertices.
        max_x_idx = float(self._frame_width - 1)
        max_y_idx = float(self._frame_height - 1)
        xyxy = np.array(
            [
                [
                    min(b.x1, max_x_idx),
                    min(b.y1, max_y_idx),
                    min(b.x2, max_x_idx),
                    min(b.y2, max_y_idx),
                ]
                for _, b in visible_items
            ],
            dtype=np.float32,
        )
        tracker_ids = np.array([v.track_id for v, _ in visible_items], dtype=np.int64)

        detections = sv.Detections(xyxy=xyxy, tracker_id=tracker_ids)
        in_roi_mask = self._zone.trigger(detections=detections)

        left_count = 0
        center_count = 0
        right_count = 0
        lead_index: Optional[int] = None
        best_rank: tuple[float, float] = (-1.0, -1.0)

        for idx, (_, bbox) in enumerate(visible_items):
            bottom_x, _ = bbox.bottom_center
            norm_x = bottom_x / float(self._frame_width)
            if norm_x < self._left_split:
                left_count += 1
            elif norm_x <= self._right_split:
                center_count += 1
            else:
                right_count += 1

            if bool(in_roi_mask[idx]):
                rank = (bbox.y2, bbox.height)
                if rank > best_rank:
                    best_rank = rank
                    lead_index = idx

        updated_vehicles: list[TrackedVehicle] = []
        for idx, (vehicle, bbox) in enumerate(visible_items):
            updated_vehicles.append(
                TrackedVehicle(
                    track_id=vehicle.track_id,
                    vehicle_class=vehicle.vehicle_class,
                    confidence=vehicle.confidence,
                    bbox=bbox,
                    in_roi=bool(in_roi_mask[idx]),
                    is_lead=(idx == lead_index),
                )
            )

        lead_vehicle = updated_vehicles[lead_index] if lead_index is not None else None
        density = ZoneDensity(left=left_count, center=center_count, right=right_count)
        return tuple(updated_vehicles), lead_vehicle, density
