"""Frame annotation utilities using Roboflow supervision and OpenCV."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import supervision as sv

from src.core.config import ConfigValidationError, validate_region_split_ratios
from src.core.models import (
    COCO_VEHICLE_CLASSES,
    AlertLevel,
    FrameAnalysisResult,
    TrackedVehicle,
    VehicleClass,
)
from src.core.video_io import VideoIOError, validate_bgr_frame

_COLOR_OUTSIDE_ROI = sv.Color.from_hex("#38BDF8")  # Sky blue
_COLOR_IN_ROI = sv.Color.from_hex("#22C55E")       # Emerald green
_COLOR_LEAD = sv.Color.from_hex("#EF4444")         # Bright red
_COLOR_ROI_LINE = sv.Color.from_hex("#FACC15")     # Amber/yellow
_COLOR_ROI_FILL_BGR = (0, 200, 255)
_VEHICLE_TO_CLASS_ID: dict[VehicleClass, int] = {
    v_cls: cls_id for cls_id, v_cls in COCO_VEHICLE_CLASSES.items()
}


def _vehicles_to_detections(vehicles: Sequence[TrackedVehicle]) -> sv.Detections:
    if not vehicles:
        return sv.Detections.empty()
    xyxy = np.array(
        [[v.bbox.x1, v.bbox.y1, v.bbox.x2, v.bbox.y2] for v in vehicles],
        dtype=np.float32,
    )
    class_ids = np.array([_VEHICLE_TO_CLASS_ID[v.vehicle_class] for v in vehicles], dtype=int)
    tracker_ids = np.array([v.track_id for v in vehicles], dtype=np.int64)
    confidences = np.array([v.confidence for v in vehicles], dtype=np.float32)
    return sv.Detections(
        xyxy=xyxy,
        class_id=class_ids,
        tracker_id=tracker_ids,
        confidence=confidences,
    )


class FrameVisualizer:
    """Renders ROI overlay, vehicle boxes, lead highlight, density guides, and FPS HUD."""

    def __init__(
        self,
        roi_polygon: np.ndarray,
        region_split_ratios: Sequence[float],
    ) -> None:
        raw_polygon = np.asarray(roi_polygon)
        if raw_polygon.ndim != 2 or raw_polygon.shape[0] < 3 or raw_polygon.shape[1] != 2:
            raise ConfigValidationError(
                f"roi_polygon must have shape (N>=3, 2), got {raw_polygon.shape}."
            )
        if raw_polygon.dtype == np.bool_ or not np.issubdtype(raw_polygon.dtype, np.integer):
            raise ConfigValidationError(
                f"roi_polygon must contain integer pixel coordinates, got dtype {raw_polygon.dtype}."
            )
        polygon_arr = raw_polygon.astype(np.int32, copy=True)
        if cv2.contourArea(polygon_arr) <= 0.0:
            raise ConfigValidationError("roi_polygon must define a polygon with positive pixel area.")
        self._roi_polygon = polygon_arr
        self._left_split, self._right_split = validate_region_split_ratios(region_split_ratios)

        self._outside_box_annotator = sv.BoxAnnotator(
            color=_COLOR_OUTSIDE_ROI,
            thickness=2,
            color_lookup=sv.ColorLookup.INDEX,
        )
        self._in_roi_box_annotator = sv.BoxAnnotator(
            color=_COLOR_IN_ROI,
            thickness=2,
            color_lookup=sv.ColorLookup.INDEX,
        )
        self._lead_box_annotator = sv.BoxAnnotator(
            color=_COLOR_LEAD,
            thickness=3,
            color_lookup=sv.ColorLookup.INDEX,
        )

        self._outside_label_annotator = sv.LabelAnnotator(
            color=_COLOR_OUTSIDE_ROI,
            text_color=sv.Color.BLACK,
            text_scale=0.45,
            text_padding=4,
            color_lookup=sv.ColorLookup.INDEX,
        )
        self._in_roi_label_annotator = sv.LabelAnnotator(
            color=_COLOR_IN_ROI,
            text_color=sv.Color.BLACK,
            text_scale=0.45,
            text_padding=4,
            color_lookup=sv.ColorLookup.INDEX,
        )
        self._lead_label_annotator = sv.LabelAnnotator(
            color=_COLOR_LEAD,
            text_color=sv.Color.WHITE,
            text_scale=0.5,
            text_thickness=2,
            text_padding=5,
            color_lookup=sv.ColorLookup.INDEX,
        )

    def _draw_roi_and_guides(self, canvas: np.ndarray) -> None:
        height, width = canvas.shape[:2]
        rx, ry, rw, rh = cv2.boundingRect(self._roi_polygon)
        x1 = max(0, rx)
        y1 = max(0, ry)
        x2 = min(width, rx + rw)
        y2 = min(height, ry + rh)
        if x2 > x1 and y2 > y1:
            roi_crop = canvas[y1:y2, x1:x2]
            overlay = roi_crop.copy()
            shifted_poly = self._roi_polygon - np.array([[x1, y1]], dtype=np.int32)
            cv2.fillPoly(overlay, [shifted_poly], _COLOR_ROI_FILL_BGR)
            cv2.addWeighted(overlay, 0.14, roi_crop, 0.86, 0.0, dst=roi_crop)

        sv.draw_polygon(
            scene=canvas,
            polygon=self._roi_polygon,
            color=_COLOR_ROI_LINE,
            thickness=2,
        )

        # Subtle vertical dividers at the bottom edge for Left | Center | Right zones
        y_top = max(0, height - 35)
        for split_ratio in (self._left_split, self._right_split):
            x_px = min(max(int(round(split_ratio * width)), 0), width - 1)
            cv2.line(canvas, (x_px, y_top), (x_px, height - 1), (180, 180, 180), 1)

    def _draw_vehicle_group(
        self,
        canvas: np.ndarray,
        vehicles: Sequence[TrackedVehicle],
        box_annotator: sv.BoxAnnotator,
        label_annotator: sv.LabelAnnotator,
        prefix: str = "",
    ) -> np.ndarray:
        if not vehicles:
            return canvas
        detections = _vehicles_to_detections(vehicles)
        labels = [
            (
                f"{prefix}#{v.track_id} {v.vehicle_class.value} {v.confidence:.2f}"
                + (f" {v.distance_m:.1f}m" if v.distance_m is not None else "")
            ).strip()
            for v in vehicles
        ]
        annotated = box_annotator.annotate(scene=canvas, detections=detections)
        annotated = label_annotator.annotate(
            scene=annotated,
            detections=detections,
            labels=labels,
        )
        return np.asarray(annotated)

    def _draw_hud(self, canvas: np.ndarray, result: FrameAnalysisResult) -> None:
        height, width = canvas.shape[:2]
        if width < 60 or height < 45:
            return

        if result.lead_kinematics is not None:
            kin = result.lead_kinematics
            ttc_str = f"{kin.ttc_sec:.1f}s" if kin.ttc_sec is not None else "INF"
            kin_line = (
                f"Lead #{kin.track_id} {kin.alert_level.value} | d={kin.smoothed_distance_m:.1f}m "
                f"v={kin.relative_velocity_mps:+.1f}m/s TTC={ttc_str}"
            )
            if kin.alert_level == AlertLevel.DANGER:
                status_color = (68, 68, 239)   # Red in BGR
            elif kin.alert_level == AlertLevel.WARNING:
                status_color = (21, 204, 250)  # Amber in BGR
            else:
                status_color = (94, 197, 34)   # Green in BGR
        else:
            lead_text = (
                f"#{result.lead_vehicle.track_id} {result.lead_vehicle.vehicle_class.value}"
                if result.lead_vehicle is not None
                else "None"
            )
            kin_line = f"Lead Target: {lead_text} | Status: SAFE"
            status_color = (94, 197, 34)

        lines = (
            f"FPS: {result.fps:.1f}  |  Infer: {result.inference_ms:.1f} ms",
            f"Traffic: {result.density.total}  (L:{result.density.left}  C:{result.density.center}  R:{result.density.right})",
            kin_line,
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.56 if width >= 480 else 0.42
        line_gap = 25 if width >= 480 else 18
        pad_x = 12
        pad_y = 12

        text_widths = [
            cv2.getTextSize(line, font, font_scale, 2 if idx == 0 else 1)[0][0]
            for idx, line in enumerate(lines)
        ]
        box_x1 = min(12, max(0, width - 20))
        box_y1 = min(12, max(0, height - 20))
        box_x2 = min(width, box_x1 + max(text_widths) + pad_x * 2)
        box_y2 = min(height, box_y1 + pad_y * 2 + line_gap * (len(lines) - 1) + 16)

        if box_x2 <= box_x1 or box_y2 <= box_y1:
            return

        hud_crop = canvas[box_y1:box_y2, box_x1:box_x2]
        overlay = np.full_like(hud_crop, (15, 23, 42))
        cv2.addWeighted(overlay, 0.72, hud_crop, 0.28, 0.0, dst=hud_crop)

        for idx, line in enumerate(lines):
            y_pos = box_y1 + pad_y + 14 + idx * line_gap
            if y_pos >= box_y2 - 2:
                break
            color = status_color if idx == 2 else (255, 255, 255)
            cv2.putText(
                canvas,
                line,
                (box_x1 + pad_x, y_pos),
                font,
                font_scale,
                color,
                2 if idx == 0 else 1,
                cv2.LINE_AA,
            )

    def annotate(self, frame_bgr: np.ndarray, result: FrameAnalysisResult) -> np.ndarray:
        """Render ROI, tracked vehicles, lead highlight, and telemetry HUD on a copy of frame_bgr."""
        validated = validate_bgr_frame(frame_bgr)
        height, width = validated.shape[:2]
        if width != result.frame_width or height != result.frame_height:
            raise VideoIOError(
                f"Frame resolution {width}x{height} does not match result resolution "
                f"{result.frame_width}x{result.frame_height}."
            )

        canvas = validated.copy()
        self._draw_roi_and_guides(canvas)

        lead_group = [v for v in result.vehicles if v.is_lead]
        in_roi_non_lead = [v for v in result.vehicles if v.in_roi and not v.is_lead]
        outside_roi = [v for v in result.vehicles if not v.in_roi and not v.is_lead]

        canvas = self._draw_vehicle_group(
            canvas,
            outside_roi,
            self._outside_box_annotator,
            self._outside_label_annotator,
        )
        canvas = self._draw_vehicle_group(
            canvas,
            in_roi_non_lead,
            self._in_roi_box_annotator,
            self._in_roi_label_annotator,
        )
        canvas = self._draw_vehicle_group(
            canvas,
            lead_group,
            self._lead_box_annotator,
            self._lead_label_annotator,
            prefix="[LEAD] ",
        )

        self._draw_hud(canvas, result)
        return canvas
