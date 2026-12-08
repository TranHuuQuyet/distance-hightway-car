"""Main UI-agnostic frame and video processing pipeline for HighwayGuard AI."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from src.core.alerts import CollisionAlertEngine
from src.core.config import ConfigValidationError, PipelineConfig, is_relative_depth_model
from src.core.depth import DepthAnythingDistanceEstimator, DepthAnythingV2Backend
from src.core.detector import YoloBotSortDetector
from src.core.distance import PinholeDistanceEstimator
from src.core.models import (
    AlertLevel,
    DetectorProtocol,
    DistanceMethod,
    FrameAnalysisResult,
    TrackedVehicle,
    VideoRunSummary,
)
from src.core.roi import RoiTargetAnalyzer
from src.core.smoothing import DistanceSmoother
from src.core.video_io import (
    VideoReader,
    VideoWriter,
    resize_frame,
    validate_output_video_path,
)
from src.core.visualizer import FrameVisualizer


class HighwayPipeline:
    """Orchestrates frame normalization, YOLO+BoT-SORT tracking, ROI targeting, and visualization."""

    def __init__(
        self,
        config: PipelineConfig,
        detector: Optional[DetectorProtocol] = None,
        depth_estimator: Optional[DepthAnythingDistanceEstimator] = None,
    ) -> None:
        self._config = config
        if depth_estimator is not None and not isinstance(depth_estimator, DepthAnythingDistanceEstimator):
            raise ConfigValidationError(
                f"depth_estimator must be a DepthAnythingDistanceEstimator instance, got {depth_estimator!r}."
            )
        if (
            config.distance_method == DistanceMethod.DEPTH_ANYTHING
            and depth_estimator is None
            and is_relative_depth_model(config.depth_model_id)
        ):
            raise ConfigValidationError(
                f"Relative depth checkpoint '{config.depth_model_id}' outputs inverse disparity "
                "and cannot be used uncalibrated in HighwayPipeline. Use a '*-Metric-Outdoor-*' "
                "checkpoint or pass a calibrated DepthAnythingDistanceEstimator."
            )

        self._detector: DetectorProtocol = (
            detector if detector is not None else YoloBotSortDetector(config)
        )
        self._roi_analyzer = RoiTargetAnalyzer(
            roi_polygon_ratios=config.roi_polygon_ratios,
            region_split_ratios=config.region_split_ratios,
            frame_width=config.target_width,
            frame_height=config.target_height,
        )
        self._visualizer = FrameVisualizer(
            roi_polygon=self._roi_analyzer.polygon_points,
            region_split_ratios=config.region_split_ratios,
        )
        self._distance_estimator = PinholeDistanceEstimator(camera=config.camera)
        self._depth_estimator: Optional[DepthAnythingDistanceEstimator] = None
        if config.distance_method == DistanceMethod.DEPTH_ANYTHING:
            if depth_estimator is not None:
                self._depth_estimator = depth_estimator
            else:
                backend = DepthAnythingV2Backend(
                    model_id=config.depth_model_id,
                    device=config.device,
                )
                self._depth_estimator = DepthAnythingDistanceEstimator(
                    backend=backend,
                    core_crop_ratio=config.depth_core_crop_ratio,
                )
        self._cached_depth_map: Optional[np.ndarray] = None
        self._depth_frames_seen: int = 0
        self._smoother = DistanceSmoother(
            mode=config.smoother_mode,
            ema_alpha=config.ema_alpha,
            max_stale_frames=config.max_stale_frames,
        )
        self._alert_engine = CollisionAlertEngine(
            thresholds=config.alert_thresholds,
            window_size=config.alert_thresholds.window_size,
        )

    @property
    def config(self) -> PipelineConfig:
        return self._config

    @property
    def device_used(self) -> str:
        return self._detector.device

    @staticmethod
    def _validate_frame_timing(frame_index: int, timestamp_sec: float) -> float:
        if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
            raise ValueError(f"frame_index must be a non-negative integer, got {frame_index!r}.")
        if (
            isinstance(timestamp_sec, bool)
            or not isinstance(timestamp_sec, (int, float))
            or not math.isfinite(float(timestamp_sec))
            or float(timestamp_sec) < 0.0
        ):
            raise ValueError(
                f"timestamp_sec must be a finite non-negative number, got {timestamp_sec!r}."
            )
        return float(timestamp_sec)

    @staticmethod
    def _check_preview_window(window_name: str, saw_visible: bool) -> tuple[bool, bool]:
        """Return (is_closed, saw_visible_prop) safely across Cocoa/Win32/Qt and Linux GTK."""
        try:
            vis = float(cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE))
        except cv2.error:
            return (True, saw_visible)

        if vis >= 1.0:
            return (False, True)
        if vis >= 0.0:
            # Explicit 0.0 (or drop below 1.0 after previously being visible) means closed.
            return (True, saw_visible)

        # WND_PROP_VISIBLE < 0 (-1.0) means property unsupported (e.g. Linux GTK backend).
        try:
            autosize = float(cv2.getWindowProperty(window_name, cv2.WND_PROP_AUTOSIZE))
        except cv2.error:
            return (True, saw_visible)
        return (autosize < 0.0, saw_visible)

    def _analyze_resized_frame(
        self,
        resized_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
    ) -> FrameAnalysisResult:
        start_time = time.perf_counter()
        raw_vehicles = self._detector.detect_and_track(resized_bgr)
        roi_vehicles, lead_vehicle, density = self._roi_analyzer.analyze(raw_vehicles)

        vehicles_with_dist: list[TrackedVehicle] = []
        updated_lead: Optional[TrackedVehicle] = None
        raw_lead_d: Optional[float] = None
        smoothed_lead_d: Optional[float] = None
        lead_vel: float = 0.0
        smoothed_cache: dict[int, tuple[float, float]] = {}

        depth_map: Optional[np.ndarray] = None
        if self._depth_estimator is not None:
            if not roi_vehicles:
                # Skip depth inference on empty frames and invalidate stale road-only cache
                self._cached_depth_map = None
                self._depth_frames_seen = 0
            else:
                if self._cached_depth_map is None or self._depth_frames_seen >= self._config.depth_stride:
                    self._cached_depth_map = self._depth_estimator.predict_depth_map(resized_bgr)
                    self._depth_frames_seen = 1
                else:
                    self._depth_frames_seen += 1
                depth_map = self._cached_depth_map

        for vehicle in roi_vehicles:
            raw_dist_m: Optional[float] = None
            if depth_map is not None and self._depth_estimator is not None:
                raw_dist_m = self._depth_estimator.estimate_from_depth_map(depth_map, vehicle)
            if raw_dist_m is None:
                raw_dist_m = self._distance_estimator.estimate(
                    vehicle,
                    frame_width=self._config.target_width,
                    frame_height=self._config.target_height,
                )
            smoothed_dist_m: Optional[float] = None
            vel_mps: float = 0.0
            if raw_dist_m is not None:
                if vehicle.track_id not in smoothed_cache:
                    smoothed_cache[vehicle.track_id] = self._smoother.update(
                        vehicle.track_id,
                        raw_dist_m,
                        timestamp_sec,
                        frame_index=frame_index,
                    )
                smoothed_dist_m, vel_mps = smoothed_cache[vehicle.track_id]

            enriched = TrackedVehicle(
                track_id=vehicle.track_id,
                vehicle_class=vehicle.vehicle_class,
                confidence=vehicle.confidence,
                bbox=vehicle.bbox,
                in_roi=vehicle.in_roi,
                is_lead=vehicle.is_lead,
                distance_m=smoothed_dist_m,
            )
            vehicles_with_dist.append(enriched)
            if enriched.is_lead:
                updated_lead = enriched
                raw_lead_d = raw_dist_m
                smoothed_lead_d = smoothed_dist_m
                lead_vel = vel_mps

        if updated_lead is not None and smoothed_lead_d is not None and raw_lead_d is not None:
            lead_kinematics, alert_event = self._alert_engine.evaluate(
                updated_lead,
                timestamp_sec,
                frame_index,
                raw_distance_m=raw_lead_d,
                smoothed_distance_m=smoothed_lead_d,
                velocity_mps=lead_vel,
            )
        else:
            lead_kinematics, alert_event = self._alert_engine.evaluate(
                None,
                timestamp_sec,
                frame_index,
            )

        elapsed_sec = max(time.perf_counter() - start_time, 1e-6)
        inference_ms = elapsed_sec * 1000.0
        fps = 1.0 / elapsed_sec

        return FrameAnalysisResult(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            frame_width=self._config.target_width,
            frame_height=self._config.target_height,
            vehicles=tuple(vehicles_with_dist),
            lead_vehicle=updated_lead,
            density=density,
            inference_ms=inference_ms,
            fps=fps,
            lead_kinematics=lead_kinematics,
            alert_event=alert_event,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
    ) -> FrameAnalysisResult:
        """Process a single BGR frame and return deterministic FrameAnalysisResult."""
        valid_ts = self._validate_frame_timing(frame_index, timestamp_sec)
        resized = resize_frame(
            frame_bgr,
            target_width=self._config.target_width,
            target_height=self._config.target_height,
        )
        return self._analyze_resized_frame(resized, frame_index, valid_ts)

    def annotate_frame(
        self,
        frame_bgr: np.ndarray,
        result: FrameAnalysisResult,
    ) -> np.ndarray:
        """Render annotated visualization for a frame and its corresponding analysis result."""
        resized = resize_frame(
            frame_bgr,
            target_width=self._config.target_width,
            target_height=self._config.target_height,
        )
        return self._visualizer.annotate(resized, result)

    def process_video(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        *,
        max_frames: Optional[int] = None,
        display: bool = False,
    ) -> VideoRunSummary:
        """Process an entire video file and return an aggregate VideoRunSummary."""
        if max_frames is not None and (
            isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames <= 0
        ):
            raise ValueError(f"max_frames must be a positive integer when provided, got {max_frames!r}.")

        validated_out: Optional[Path] = (
            validate_output_video_path(input_path, output_path) if output_path is not None else None
        )

        need_annotation = display or validated_out is not None
        total_frames = 0
        total_inference_ms = 0.0
        seen_track_ids: set[int] = set()
        frames_with_lead = 0
        warning_frames = 0
        danger_frames = 0
        alert_events_count = 0
        out_path_str = str(validated_out) if validated_out is not None else None
        window_opened = False
        saw_visible_prop = False

        run_start = time.perf_counter()
        writer: Optional[VideoWriter] = None

        try:
            with VideoReader(input_path) as reader:
                reset_fn = getattr(self._detector, "reset", None)
                if callable(reset_fn):
                    reset_fn()
                self._smoother.reset()
                self._alert_engine.reset()
                self._cached_depth_map = None
                self._depth_frames_seen = 0
                if validated_out is not None:
                    writer = VideoWriter(
                        output_path=validated_out,
                        width=self._config.target_width,
                        height=self._config.target_height,
                        fps=reader.fps,
                    )

                for frame_idx, timestamp_sec, frame_bgr in reader.frames():
                    if max_frames is not None and total_frames >= max_frames:
                        break

                    resized = resize_frame(
                        frame_bgr,
                        target_width=self._config.target_width,
                        target_height=self._config.target_height,
                    )
                    result = self._analyze_resized_frame(
                        resized,
                        frame_index=frame_idx,
                        timestamp_sec=timestamp_sec,
                    )

                    total_frames += 1
                    total_inference_ms += result.inference_ms
                    if result.lead_vehicle is not None:
                        frames_with_lead += 1
                    if result.lead_kinematics is not None:
                        if result.lead_kinematics.alert_level == AlertLevel.WARNING:
                            warning_frames += 1
                        elif result.lead_kinematics.alert_level == AlertLevel.DANGER:
                            danger_frames += 1
                    if result.alert_event is not None:
                        alert_events_count += 1
                    for vehicle in result.vehicles:
                        seen_track_ids.add(vehicle.track_id)

                    if need_annotation:
                        annotated = self._visualizer.annotate(resized, result)
                        if writer is not None:
                            writer.write(annotated)
                        if display:
                            cv2.imshow("HighwayGuard AI", annotated)
                            window_opened = True
                            key = cv2.waitKey(1) & 0xFF
                            if key in (ord("q"), 27):
                                break
                            is_closed, saw_visible_prop = self._check_preview_window(
                                "HighwayGuard AI",
                                saw_visible_prop,
                            )
                            if is_closed:
                                break
        finally:
            self._cached_depth_map = None
            self._depth_frames_seen = 0
            if writer is not None:
                writer.close()
            if window_opened:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass

        total_elapsed_sec = max(time.perf_counter() - run_start, 1e-6)
        avg_fps = total_frames / total_elapsed_sec if total_frames > 0 else 0.0
        avg_inference_ms = total_inference_ms / total_frames if total_frames > 0 else 0.0

        return VideoRunSummary(
            input_path=str(input_path),
            output_path=out_path_str,
            device_used=self.device_used,
            total_frames=total_frames,
            avg_fps=avg_fps,
            avg_inference_ms=avg_inference_ms,
            unique_track_ids=len(seen_track_ids),
            frames_with_lead_vehicle=frames_with_lead,
            warning_frames=warning_frames,
            danger_frames=danger_frames,
            alert_events_count=alert_events_count,
        )
