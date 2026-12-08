"""Headless Highway Dashcam benchmark runner for FPS, Lead ID Switch, and False Positive Rate."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Optional, Sequence

from src.core.config import ConfigValidationError, PipelineConfig
from src.core.detector import YoloBotSortDetector
from src.core.models import AlertLevel, DetectorProtocol, TrackedVehicle
from src.core.pipeline import HighwayPipeline
from src.core.video_io import VideoIOError, VideoReader
from src.eval.kitti import EvaluationError, compute_bbox_iou

DEFAULT_SWITCH_IOU_THRESHOLD: float = 0.30
DEFAULT_TARGET_FPS: float = 20.0
DEFAULT_TARGET_STABILITY_PCT: float = 90.0
DEFAULT_TARGET_MAX_FPR_PCT: float = 5.0


@dataclass(frozen=True)
class DashcamClipSpec:
    """Configuration describing a single Highway Dashcam benchmark clip."""

    video_path: Path
    scenario_name: str
    is_safe_clip: bool = False
    max_frames: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.video_path, (str, Path)):
            raise EvaluationError(f"DashcamClipSpec.video_path must be a valid path, got {self.video_path!r}.")
        raw_path = str(self.video_path)
        if not raw_path.strip() or "\x00" in raw_path:
            raise EvaluationError(f"DashcamClipSpec.video_path must be a valid path, got {self.video_path!r}.")
        object.__setattr__(self, "video_path", Path(self.video_path))

        if not isinstance(self.scenario_name, str) or not self.scenario_name.strip():
            raise EvaluationError(f"DashcamClipSpec.scenario_name must be a non-empty string, got {self.scenario_name!r}.")
        if not isinstance(self.is_safe_clip, bool):
            raise EvaluationError(f"DashcamClipSpec.is_safe_clip must be a bool, got {self.is_safe_clip!r}.")
        if self.max_frames is not None and (
            isinstance(self.max_frames, bool) or not isinstance(self.max_frames, int) or self.max_frames <= 0
        ):
            raise EvaluationError(
                f"DashcamClipSpec.max_frames must be a positive integer or None, got {self.max_frames!r}."
            )


@dataclass(frozen=True)
class DashcamClipMetrics:
    """Operational metrics recorded on a single Highway Dashcam clip."""

    scenario_name: str
    video_name: str
    is_safe_clip: bool
    device_used: str
    total_frames: int
    avg_fps: float
    avg_inference_ms: float
    lead_frames: int
    lead_id_switches: int
    lead_stability_pct: float
    warning_frames: int
    danger_frames: int
    alert_events_count: int
    false_positive_rate_pct: Optional[float]
    min_lead_distance_m: Optional[float]
    min_ttc_sec: Optional[float]


@dataclass(frozen=True)
class DashcamBenchmarkReport:
    """Aggregate benchmark report across one or more Highway Dashcam clips."""

    clips: tuple[DashcamClipMetrics, ...]
    overall_avg_fps: float
    overall_lead_stability_pct: float
    overall_safe_fpr_pct: Optional[float]
    meets_fps_target: bool
    meets_stability_target: bool
    meets_fpr_target: Optional[bool]


def _require_positive_bound(value: object, name: str, *, upper: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvaluationError(f"{name} must be a finite number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise EvaluationError(f"{name} must be finite and > 0, got {num}.")
    if upper is not None and num > upper:
        raise EvaluationError(f"{name} must be <= {upper}, got {num}.")
    return num


def evaluate_dashcam_clip(
    clip: DashcamClipSpec,
    *,
    config: PipelineConfig,
    detector: Optional[DetectorProtocol] = None,
    switch_iou_threshold: float = DEFAULT_SWITCH_IOU_THRESHOLD,
) -> DashcamClipMetrics:
    """Run headless HighwayPipeline on a single dashcam clip and compute operational metrics.

    Note on `lead_id_switches`: counts consecutive frames where both frame `t-1` and frame `t`
    contain a lead vehicle, `track_id` changes, and `IoU(prev_lead.bbox, curr_lead.bbox) >= switch_iou_threshold`.
    A frame without a lead vehicle resets `prev_lead = None`, so temporary 1-frame lead dropouts
    are treated as new track appearances rather than consecutive-frame ID switches.
    """
    if not isinstance(clip, DashcamClipSpec):
        raise EvaluationError(f"clip must be a DashcamClipSpec instance, got {clip!r}.")
    if not isinstance(config, PipelineConfig):
        raise ConfigValidationError("config must be a PipelineConfig instance.")
    if detector is not None and not isinstance(detector, DetectorProtocol):
        raise EvaluationError(f"detector must implement DetectorProtocol, got {type(detector).__name__}.")
    iou_thr = _require_positive_bound(switch_iou_threshold, "switch_iou_threshold", upper=1.0)

    clip_path = clip.video_path
    total_frames = 0
    lead_frames = 0
    lead_id_switches = 0
    warning_frames = 0
    danger_frames = 0
    alert_events_count = 0
    min_lead_distance_m: Optional[float] = None
    min_ttc_sec: Optional[float] = None
    prev_lead: Optional[TrackedVehicle] = None
    total_infer_ms = 0.0

    with VideoReader(clip_path) as reader:
        if detector is not None:
            reset_fn = getattr(detector, "reset", None)
            if callable(reset_fn):
                reset_fn()

        pipeline = HighwayPipeline(config=config, detector=detector)
        device_used = pipeline.device_used
        wall_start = time.perf_counter()

        for frame_idx, timestamp_sec, frame_bgr in reader.frames():
            if clip.max_frames is not None and total_frames >= clip.max_frames:
                break

            result = pipeline.process_frame(
                frame_bgr,
                frame_index=frame_idx,
                timestamp_sec=timestamp_sec,
            )
            total_infer_ms += result.inference_ms
            total_frames += 1

            curr_lead = result.lead_vehicle
            if curr_lead is not None:
                lead_frames += 1
                if prev_lead is not None and curr_lead.track_id != prev_lead.track_id:
                    if compute_bbox_iou(prev_lead.bbox, curr_lead.bbox) >= iou_thr:
                        lead_id_switches += 1
            prev_lead = curr_lead

            kin = result.lead_kinematics
            if kin is not None:
                if kin.alert_level == AlertLevel.WARNING:
                    warning_frames += 1
                elif kin.alert_level == AlertLevel.DANGER:
                    danger_frames += 1
                if min_lead_distance_m is None or kin.smoothed_distance_m < min_lead_distance_m:
                    min_lead_distance_m = kin.smoothed_distance_m
                if kin.ttc_sec is not None and (min_ttc_sec is None or kin.ttc_sec < min_ttc_sec):
                    min_ttc_sec = kin.ttc_sec

            if result.alert_event is not None:
                alert_events_count += 1

        wall_elapsed = max(time.perf_counter() - wall_start, 1e-6)

    if total_frames == 0:
        raise VideoIOError(f"Video clip contains 0 readable frames: {clip_path}")

    avg_fps = total_frames / wall_elapsed
    avg_infer_ms = total_infer_ms / total_frames
    lead_stability_pct = (
        100.0 * (lead_frames - lead_id_switches) / lead_frames if lead_frames > 0 else 100.0
    )
    fpr_pct = (100.0 * danger_frames / total_frames) if clip.is_safe_clip else None

    return DashcamClipMetrics(
        scenario_name=clip.scenario_name.strip(),
        video_name=clip_path.name,
        is_safe_clip=clip.is_safe_clip,
        device_used=device_used,
        total_frames=total_frames,
        avg_fps=avg_fps,
        avg_inference_ms=avg_infer_ms,
        lead_frames=lead_frames,
        lead_id_switches=lead_id_switches,
        lead_stability_pct=lead_stability_pct,
        warning_frames=warning_frames,
        danger_frames=danger_frames,
        alert_events_count=alert_events_count,
        false_positive_rate_pct=fpr_pct,
        min_lead_distance_m=min_lead_distance_m,
        min_ttc_sec=min_ttc_sec,
    )


def run_dashcam_benchmark(
    clips: Sequence[DashcamClipSpec],
    *,
    config: PipelineConfig,
    detector: Optional[DetectorProtocol] = None,
    switch_iou_threshold: float = DEFAULT_SWITCH_IOU_THRESHOLD,
    target_fps: float = DEFAULT_TARGET_FPS,
    target_stability_pct: float = DEFAULT_TARGET_STABILITY_PCT,
    target_max_fpr_pct: float = DEFAULT_TARGET_MAX_FPR_PCT,
) -> DashcamBenchmarkReport:
    """Run headless operational benchmarks across one or more Highway Dashcam clips."""
    if not isinstance(clips, Sequence) or isinstance(clips, (str, bytes)) or len(clips) == 0:
        raise EvaluationError("clips must be a non-empty sequence of DashcamClipSpec instances.")
    for idx, clip in enumerate(clips):
        if not isinstance(clip, DashcamClipSpec):
            raise EvaluationError(f"clips[{idx}] must be a DashcamClipSpec instance, got {clip!r}.")

    if not isinstance(config, PipelineConfig):
        raise ConfigValidationError("config must be a PipelineConfig instance.")
    if detector is not None and not isinstance(detector, DetectorProtocol):
        raise EvaluationError(f"detector must implement DetectorProtocol, got {type(detector).__name__}.")

    iou_thr = _require_positive_bound(switch_iou_threshold, "switch_iou_threshold", upper=1.0)
    t_fps = _require_positive_bound(target_fps, "target_fps")
    t_stab = _require_positive_bound(target_stability_pct, "target_stability_pct", upper=100.0)
    t_fpr = _require_positive_bound(target_max_fpr_pct, "target_max_fpr_pct", upper=100.0)

    # Probe all clips upfront so invalid/missing files fail fast before loading heavy YOLO weights
    for clip in clips:
        with VideoReader(clip.video_path):
            pass

    shared_detector: DetectorProtocol = (
        detector if detector is not None else YoloBotSortDetector(config=config)
    )

    metrics_list: list[DashcamClipMetrics] = []
    for clip in clips:
        metrics_list.append(
            evaluate_dashcam_clip(
                clip,
                config=config,
                detector=shared_detector,
                switch_iou_threshold=iou_thr,
            )
        )

    total_frames = sum(m.total_frames for m in metrics_list)
    total_wall_sec = sum((m.total_frames / m.avg_fps) for m in metrics_list if m.avg_fps > 0.0)
    overall_avg_fps = (total_frames / total_wall_sec) if total_wall_sec > 0.0 else 0.0

    total_lead = sum(m.lead_frames for m in metrics_list)
    total_switches = sum(m.lead_id_switches for m in metrics_list)
    overall_stability_pct = (
        100.0 * (total_lead - total_switches) / total_lead if total_lead > 0 else 100.0
    )

    safe_clips = [m for m in metrics_list if m.is_safe_clip]
    if safe_clips:
        safe_frames = sum(m.total_frames for m in safe_clips)
        safe_danger = sum(m.danger_frames for m in safe_clips)
        overall_safe_fpr_pct: Optional[float] = (100.0 * safe_danger / safe_frames) if safe_frames > 0 else 0.0
        meets_fpr: Optional[bool] = overall_safe_fpr_pct < t_fpr
    else:
        overall_safe_fpr_pct = None
        meets_fpr = None

    return DashcamBenchmarkReport(
        clips=tuple(metrics_list),
        overall_avg_fps=overall_avg_fps,
        overall_lead_stability_pct=overall_stability_pct,
        overall_safe_fpr_pct=overall_safe_fpr_pct,
        meets_fps_target=(overall_avg_fps >= t_fps),
        meets_stability_target=(overall_stability_pct >= t_stab),
        meets_fpr_target=meets_fpr,
    )
