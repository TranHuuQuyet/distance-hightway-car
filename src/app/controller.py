"""UI-decoupled controller, configuration mapper, and session runner for HighwayGuard AI Dashboard."""

from __future__ import annotations

from collections import deque
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
import re
import time
from typing import Iterator, Optional, Union
import uuid

import numpy as np

from src.core.config import (
    AlertThresholds,
    CameraConfig,
    ConfigValidationError,
    PipelineConfig,
)
from src.core.models import (
    AlertLevel,
    DetectorProtocol,
    FrameAnalysisResult,
    PinholeMode,
    SmootherMode,
)
from src.core.pipeline import HighwayPipeline
from src.core.video_io import VideoIOError, VideoReader, resize_frame
from src.storage.event_store import (
    AlertEventStore,
    StoredAlertRecord,
    sanitize_video_name,
    validate_session_id,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR: Path = REPO_ROOT / "models"
ALLOWED_MODEL_NAMES: tuple[str, ...] = ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolov8s.pt")
SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")
DEFAULT_MAX_TELEMETRY_POINTS: int = 1000
_SAFE_PREFIX_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True)
class DashboardSettings:
    """User-editable dashboard controls mapped into validated PipelineConfig."""

    model_path: str = "yolo11s.pt"
    device: str = "auto"
    conf_threshold: float = 0.35
    pinhole_mode: PinholeMode = PinholeMode.HEIGHT
    fov_deg: float = 70.0
    focal_length_px: Optional[float] = None
    smoother_mode: SmootherMode = SmootherMode.KALMAN
    ema_alpha: float = 0.35
    roi_top_y: float = 0.58
    roi_bottom_y: float = 0.95
    roi_top_width: float = 0.16
    roi_bottom_width: float = 0.70
    warning_distance_m: float = 25.0
    danger_distance_m: float = 12.0
    warning_ttc_sec: float = 4.0
    danger_ttc_sec: float = 2.2
    debounce_frames: int = 3
    cooldown_sec: float = 4.0
    max_frames: Optional[int] = None


@dataclass(frozen=True)
class FrameTelemetryPoint:
    """Per-frame structured telemetry point for dashboard charts."""

    frame_index: int
    timestamp_sec: float
    fps: float
    alert_level: AlertLevel
    smoothed_distance_m: Optional[float]
    ttc_sec: Optional[float]
    left_count: int
    center_count: int
    right_count: int


@dataclass(frozen=True)
class SessionRunResult:
    """Summary returned when running an entire video session through DashboardSessionRunner."""

    session_id: str
    video_name: str
    total_frames: int
    avg_fps: float
    warning_frames: int
    danger_frames: int
    saved_events: tuple[StoredAlertRecord, ...]
    telemetry: tuple[FrameTelemetryPoint, ...]


def _require_unit_ratio(value: object, name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"{name} must be a finite number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num):
        raise ConfigValidationError(f"{name} must be finite, got {value!r}.")
    low_ok = (num >= 0.0) if allow_zero else (num > 0.0)
    if not (low_ok and num <= 1.0):
        bound = "[0.0, 1.0]" if allow_zero else "(0.0, 1.0]"
        raise ConfigValidationError(f"{name} must be in {bound}, got {num}.")
    return num


def _validate_positive_int(
    value: object,
    name: str,
    *,
    error_cls: type[Exception],
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise error_cls(f"{name} must be a positive integer, got {value!r}.")
    return value


def _validate_positive_optional_int(
    value: object,
    name: str,
    *,
    error_cls: type[Exception],
) -> Optional[int]:
    if value is None:
        return None
    return _validate_positive_int(value, name, error_cls=error_cls)


def _validate_path_input(path: object, name: str, *, error_cls: type[Exception]) -> Path:
    if not isinstance(path, (str, Path)):
        raise error_cls(f"{name} must be a str or Path, got {type(path).__name__}.")
    raw = str(path)
    if not raw.strip() or "\x00" in raw:
        raise error_cls(f"{name} must be a non-empty valid path without null bytes.")
    try:
        return Path(path)
    except (TypeError, ValueError) as exc:
        raise error_cls(f"Invalid {name}: {exc}") from exc


def discover_model_weights(models_dir: Union[str, Path] = DEFAULT_MODELS_DIR) -> list[str]:
    """Return allowlisted Ultralytics model names plus verified local `.pt` weights in `models_dir`."""
    options: list[str] = list(ALLOWED_MODEL_NAMES)
    if not isinstance(models_dir, (str, Path)) or not str(models_dir).strip() or "\x00" in str(models_dir):
        return options
    seen = set(options)
    try:
        root = Path(models_dir).resolve()
        if not root.is_dir():
            return options
        local_weights: list[str] = []
        for entry in root.iterdir():
            try:
                if entry.suffix.lower() != ".pt":
                    continue
                resolved = entry.resolve()
                if (
                    not resolved.is_file()
                    or not resolved.is_relative_to(root)
                    or resolved.suffix.lower() != ".pt"
                ):
                    continue
                if resolved.is_relative_to(REPO_ROOT):
                    display = resolved.relative_to(REPO_ROOT).as_posix()
                else:
                    display = str(resolved)
                if display not in seen:
                    seen.add(display)
                    local_weights.append(display)
            except OSError:
                continue
        options.extend(sorted(local_weights, key=str.lower))
    except (OSError, ValueError):
        return options
    return options


def validate_model_path(
    model_path: object,
    *,
    models_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
) -> str:
    """Validate YOLO model weights against the allowlist or local `models_dir` `.pt` files."""
    models_dir_path = _validate_path_input(models_dir, "models_dir", error_cls=ConfigValidationError)
    if not isinstance(model_path, str):
        raise ConfigValidationError(f"model_path must be a string, got {type(model_path).__name__}.")
    stripped = model_path.strip()
    if not stripped or "\x00" in stripped:
        raise ConfigValidationError("model_path must be a non-empty string without null bytes.")
    if "://" in stripped:
        raise ConfigValidationError(f"Remote URLs are not allowed for model_path: {model_path!r}.")

    normalized = stripped.replace("\\", "/")
    parts = Path(normalized).parts
    if ".." in parts:
        raise ConfigValidationError(f"Path traversal is not allowed in model_path: {model_path!r}.")

    if "/" not in normalized and stripped in ALLOWED_MODEL_NAMES:
        return stripped

    if Path(normalized).suffix.lower() != ".pt":
        raise ConfigValidationError(
            f"model_path must be an allowlisted weight {ALLOWED_MODEL_NAMES} or a local .pt file in models/."
        )

    try:
        allowed_root = models_dir_path.resolve()
    except (OSError, ValueError) as exc:
        raise ConfigValidationError(f"Invalid models_dir: {exc}") from exc

    if allowed_root.is_dir():
        candidates: list[Path] = []
        raw_path = Path(normalized)
        if raw_path.is_absolute():
            candidates.append(raw_path)
        else:
            candidates.append(REPO_ROOT / raw_path)
            candidates.append(allowed_root / raw_path)

        for candidate in candidates:
            try:
                resolved = candidate.resolve()
                if (
                    resolved.is_relative_to(allowed_root)
                    and resolved.is_file()
                    and resolved.suffix.lower() == ".pt"
                ):
                    return str(resolved)
            except OSError:
                continue

    raise ConfigValidationError(
        f"Unsupported or untrusted model_path {model_path!r}. "
        f"Use one of {ALLOWED_MODEL_NAMES} or a local .pt file inside {allowed_root}."
    )


def build_pipeline_config(
    settings: DashboardSettings,
    *,
    models_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
) -> PipelineConfig:
    """Convert DashboardSettings into a validated PipelineConfig."""
    if not isinstance(settings, DashboardSettings):
        raise ConfigValidationError("settings must be a DashboardSettings instance.")

    safe_model_path = validate_model_path(settings.model_path, models_dir=models_dir)
    top_y = _require_unit_ratio(settings.roi_top_y, "roi_top_y", allow_zero=True)
    bottom_y = _require_unit_ratio(settings.roi_bottom_y, "roi_bottom_y", allow_zero=True)
    if top_y >= bottom_y:
        raise ConfigValidationError(
            f"roi_top_y ({top_y}) must be strictly less than roi_bottom_y ({bottom_y})."
        )

    top_w = _require_unit_ratio(settings.roi_top_width, "roi_top_width", allow_zero=False)
    bottom_w = _require_unit_ratio(settings.roi_bottom_width, "roi_bottom_width", allow_zero=False)
    _validate_positive_optional_int(
        settings.max_frames,
        "max_frames",
        error_cls=ConfigValidationError,
    )

    roi_polygon = (
        (0.5 - bottom_w / 2.0, bottom_y),
        (0.5 - top_w / 2.0, top_y),
        (0.5 + top_w / 2.0, top_y),
        (0.5 + bottom_w / 2.0, bottom_y),
    )

    camera = CameraConfig(
        focal_length_px=settings.focal_length_px,
        fov_deg=settings.fov_deg,
        pinhole_mode=settings.pinhole_mode,
    )
    thresholds = AlertThresholds(
        warning_distance_m=settings.warning_distance_m,
        danger_distance_m=settings.danger_distance_m,
        warning_ttc_sec=settings.warning_ttc_sec,
        danger_ttc_sec=settings.danger_ttc_sec,
        debounce_frames=settings.debounce_frames,
        cooldown_sec=settings.cooldown_sec,
    )
    return PipelineConfig(
        model_path=safe_model_path,
        device=settings.device,
        conf_threshold=settings.conf_threshold,
        roi_polygon_ratios=roi_polygon,
        camera=camera,
        smoother_mode=settings.smoother_mode,
        ema_alpha=settings.ema_alpha,
        alert_thresholds=thresholds,
    )


def discover_sample_videos(samples_dir: Union[str, Path]) -> list[Path]:
    """Return sorted list of supported video files strictly inside `samples_dir`."""
    if not isinstance(samples_dir, (str, Path)) or "\x00" in str(samples_dir):
        return []
    try:
        root = Path(samples_dir).resolve()
        if not root.is_dir():
            return []
        videos: list[Path] = []
        for entry in root.iterdir():
            try:
                if entry.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
                    continue
                resolved = entry.resolve()
                if (
                    resolved.is_file()
                    and resolved.is_relative_to(root)
                    and resolved.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
                ):
                    videos.append(entry)
            except OSError:
                continue
        return sorted(videos, key=lambda p: p.name.lower())
    except (OSError, ValueError):
        return []


def save_uploaded_bytes(
    filename: str,
    payload: Union[bytes, bytearray, memoryview],
    target_dir: Union[str, Path],
) -> Path:
    """Safely stage uploaded video bytes into `target_dir` after validating name & extension."""
    if not isinstance(filename, str) or not filename.strip() or "\x00" in filename:
        raise VideoIOError(f"Invalid upload filename: {filename!r}.")
    if not isinstance(payload, (bytes, bytearray, memoryview)) or len(payload) == 0:
        raise VideoIOError("Uploaded video payload is empty.")

    target_root_raw = _validate_path_input(target_dir, "target_dir", error_cls=VideoIOError)
    clean_name = Path(filename.strip().replace("\\", "/")).name
    suffix = Path(clean_name).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        raise VideoIOError(
            f"Unsupported video format '{suffix}'. Supported: {SUPPORTED_VIDEO_EXTENSIONS}."
        )

    safe_stem = (_SAFE_PREFIX_RE.sub("_", Path(clean_name).stem).strip("_") or "upload")[:64]
    try:
        root = target_root_raw.resolve()
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VideoIOError(f"Cannot prepare upload staging directory {target_root_raw}: {exc}") from exc

    dest = (root / f"{safe_stem}_{uuid.uuid4().hex[:8]}{suffix}").resolve()
    if not dest.is_relative_to(root):
        raise VideoIOError("Resolved upload path escapes staging directory.")

    try:
        with dest.open("wb") as handle:
            handle.write(payload)
    except OSError as exc:
        try:
            if dest.is_file():
                dest.unlink()
        except OSError:
            pass
        raise VideoIOError(f"Failed to write uploaded video to {dest}: {exc}") from exc
    return dest


def create_session_id(prefix: str = "session") -> str:
    """Generate a URL- and filesystem-safe unique session identifier."""
    if not isinstance(prefix, str):
        raise ValueError(f"prefix must be a string, got {type(prefix).__name__}.")
    safe_prefix = (_SAFE_PREFIX_RE.sub("_", prefix.strip()).strip("_") or "session")[:64]
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{safe_prefix}_{ts}_{uuid.uuid4().hex[:6]}"


class DashboardSessionRunner:
    """Streams video frames through HighwayPipeline and persists alerts into AlertEventStore."""

    def __init__(
        self,
        config: PipelineConfig,
        store: AlertEventStore,
        detector: Optional[DetectorProtocol] = None,
    ) -> None:
        if not isinstance(config, PipelineConfig):
            raise ConfigValidationError("config must be a PipelineConfig instance.")
        if not isinstance(store, AlertEventStore):
            raise ValueError("store must be an AlertEventStore instance.")
        self._config = config
        self._store = store
        self._detector = detector

    def _validate_run_inputs(
        self,
        video_path: Union[str, Path],
        *,
        session_id: str,
        video_name: Optional[str],
        max_frames: Optional[int],
    ) -> tuple[Path, str, str, Optional[int]]:
        self._store.ensure_open()
        safe_session = validate_session_id(session_id)
        safe_video_path = _validate_path_input(video_path, "video_path", error_cls=VideoIOError)
        raw_video_name = video_name if video_name is not None else safe_video_path.name
        safe_video_name = sanitize_video_name(raw_video_name)
        validated_max_frames = _validate_positive_optional_int(
            max_frames,
            "max_frames",
            error_cls=ValueError,
        )
        return safe_video_path, safe_session, safe_video_name, validated_max_frames

    def iter_video(
        self,
        video_path: Union[str, Path],
        *,
        session_id: str,
        video_name: Optional[str] = None,
        max_frames: Optional[int] = None,
    ) -> Iterator[
        tuple[FrameAnalysisResult, np.ndarray, Optional[StoredAlertRecord], FrameTelemetryPoint]
    ]:
        """Validate session inputs upfront, then stream per-frame analysis, alerts, and telemetry."""
        safe_video_path, safe_session, safe_video_name, validated_max_frames = (
            self._validate_run_inputs(
                video_path,
                session_id=session_id,
                video_name=video_name,
                max_frames=max_frames,
            )
        )
        return self._iter_video_frames(
            safe_video_path,
            session_id=safe_session,
            video_name=safe_video_name,
            max_frames=validated_max_frames,
        )

    def _iter_video_frames(
        self,
        video_path: Path,
        *,
        session_id: str,
        video_name: str,
        max_frames: Optional[int],
        annotate_all_frames: bool = True,
    ) -> Iterator[
        tuple[FrameAnalysisResult, np.ndarray, Optional[StoredAlertRecord], FrameTelemetryPoint]
    ]:
        with VideoReader(video_path) as reader:
            if self._detector is not None:
                reset_fn = getattr(self._detector, "reset", None)
                if callable(reset_fn):
                    reset_fn()

            # Fresh HighwayPipeline per session prevents cross-session smoother/alert leakage
            pipeline = HighwayPipeline(config=self._config, detector=self._detector)

            processed = 0
            for frame_idx, timestamp_sec, frame_bgr in reader.frames():
                if max_frames is not None and processed >= max_frames:
                    break

                resized = resize_frame(
                    frame_bgr,
                    target_width=self._config.target_width,
                    target_height=self._config.target_height,
                )
                result = pipeline.process_frame(
                    resized,
                    frame_index=frame_idx,
                    timestamp_sec=timestamp_sec,
                )
                annotated = (
                    pipeline.annotate_frame(resized, result)
                    if (annotate_all_frames or result.alert_event is not None)
                    else resized
                )

                saved_record: Optional[StoredAlertRecord] = None
                if result.alert_event is not None:
                    saved_record = self._store.save_event(
                        session_id=session_id,
                        video_name=video_name,
                        event=result.alert_event,
                        snapshot_bgr=annotated,
                    )

                kin = result.lead_kinematics
                telemetry = FrameTelemetryPoint(
                    frame_index=frame_idx,
                    timestamp_sec=timestamp_sec,
                    fps=result.fps,
                    alert_level=kin.alert_level if kin is not None else AlertLevel.SAFE,
                    smoothed_distance_m=kin.smoothed_distance_m if kin is not None else None,
                    ttc_sec=kin.ttc_sec if kin is not None else None,
                    left_count=result.density.left,
                    center_count=result.density.center,
                    right_count=result.density.right,
                )
                processed += 1
                yield (result, annotated, saved_record, telemetry)

    def run_video(
        self,
        video_path: Union[str, Path],
        *,
        session_id: str,
        video_name: Optional[str] = None,
        max_frames: Optional[int] = None,
        max_telemetry_points: int = DEFAULT_MAX_TELEMETRY_POINTS,
    ) -> SessionRunResult:
        """Process an entire video session and return aggregate SessionRunResult with bounded telemetry."""
        validated_cap = _validate_positive_int(
            max_telemetry_points,
            "max_telemetry_points",
            error_cls=ValueError,
        )

        safe_video_path, safe_session, safe_video_name, validated_max_frames = (
            self._validate_run_inputs(
                video_path,
                session_id=session_id,
                video_name=video_name,
                max_frames=max_frames,
            )
        )
        start_time = time.perf_counter()

        total_frames = 0
        warning_frames = 0
        danger_frames = 0
        saved_events: list[StoredAlertRecord] = []
        telemetry_points: deque[FrameTelemetryPoint] = deque(maxlen=validated_cap)

        with contextlib.closing(
            self._iter_video_frames(
                safe_video_path,
                session_id=safe_session,
                video_name=safe_video_name,
                max_frames=validated_max_frames,
                annotate_all_frames=False,
            )
        ) as frame_stream:
            for _result, _annotated, saved_record, point in frame_stream:
                total_frames += 1
                telemetry_points.append(point)
                if point.alert_level == AlertLevel.WARNING:
                    warning_frames += 1
                elif point.alert_level == AlertLevel.DANGER:
                    danger_frames += 1
                if saved_record is not None:
                    saved_events.append(saved_record)

        elapsed = max(time.perf_counter() - start_time, 1e-6)
        avg_fps = total_frames / elapsed if total_frames > 0 else 0.0

        return SessionRunResult(
            session_id=safe_session,
            video_name=safe_video_name,
            total_frames=total_frames,
            avg_fps=avg_fps,
            warning_frames=warning_frames,
            danger_frames=danger_frames,
            saved_events=tuple(saved_events),
            telemetry=tuple(telemetry_points),
        )
