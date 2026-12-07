from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from src.core.alerts import CollisionAlertEngine
from src.core.cli import main as cli_main
from src.core.config import (
    DEFAULT_VEHICLE_DIMENSIONS,
    AlertThresholds,
    CameraConfig,
    ConfigValidationError,
    PipelineConfig,
)
from src.core.distance import PinholeDistanceEstimator
from src.core.models import (
    AlertEvent,
    AlertLevel,
    BoundingBox,
    FrameAnalysisResult,
    LeadKinematics,
    PinholeMode,
    SmootherMode,
    TrackedVehicle,
    VehicleClass,
    VehicleDimensions,
    VideoRunSummary,
    ZoneDensity,
)
from src.core.pipeline import HighwayPipeline
from src.core.smoothing import DistanceSmoother
from src.core.visualizer import FrameVisualizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class StubDetector:
    """Offline detector returning scripted frames of TrackedVehicles."""

    def __init__(self, frames: list[list[TrackedVehicle]], device: str = "cpu") -> None:
        self._frames = frames
        self._device = device
        self._idx = 0

    @property
    def device(self) -> str:
        return self._device

    def reset(self) -> None:
        self._idx = 0

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[TrackedVehicle]:
        if self._idx < len(self._frames):
            out = self._frames[self._idx]
        else:
            out = []
        self._idx += 1
        return list(out)


def _create_video(path: Path, num_frames: int = 8) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 180))
    assert writer.isOpened()
    for i in range(num_frames):
        writer.write(np.full((180, 320, 3), (i * 15) % 255, dtype=np.uint8))
    writer.release()
    return path


# ---------------------------------------------------------------------------
# AC-1: Models, Thresholds & Config Validation + Backward Compatibility
# ---------------------------------------------------------------------------


def test_ac1_enums_configs_and_backward_compatibility() -> None:
    cfg = PipelineConfig()
    assert cfg.camera.pinhole_mode == PinholeMode.HEIGHT
    assert cfg.smoother_mode == SmootherMode.KALMAN
    assert cfg.alert_thresholds.danger_distance_m == 12.0
    assert cfg.alert_thresholds.warning_distance_m == 25.0
    assert cfg.alert_thresholds.window_size == 5
    hash(cfg)

    # DEFAULT_VEHICLE_DIMENSIONS is read-only (MappingProxyType)
    with pytest.raises(TypeError):
        DEFAULT_VEHICLE_DIMENSIONS[VehicleClass.CAR] = VehicleDimensions(2.0, 2.0)  # type: ignore[index]

    th = AlertThresholds(warning_distance_m=30, danger_distance_m=10, cooldown_sec=3)  # type: ignore[arg-type]
    assert isinstance(th.warning_distance_m, float)
    assert isinstance(th.danger_distance_m, float)
    assert isinstance(th.cooldown_sec, float)

    # SPEC-001 positional/keyword compatibility
    res = FrameAnalysisResult(0, 0.0, 1280, 720, (), None, ZoneDensity(0, 0, 0), 1.0, 60.0)
    assert res.lead_kinematics is None and res.alert_event is None
    summary = VideoRunSummary("in.mp4", None, "cpu", 1, 30.0, 5.0, 0, 0)
    assert summary.warning_frames == 0 and summary.danger_frames == 0 and summary.alert_events_count == 0


@pytest.mark.parametrize(
    "factory",
    [
        lambda: CameraConfig(focal_length_px=0.0),
        lambda: CameraConfig(focal_length_px=-500.0),
        lambda: CameraConfig(focal_length_px=float("nan")),
        lambda: CameraConfig(fov_deg=0.0),
        lambda: CameraConfig(fov_deg=1e-322),
        lambda: CameraConfig(fov_deg=180.0),
        lambda: AlertThresholds(danger_distance_m=25.0, warning_distance_m=25.0),
        lambda: AlertThresholds(danger_distance_m=30.0, warning_distance_m=20.0),
        lambda: AlertThresholds(danger_ttc_sec=5.0, warning_ttc_sec=4.0),
        lambda: AlertThresholds(min_closing_speed_mps=-0.1),
        lambda: AlertThresholds(debounce_frames=0),
        lambda: AlertThresholds(cooldown_sec=-1.0),
        lambda: AlertThresholds(window_size=1),
        lambda: PipelineConfig(ema_alpha=0.0),
        lambda: PipelineConfig(ema_alpha=1.2),
        lambda: PipelineConfig(max_stale_frames=0),
    ],
)
def test_ac1_invalid_week2_configs_raise_config_validation_error(factory: Any) -> None:
    with pytest.raises(ConfigValidationError):
        factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: VehicleDimensions(height_m=0.0, width_m=1.8),
        lambda: TrackedVehicle(1, VehicleClass.CAR, 0.9, BoundingBox(0, 0, 10, 10), distance_m=0.0),
        lambda: LeadKinematics(-1, 10.0, 10.0, 0.0, None, AlertLevel.SAFE),
        lambda: LeadKinematics(1, float("nan"), 10.0, 0.0, None, AlertLevel.SAFE),
        lambda: LeadKinematics(1, 10.0, -5.0, 0.0, None, AlertLevel.SAFE),
        lambda: LeadKinematics(1, 10.0, 10.0, 0.0, -1.0, AlertLevel.SAFE),
        lambda: LeadKinematics(1, 10.0, 10.0, 0.0, None, "SAFE"),  # type: ignore[arg-type]
        lambda: AlertEvent(-1, 0.0, 1, VehicleClass.CAR, AlertLevel.WARNING, 15.0, 1.0, 15.0),
        lambda: AlertEvent(0, float("nan"), 1, VehicleClass.CAR, AlertLevel.WARNING, 15.0, 1.0, 15.0),
        lambda: AlertEvent(0, 0.0, 1, "car", AlertLevel.WARNING, 15.0, 1.0, 15.0),  # type: ignore[arg-type]
    ],
)
def test_ac1_invalid_week2_domain_models_raise_value_error(factory: Any) -> None:
    with pytest.raises(ValueError):
        factory()


# ---------------------------------------------------------------------------
# AC-2: Pinhole Distance Estimator
# ---------------------------------------------------------------------------


def test_ac2_pinhole_height_width_classes_fov_and_clamping() -> None:
    est_h = PinholeDistanceEstimator(CameraConfig(focal_length_px=1000.0, pinhole_mode=PinholeMode.HEIGHT))
    car = TrackedVehicle(1, VehicleClass.CAR, 0.9, BoundingBox(500.0, 300.0, 620.0, 400.0))  # w=120, h=100
    assert math.isclose(est_h.estimate(car, 1280, 720) or 0.0, 15.0, rel_tol=1e-4)

    moto = TrackedVehicle(2, VehicleClass.MOTORCYCLE, 0.9, BoundingBox(500.0, 300.0, 580.0, 410.0))  # h=110
    assert math.isclose(est_h.estimate(moto, 1280, 720) or 0.0, 10.0, rel_tol=1e-4)

    bus = TrackedVehicle(3, VehicleClass.BUS, 0.9, BoundingBox(500.0, 200.0, 750.0, 510.0))  # h=310
    assert math.isclose(est_h.estimate(bus, 1280, 720) or 0.0, 10.0, rel_tol=1e-4)

    est_w = PinholeDistanceEstimator(CameraConfig(focal_length_px=1000.0, pinhole_mode=PinholeMode.WIDTH))
    assert math.isclose(est_w.estimate(car, 1280, 720) or 0.0, 15.0, rel_tol=1e-4)

    # Analytical FOV verification for both HEIGHT (uses frame_height) and WIDTH (uses frame_width)
    expected_f_h = 720.0 / (2.0 * math.tan(math.radians(70.0) / 2.0))
    est_fov_h = PinholeDistanceEstimator(CameraConfig(focal_length_px=None, fov_deg=70.0, pinhole_mode=PinholeMode.HEIGHT))
    assert math.isclose(est_fov_h.estimate(car, 1280, 720) or 0.0, (1.50 * expected_f_h) / 100.0, rel_tol=1e-4)

    expected_f_w = 1280.0 / (2.0 * math.tan(math.radians(70.0) / 2.0))
    est_fov_w = PinholeDistanceEstimator(CameraConfig(focal_length_px=None, fov_deg=70.0, pinhole_mode=PinholeMode.WIDTH))
    assert math.isclose(est_fov_w.estimate(car, 1280, 720) or 0.0, (1.80 * expected_f_w) / 120.0, rel_tol=1e-4)

    # Invalid vehicle_dimensions mapping fails fast
    with pytest.raises(ConfigValidationError):
        PinholeDistanceEstimator(vehicle_dimensions={"car": VehicleDimensions(1.5, 1.8)})  # type: ignore[dict-item]

    # Tiny < 1px bbox returns None on valid frame, but invalid frame dims still raise ConfigValidationError first
    tiny_car = TrackedVehicle(4, VehicleClass.CAR, 0.9, BoundingBox(500.0, 300.0, 500.5, 300.5))
    assert est_h.estimate(tiny_car, 1280, 720) is None
    with pytest.raises(ConfigValidationError):
        est_h.estimate(tiny_car, -1, 720)

    # Distance clamping [0.5, 200.0]
    very_close = TrackedVehicle(5, VehicleClass.TRUCK, 0.9, BoundingBox(0.0, 0.0, 1280.0, 720.0))
    est_close = PinholeDistanceEstimator(CameraConfig(focal_length_px=10.0, pinhole_mode=PinholeMode.HEIGHT))
    assert est_close.estimate(very_close, 1280, 720) == 0.5
    far_car = TrackedVehicle(6, VehicleClass.CAR, 0.9, BoundingBox(600.0, 350.0, 605.0, 351.0))
    assert est_h.estimate(far_car, 1280, 720) == 200.0


# ---------------------------------------------------------------------------
# AC-3: Temporal Smoother (Kalman vs EMA, Exact dt==0, Multi-Track Frame Eviction)
# ---------------------------------------------------------------------------


def test_ac3_kalman_and_ema_behave_distinctly_and_handle_edge_cases() -> None:
    kalman = DistanceSmoother(mode=SmootherMode.KALMAN, max_stale_frames=5)
    ema = DistanceSmoother(mode=SmootherMode.EMA, ema_alpha=0.35, max_stale_frames=5)

    raw_series = [40.0, 39.2, 36.8, 37.5, 35.1, 33.4, 31.8, 29.9, 28.2, 26.0]
    k_d = k_v = e_d = e_v = 0.0
    for idx, raw_d in enumerate(raw_series):
        k_d, k_v = kalman.update(10, raw_d, idx * 0.1, frame_index=idx)
        e_d, e_v = ema.update(10, raw_d, idx * 0.1, frame_index=idx)

    assert 24.0 <= k_d <= 29.0 and k_v > 5.0
    assert 24.0 <= e_d <= 31.0 and e_v > 5.0
    assert not math.isclose(k_d, e_d, abs_tol=1e-3)

    # Exact dt == 0.0 and sub-millisecond dt (2e-6) leave BOTH Kalman and EMA state unchanged!
    assert kalman.update(10, 5.0, 0.9, frame_index=10) == (k_d, k_v)
    assert kalman.update(10, 5.0, 0.9 + 2e-6, frame_index=10) == (k_d, k_v)
    assert ema.update(10, 5.0, 0.9, frame_index=10) == (e_d, e_v)
    assert ema.update(10, 5.0, 0.9 + 2e-6, frame_index=10) == (e_d, e_v)

    # Out-of-order past sample (dt < 0) leaves filter state unchanged
    assert kalman.update(10, 5.0, 0.1, frame_index=10) == (k_d, k_v)

    with pytest.raises(ValueError):
        kalman.update(-1, 20.0, 1.0)
    with pytest.raises(ValueError):
        kalman.update(True, 20.0, 1.0)  # type: ignore[arg-type]

    # Multi-track frame-based eviction
    multi = DistanceSmoother(mode=SmootherMode.EMA, ema_alpha=0.5, max_stale_frames=5)
    multi.update(track_id=99, raw_distance_m=40.0, timestamp_sec=0.0)
    for frame in range(1, 4):
        for other_tid in range(1, 11):
            multi.update(track_id=other_tid, raw_distance_m=30.0, timestamp_sec=frame * 0.1)
    d_still_alive, _ = multi.update(track_id=99, raw_distance_m=60.0, timestamp_sec=0.4)
    assert math.isclose(d_still_alive, 50.0, abs_tol=1e-6)

    for frame in range(5, 12):
        multi.update(track_id=1, raw_distance_m=30.0, timestamp_sec=frame * 0.1)
    d_evicted, _ = multi.update(track_id=99, raw_distance_m=80.0, timestamp_sec=1.2)
    assert math.isclose(d_evicted, 80.0, abs_tol=1e-6)

    multi.reset()
    d_reset, v_reset = multi.update(track_id=1, raw_distance_m=55.0, timestamp_sec=0.0)
    assert math.isclose(d_reset, 55.0, abs_tol=1e-6) and v_reset == 0.0


# ---------------------------------------------------------------------------
# AC-4: CollisionAlertEngine (OR Logic, TTC-Only DANGER, Boundaries, Track Switch, Out-of-Order)
# ---------------------------------------------------------------------------


def test_ac4_alert_engine_debounce_deescalation_track_switch_and_cooldown() -> None:
    thresholds = AlertThresholds(
        warning_distance_m=25.0,
        danger_distance_m=12.0,
        warning_ttc_sec=4.0,
        danger_ttc_sec=2.2,
        min_closing_speed_mps=0.5,
        debounce_frames=3,
        cooldown_sec=4.0,
        window_size=4,
    )
    engine = CollisionAlertEngine(thresholds=thresholds)
    lead1 = TrackedVehicle(7, VehicleClass.CAR, 0.9, BoundingBox(580, 420, 700, 560), in_roi=True, is_lead=True)
    lead2 = TrackedVehicle(8, VehicleClass.TRUCK, 0.9, BoundingBox(580, 420, 700, 560), in_roi=True, is_lead=True)

    # Single-frame spike to 8m stays SAFE
    k0, ev0 = engine.evaluate(lead1, timestamp_sec=0.0, frame_index=0, raw_distance_m=8.0, smoothed_distance_m=8.0)
    assert k0 is not None and k0.alert_level == AlertLevel.SAFE and ev0 is None

    # Steady 20m -> WARNING after 3 frames, ttc_sec=None after window fills
    events: list[AlertEvent] = []
    for idx in range(1, 6):
        kin, ev = engine.evaluate(lead1, idx * 0.1, idx, raw_distance_m=20.0, smoothed_distance_m=20.0)
        if ev is not None:
            events.append(ev)
    assert kin is not None and kin.alert_level == AlertLevel.WARNING and kin.ttc_sec is None
    assert len(events) == 1 and events[0].alert_level == AlertLevel.WARNING

    # Escalate to DANGER over 3 frames; cooldown suppresses repeated events
    danger_events: list[AlertEvent] = []
    for idx in range(6, 16):
        kin, ev = engine.evaluate(lead1, idx * 0.1, idx, raw_distance_m=10.0, smoothed_distance_m=10.0)
        if ev is not None:
            danger_events.append(ev)
    assert kin is not None and kin.alert_level == AlertLevel.DANGER
    assert len(danger_events) == 1

    # Out-of-order past timestamp (ts=0.2 < 1.5) with safe d=45m MUST NOT de-escalate DANGER -> SAFE
    k_past, ev_past = engine.evaluate(lead1, 0.2, 16, raw_distance_m=45.0, smoothed_distance_m=45.0)
    assert k_past is not None and k_past.alert_level == AlertLevel.DANGER and ev_past is None

    # Switching lead vehicle to track 8 while track 7 is in DANGER resets debounce
    k_switch, ev_switch = engine.evaluate(lead2, 1.6, 17, raw_distance_m=9.0, smoothed_distance_m=9.0)
    assert k_switch is not None and k_switch.alert_level == AlertLevel.SAFE and ev_switch is None

    # Switch back to lead1, escalate again, then test de-escalation DANGER -> WARNING -> SAFE
    for idx in range(18, 24):
        kin, _ = engine.evaluate(lead1, idx * 0.1, idx, raw_distance_m=10.0, smoothed_distance_m=10.0)
    assert kin is not None and kin.alert_level == AlertLevel.DANGER

    k_warn, _ = engine.evaluate(lead1, 2.4, 24, raw_distance_m=18.0, smoothed_distance_m=18.0)
    assert k_warn is not None and k_warn.alert_level == AlertLevel.WARNING
    k_safe, _ = engine.evaluate(lead1, 2.5, 25, raw_distance_m=45.0, smoothed_distance_m=45.0)
    assert k_safe is not None and k_safe.alert_level == AlertLevel.SAFE

    # evaluate(None) resets streak
    engine.evaluate(lead1, 2.6, 26, raw_distance_m=18.0, smoothed_distance_m=18.0)
    engine.evaluate(lead1, 2.7, 27, raw_distance_m=18.0, smoothed_distance_m=18.0)
    assert engine.evaluate(None, 2.8, 28) == (None, None)
    k_post_none, _ = engine.evaluate(lead1, 2.9, 29, raw_distance_m=18.0, smoothed_distance_m=18.0)
    assert k_post_none is not None and k_post_none.alert_level == AlertLevel.SAFE

    # Repeated duplicate timestamps do NOT flush valid window history
    engine.reset()
    engine.evaluate(lead1, 0.0, 0, raw_distance_m=30.0, smoothed_distance_m=30.0)
    engine.evaluate(lead1, 0.1, 1, raw_distance_m=28.0, smoothed_distance_m=28.0)
    for dup_idx in range(2, 8):
        k_dup, _ = engine.evaluate(lead1, 0.1, dup_idx, raw_distance_m=28.0, smoothed_distance_m=28.0)
        assert k_dup is not None and math.isclose(k_dup.relative_velocity_mps, 20.0, rel_tol=1e-4)

    # Cooldown expiry emits new DANGER event after cooldown_sec=4.0
    engine.reset()
    for idx in range(6):
        engine.evaluate(lead1, idx * 0.1, idx, raw_distance_m=10.0, smoothed_distance_m=10.0)
    _, ev_cd = engine.evaluate(lead1, 5.0, 50, raw_distance_m=10.0, smoothed_distance_m=10.0)
    assert ev_cd is not None and ev_cd.alert_level == AlertLevel.DANGER

    # Validation guards on evaluate()
    with pytest.raises(ValueError):
        engine.evaluate(lead1, 6.0, -1, smoothed_distance_m=15.0)
    with pytest.raises(ValueError):
        engine.evaluate(lead1, float("nan"), 60, smoothed_distance_m=15.0)
    with pytest.raises(ValueError):
        engine.evaluate(lead1, 6.0, 60, smoothed_distance_m=-5.0)
    with pytest.raises(ValueError):
        engine.evaluate(lead1, 6.0, 60, raw_distance_m=float("nan"), smoothed_distance_m=15.0)
    with pytest.raises(ValueError):
        engine.evaluate(lead1, 6.0, 60, smoothed_distance_m=15.0, velocity_mps="12.5")  # type: ignore[arg-type]


def test_ac4_ttc_only_danger_boundaries_receding_3arg_and_overflow() -> None:
    # Pure TTC DANGER: distance stays >= 25.0m (above warning_distance_m), closing at 20 m/s -> TTC ~ 1.5s < 2.2s
    engine = CollisionAlertEngine(
        thresholds=AlertThresholds(debounce_frames=2, cooldown_sec=4.0, window_size=3),
    )
    lead = TrackedVehicle(5, VehicleClass.CAR, 0.9, BoundingBox(580, 420, 700, 560), in_roi=True, is_lead=True)
    distances = [40.0, 38.0, 36.0, 34.0, 32.0, 30.0]  # v_rel = 20 m/s -> TTC from 1.9s down to 1.5s
    last_kin = None
    for idx, d in enumerate(distances):
        last_kin, _ = engine.evaluate(lead, idx * 0.1, idx, raw_distance_m=d, smoothed_distance_m=d)
    assert last_kin is not None
    assert last_kin.smoothed_distance_m >= 25.0
    assert last_kin.ttc_sec is not None and last_kin.ttc_sec < 2.2
    assert last_kin.alert_level == AlertLevel.DANGER

    # Strict inequality boundaries: d == 25.0 -> SAFE; d == 12.0 -> WARNING (not DANGER)
    b_engine = CollisionAlertEngine(thresholds=AlertThresholds(debounce_frames=1, window_size=2))
    k_at_25, _ = b_engine.evaluate(lead, 0.0, 0, smoothed_distance_m=25.0)
    assert k_at_25 is not None and k_at_25.alert_level == AlertLevel.SAFE
    k_at_12, _ = b_engine.evaluate(lead, 1.0, 1, smoothed_distance_m=12.0, velocity_mps=0.0)
    # Wait: t=0->1 d=25->12 gives v_rel=13! Use a fresh engine with steady d=12.0:
    b_engine.reset()
    k_12_only, _ = b_engine.evaluate(lead, 0.0, 0, smoothed_distance_m=12.0)
    assert k_12_only is not None and k_12_only.alert_level == AlertLevel.WARNING

    # 3-arg evaluate(lead, ts, idx) using lead.distance_m + receding vehicle (v_rel < 0 -> ttc_sec is None) + max_gap_sec reset
    g_engine = CollisionAlertEngine(thresholds=AlertThresholds(debounce_frames=1, window_size=3), max_gap_sec=1.0)
    lead_close = TrackedVehicle(9, VehicleClass.CAR, 0.9, BoundingBox(580, 420, 700, 560), True, True, distance_m=10.0)
    lead_receding = TrackedVehicle(9, VehicleClass.CAR, 0.9, BoundingBox(580, 420, 700, 560), True, True, distance_m=11.0)
    k_f0, _ = g_engine.evaluate(lead_close, 0.0, 0)
    assert k_f0 is not None and k_f0.alert_level == AlertLevel.WARNING
    k_rec, _ = g_engine.evaluate(lead_receding, 0.1, 1)
    assert k_rec is not None and k_rec.relative_velocity_mps < 0.0 and k_rec.ttc_sec is None
    assert k_rec.alert_level == AlertLevel.DANGER  # Escalates WARNING -> DANGER via d < 12m even while receding

    # After gap > max_gap_sec=1.0, window clears so v_rel resets to 0.0
    k_after_gap, _ = g_engine.evaluate(lead_close, 5.0, 50)
    assert k_after_gap is not None and k_after_gap.relative_velocity_mps == 0.0

    # Overflow guard: min_closing_speed_mps=0.0 with subnormal velocity=1e-310 must NOT crash with inf ttc_sec
    zero_eps_engine = CollisionAlertEngine(thresholds=AlertThresholds(min_closing_speed_mps=0.0, debounce_frames=1))
    k_sub, _ = zero_eps_engine.evaluate(lead, 0.0, 0, smoothed_distance_m=100.0, velocity_mps=1e-310)
    assert k_sub is not None and k_sub.ttc_sec is None


# ---------------------------------------------------------------------------
# AC-5 & AC-6: End-to-End Kalman Pipeline, Cut-In Warm Smoothing, Visualizer & CLI
# ---------------------------------------------------------------------------


def test_ac5_pipeline_kalman_cutin_visualizer_summary_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video_in = _create_video(tmp_path / "hw.mp4", num_frames=8)
    video_out = tmp_path / "hw_out.mp4"

    # Default SmootherMode.KALMAN end-to-end
    cfg = PipelineConfig(
        device="cpu",
        camera=CameraConfig(focal_length_px=1000.0, pinhole_mode=PinholeMode.HEIGHT),
        alert_thresholds=AlertThresholds(debounce_frames=2, cooldown_sec=5.0, window_size=3),
    )
    assert cfg.smoother_mode == SmootherMode.KALMAN

    # Track 1 leads at far_box (30m); Track 2 approaches in side lane then cuts into ROI at frame 3
    close_box = BoundingBox(560, 420, 720, 570)       # h=150 -> 10m
    far_box = BoundingBox(590, 460, 690, 510)         # h=50 -> 30m
    side_box_1 = BoundingBox(50, 400, 150, 460)       # h=60 -> 25m (outside ROI)
    side_box_2 = BoundingBox(50, 380, 170, 480)       # h=100 -> 15m (outside ROI)
    frames_det = [
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, far_box), TrackedVehicle(2, VehicleClass.CAR, 0.9, side_box_1)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box), TrackedVehicle(2, VehicleClass.CAR, 0.9, side_box_2)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box), TrackedVehicle(2, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
    ]
    pipeline = HighwayPipeline(config=cfg, detector=StubDetector(frames_det))

    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    r0 = pipeline.process_frame(blank, 0, 0.0)
    r1 = pipeline.process_frame(blank, 1, 0.1)
    assert r0.lead_vehicle is not None and r0.lead_kinematics is not None
    assert r1.lead_vehicle is not None and r1.lead_kinematics is not None
    assert r1.lead_vehicle.distance_m == r1.lead_kinematics.smoothed_distance_m
    # Non-lead Track 2 is ALSO smoothed (25m -> raw 15m, smoothed must lie strictly between 15 and 25!)
    non_lead_t2 = [v for v in r1.vehicles if v.track_id == 2][0]
    assert non_lead_t2.distance_m is not None and 15.0 < non_lead_t2.distance_m < 25.0

    # Differential FrameVisualizer checks for distance label, SAFE/WARNING/DANGER HUD, and TTC vs INF
    vis = FrameVisualizer(
        roi_polygon=np.array([[192, 684], [538, 418], [742, 418], [1088, 684]], dtype=np.int32),
        region_split_ratios=(0.33, 0.67),
    )
    v_no_dist = TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box, True, True, distance_m=None)
    v_with_dist = TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box, True, True, distance_m=10.5)
    res_no_dist = FrameAnalysisResult(0, 0.0, 1280, 720, (v_no_dist,), v_no_dist, ZoneDensity(0, 1, 0), 5.0, 30.0)
    res_safe = FrameAnalysisResult(
        0, 0.0, 1280, 720, (v_with_dist,), v_with_dist, ZoneDensity(0, 1, 0), 5.0, 30.0,
        lead_kinematics=LeadKinematics(1, 10.5, 10.5, 0.0, None, AlertLevel.SAFE),
    )
    res_warn = FrameAnalysisResult(
        0, 0.0, 1280, 720, (v_with_dist,), v_with_dist, ZoneDensity(0, 1, 0), 5.0, 30.0,
        lead_kinematics=LeadKinematics(1, 10.5, 10.5, 5.0, 2.1, AlertLevel.WARNING),
    )
    res_danger = FrameAnalysisResult(
        0, 0.0, 1280, 720, (v_with_dist,), v_with_dist, ZoneDensity(0, 1, 0), 5.0, 30.0,
        lead_kinematics=LeadKinematics(1, 10.5, 10.5, 5.0, 2.1, AlertLevel.DANGER),
    )
    img_no_dist = vis.annotate(blank, res_no_dist)
    img_safe = vis.annotate(blank, res_safe)
    img_warn = vis.annotate(blank, res_warn)
    img_danger = vis.annotate(blank, res_danger)
    assert not np.array_equal(img_no_dist, img_safe)
    assert not np.array_equal(img_safe, img_warn)
    assert not np.array_equal(img_warn, img_danger)

    # Full process_video run resets smoother/alerts and populates VideoRunSummary alert counts
    summary = pipeline.process_video(input_path=video_in, output_path=video_out, display=False)
    assert summary.total_frames == 8
    assert summary.warning_frames >= 1
    assert summary.danger_frames >= 1
    assert summary.alert_events_count == 2

    mock_inst = MagicMock()
    mock_inst.process_video.return_value = summary
    with patch("src.core.cli.HighwayPipeline", return_value=mock_inst):
        rc = cli_main(["--input", str(video_in), "--device", "cpu", "--no-display"])
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert f"warning_frames={summary.warning_frames}" in out_txt
    assert f"danger_frames={summary.danger_frames}" in out_txt
    assert f"alerts={summary.alert_events_count}" in out_txt


def test_ac6_no_sqlite_or_streamlit_or_any_in_src_core() -> None:
    core_dir = PROJECT_ROOT / "src" / "core"
    for py_file in core_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("streamlit", "sqlite3"))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    assert not node.module.startswith(("streamlit", "sqlite3"))
                if node.module == "typing":
                    for alias in node.names:
                        assert alias.name != "Any"
