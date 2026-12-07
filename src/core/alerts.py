"""Kinematics (v_rel, TTC) and debounced 3-level collision warning state machine."""

from __future__ import annotations

from collections import deque
import math
from typing import Optional

from src.core.config import AlertThresholds, ConfigValidationError
from src.core.models import (
    AlertEvent,
    AlertLevel,
    LeadKinematics,
    TrackedVehicle,
)
from src.core.smoothing import MIN_VALID_DT_SEC

_SEVERITY_ORDER: dict[AlertLevel, int] = {
    AlertLevel.SAFE: 0,
    AlertLevel.WARNING: 1,
    AlertLevel.DANGER: 2,
}


class CollisionAlertEngine:
    """Computes sliding-window closing velocity, TTC, and debounced risk alerts with cooldown."""

    def __init__(
        self,
        thresholds: AlertThresholds = AlertThresholds(),
        window_size: Optional[int] = None,
        max_gap_sec: float = 2.0,
        max_stale_sec: float = 30.0,
    ) -> None:
        if not isinstance(thresholds, AlertThresholds):
            raise ConfigValidationError("thresholds must be an AlertThresholds instance.")
        resolved_window = thresholds.window_size if window_size is None else window_size
        if isinstance(resolved_window, bool) or not isinstance(resolved_window, int) or resolved_window < 2:
            raise ConfigValidationError(f"window_size must be an integer >= 2, got {resolved_window!r}.")
        if (
            isinstance(max_gap_sec, bool)
            or not isinstance(max_gap_sec, (int, float))
            or not math.isfinite(float(max_gap_sec))
            or float(max_gap_sec) <= 0.0
        ):
            raise ConfigValidationError(f"max_gap_sec must be finite and > 0, got {max_gap_sec!r}.")
        if (
            isinstance(max_stale_sec, bool)
            or not isinstance(max_stale_sec, (int, float))
            or not math.isfinite(float(max_stale_sec))
            or float(max_stale_sec) <= 0.0
        ):
            raise ConfigValidationError(f"max_stale_sec must be finite and > 0, got {max_stale_sec!r}.")

        self._thresholds = thresholds
        self._window_size = resolved_window
        self._max_gap_sec = float(max_gap_sec)
        self._max_stale_sec = float(max_stale_sec)
        self._history: dict[int, deque[tuple[float, float]]] = {}
        self._active_lead_track_id: Optional[int] = None
        self._current_level: AlertLevel = AlertLevel.SAFE
        self._escalation_streak: int = 0
        self._last_emitted: dict[int, tuple[AlertLevel, float]] = {}

    def reset(self) -> None:
        """Reset all kinematics windows, hysteresis streaks, and event cooldown state."""
        self._history.clear()
        self._active_lead_track_id = None
        self._current_level = AlertLevel.SAFE
        self._escalation_streak = 0
        self._last_emitted.clear()

    def _reset_active_debounce(self) -> None:
        self._active_lead_track_id = None
        self._current_level = AlertLevel.SAFE
        self._escalation_streak = 0

    def _evict_stale_tracks(self, current_ts: float) -> None:
        stale_hist = [
            tid
            for tid, dq in self._history.items()
            if not dq or (current_ts - dq[-1][0]) > self._max_stale_sec
        ]
        for tid in stale_hist:
            del self._history[tid]

        retention = max(self._max_stale_sec, self._thresholds.cooldown_sec)
        stale_emitted = [
            tid
            for tid, (_, last_ts) in self._last_emitted.items()
            if (current_ts - last_ts) > retention
        ]
        for tid in stale_emitted:
            del self._last_emitted[tid]

    def _classify_raw_risk(self, distance_m: float, ttc_sec: Optional[float]) -> AlertLevel:
        if distance_m < self._thresholds.danger_distance_m or (
            ttc_sec is not None and ttc_sec < self._thresholds.danger_ttc_sec
        ):
            return AlertLevel.DANGER
        if distance_m < self._thresholds.warning_distance_m or (
            ttc_sec is not None and ttc_sec < self._thresholds.warning_ttc_sec
        ):
            return AlertLevel.WARNING
        return AlertLevel.SAFE

    def _update_debounced_state(self, raw_risk: AlertLevel) -> AlertLevel:
        current_sev = _SEVERITY_ORDER[self._current_level]
        raw_sev = _SEVERITY_ORDER[raw_risk]

        if raw_sev == current_sev:
            self._escalation_streak = 0
            return self._current_level

        if raw_sev < current_sev:
            self._current_level = raw_risk
            self._escalation_streak = 0
            return self._current_level

        # Escalation requires `debounce_frames` consecutive frames at higher risk
        self._escalation_streak += 1
        if self._escalation_streak >= self._thresholds.debounce_frames:
            if self._current_level == AlertLevel.SAFE:
                self._current_level = AlertLevel.WARNING
            else:
                self._current_level = AlertLevel.DANGER
            self._escalation_streak = 0

        return self._current_level

    @staticmethod
    def _validate_positive_distance(value: object, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
        return float(value)

    def evaluate(
        self,
        lead_vehicle: Optional[TrackedVehicle],
        timestamp_sec: float,
        frame_index: int,
        *,
        raw_distance_m: Optional[float] = None,
        smoothed_distance_m: Optional[float] = None,
        velocity_mps: Optional[float] = None,
    ) -> tuple[Optional[LeadKinematics], Optional[AlertEvent]]:
        """Evaluate lead vehicle risk and return `(LeadKinematics, optional AlertEvent)`."""
        if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
            raise ValueError(f"frame_index must be a non-negative integer, got {frame_index!r}.")
        if (
            isinstance(timestamp_sec, bool)
            or not isinstance(timestamp_sec, (int, float))
            or not math.isfinite(float(timestamp_sec))
            or float(timestamp_sec) < 0.0
        ):
            raise ValueError(f"timestamp_sec must be finite and >= 0, got {timestamp_sec!r}.")

        ts = float(timestamp_sec)
        self._evict_stale_tracks(ts)

        if lead_vehicle is None:
            self._reset_active_debounce()
            return (None, None)

        if smoothed_distance_m is not None:
            effective_d = self._validate_positive_distance(smoothed_distance_m, "smoothed_distance_m")
        elif raw_distance_m is not None:
            effective_d = self._validate_positive_distance(raw_distance_m, "raw_distance_m")
        elif lead_vehicle.distance_m is not None:
            effective_d = self._validate_positive_distance(lead_vehicle.distance_m, "lead_vehicle.distance_m")
        else:
            self._reset_active_debounce()
            return (None, None)

        raw_d = (
            self._validate_positive_distance(raw_distance_m, "raw_distance_m")
            if raw_distance_m is not None
            else effective_d
        )

        validated_vel: Optional[float] = None
        if velocity_mps is not None:
            if (
                isinstance(velocity_mps, bool)
                or not isinstance(velocity_mps, (int, float))
                or not math.isfinite(float(velocity_mps))
            ):
                raise ValueError(f"velocity_mps must be a finite number, got {velocity_mps!r}.")
            validated_vel = float(velocity_mps)

        # Prevent cross-track debounce leakage when lead vehicle changes (cut-in or ID switch)
        if lead_vehicle.track_id != self._active_lead_track_id:
            self._current_level = AlertLevel.SAFE
            self._escalation_streak = 0
            self._active_lead_track_id = lead_vehicle.track_id

        window = self._history.setdefault(lead_vehicle.track_id, deque(maxlen=self._window_size))
        if window and ts < window[-1][0]:
            # Ignore out-of-order past sample without clearing window or mutating active alert state
            fallback_v = validated_vel if validated_vel is not None else 0.0
            stale_ttc: Optional[float] = None
            if fallback_v > self._thresholds.min_closing_speed_mps:
                raw_ttc = effective_d / fallback_v
                if math.isfinite(raw_ttc) and raw_ttc > 0.0:
                    stale_ttc = raw_ttc
            return (
                LeadKinematics(
                    track_id=lead_vehicle.track_id,
                    raw_distance_m=raw_d,
                    smoothed_distance_m=effective_d,
                    relative_velocity_mps=fallback_v,
                    ttc_sec=stale_ttc,
                    alert_level=self._current_level,
                ),
                None,
            )

        if window and (ts - window[-1][0]) > self._max_gap_sec:
            window.clear()

        if not window or (ts - window[-1][0]) >= MIN_VALID_DT_SEC:
            window.append((ts, effective_d))

        if len(window) >= 2:
            dt = window[-1][0] - window[0][0]
            if dt >= MIN_VALID_DT_SEC:
                candidate_v = -(window[-1][1] - window[0][1]) / dt
                v_rel = candidate_v if math.isfinite(candidate_v) else (validated_vel or 0.0)
            else:
                v_rel = validated_vel if validated_vel is not None else 0.0
        else:
            v_rel = validated_vel if validated_vel is not None else 0.0

        ttc_sec: Optional[float] = None
        if v_rel > self._thresholds.min_closing_speed_mps:
            raw_ttc = effective_d / v_rel
            if math.isfinite(raw_ttc) and raw_ttc > 0.0:
                ttc_sec = raw_ttc

        raw_risk = self._classify_raw_risk(effective_d, ttc_sec)
        alert_level = self._update_debounced_state(raw_risk)

        kinematics = LeadKinematics(
            track_id=lead_vehicle.track_id,
            raw_distance_m=raw_d,
            smoothed_distance_m=effective_d,
            relative_velocity_mps=v_rel,
            ttc_sec=ttc_sec,
            alert_level=alert_level,
        )

        event: Optional[AlertEvent] = None
        if alert_level in (AlertLevel.WARNING, AlertLevel.DANGER):
            last_info = self._last_emitted.get(lead_vehicle.track_id)
            should_emit = (
                last_info is None
                or _SEVERITY_ORDER[alert_level] > _SEVERITY_ORDER[last_info[0]]
                or (ts - last_info[1]) >= self._thresholds.cooldown_sec
            )
            if should_emit:
                self._last_emitted[lead_vehicle.track_id] = (alert_level, ts)
                event = AlertEvent(
                    frame_index=frame_index,
                    timestamp_sec=ts,
                    track_id=lead_vehicle.track_id,
                    vehicle_class=lead_vehicle.vehicle_class,
                    alert_level=alert_level,
                    distance_m=effective_d,
                    relative_velocity_mps=v_rel,
                    ttc_sec=ttc_sec,
                )

        return (kinematics, event)
