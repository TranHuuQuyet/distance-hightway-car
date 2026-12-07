"""Per-track temporal distance smoothing (1D Constant-Velocity Kalman & EMA)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from src.core.config import ConfigValidationError
from src.core.distance import MAX_DISTANCE_M, MIN_DISTANCE_M
from src.core.models import SmootherMode

MIN_VALID_DT_SEC: float = 1e-3


@dataclass
class _TrackFilterState:
    """Internal per-track state for EMA and 1D Kalman Filter."""

    distance_m: float
    velocity_mps: float
    last_timestamp_sec: float
    last_frame_step: int
    covariance: np.ndarray  # 2x2 matrix for [distance, closing_velocity]


class DistanceSmoother:
    """Smooths noisy per-track distance measurements and tracks closing velocity."""

    def __init__(
        self,
        mode: SmootherMode = SmootherMode.KALMAN,
        ema_alpha: float = 0.35,
        max_stale_frames: int = 30,
    ) -> None:
        if not isinstance(mode, SmootherMode):
            raise ConfigValidationError(f"mode must be a SmootherMode enum, got {mode!r}.")
        if (
            isinstance(ema_alpha, bool)
            or not isinstance(ema_alpha, (int, float))
            or not math.isfinite(float(ema_alpha))
            or not (0.0 < float(ema_alpha) <= 1.0)
        ):
            raise ConfigValidationError(f"ema_alpha must be in (0.0, 1.0], got {ema_alpha!r}.")
        if isinstance(max_stale_frames, bool) or not isinstance(max_stale_frames, int) or max_stale_frames <= 0:
            raise ConfigValidationError(
                f"max_stale_frames must be a positive integer, got {max_stale_frames!r}."
            )

        self._mode = mode
        self._ema_alpha = float(ema_alpha)
        self._max_stale_frames = max_stale_frames
        self._frame_step: int = 0
        self._last_global_ts: Optional[float] = None
        self._tracks: dict[int, _TrackFilterState] = {}

        # Measurement & process noise tuning for highway dashcam distance jitter
        self._measurement_var = 2.25
        self._process_pos_var = 0.25
        self._process_vel_var = 1.50

    def reset(self) -> None:
        """Clear all tracked filter states."""
        self._tracks.clear()
        self._frame_step = 0
        self._last_global_ts = None

    def _advance_frame_clock(self, ts: float, frame_index: Optional[int]) -> int:
        if frame_index is not None:
            if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
                raise ValueError(f"frame_index must be a non-negative integer, got {frame_index!r}.")
            self._frame_step = max(self._frame_step, frame_index)
        else:
            if self._last_global_ts is None or ts > self._last_global_ts + 1e-9:
                self._frame_step += 1
                self._last_global_ts = ts
        return self._frame_step

    def _evict_stale_tracks(self) -> None:
        stale_ids = [
            tid
            for tid, state in self._tracks.items()
            if (self._frame_step - state.last_frame_step) > self._max_stale_frames
        ]
        for tid in stale_ids:
            del self._tracks[tid]

    def update(
        self,
        track_id: int,
        raw_distance_m: float,
        timestamp_sec: float,
        *,
        frame_index: Optional[int] = None,
    ) -> tuple[float, float]:
        """Update filter for `track_id` and return `(smoothed_distance_m, closing_velocity_mps)`."""
        if isinstance(track_id, bool) or not isinstance(track_id, int) or track_id < 0:
            raise ValueError(f"track_id must be a non-negative integer, got {track_id!r}.")
        if (
            isinstance(raw_distance_m, bool)
            or not isinstance(raw_distance_m, (int, float))
            or not math.isfinite(float(raw_distance_m))
            or float(raw_distance_m) <= 0.0
        ):
            raise ValueError(f"raw_distance_m must be finite and > 0, got {raw_distance_m!r}.")
        if (
            isinstance(timestamp_sec, bool)
            or not isinstance(timestamp_sec, (int, float))
            or not math.isfinite(float(timestamp_sec))
            or float(timestamp_sec) < 0.0
        ):
            raise ValueError(f"timestamp_sec must be finite and >= 0, got {timestamp_sec!r}.")

        z = min(max(float(raw_distance_m), MIN_DISTANCE_M), MAX_DISTANCE_M)
        ts = float(timestamp_sec)

        current_step = self._advance_frame_clock(ts, frame_index)
        self._evict_stale_tracks()

        state = self._tracks.get(track_id)
        if state is None:
            init_cov = np.array([[4.0, 0.0], [0.0, 25.0]], dtype=np.float64)
            self._tracks[track_id] = _TrackFilterState(
                distance_m=z,
                velocity_mps=0.0,
                last_timestamp_sec=ts,
                last_frame_step=current_step,
                covariance=init_cov,
            )
            return (z, 0.0)

        dt = ts - state.last_timestamp_sec
        if dt < MIN_VALID_DT_SEC:
            # Ignore out-of-order, duplicate, or sub-millisecond samples without mutating filter state
            return (state.distance_m, state.velocity_mps)

        state.last_frame_step = current_step

        if self._mode == SmootherMode.EMA:
            smoothed = (self._ema_alpha * z) + ((1.0 - self._ema_alpha) * state.distance_m)
            smoothed = min(max(smoothed, MIN_DISTANCE_M), MAX_DISTANCE_M)
            vel = -(smoothed - state.distance_m) / dt
            state.distance_m = smoothed
            state.velocity_mps = vel
            state.last_timestamp_sec = ts
            return (smoothed, vel)

        # 1D Constant-Velocity Kalman Filter: x = [distance_m, closing_velocity_mps]^T
        # Reset filter on very large temporal gaps to avoid covariance overflow
        if dt > 10.0:
            state.distance_m = z
            state.velocity_mps = 0.0
            state.last_timestamp_sec = ts
            state.covariance = np.array([[4.0, 0.0], [0.0, 25.0]], dtype=np.float64)
            return (z, 0.0)

        x = np.array([state.distance_m, state.velocity_mps], dtype=np.float64)
        p = state.covariance

        f_mat = np.array([[1.0, -dt], [0.0, 1.0]], dtype=np.float64)
        q_mat = np.array(
            [[self._process_pos_var * dt, 0.0], [0.0, self._process_vel_var * dt]],
            dtype=np.float64,
        )
        x = f_mat @ x
        p = f_mat @ p @ f_mat.T + q_mat
        state.last_timestamp_sec = ts

        # Joseph stabilized measurement update: H = [1, 0]
        h_vec = np.array([1.0, 0.0], dtype=np.float64)
        innovation = z - x[0]
        s_scalar = float(p[0, 0] + self._measurement_var)
        k_gain = p[:, 0] / s_scalar
        x = x + k_gain * innovation
        i_kh = np.eye(2, dtype=np.float64) - np.outer(k_gain, h_vec)
        p = i_kh @ p @ i_kh.T + np.outer(k_gain, k_gain) * self._measurement_var
        p = 0.5 * (p + p.T)

        if not (math.isfinite(float(x[0])) and math.isfinite(float(x[1]))):
            state.distance_m = z
            state.velocity_mps = 0.0
            state.covariance = np.array([[4.0, 0.0], [0.0, 25.0]], dtype=np.float64)
            return (z, 0.0)

        smoothed_d = min(max(float(x[0]), MIN_DISTANCE_M), MAX_DISTANCE_M)
        vel_mps = float(x[1])
        state.distance_m = smoothed_d
        state.velocity_mps = vel_mps
        state.covariance = p
        return (smoothed_d, vel_mps)
