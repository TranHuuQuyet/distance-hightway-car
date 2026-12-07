"""Video reading, resizing, validation, and writing utilities for HighwayGuard AI."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterator, Optional, Union

import cv2
import numpy as np


class VideoIOError(RuntimeError):
    """Raised when reading or writing a video stream fails."""


def validate_bgr_frame(
    frame_bgr: object,
    *,
    error_cls: type[Exception] = VideoIOError,
) -> np.ndarray:
    """Validate that input is a non-empty (H, W, 3) uint8 BGR NumPy array."""
    if not isinstance(frame_bgr, np.ndarray):
        raise error_cls("Input frame must be a numpy.ndarray.")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise error_cls(
            f"Input frame must have shape (H, W, 3) in BGR format, got {frame_bgr.shape}."
        )
    if frame_bgr.shape[0] <= 0 or frame_bgr.shape[1] <= 0:
        raise error_cls(f"Input frame must have non-zero dimensions, got {frame_bgr.shape}.")
    if frame_bgr.dtype != np.uint8:
        raise error_cls(f"Input frame must have uint8 dtype, got {frame_bgr.dtype}.")
    return frame_bgr


def _require_positive_int_dim(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise VideoIOError(f"Invalid {name}: {value!r} (expected positive int).")
    return value


def resize_frame(frame_bgr: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """Validate and resize a BGR frame to (target_width, target_height) if dimensions differ."""
    validated = validate_bgr_frame(frame_bgr, error_cls=VideoIOError)
    width_int = _require_positive_int_dim(target_width, "target_width")
    height_int = _require_positive_int_dim(target_height, "target_height")

    height, width = validated.shape[:2]
    if width == width_int and height == height_int:
        return validated
    return cv2.resize(validated, (width_int, height_int), interpolation=cv2.INTER_LINEAR)


def validate_output_video_path(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
) -> Path:
    """Ensure output_path is a valid file path distinct from input_path."""
    out_str = str(output_path)
    if not out_str.strip():
        raise VideoIOError("output_path must be a non-empty path.")
    resolved_in = Path(input_path).resolve()
    resolved_out = Path(output_path).resolve()
    if resolved_in == resolved_out or (
        resolved_in.exists() and resolved_out.exists() and os.path.samefile(resolved_in, resolved_out)
    ):
        raise VideoIOError(
            f"output_path must differ from input_path to avoid overwriting source video: {resolved_out}"
        )
    if resolved_out.is_dir():
        raise VideoIOError(f"output_path points to an existing directory: {resolved_out}")
    return Path(output_path)


class VideoReader:
    """Safe context-managed OpenCV video reader with validation and single-pass iteration."""

    def __init__(self, video_path: Union[str, Path]) -> None:
        self._path = Path(video_path)
        if not self._path.is_file():
            raise VideoIOError(f"Video file does not exist: {self._path}")

        self._cap = cv2.VideoCapture(str(self._path))
        if not self._cap.isOpened():
            self._cap.release()
            raise VideoIOError(f"Unable to open video stream: {self._path}")

        try:
            raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self._fps: float = raw_fps if (math.isfinite(raw_fps) and raw_fps >= 1e-3) else 30.0

            raw_count = float(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            self._reported_frame_count: int = (
                int(raw_count) if (math.isfinite(raw_count) and raw_count >= 0.0) else 0
            )

            # Verify at least one frame is readable so corrupted files fail fast
            ok, first_frame = self._cap.read()
            if not ok or first_frame is None or first_frame.size == 0:
                raise VideoIOError(f"Video stream contains zero readable frames: {self._path}")
        except VideoIOError:
            self._cap.release()
            raise
        except Exception as exc:
            self._cap.release()
            raise VideoIOError(f"Failed while probing video stream {self._path}: {exc}") from exc

        self._prefetched_first: Optional[np.ndarray] = first_frame
        self._iterated = False
        self._closed = False

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def reported_frame_count(self) -> int:
        return self._reported_frame_count

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield (frame_index, timestamp_sec, frame_bgr) sequentially (single-pass)."""
        if self._closed:
            raise VideoIOError("Cannot iterate over a closed VideoReader.")
        if self._iterated:
            raise VideoIOError("VideoReader can only be iterated once; create a new VideoReader to replay.")
        self._iterated = True

        frame_idx = 0
        if self._prefetched_first is not None:
            first = self._prefetched_first
            self._prefetched_first = None
            yield (frame_idx, 0.0, first)
            frame_idx += 1

        while not self._closed:
            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                break
            timestamp_sec = frame_idx / self._fps
            yield (frame_idx, timestamp_sec, frame)
            frame_idx += 1

    def close(self) -> None:
        if not self._closed:
            self._cap.release()
            self._closed = True

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


class VideoWriter:
    """Safe context-managed OpenCV MP4 video writer."""

    def __init__(
        self,
        output_path: Union[str, Path],
        width: int,
        height: int,
        fps: float = 30.0,
    ) -> None:
        width_int = _require_positive_int_dim(width, "writer width")
        height_int = _require_positive_int_dim(height, "writer height")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(float(fps)) or float(fps) <= 0.0:
            raise VideoIOError(f"Writer FPS must be a positive finite number, got {fps}.")

        self._width = width_int
        self._height = height_int
        self._path = Path(output_path)
        if self._path.is_dir():
            raise VideoIOError(f"output_path points to a directory: {self._path}")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise VideoIOError(f"Cannot prepare output directory for {self._path}: {exc}") from exc
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self._path), fourcc, float(fps), (width_int, height_int))
        if not self._writer.isOpened():
            self._writer.release()
            raise VideoIOError(f"Failed to open VideoWriter for path: {self._path}")
        self._closed = False

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._closed:
            raise VideoIOError("Cannot write to a closed VideoWriter.")
        validated = validate_bgr_frame(frame_bgr, error_cls=VideoIOError)
        height, width = validated.shape[:2]
        if width != self._width or height != self._height:
            raise VideoIOError(
                f"Frame resolution {width}x{height} does not match VideoWriter {self._width}x{self._height}."
            )
        self._writer.write(np.ascontiguousarray(validated))

    def close(self) -> None:
        if not self._closed:
            self._writer.release()
            self._closed = True

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
