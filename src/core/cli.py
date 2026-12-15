"""Standalone CLI entry point for HighwayGuard AI core vision and kinematics pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

import cv2

from src.core.config import (
    DEFAULT_DEPTH_MODEL_ID,
    METRIC_DEPTH_MODELS,
    VALID_DEVICES,
    CameraConfig,
    ConfigValidationError,
    PipelineConfig,
)
from src.core.models import DistanceMethod, PinholeMode, SmootherMode
from src.core.pipeline import HighwayPipeline
from src.core.video_io import VideoIOError, VideoReader, validate_output_video_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for running the core detection/tracking/ROI pipeline."""
    parser = argparse.ArgumentParser(
        prog="highwayguard",
        description="HighwayGuard AI — Standalone Vehicle Detection, BoT-SORT Tracking & ROI CLI",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input dashcam video file.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save annotated output MP4 video.",
    )
    parser.add_argument(
        "--model",
        default="yolo11s.pt",
        help="YOLO model weights path or name (default: yolo11s.pt).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        type=lambda s: s.strip().lower(),
        choices=VALID_DEVICES,
        help="Compute device selection (default: auto -> cuda -> mps -> cpu).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Detection confidence threshold in (0, 1] (default: 0.35).",
    )
    parser.add_argument(
        "--pinhole-mode",
        default=PinholeMode.HEIGHT.value,
        type=lambda s: s.strip().lower(),
        choices=tuple(m.value for m in PinholeMode),
        help="Pinhole bounding-box dimension mode (default: height).",
    )
    parser.add_argument(
        "--smoother",
        default=SmootherMode.KALMAN.value,
        type=lambda s: s.strip().lower(),
        choices=tuple(m.value for m in SmootherMode),
        help="Per-track distance smoother (default: kalman).",
    )
    parser.add_argument(
        "--distance-method",
        default=DistanceMethod.PINHOLE.value,
        type=lambda s: s.strip().lower(),
        choices=tuple(m.value for m in DistanceMethod),
        help="Monocular distance estimation backend (default: pinhole).",
    )
    parser.add_argument(
        "--depth-model",
        default=DEFAULT_DEPTH_MODEL_ID,
        help=(
            "Allowlisted metric Depth Anything V2 HuggingFace checkpoint ID "
            f"(used with --distance-method depth_anything; default: {DEFAULT_DEPTH_MODEL_ID})."
        ),
    )
    parser.add_argument(
        "--depth-crop-ratio",
        type=float,
        default=0.50,
        help="Centered bbox core-crop ratio in (0, 1] for depth median extraction (default: 0.50).",
    )
    parser.add_argument(
        "--depth-stride",
        type=int,
        default=1,
        help="Run depth model every N frames and reuse cached depth map in between (default: 1).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening an OpenCV preview window.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning 0 on success and non-zero on error."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        camera = CameraConfig(pinhole_mode=PinholeMode(args.pinhole_mode))
        distance_method = DistanceMethod(args.distance_method)
        config = PipelineConfig(
            model_path=args.model,
            device=args.device,
            conf_threshold=args.conf,
            camera=camera,
            smoother_mode=SmootherMode(args.smoother),
            distance_method=distance_method,
            depth_model_id=args.depth_model,
            depth_core_crop_ratio=args.depth_crop_ratio,
            depth_stride=args.depth_stride,
        )
        if (
            config.distance_method == DistanceMethod.DEPTH_ANYTHING
            and config.depth_model_id not in METRIC_DEPTH_MODELS
        ):
            raise ConfigValidationError(
                f"Uncalibrated relative depth checkpoint '{config.depth_model_id}' is not supported "
                f"for live CLI video inference. Use a metric checkpoint: {METRIC_DEPTH_MODELS}."
            )
        if args.max_frames is not None and args.max_frames <= 0:
            raise ValueError(f"--max-frames must be positive, got {args.max_frames}.")

        input_path = Path(args.input)
        if args.output is not None:
            validate_output_video_path(input_path, args.output)

        # Fail fast on missing or unreadable streams before loading heavy YOLO weights
        with VideoReader(input_path):
            pass

        pipeline = HighwayPipeline(config=config)
        summary = pipeline.process_video(
            input_path=input_path,
            output_path=args.output,
            max_frames=args.max_frames,
            display=not args.no_display,
        )
    except (
        ConfigValidationError,
        VideoIOError,
        ImportError,
        cv2.error,
        RuntimeError,
        ValueError,
        OSError,
    ) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(
        f"HighwayGuard AI Summary | device={summary.device_used} "
        f"| frames={summary.total_frames} "
        f"| avg_fps={summary.avg_fps:.2f} "
        f"| avg_infer_ms={summary.avg_inference_ms:.2f} "
        f"| unique_tracks={summary.unique_track_ids} "
        f"| lead_frames={summary.frames_with_lead_vehicle} "
        f"| warning_frames={summary.warning_frames} "
        f"| danger_frames={summary.danger_frames} "
        f"| alerts={summary.alert_events_count}"
    )
    if summary.output_path is not None:
        print(f"Annotated video saved to: {summary.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
