"""Standalone CLI entry point for HighwayGuard AI core vision and kinematics pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

import cv2

from src.core.config import VALID_DEVICES, ConfigValidationError, PipelineConfig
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
        config = PipelineConfig(
            model_path=args.model,
            device=args.device,
            conf_threshold=args.conf,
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
