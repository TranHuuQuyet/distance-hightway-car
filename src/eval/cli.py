"""Standalone CLI for HighwayGuard AI KITTI & Highway Dashcam quantitative evaluations.

Usage:
    python -m src.eval.cli kitti --dataset-dir data/kitti --mode oracle --output-dir outputs/eval
    python -m src.eval.cli dashcam --videos data/samples/brake.mp4 --safe-videos data/samples/normal.mp4
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Optional, Sequence

import cv2

from src.app.controller import validate_model_path
from src.core.config import (
    DEFAULT_DEPTH_MODEL_ID,
    VALID_DEVICES,
    ConfigValidationError,
    PipelineConfig,
    is_relative_depth_model,
    validate_depth_model_id,
)
from src.core.depth import DepthAnythingDistanceEstimator, DepthAnythingV2Backend
from src.core.detector import YoloBotSortDetector
from src.core.models import DetectorProtocol
from src.core.video_io import VideoIOError, VideoReader
from src.eval.dashcam import (
    DEFAULT_SWITCH_IOU_THRESHOLD,
    DashcamClipSpec,
    run_dashcam_benchmark,
)
from src.eval.kitti import (
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MAX_DISTANCE_M,
    DEFAULT_MAX_OCCLUDED,
    DEFAULT_MAX_TRUNCATED,
    DEFAULT_MIN_DISTANCE_M,
    DEFAULT_TARGET_MAE_M,
    EvaluationError,
    compare_pinhole_and_depth,
    compare_pinhole_modes,
    validate_kitti_dataset_inputs,
)
from src.eval.report import (
    export_dashcam_report,
    export_kitti_report,
    export_kitti_three_way_report,
    format_dashcam_markdown,
    format_kitti_markdown,
    format_kitti_three_way_markdown,
    validate_output_dir_arg,
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with `kitti` and `dashcam` benchmark subcommands."""
    parser = argparse.ArgumentParser(
        prog="highwayguard-eval",
        description="HighwayGuard AI — Quantitative Evaluation & Benchmark CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: KITTI 3D Distance Evaluation
    p_kitti = subparsers.add_parser(
        "kitti",
        help="Evaluate Pinhole HEIGHT vs WIDTH distance accuracy against KITTI LiDAR ground truth.",
    )
    p_kitti.add_argument(
        "--dataset-dir",
        required=True,
        help="KITTI subset root containing calib/, label_2/, and (for detector mode or --with-depth) image_2/.",
    )
    p_kitti.add_argument(
        "--mode",
        choices=("oracle", "detector"),
        default="oracle",
        help="Evaluation mode: 'oracle' uses GT 2D boxes (no GPU); 'detector' matches YOLO predictions via IoU.",
    )
    p_kitti.add_argument("--model", default="yolo11s.pt", help="YOLO weights (used in detector mode).")
    p_kitti.add_argument(
        "--device",
        default="auto",
        type=lambda s: s.strip().lower(),
        choices=VALID_DEVICES,
        help="Compute device for detector mode and/or --with-depth (auto/cuda/mps/cpu).",
    )
    p_kitti.add_argument("--conf", type=float, default=0.35, help="Detector confidence threshold in (0, 1].")
    p_kitti.add_argument("--iou-threshold", type=float, default=DEFAULT_IOU_THRESHOLD, help="Matching 2D IoU threshold.")
    p_kitti.add_argument("--min-dist", type=float, default=DEFAULT_MIN_DISTANCE_M, help="Min LiDAR depth (m).")
    p_kitti.add_argument("--max-dist", type=float, default=DEFAULT_MAX_DISTANCE_M, help="Max LiDAR depth (m).")
    p_kitti.add_argument("--max-truncated", type=float, default=DEFAULT_MAX_TRUNCATED, help="Max KITTI truncation [0,1].")
    p_kitti.add_argument("--max-occluded", type=int, default=DEFAULT_MAX_OCCLUDED, help="Max KITTI occlusion {0,1,2,3}.")
    p_kitti.add_argument("--max-samples", type=int, default=None, help="Optional cap on number of KITTI samples.")
    p_kitti.add_argument("--target-mae", type=float, default=DEFAULT_TARGET_MAE_M, help="Proposal target MAE (m).")
    p_kitti.add_argument(
        "--with-depth",
        action="store_true",
        help="Include Depth Anything V2 Small for 3-way KITTI accuracy & latency comparison.",
    )
    p_kitti.add_argument(
        "--depth-model",
        default=DEFAULT_DEPTH_MODEL_ID,
        help="Allowlisted HuggingFace Depth Anything V2 checkpoint ID (used with --with-depth).",
    )
    p_kitti.add_argument(
        "--depth-crop-ratio",
        type=float,
        default=0.50,
        help="Centered bbox core-crop ratio in (0, 1] for depth median extraction (default: 0.50).",
    )
    p_kitti.add_argument("--output-dir", default=None, help="Optional directory to write .md, .json, and .csv reports.")

    # Subcommand 2: Highway Dashcam Benchmark
    p_dash = subparsers.add_parser(
        "dashcam",
        help="Benchmark FPS, Lead ID Switch stability, and safe-clip FPR on Highway Dashcam clips.",
    )
    p_dash.add_argument(
        "--videos",
        action="append",
        default=[],
        help="Hazard/scenario dashcam video path (repeatable).",
    )
    p_dash.add_argument(
        "--safe-videos",
        action="append",
        default=[],
        help="Normal safe-driving dashcam video path for False Positive Rate measurement (repeatable).",
    )
    p_dash.add_argument("--model", default="yolo11s.pt", help="YOLO model weights.")
    p_dash.add_argument(
        "--device",
        default="auto",
        type=lambda s: s.strip().lower(),
        choices=VALID_DEVICES,
        help="Compute device (auto/cuda/mps/cpu).",
    )
    p_dash.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold in (0, 1].")
    p_dash.add_argument("--max-frames", type=int, default=None, help="Optional max frames per clip.")
    p_dash.add_argument(
        "--switch-iou",
        type=float,
        default=DEFAULT_SWITCH_IOU_THRESHOLD,
        help="IoU threshold for attributing consecutive track_id changes to an ID switch.",
    )
    p_dash.add_argument("--output-dir", default=None, help="Optional directory to write .md, .json, and .csv reports.")
    return parser


def _parse_cli_video_path(raw: str, flag_name: str) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise EvaluationError(f"{flag_name} requires a non-empty valid video path, got {raw!r}.")
    return Path(raw)


def _run_kitti_command(args: argparse.Namespace) -> int:
    # Fail fast on all arguments, dataset layout, and output path BEFORE loading heavy models
    if args.output_dir is not None:
        validate_output_dir_arg(args.output_dir)
    if not math.isfinite(float(args.target_mae)) or float(args.target_mae) <= 0.0:
        raise EvaluationError(f"--target-mae must be finite and > 0, got {args.target_mae!r}.")

    safe_depth_model: Optional[str] = None
    if args.with_depth:
        safe_depth_model = validate_depth_model_id(args.depth_model)
        if is_relative_depth_model(safe_depth_model):
            raise ConfigValidationError(
                f"Relative depth checkpoint '{safe_depth_model}' outputs inverse disparity and cannot be "
                "evaluated uncalibrated via CLI. Use a '*-Metric-Outdoor-*' checkpoint (e.g. "
                f"'{DEFAULT_DEPTH_MODEL_ID}') or calibrate via fit_depth_scale_calibration() in Python."
            )
        crop_ratio = float(args.depth_crop_ratio)
        if not math.isfinite(crop_ratio) or not (0.0 < crop_ratio <= 1.0):
            raise EvaluationError(f"--depth-crop-ratio must be in (0.0, 1.0], got {args.depth_crop_ratio!r}.")

    validate_kitti_dataset_inputs(
        args.dataset_dir,
        require_images=(args.mode == "detector" or bool(args.with_depth)),
        iou_threshold=args.iou_threshold,
        min_distance_m=args.min_dist,
        max_distance_m=args.max_dist,
        max_truncated=args.max_truncated,
        max_occluded=args.max_occluded,
        max_samples=args.max_samples,
    )

    detector: Optional[DetectorProtocol] = None
    if args.mode == "detector":
        safe_model = validate_model_path(args.model)
        cfg = PipelineConfig(model_path=safe_model, device=args.device, conf_threshold=args.conf)
        detector = YoloBotSortDetector(config=cfg)

    if args.with_depth and safe_depth_model is not None:
        depth_backend = DepthAnythingV2Backend(model_id=safe_depth_model, device=args.device)
        depth_estimator = DepthAnythingDistanceEstimator(
            backend=depth_backend,
            core_crop_ratio=float(args.depth_crop_ratio),
        )
        three_way = compare_pinhole_and_depth(
            args.dataset_dir,
            depth_estimator=depth_estimator,
            model_id=safe_depth_model,
            detector=detector,
            iou_threshold=args.iou_threshold,
            min_distance_m=args.min_dist,
            max_distance_m=args.max_dist,
            max_truncated=args.max_truncated,
            max_occluded=args.max_occluded,
            max_samples=args.max_samples,
            target_mae_m=args.target_mae,
        )
        print(format_kitti_three_way_markdown(three_way))
        if args.output_dir is not None:
            exported = export_kitti_three_way_report(three_way, args.output_dir)
            print(f"3-way KITTI reports exported to: {exported['markdown'].parent}")
        return 0

    report = compare_pinhole_modes(
        args.dataset_dir,
        detector=detector,
        iou_threshold=args.iou_threshold,
        min_distance_m=args.min_dist,
        max_distance_m=args.max_dist,
        max_truncated=args.max_truncated,
        max_occluded=args.max_occluded,
        max_samples=args.max_samples,
        target_mae_m=args.target_mae,
    )
    print(format_kitti_markdown(report))
    if args.output_dir is not None:
        exported = export_kitti_report(report, args.output_dir)
        print(f"KITTI reports exported to: {exported['markdown'].parent}")
    return 0


def _run_dashcam_command(args: argparse.Namespace) -> int:
    if args.output_dir is not None:
        validate_output_dir_arg(args.output_dir)
    if not math.isfinite(float(args.switch_iou)) or not (0.0 < float(args.switch_iou) <= 1.0):
        raise EvaluationError(f"--switch-iou must be in (0.0, 1.0], got {args.switch_iou!r}.")

    clips: list[DashcamClipSpec] = []
    for raw_vid in args.videos:
        vid_path = _parse_cli_video_path(raw_vid, "--videos")
        clips.append(
            DashcamClipSpec(
                video_path=vid_path,
                scenario_name=vid_path.stem or vid_path.name,
                is_safe_clip=False,
                max_frames=args.max_frames,
            )
        )
    for raw_safe in args.safe_videos:
        vid_path = _parse_cli_video_path(raw_safe, "--safe-videos")
        clips.append(
            DashcamClipSpec(
                video_path=vid_path,
                scenario_name=f"Safe: {vid_path.stem or vid_path.name}",
                is_safe_clip=True,
                max_frames=args.max_frames,
            )
        )

    if not clips:
        raise EvaluationError("At least one --videos or --safe-videos path must be provided.")

    safe_model = validate_model_path(args.model)
    cfg = PipelineConfig(model_path=safe_model, device=args.device, conf_threshold=args.conf)

    # Probe every video stream before loading heavy YOLO weights
    for clip in clips:
        with VideoReader(clip.video_path):
            pass

    detector = YoloBotSortDetector(config=cfg)
    report = run_dashcam_benchmark(
        clips,
        config=cfg,
        detector=detector,
        switch_iou_threshold=args.switch_iou,
    )
    print(format_dashcam_markdown(report))
    if args.output_dir is not None:
        exported = export_dashcam_report(report, args.output_dir)
        print(f"Dashcam benchmark reports exported to: {exported['markdown'].parent}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Evaluation CLI entry point returning 0 on success and 1 on handled errors."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "kitti":
            return _run_kitti_command(args)
        if args.command == "dashcam":
            return _run_dashcam_command(args)
        raise EvaluationError(f"Unknown evaluation subcommand: {args.command!r}.")
    except (
        EvaluationError,
        ConfigValidationError,
        VideoIOError,
        ImportError,
        cv2.error,
        OSError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
