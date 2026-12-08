"""KITTI 3D Object Detection subset parser and monocular Pinhole distance evaluator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import statistics
from typing import Mapping, Optional, Sequence, Union

import cv2

from src.core.config import CameraConfig, ConfigValidationError
from src.core.distance import PinholeDistanceEstimator
from src.core.models import (
    BoundingBox,
    DetectorProtocol,
    PinholeMode,
    TrackedVehicle,
    VehicleClass,
    VehicleDimensions,
)

DEFAULT_KITTI_WIDTH: int = 1242
DEFAULT_KITTI_HEIGHT: int = 375
DEFAULT_MIN_DISTANCE_M: float = 5.0
DEFAULT_MAX_DISTANCE_M: float = 40.0
DEFAULT_MAX_TRUNCATED: float = 0.5
DEFAULT_MAX_OCCLUDED: int = 2
DEFAULT_IOU_THRESHOLD: float = 0.5
DEFAULT_TARGET_MAE_M: float = 3.5

_KITTI_CLASS_MAP: dict[str, VehicleClass] = {
    "car": VehicleClass.CAR,
    "van": VehicleClass.CAR,
    "truck": VehicleClass.TRUCK,
    "bus": VehicleClass.BUS,
    "motorcycle": VehicleClass.MOTORCYCLE,
    "motorbike": VehicleClass.MOTORCYCLE,
}
_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg")


class EvaluationError(RuntimeError):
    """Raised when KITTI dataset parsing, dashcam benchmarking, or report export fails."""


@dataclass(frozen=True)
class KittiCalib:
    """Left color camera intrinsic parameters parsed from KITTI `calib/*.txt` P2 matrix."""

    sample_id: str
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class KittiAnnotation:
    """Filtered vehicle ground-truth annotation parsed from KITTI `label_2/*.txt`."""

    sample_id: str
    raw_type: str
    vehicle_class: VehicleClass
    truncated: float
    occluded: int
    bbox: BoundingBox
    gt_distance_m: float


@dataclass(frozen=True)
class KittiSampleError:
    """Per-object distance estimation error against KITTI LiDAR ground truth."""

    sample_id: str
    vehicle_class: VehicleClass
    gt_distance_m: float
    pred_distance_m: float
    abs_error_m: float
    signed_error_m: float
    iou: float


@dataclass(frozen=True)
class KittiClassMetrics:
    """Aggregated KITTI distance accuracy metrics for a single VehicleClass."""

    vehicle_class: VehicleClass
    count: int
    mae_m: float
    rmse_m: float
    median_ae_m: float
    bias_m: float


@dataclass(frozen=True)
class KittiEvalReport:
    """Evaluation report for a single PinholeMode over a KITTI subset."""

    pinhole_mode: PinholeMode
    detector_mode: str
    samples_evaluated: int
    gt_objects_in_range: int
    matched_objects: int
    recall: float
    mae_m: Optional[float]
    rmse_m: Optional[float]
    median_ae_m: Optional[float]
    bias_m: Optional[float]
    per_class: tuple[KittiClassMetrics, ...]
    errors: tuple[KittiSampleError, ...]


@dataclass(frozen=True)
class KittiComparisonReport:
    """Side-by-side comparison of PinholeMode.HEIGHT vs PinholeMode.WIDTH on KITTI."""

    height_report: KittiEvalReport
    width_report: KittiEvalReport
    recommended_mode: Optional[PinholeMode]
    target_mae_m: float
    meets_target: bool


def _validate_path_arg(path: object, name: str) -> Path:
    if not isinstance(path, (str, Path)):
        raise EvaluationError(f"{name} must be a str or Path, got {type(path).__name__}.")
    raw = str(path)
    if not raw.strip() or "\x00" in raw:
        raise EvaluationError(f"{name} must be a non-empty valid path without null bytes.")
    try:
        return Path(path)
    except (TypeError, ValueError) as exc:
        raise EvaluationError(f"Invalid {name}: {exc}") from exc


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvaluationError(f"{name} must be a finite number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num):
        raise EvaluationError(f"{name} must be finite, got {value!r}.")
    return num


def _validate_filter_params(
    *,
    min_distance_m: float,
    max_distance_m: float,
    max_truncated: float,
    max_occluded: int,
) -> tuple[float, float, float, int]:
    min_d = _require_finite_float(min_distance_m, "min_distance_m")
    max_d = _require_finite_float(max_distance_m, "max_distance_m")
    if min_d <= 0.0 or max_d <= min_d:
        raise EvaluationError(
            f"Distance bounds must satisfy 0 < min_distance_m < max_distance_m, got [{min_d}, {max_d}]."
        )
    max_trunc = _require_finite_float(max_truncated, "max_truncated")
    if not (0.0 <= max_trunc <= 1.0):
        raise EvaluationError(f"max_truncated must be in [0.0, 1.0], got {max_trunc}.")
    if isinstance(max_occluded, bool) or not isinstance(max_occluded, int) or max_occluded not in (0, 1, 2, 3):
        raise EvaluationError(f"max_occluded must be an integer in {{0, 1, 2, 3}}, got {max_occluded!r}.")
    return min_d, max_d, max_trunc, max_occluded


def _ensure_contained_subdir(subdir: Path, dataset_root: Path, label: str) -> Path:
    try:
        root_resolved = dataset_root.resolve()
        sub_resolved = subdir.resolve()
    except (OSError, RuntimeError) as exc:
        raise EvaluationError(f"Failed to resolve KITTI {label} directory {subdir}: {exc}") from exc
    if not sub_resolved.is_relative_to(root_resolved):
        raise EvaluationError(f"KITTI {label} directory escapes dataset_dir: {subdir}")
    if not sub_resolved.is_dir():
        raise EvaluationError(f"KITTI {label} directory not found: {subdir}")
    return sub_resolved


def _ensure_contained_file(
    path: Path,
    allowed_subdir: Path,
    dataset_root: Path,
    label: str,
) -> Path:
    try:
        resolved = path.resolve()
        subdir_resolved = allowed_subdir.resolve()
        root_resolved = dataset_root.resolve()
    except (OSError, RuntimeError) as exc:
        raise EvaluationError(f"Failed to resolve {label} path {path}: {exc}") from exc
    if not resolved.is_relative_to(subdir_resolved) or not resolved.is_relative_to(root_resolved):
        raise EvaluationError(f"{label} escapes dataset directory: {path}")
    if not resolved.is_file():
        raise EvaluationError(f"Missing {label} file: {path}")
    return resolved


def validate_kitti_dataset_inputs(
    dataset_dir: Union[str, Path],
    *,
    require_images: bool = False,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    min_distance_m: float = DEFAULT_MIN_DISTANCE_M,
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
    max_truncated: float = DEFAULT_MAX_TRUNCATED,
    max_occluded: int = DEFAULT_MAX_OCCLUDED,
    max_samples: Optional[int] = None,
) -> tuple[Path, Path, Path, Optional[Path], list[Path]]:
    """Validate KITTI dataset layout, bounds, and containment before loading any detector."""
    root = _validate_path_arg(dataset_dir, "dataset_dir")
    iou_thr = _require_finite_float(iou_threshold, "iou_threshold")
    if not (0.0 < iou_thr <= 1.0):
        raise EvaluationError(f"iou_threshold must be in (0.0, 1.0], got {iou_thr}.")
    _validate_filter_params(
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
        max_truncated=max_truncated,
        max_occluded=max_occluded,
    )
    if max_samples is not None and (
        isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples <= 0
    ):
        raise EvaluationError(f"max_samples must be a positive integer or None, got {max_samples!r}.")

    try:
        root_resolved = root.resolve()
    except (OSError, RuntimeError) as exc:
        raise EvaluationError(f"Cannot resolve KITTI dataset_dir {root}: {exc}") from exc
    if not root_resolved.is_dir():
        raise EvaluationError(f"KITTI dataset_dir not found: {root}")

    calib_dir = _ensure_contained_subdir(root_resolved / "calib", root_resolved, "calib")
    label_dir = _ensure_contained_subdir(root_resolved / "label_2", root_resolved, "label_2")
    image_dir: Optional[Path] = None
    if require_images:
        image_dir = _ensure_contained_subdir(root_resolved / "image_2", root_resolved, "image_2")

    try:
        label_files = sorted(
            (p for p in label_dir.iterdir() if p.suffix.lower() == ".txt"),
            key=lambda p: p.name.lower(),
        )
    except OSError as exc:
        raise EvaluationError(f"Failed to enumerate KITTI labels in {label_dir}: {exc}") from exc

    if not label_files:
        raise EvaluationError(f"No KITTI label .txt files found in {label_dir}.")
    if max_samples is not None:
        label_files = label_files[:max_samples]

    return root_resolved, calib_dir, label_dir, image_dir, label_files


def parse_kitti_calib(
    calib_path: Union[str, Path],
    *,
    sample_id_override: Optional[str] = None,
) -> KittiCalib:
    """Parse KITTI `calib/<id>.txt` and extract left-camera P2 focal lengths and principal point."""
    path = _validate_path_arg(calib_path, "calib_path")
    sample_id = sample_id_override if sample_id_override is not None else path.stem
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EvaluationError(f"Failed to read KITTI calib file '{sample_id}' ({path}): {exc}") from exc

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("P2:"):
            continue
        tokens = line[len("P2:") :].strip().split()
        if len(tokens) != 12:
            raise EvaluationError(
                f"Malformed P2 matrix in KITTI calib '{sample_id}': expected 12 floats, got {len(tokens)}."
            )
        try:
            vals = [float(tok) for tok in tokens]
        except ValueError as exc:
            raise EvaluationError(f"Non-numeric P2 entry in KITTI calib '{sample_id}': {exc}") from exc
        if any(not math.isfinite(v) for v in vals):
            raise EvaluationError(f"Non-finite P2 entry in KITTI calib '{sample_id}'.")

        fx, fy, cx, cy = vals[0], vals[5], vals[2], vals[6]
        if fx <= 0.0 or fy <= 0.0:
            raise EvaluationError(
                f"Non-positive focal length in KITTI calib '{sample_id}': fx={fx}, fy={fy}."
            )
        return KittiCalib(sample_id=sample_id, fx=fx, fy=fy, cx=cx, cy=cy)

    raise EvaluationError(f"Missing 'P2:' projection matrix in KITTI calib '{sample_id}' ({path}).")


def parse_kitti_labels(
    label_path: Union[str, Path],
    *,
    min_distance_m: float = DEFAULT_MIN_DISTANCE_M,
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
    max_truncated: float = DEFAULT_MAX_TRUNCATED,
    max_occluded: int = DEFAULT_MAX_OCCLUDED,
    sample_id_override: Optional[str] = None,
) -> list[KittiAnnotation]:
    """Parse KITTI `label_2/<id>.txt` and return filtered vehicle annotations in camera coordinates."""
    path = _validate_path_arg(label_path, "label_path")
    min_d, max_d, max_trunc, max_occ = _validate_filter_params(
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
        max_truncated=max_truncated,
        max_occluded=max_occluded,
    )
    sample_id = sample_id_override if sample_id_override is not None else path.stem
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EvaluationError(f"Failed to read KITTI label file '{sample_id}' ({path}): {exc}") from exc

    annotations: list[KittiAnnotation] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 15:
            raise EvaluationError(
                f"Malformed KITTI label in '{sample_id}' line {line_no}: expected >= 15 fields, got {len(parts)}."
            )

        raw_type = parts[0]
        vehicle_class = _KITTI_CLASS_MAP.get(raw_type.lower())
        if vehicle_class is None:
            continue

        try:
            truncated = float(parts[1])
            occluded = int(parts[2])
            x1, y1, x2, y2 = (float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7]))
            loc_z = float(parts[13])
        except ValueError as exc:
            raise EvaluationError(
                f"Invalid numeric field in KITTI label '{sample_id}' line {line_no}: {exc}"
            ) from exc

        if not (
            math.isfinite(truncated)
            and math.isfinite(x1)
            and math.isfinite(y1)
            and math.isfinite(x2)
            and math.isfinite(y2)
            and math.isfinite(loc_z)
        ):
            raise EvaluationError(f"Non-finite value in KITTI label '{sample_id}' line {line_no}.")
        if not (0.0 <= truncated <= 1.0):
            raise EvaluationError(
                f"Invalid truncated ratio {truncated} in KITTI label '{sample_id}' line {line_no}."
            )
        if occluded not in (0, 1, 2, 3):
            raise EvaluationError(
                f"Invalid occluded level {occluded} in KITTI label '{sample_id}' line {line_no}."
            )
        try:
            bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
        except ValueError as exc:
            raise EvaluationError(
                f"Invalid bounding box in KITTI label '{sample_id}' line {line_no}: {exc}"
            ) from exc

        if loc_z <= 0.0:
            continue
        if not (min_d <= loc_z <= max_d):
            continue
        if truncated > max_trunc or occluded > max_occ:
            continue

        annotations.append(
            KittiAnnotation(
                sample_id=sample_id,
                raw_type=raw_type,
                vehicle_class=vehicle_class,
                truncated=truncated,
                occluded=occluded,
                bbox=bbox,
                gt_distance_m=loc_z,
            )
        )
    return annotations


def compute_bbox_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute exact 2D Intersection-over-Union between two BoundingBoxes in [0.0, 1.0]."""
    if not isinstance(box_a, BoundingBox) or not isinstance(box_b, BoundingBox):
        raise EvaluationError("compute_bbox_iou requires two BoundingBox instances.")

    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = box_a.width * box_a.height
    area_b = box_b.width * box_b.height
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return min(max(inter_area / union, 0.0), 1.0)


def _match_detections_to_gt(
    detections: Sequence[TrackedVehicle],
    annotations: Sequence[KittiAnnotation],
    iou_threshold: float,
) -> list[tuple[TrackedVehicle, KittiAnnotation, float]]:
    """Deterministically match detections to same-class GT annotations greedily by descending IoU."""
    candidates: list[tuple[float, int, int]] = []
    for gt_idx, gt in enumerate(annotations):
        for det_idx, det in enumerate(detections):
            if det.vehicle_class != gt.vehicle_class:
                continue
            iou = compute_bbox_iou(det.bbox, gt.bbox)
            if iou >= iou_threshold:
                candidates.append((iou, -gt_idx, -det_idx))

    candidates.sort(reverse=True)
    used_gt: set[int] = set()
    used_det: set[int] = set()
    matches: list[tuple[TrackedVehicle, KittiAnnotation, float]] = []
    for iou, neg_gt, neg_det in candidates:
        gt_idx = -neg_gt
        det_idx = -neg_det
        if gt_idx in used_gt or det_idx in used_det:
            continue
        used_gt.add(gt_idx)
        used_det.add(det_idx)
        matches.append((detections[det_idx], annotations[gt_idx], iou))
    return matches


def _find_kitti_image(image_dir: Path, dataset_root: Path, sample_id: str) -> Path:
    for ext in _IMAGE_EXTENSIONS:
        candidate = image_dir / f"{sample_id}{ext}"
        if candidate.exists() or candidate.is_symlink():
            return _ensure_contained_file(
                candidate,
                image_dir,
                dataset_root,
                f"image_2 '{sample_id}'",
            )
    raise EvaluationError(f"Missing KITTI image for sample '{sample_id}' in {image_dir}.")


def _aggregate_error_stats(errors: Sequence[KittiSampleError]) -> tuple[float, float, float, float]:
    abs_errs = [e.abs_error_m for e in errors]
    signed_errs = [e.signed_error_m for e in errors]
    mae = sum(abs_errs) / len(abs_errs)
    rmse = math.sqrt(sum(err * err for err in signed_errs) / len(signed_errs))
    median_ae = float(statistics.median(abs_errs))
    bias = sum(signed_errs) / len(signed_errs)
    return mae, rmse, median_ae, bias


def _build_kitti_eval_report(
    *,
    pinhole_mode: PinholeMode,
    detector_mode: str,
    samples_evaluated: int,
    gt_total: int,
    errors: Sequence[KittiSampleError],
) -> KittiEvalReport:
    matched_count = len(errors)
    recall = (matched_count / gt_total) if gt_total > 0 else 0.0
    if matched_count == 0:
        return KittiEvalReport(
            pinhole_mode=pinhole_mode,
            detector_mode=detector_mode,
            samples_evaluated=samples_evaluated,
            gt_objects_in_range=gt_total,
            matched_objects=0,
            recall=recall,
            mae_m=None,
            rmse_m=None,
            median_ae_m=None,
            bias_m=None,
            per_class=(),
            errors=(),
        )

    mae, rmse, median_ae, bias = _aggregate_error_stats(errors)
    grouped: dict[VehicleClass, list[KittiSampleError]] = {}
    for err in errors:
        grouped.setdefault(err.vehicle_class, []).append(err)

    per_class: list[KittiClassMetrics] = []
    for cls_key in sorted(grouped.keys(), key=lambda c: c.value):
        cls_errs = grouped[cls_key]
        c_mae, c_rmse, c_med, c_bias = _aggregate_error_stats(cls_errs)
        per_class.append(
            KittiClassMetrics(
                vehicle_class=cls_key,
                count=len(cls_errs),
                mae_m=c_mae,
                rmse_m=c_rmse,
                median_ae_m=c_med,
                bias_m=c_bias,
            )
        )

    return KittiEvalReport(
        pinhole_mode=pinhole_mode,
        detector_mode=detector_mode,
        samples_evaluated=samples_evaluated,
        gt_objects_in_range=gt_total,
        matched_objects=matched_count,
        recall=recall,
        mae_m=mae,
        rmse_m=rmse,
        median_ae_m=median_ae,
        bias_m=bias,
        per_class=tuple(per_class),
        errors=tuple(errors),
    )


def _evaluate_kitti_modes(
    dataset_dir: Union[str, Path],
    modes: tuple[PinholeMode, ...],
    *,
    detector: Optional[DetectorProtocol] = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    min_distance_m: float = DEFAULT_MIN_DISTANCE_M,
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
    max_truncated: float = DEFAULT_MAX_TRUNCATED,
    max_occluded: int = DEFAULT_MAX_OCCLUDED,
    max_samples: Optional[int] = None,
    vehicle_dimensions: Optional[Mapping[VehicleClass, VehicleDimensions]] = None,
) -> dict[PinholeMode, KittiEvalReport]:
    """Single-pass KITTI evaluator sharing parsed files and detector matches across all requested modes."""
    for mode in modes:
        if not isinstance(mode, PinholeMode):
            raise EvaluationError(f"pinhole_mode must be a PinholeMode enum, got {mode!r}.")
    if detector is not None and not isinstance(detector, DetectorProtocol):
        raise EvaluationError(f"detector must implement DetectorProtocol, got {type(detector).__name__}.")
    if vehicle_dimensions is not None:
        if not isinstance(vehicle_dimensions, Mapping):
            raise EvaluationError(
                f"vehicle_dimensions must be a Mapping[VehicleClass, VehicleDimensions], got {type(vehicle_dimensions).__name__}."
            )
        for cls_k, dim_v in vehicle_dimensions.items():
            if not isinstance(cls_k, VehicleClass) or not isinstance(dim_v, VehicleDimensions):
                raise EvaluationError(
                    f"vehicle_dimensions entries must map VehicleClass -> VehicleDimensions, got {cls_k!r}: {dim_v!r}."
                )

    root_resolved, calib_dir, label_dir, image_dir, label_files = validate_kitti_dataset_inputs(
        dataset_dir,
        require_images=(detector is not None),
        iou_threshold=iou_threshold,
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
        max_truncated=max_truncated,
        max_occluded=max_occluded,
        max_samples=max_samples,
    )
    iou_thr = float(iou_threshold)
    min_d, max_d, max_trunc, max_occ = _validate_filter_params(
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
        max_truncated=max_truncated,
        max_occluded=max_occluded,
    )

    errors_by_mode: dict[PinholeMode, list[KittiSampleError]] = {mode: [] for mode in modes}
    gt_total = 0

    for raw_label_file in label_files:
        # Derive sample_id prior to symlink resolution to avoid silent cross-sample remapping
        sample_id = raw_label_file.stem
        label_file = _ensure_contained_file(
            raw_label_file,
            label_dir,
            root_resolved,
            f"label_2 '{sample_id}'",
        )
        calib_file = _ensure_contained_file(
            calib_dir / f"{sample_id}.txt",
            calib_dir,
            root_resolved,
            f"calib '{sample_id}'",
        )

        calib = parse_kitti_calib(calib_file, sample_id_override=sample_id)
        annotations = parse_kitti_labels(
            label_file,
            min_distance_m=min_d,
            max_distance_m=max_d,
            max_truncated=max_trunc,
            max_occluded=max_occ,
            sample_id_override=sample_id,
        )
        gt_total += len(annotations)

        if detector is None:
            frame_w, frame_h = DEFAULT_KITTI_WIDTH, DEFAULT_KITTI_HEIGHT
            pairs: list[tuple[TrackedVehicle, KittiAnnotation, float]] = [
                (
                    TrackedVehicle(
                        track_id=idx,
                        vehicle_class=ann.vehicle_class,
                        confidence=1.0,
                        bbox=ann.bbox,
                    ),
                    ann,
                    1.0,
                )
                for idx, ann in enumerate(annotations)
            ]
        else:
            if image_dir is None:
                raise EvaluationError("KITTI image_2 directory required in detector mode.")
            img_path = _find_kitti_image(image_dir, root_resolved, sample_id)
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None or img_bgr.size == 0:
                raise EvaluationError(f"Corrupted or unreadable KITTI image: {img_path}")
            frame_h, frame_w = int(img_bgr.shape[0]), int(img_bgr.shape[1])

            reset_fn = getattr(detector, "reset", None)
            if callable(reset_fn):
                reset_fn()
            detections = detector.detect_and_track(img_bgr)
            pairs = _match_detections_to_gt(detections, annotations, iou_threshold=iou_thr)

        for mode in modes:
            focal_px = calib.fy if mode == PinholeMode.HEIGHT else calib.fx
            try:
                estimator = PinholeDistanceEstimator(
                    camera=CameraConfig(focal_length_px=focal_px, pinhole_mode=mode),
                    vehicle_dimensions=vehicle_dimensions,
                )
            except ConfigValidationError as exc:
                raise EvaluationError(f"Failed to configure PinholeDistanceEstimator: {exc}") from exc

            for vehicle, ann, iou in pairs:
                pred_dist = estimator.estimate(vehicle, frame_w, frame_h)
                if pred_dist is None:
                    continue
                signed = pred_dist - ann.gt_distance_m
                errors_by_mode[mode].append(
                    KittiSampleError(
                        sample_id=sample_id,
                        vehicle_class=ann.vehicle_class,
                        gt_distance_m=ann.gt_distance_m,
                        pred_distance_m=pred_dist,
                        abs_error_m=abs(signed),
                        signed_error_m=signed,
                        iou=iou,
                    )
                )

    detector_mode = "oracle" if detector is None else "detector"
    return {
        mode: _build_kitti_eval_report(
            pinhole_mode=mode,
            detector_mode=detector_mode,
            samples_evaluated=len(label_files),
            gt_total=gt_total,
            errors=errors_by_mode[mode],
        )
        for mode in modes
    }


def evaluate_kitti_subset(
    dataset_dir: Union[str, Path],
    *,
    pinhole_mode: PinholeMode = PinholeMode.HEIGHT,
    detector: Optional[DetectorProtocol] = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    min_distance_m: float = DEFAULT_MIN_DISTANCE_M,
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
    max_truncated: float = DEFAULT_MAX_TRUNCATED,
    max_occluded: int = DEFAULT_MAX_OCCLUDED,
    max_samples: Optional[int] = None,
    vehicle_dimensions: Optional[Mapping[VehicleClass, VehicleDimensions]] = None,
) -> KittiEvalReport:
    """Evaluate monocular Pinhole distance accuracy on a KITTI 3D Object Detection subset."""
    reports = _evaluate_kitti_modes(
        dataset_dir,
        modes=(pinhole_mode,),
        detector=detector,
        iou_threshold=iou_threshold,
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
        max_truncated=max_truncated,
        max_occluded=max_occluded,
        max_samples=max_samples,
        vehicle_dimensions=vehicle_dimensions,
    )
    return reports[pinhole_mode]


def compare_pinhole_modes(
    dataset_dir: Union[str, Path],
    *,
    detector: Optional[DetectorProtocol] = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    min_distance_m: float = DEFAULT_MIN_DISTANCE_M,
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
    max_truncated: float = DEFAULT_MAX_TRUNCATED,
    max_occluded: int = DEFAULT_MAX_OCCLUDED,
    max_samples: Optional[int] = None,
    vehicle_dimensions: Optional[Mapping[VehicleClass, VehicleDimensions]] = None,
    target_mae_m: float = DEFAULT_TARGET_MAE_M,
) -> KittiComparisonReport:
    """Compare PinholeMode.HEIGHT vs PinholeMode.WIDTH in a single controlled pass over KITTI."""
    target_mae = _require_finite_float(target_mae_m, "target_mae_m")
    if target_mae <= 0.0:
        raise EvaluationError(f"target_mae_m must be > 0, got {target_mae}.")

    reports = _evaluate_kitti_modes(
        dataset_dir,
        modes=(PinholeMode.HEIGHT, PinholeMode.WIDTH),
        detector=detector,
        iou_threshold=iou_threshold,
        min_distance_m=min_distance_m,
        max_distance_m=max_distance_m,
        max_truncated=max_truncated,
        max_occluded=max_occluded,
        max_samples=max_samples,
        vehicle_dimensions=vehicle_dimensions,
    )
    height_report = reports[PinholeMode.HEIGHT]
    width_report = reports[PinholeMode.WIDTH]

    h_mae = height_report.mae_m
    w_mae = width_report.mae_m
    if h_mae is None and w_mae is None:
        recommended: Optional[PinholeMode] = None
        best_mae: Optional[float] = None
    elif h_mae is not None and (w_mae is None or h_mae <= w_mae):
        recommended = PinholeMode.HEIGHT
        best_mae = h_mae
    else:
        recommended = PinholeMode.WIDTH
        best_mae = w_mae

    return KittiComparisonReport(
        height_report=height_report,
        width_report=width_report,
        recommended_mode=recommended,
        target_mae_m=target_mae,
        meets_target=(best_mae is not None and best_mae <= target_mae),
    )
