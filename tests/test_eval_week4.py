from __future__ import annotations

import ast
import csv
import io
import json
import math
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.core.config import DEFAULT_VEHICLE_DIMENSIONS, ConfigValidationError, PipelineConfig
from src.core.models import (
    BoundingBox,
    PinholeMode,
    SmootherMode,
    TrackedVehicle,
    VehicleClass,
)
from src.core.video_io import VideoIOError
from src.eval.cli import main as eval_cli_main
from src.eval.dashcam import (
    DashcamBenchmarkReport,
    DashcamClipMetrics,
    DashcamClipSpec,
    evaluate_dashcam_clip,
    run_dashcam_benchmark,
)
from src.eval.kitti import (
    EvaluationError,
    KittiComparisonReport,
    KittiEvalReport,
    compare_pinhole_modes,
    compute_bbox_iou,
    evaluate_kitti_subset,
    parse_kitti_calib,
    parse_kitti_labels,
)
from src.eval.report import (
    export_dashcam_report,
    export_kitti_report,
    format_dashcam_markdown,
    format_kitti_markdown,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ScriptedEvalDetector:
    """Offline deterministic detector for Week 4 KITTI & Dashcam evaluation tests."""

    def __init__(
        self,
        frames: list[list[TrackedVehicle]],
        device: str = "cpu",
        *,
        rewind_on_reset: bool = True,
    ) -> None:
        self._frames = frames
        self._device = device
        self._rewind_on_reset = rewind_on_reset
        self._idx = 0
        self.reset_calls = 0

    @property
    def device(self) -> str:
        return self._device

    def reset(self) -> None:
        self.reset_calls += 1
        if self._rewind_on_reset:
            self._idx = 0

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[TrackedVehicle]:
        if self._idx < len(self._frames):
            out = self._frames[self._idx]
        else:
            out = []
        self._idx += 1
        return list(out)


def _create_sample_video(path: Path, num_frames: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 180))
    assert writer.isOpened()
    for i in range(num_frames):
        writer.write(np.full((180, 320, 3), (i * 25) % 255, dtype=np.uint8))
    writer.release()
    return path


def _write_kitti_sample(
    root: Path,
    sample_id: str,
    label_lines: list[str],
    *,
    fx: float = 720.0,
    fy: float = 720.0,
    cx: float = 620.0,
    cy: float = 185.0,
    with_image: bool = True,
    scientific_calib: bool = False,
) -> None:
    (root / "calib").mkdir(parents=True, exist_ok=True)
    (root / "label_2").mkdir(parents=True, exist_ok=True)
    p2_vals = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    fmt = "{:.6e}" if scientific_calib else "{:.6f}"
    p2_str = " ".join(fmt.format(v) for v in p2_vals)
    (root / "calib" / f"{sample_id}.txt").write_text(
        f"P0: {p2_str}\nP2: {p2_str}\n",
        encoding="utf-8",
    )
    (root / "label_2" / f"{sample_id}.txt").write_text(
        "\n".join(label_lines) + ("\n" if label_lines else ""),
        encoding="utf-8",
    )
    if with_image:
        (root / "image_2").mkdir(parents=True, exist_ok=True)
        img = np.full((375, 1242, 3), 100, dtype=np.uint8)
        cv2.imwrite(str(root / "image_2" / f"{sample_id}.png"), img)


def _kitti_line(
    obj_type: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    loc_z: float,
    *,
    truncated: float = 0.0,
    occluded: int = 0,
) -> str:
    return (
        f"{obj_type} {truncated:.2f} {occluded} 0.00 "
        f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
        f"1.50 1.80 4.20 0.00 1.65 {loc_z:.2f} 0.00"
    )


# ---------------------------------------------------------------------------
# AC-1 & AC-4: KITTI Calibration/Label Parsing, Single-Pass Oracle & Detector Evaluation
# ---------------------------------------------------------------------------


def test_ac1_kitti_parsers_dontcare_classes_and_bbox_iou(tmp_path: Path) -> None:
    dataset = tmp_path / "kitti"
    # Includes authentic KITTI DontCare line (-1 -1 -10 ... -1000 -1000 -1000),
    # scientific-notation P2, Bus/Motorcycle mappings, and loc_z <= 0 filtering.
    real_dontcare = "DontCare -1 -1 -10 10.00 10.00 50.00 50.00 -1 -1 -1 -1000 -1000 -1000 -10"
    _write_kitti_sample(
        dataset,
        "000001",
        [
            _kitti_line("Car", 500, 180, 560, 234, 20.0),
            _kitti_line("Truck", 200, 100, 320, 220, 25.0),
            _kitti_line("Bus", 700, 90, 820, 210, 30.0),
            _kitti_line("Motorcycle", 850, 190, 890, 240, 15.0),
            _kitti_line("Pedestrian", 100, 150, 130, 250, 15.0),  # ignored non-vehicle
            real_dontcare,                                        # authentic KITTI DontCare ignored
            _kitti_line("Car", 400, 180, 440, 210, -2.0),         # filtered (loc_z <= 0)
            _kitti_line("Car", 400, 180, 440, 210, 45.0),         # filtered (> 40m)
            _kitti_line("Car", 400, 180, 440, 210, 3.0),          # filtered (< 5m)
            _kitti_line("Car", 400, 180, 440, 210, 15.0, truncated=0.8),  # filtered (truncated)
            _kitti_line("Car", 400, 180, 440, 210, 15.0, occluded=3),     # filtered (occluded)
        ],
        fx=721.5377,
        fy=721.5377,
        scientific_calib=True,
    )

    calib = parse_kitti_calib(dataset / "calib" / "000001.txt")
    assert calib.sample_id == "000001"
    assert calib.fx == pytest.approx(721.5377, rel=1e-5)
    assert calib.fy == pytest.approx(721.5377, rel=1e-5)

    anns = parse_kitti_labels(dataset / "label_2" / "000001.txt")
    assert [a.vehicle_class for a in anns] == [
        VehicleClass.CAR,
        VehicleClass.TRUCK,
        VehicleClass.BUS,
        VehicleClass.MOTORCYCLE,
    ]
    assert anns[0].gt_distance_m == pytest.approx(20.0)
    assert anns[3].gt_distance_m == pytest.approx(15.0)

    a = BoundingBox(0, 0, 10, 10)
    b = BoundingBox(5, 0, 15, 10)
    c = BoundingBox(20, 20, 30, 30)
    assert compute_bbox_iou(a, a) == pytest.approx(1.0)
    assert compute_bbox_iou(a, b) == pytest.approx(50.0 / 150.0)
    assert compute_bbox_iou(a, c) == pytest.approx(0.0)


def test_ac1_kitti_oracle_and_single_pass_detector_comparison(tmp_path: Path) -> None:
    dataset = tmp_path / "kitti_cmp"
    car_h_20 = DEFAULT_VEHICLE_DIMENSIONS[VehicleClass.CAR].height_m * 720.0 / 20.0
    truck_h_30 = DEFAULT_VEHICLE_DIMENSIONS[VehicleClass.TRUCK].height_m * 720.0 / 30.0
    van_h_15 = DEFAULT_VEHICLE_DIMENSIONS[VehicleClass.CAR].height_m * 720.0 / 15.0
    _write_kitti_sample(
        dataset,
        "000001",
        [
            _kitti_line("Car", 500, 180, 620, 180.0 + car_h_20, 20.0),
            _kitti_line("Truck", 200, 120, 340, 120.0 + truck_h_30, 30.0),
        ],
        fx=720.0,
        fy=720.0,
    )
    _write_kitti_sample(
        dataset,
        "000002",
        [
            _kitti_line("Van", 600, 180, 740, 180.0 + van_h_15, 15.0),
        ],
        fx=720.0,
        fy=720.0,
    )

    cmp_oracle = compare_pinhole_modes(dataset, target_mae_m=3.5)
    assert isinstance(cmp_oracle, KittiComparisonReport)
    assert cmp_oracle.height_report.detector_mode == "oracle"
    assert cmp_oracle.height_report.samples_evaluated == 2
    assert cmp_oracle.height_report.matched_objects == 3
    assert cmp_oracle.height_report.recall == pytest.approx(1.0)
    assert cmp_oracle.height_report.mae_m == pytest.approx(0.0, abs=1e-4)
    assert cmp_oracle.width_report.mae_m is not None and cmp_oracle.width_report.mae_m > 5.0
    assert cmp_oracle.recommended_mode == PinholeMode.HEIGHT
    assert cmp_oracle.meets_target is True
    assert len(cmp_oracle.height_report.per_class) == 2

    # Single-pass detector comparison with non-rewinding detector + greedy 1-to-1 IoU conflict & class mismatch:
    # - Sample 000001: two overlapping CAR detections competing for the same GT car (higher IoU wins),
    #   plus a CAR box over the GT TRUCK (class mismatch -> must NOT match).
    # - Sample 000002: exact CAR match for GT Van.
    det_non_rewinding = ScriptedEvalDetector(
        [
            [
                TrackedVehicle(1, VehicleClass.CAR, 0.9, BoundingBox(500, 180, 620, 180.0 + car_h_20)),
                TrackedVehicle(2, VehicleClass.CAR, 0.8, BoundingBox(510, 180, 630, 180.0 + car_h_20 + 20.0)),
                TrackedVehicle(3, VehicleClass.CAR, 0.9, BoundingBox(200, 120, 340, 120.0 + truck_h_30)),  # wrong class
            ],
            [
                TrackedVehicle(4, VehicleClass.CAR, 0.85, BoundingBox(600, 180, 740, 180.0 + van_h_15)),
            ],
        ],
        rewind_on_reset=False,
    )
    cmp_det = compare_pinhole_modes(dataset, detector=det_non_rewinding, target_mae_m=3.5)
    assert cmp_det.height_report.detector_mode == "detector"
    assert cmp_det.height_report.matched_objects == 2
    assert cmp_det.width_report.matched_objects == 2  # Single pass did NOT exhaust detector!
    assert cmp_det.height_report.recall == pytest.approx(2.0 / 3.0)
    assert cmp_det.height_report.mae_m == pytest.approx(0.0, abs=1e-4)
    assert cmp_det.width_report.mae_m is not None and cmp_det.width_report.mae_m > 5.0
    assert cmp_det.recommended_mode == PinholeMode.HEIGHT
    assert det_non_rewinding.reset_calls == 2  # Exactly 1 pass across 2 KITTI images (NOT 4)

    # Analytical non-zero signed-error verification (kills RMSE/Median/Bias/sign/WIDTH/target mutations):
    # With fy=fx=720 and CAR height_m=1.50, width_m=1.80:
    #   Obj 1 (CAR, gt=10.0m): h_px = 1.5*720/12.0 = 90.0 -> pred_h=12.0m (signed +2.0m), w_px = 1.8*720/10.0 = 129.6 -> pred_w=10.0m (0.0m)
    #   Obj 2 (CAR, gt=20.0m): h_px = 1.5*720/16.0 = 67.5 -> pred_h=16.0m (signed -4.0m), w_px = 1.8*720/20.0 = 64.8 -> pred_w=20.0m (0.0m)
    #   Obj 3 (TRUCK, gt=20.0m, h=3.30, w=2.50): h_px = 3.3*720/28.0 -> pred_h=28.0m (signed +8.0m), w_px = 2.5*720/20.0 = 90.0 -> pred_w=20.0m (0.0m)
    # Expected HEIGHT metrics across 3 objects:
    #   signed = [+2.0, -4.0, +8.0], abs = [2.0, 4.0, 8.0]
    #   MAE = 14/3, RMSE = sqrt((4+16+64)/3) = sqrt(28), Median AE = 4.0, Bias = +6/3 = +2.0
    #   Per-class CAR (2 objs): MAE=3.0, RMSE=sqrt(10), Median AE=3.0, Bias=-1.0
    #   Per-class TRUCK (1 obj): MAE=8.0, RMSE=8.0, Median AE=8.0, Bias=+8.0
    # Expected WIDTH metrics: MAE = 0.0 -> recommended_mode == WIDTH!
    ds_math = tmp_path / "kitti_math"
    car_dim = DEFAULT_VEHICLE_DIMENSIONS[VehicleClass.CAR]
    trk_dim = DEFAULT_VEHICLE_DIMENSIONS[VehicleClass.TRUCK]
    _write_kitti_sample(
        ds_math,
        "000001",
        [
            _kitti_line("Car", 100.0, 100.0, 100.0 + car_dim.width_m * 720.0 / 10.0, 100.0 + car_dim.height_m * 720.0 / 12.0, 10.0),
            _kitti_line("Car", 400.0, 100.0, 400.0 + car_dim.width_m * 720.0 / 20.0, 100.0 + car_dim.height_m * 720.0 / 16.0, 20.0),
        ],
        fx=720.0,
        fy=720.0,
    )
    _write_kitti_sample(
        ds_math,
        "000002",
        [
            _kitti_line("Truck", 200.0, 80.0, 200.0 + trk_dim.width_m * 720.0 / 20.0, 80.0 + trk_dim.height_m * 720.0 / 28.0, 20.0),
        ],
        fx=720.0,
        fy=720.0,
    )

    cmp_math = compare_pinhole_modes(ds_math, target_mae_m=3.5)
    h_rep = cmp_math.height_report
    assert h_rep.mae_m == pytest.approx(14.0 / 3.0, rel=1e-3)
    assert h_rep.rmse_m == pytest.approx(math.sqrt(28.0), rel=1e-3)
    assert h_rep.median_ae_m == pytest.approx(4.0, rel=1e-3)
    assert h_rep.bias_m == pytest.approx(2.0, rel=1e-3)
    by_cls = {c.vehicle_class: c for c in h_rep.per_class}
    assert by_cls[VehicleClass.CAR].count == 2
    assert by_cls[VehicleClass.CAR].mae_m == pytest.approx(3.0, rel=1e-3)
    assert by_cls[VehicleClass.CAR].rmse_m == pytest.approx(math.sqrt(10.0), rel=1e-3)
    assert by_cls[VehicleClass.CAR].median_ae_m == pytest.approx(3.0, rel=1e-3)
    assert by_cls[VehicleClass.CAR].bias_m == pytest.approx(-1.0, rel=1e-3)
    assert by_cls[VehicleClass.TRUCK].count == 1
    assert by_cls[VehicleClass.TRUCK].mae_m == pytest.approx(8.0, rel=1e-3)
    assert by_cls[VehicleClass.TRUCK].bias_m == pytest.approx(8.0, rel=1e-3)
    # WIDTH wins with ~0.0 MAE
    assert cmp_math.width_report.mae_m == pytest.approx(0.0, abs=1e-2)
    assert cmp_math.recommended_mode == PinholeMode.WIDTH
    assert cmp_math.meets_target is True

    # Non-empty matches exceeding target_mae_m -> meets_target is False (and max_samples=1 caps samples)
    ds_fail_target = tmp_path / "kitti_fail_target"
    _write_kitti_sample(
        ds_fail_target,
        "000001",
        [_kitti_line("Car", 100.0, 100.0, 100.0 + car_dim.width_m * 720.0 / 12.0, 100.0 + car_dim.height_m * 720.0 / 12.0, 20.0)],
        fx=720.0,
        fy=720.0,
    )
    _write_kitti_sample(
        ds_fail_target,
        "000002",
        [_kitti_line("Car", 100.0, 100.0, 100.0 + car_dim.width_m * 720.0 / 20.0, 100.0 + car_dim.height_m * 720.0 / 20.0, 20.0)],
        fx=720.0,
        fy=720.0,
    )
    cmp_fail = compare_pinhole_modes(ds_fail_target, max_samples=1, target_mae_m=3.5)
    assert cmp_fail.height_report.samples_evaluated == 1
    assert cmp_fail.height_report.mae_m == pytest.approx(8.0, rel=1e-3)
    assert cmp_fail.meets_target is False


def test_ac4_kitti_edge_cases_malformed_zero_matches_and_symlink_defenses(tmp_path: Path) -> None:
    for bad_dir in (tmp_path / "does_not_exist", "", "bad\x00dir", None):
        with pytest.raises(EvaluationError):
            evaluate_kitti_subset(bad_dir)  # type: ignore[arg-type]

    # Non-DetectorProtocol object rejected upfront
    valid_ds = tmp_path / "kitti_proto"
    _write_kitti_sample(valid_ds, "000001", [_kitti_line("Car", 500, 180, 560, 234, 20.0)])
    with pytest.raises(EvaluationError):
        evaluate_kitti_subset(valid_ds, detector="not-a-detector")  # type: ignore[arg-type]

    # Malformed calib (missing P2 / non-positive focal)
    bad_calib = tmp_path / "bad_calib.txt"
    bad_calib.write_text("P0: 1 2 3\n", encoding="utf-8")
    with pytest.raises(EvaluationError):
        parse_kitti_calib(bad_calib)

    bad_calib_zero = tmp_path / "zero_calib.txt"
    bad_calib_zero.write_text("P2: 0 0 600 0 0 720 180 0 0 0 1 0\n", encoding="utf-8")
    with pytest.raises(EvaluationError):
        parse_kitti_calib(bad_calib_zero)

    # Malformed label line (< 15 tokens)
    bad_label = tmp_path / "bad_label.txt"
    bad_label.write_text("Car 0.0 0 0.0 10 20 30\n", encoding="utf-8")
    with pytest.raises(EvaluationError):
        parse_kitti_labels(bad_label)

    # Zero valid vehicle annotations in range returns valid report with mae_m=None and exports cleanly
    empty_ds = tmp_path / "kitti_empty"
    _write_kitti_sample(empty_ds, "000010", [_kitti_line("Pedestrian", 100, 100, 130, 200, 15.0)])
    cmp_empty = compare_pinhole_modes(empty_ds)
    assert cmp_empty.height_report.matched_objects == 0
    assert cmp_empty.height_report.mae_m is None
    assert cmp_empty.recommended_mode is None
    assert cmp_empty.meets_target is False
    empty_md = format_kitti_markdown(cmp_empty)
    assert "N/A" in empty_md and "FAIL" in empty_md
    empty_exported = export_kitti_report(cmp_empty, tmp_path / "empty_kitti_out")
    assert empty_exported["json"].is_file()

    # Non-Mapping vehicle_dimensions rejected upfront before sample loop
    with pytest.raises(EvaluationError):
        evaluate_kitti_subset(valid_ds, vehicle_dimensions=[])  # type: ignore[arg-type]

    # Symlink escaping label_2/ file must be rejected
    esc_file_ds = tmp_path / "kitti_escape_file"
    _write_kitti_sample(esc_file_ds, "000001", [_kitti_line("Car", 500, 180, 560, 234, 20.0)])
    outside_txt = tmp_path / "outside.txt"
    outside_txt.write_text(_kitti_line("Car", 500, 180, 560, 234, 20.0) + "\n", encoding="utf-8")
    (esc_file_ds / "label_2" / "000001.txt").unlink()
    (esc_file_ds / "label_2" / "000001.txt").symlink_to(outside_txt)
    with pytest.raises(EvaluationError):
        evaluate_kitti_subset(esc_file_ds)

    # Symlinked subdirectory (label_2/ pointing outside dataset_dir) MUST be rejected
    outside_sub = tmp_path / "outside_labels_dir"
    outside_sub.mkdir()
    (outside_sub / "000001.txt").write_text(_kitti_line("Car", 500, 180, 560, 234, 20.0) + "\n", encoding="utf-8")
    esc_dir_ds = tmp_path / "kitti_escape_dir"
    _write_kitti_sample(esc_dir_ds, "000001", [_kitti_line("Car", 500, 180, 560, 234, 20.0)])
    for child in (esc_dir_ds / "label_2").iterdir():
        child.unlink()
    (esc_dir_ds / "label_2").rmdir()
    (esc_dir_ds / "label_2").symlink_to(outside_sub, target_is_directory=True)
    with pytest.raises(EvaluationError):
        evaluate_kitti_subset(esc_dir_ds)

    # Symlink escaping calib/ or image_2/ file must be rejected
    esc_calib_ds = tmp_path / "kitti_escape_calib"
    _write_kitti_sample(esc_calib_ds, "000001", [_kitti_line("Car", 500, 180, 560, 234, 20.0)])
    outside_calib = tmp_path / "outside_calib.txt"
    outside_calib.write_text((esc_calib_ds / "calib" / "000001.txt").read_text(encoding="utf-8"), encoding="utf-8")
    (esc_calib_ds / "calib" / "000001.txt").unlink()
    (esc_calib_ds / "calib" / "000001.txt").symlink_to(outside_calib)
    with pytest.raises(EvaluationError):
        evaluate_kitti_subset(esc_calib_ds)

    esc_img_ds = tmp_path / "kitti_escape_img"
    _write_kitti_sample(esc_img_ds, "000001", [_kitti_line("Car", 500, 180, 560, 234, 20.0)])
    outside_img = tmp_path / "outside.png"
    cv2.imwrite(str(outside_img), np.zeros((375, 1242, 3), dtype=np.uint8))
    (esc_img_ds / "image_2" / "000001.png").unlink()
    (esc_img_ds / "image_2" / "000001.png").symlink_to(outside_img)
    with pytest.raises(EvaluationError):
        evaluate_kitti_subset(esc_img_ds, detector=ScriptedEvalDetector([[]]))

    # Internal label symlink preserves original sample_id (raw_label_file.stem), not target stem
    internal_sym_ds = tmp_path / "kitti_internal_sym"
    _write_kitti_sample(internal_sym_ds, "000001", [_kitti_line("Car", 500, 180, 560, 234, 20.0)])
    _write_kitti_sample(internal_sym_ds, "000002", [_kitti_line("Car", 500, 180, 560, 234, 20.0)])
    (internal_sym_ds / "label_2" / "000001.txt").unlink()
    (internal_sym_ds / "label_2" / "000001.txt").symlink_to(internal_sym_ds / "label_2" / "000002.txt")
    rep_sym = evaluate_kitti_subset(internal_sym_ds)
    assert [e.sample_id for e in rep_sym.errors] == ["000001", "000002"]


# ---------------------------------------------------------------------------
# AC-2 & AC-4: Highway Dashcam Benchmark (FPS, ID Switch vs Cut-In, Safe FPR, Shared Detector)
# ---------------------------------------------------------------------------


def test_ac2_dashcam_id_switch_cut_in_zero_lead_no_safe_and_shared_detector(tmp_path: Path) -> None:
    clip_safe = _create_sample_video(tmp_path / "safe_highway.mp4", num_frames=6)
    clip_hazard = _create_sample_video(tmp_path / "hazard_brake.mp4", num_frames=6)
    cfg = PipelineConfig(device="cpu", smoother_mode=SmootherMode.EMA, ema_alpha=0.9)

    # DashcamClipSpec coerces str video_path to Path and rejects invalid values
    spec_from_str = DashcamClipSpec(video_path=str(clip_safe), scenario_name="Safe", is_safe_clip=True)  # type: ignore[arg-type]
    assert isinstance(spec_from_str.video_path, Path)
    with pytest.raises(EvaluationError):
        DashcamClipSpec(video_path="", scenario_name="Bad")  # type: ignore[arg-type]

    # 1) Safe clip: 1 true ID switch (IoU=1.0) and 1 cut-in (IoU=0.0 -> NOT an ID switch)
    far_box_a = BoundingBox(590, 460, 690, 510)
    far_box_b = BoundingBox(610, 580, 670, 625)
    det_safe = ScriptedEvalDetector(
        [
            [TrackedVehicle(1, VehicleClass.CAR, 0.9, far_box_a)],
            [TrackedVehicle(1, VehicleClass.CAR, 0.9, far_box_a)],
            [TrackedVehicle(1, VehicleClass.CAR, 0.9, far_box_a)],
            [TrackedVehicle(2, VehicleClass.CAR, 0.9, far_box_a)],  # True ID switch
            [TrackedVehicle(2, VehicleClass.CAR, 0.9, far_box_a)],
            [TrackedVehicle(3, VehicleClass.CAR, 0.9, far_box_b)],  # Cut-in (IoU=0 -> not switch)
        ]
    )
    m_safe = evaluate_dashcam_clip(
        DashcamClipSpec(video_path=clip_safe, scenario_name="Safe Highway", is_safe_clip=True),
        config=cfg,
        detector=det_safe,
        switch_iou_threshold=0.30,
    )
    assert isinstance(m_safe, DashcamClipMetrics)
    assert m_safe.total_frames == 6 and m_safe.lead_frames == 6
    assert m_safe.lead_id_switches == 1
    assert m_safe.lead_stability_pct == pytest.approx(100.0 * 5.0 / 6.0)
    assert m_safe.false_positive_rate_pct == pytest.approx(0.0)
    assert m_safe.avg_inference_ms > 0.0

    # 2) Zero lead vehicles (lead_frames == 0 -> stability 100.0%, max_frames capping = 3)
    m_empty = evaluate_dashcam_clip(
        DashcamClipSpec(video_path=clip_safe, scenario_name="Empty Road", is_safe_clip=True, max_frames=3),
        config=cfg,
        detector=ScriptedEvalDetector([[]] * 6),
    )
    assert m_empty.total_frames == 3
    assert m_empty.lead_frames == 0
    assert m_empty.lead_stability_pct == pytest.approx(100.0)
    assert m_empty.min_lead_distance_m is None and m_empty.min_ttc_sec is None

    # 3) Zero safe clips -> overall_safe_fpr_pct is None and meets_fpr_target is None
    close_box = BoundingBox(540, 420, 740, 620)
    det_hazard = ScriptedEvalDetector([[TrackedVehicle(10, VehicleClass.CAR, 0.9, close_box)]] * 6)
    rep_no_safe = run_dashcam_benchmark(
        [DashcamClipSpec(video_path=clip_hazard, scenario_name="Hard Brake", is_safe_clip=False)],
        config=cfg,
        detector=det_hazard,
    )
    assert rep_no_safe.overall_safe_fpr_pct is None
    assert rep_no_safe.meets_fpr_target is None
    assert rep_no_safe.clips[0].danger_frames >= 1

    # 4) Mixed hazard (danger_frames >= 1) + safe (danger_frames == 0) in ONE run_dashcam_benchmark call:
    #    Proves hazard clip does NOT pollute overall_safe_fpr_pct and cross-clip alert state is isolated!
    class _TwoClipDetector:
        def __init__(self) -> None:
            self._clip_idx = -1
            self._frame_idx = 0

        @property
        def device(self) -> str:
            return "cpu"

        def reset(self) -> None:
            self._clip_idx += 1
            self._frame_idx = 0

        def detect_and_track(self, frame_bgr: np.ndarray) -> list[TrackedVehicle]:
            self._frame_idx += 1
            box = close_box if self._clip_idx == 0 else far_box_a
            return [TrackedVehicle(10, VehicleClass.CAR, 0.9, box)]

    rep_mixed = run_dashcam_benchmark(
        [
            DashcamClipSpec(video_path=clip_hazard, scenario_name="Hard Brake", is_safe_clip=False),
            DashcamClipSpec(video_path=clip_safe, scenario_name="Normal Safe", is_safe_clip=True),
        ],
        config=cfg,
        detector=_TwoClipDetector(),
    )
    haz_m, safe_m = rep_mixed.clips
    assert haz_m.danger_frames >= 1
    assert haz_m.alert_events_count >= 1
    assert haz_m.min_lead_distance_m is not None
    assert haz_m.false_positive_rate_pct is None
    assert safe_m.danger_frames == 0
    assert safe_m.false_positive_rate_pct == pytest.approx(0.0)
    assert rep_mixed.overall_safe_fpr_pct == pytest.approx(0.0)
    assert rep_mixed.meets_fpr_target is True

    # 5) Failing FPR target when a safe clip triggers false DANGER alerts (> 5%)
    rep_bad_fpr = run_dashcam_benchmark(
        [DashcamClipSpec(video_path=clip_safe, scenario_name="Noisy Safe", is_safe_clip=True)],
        config=cfg,
        detector=ScriptedEvalDetector([[TrackedVehicle(10, VehicleClass.CAR, 0.9, close_box)]] * 6),
    )
    assert rep_bad_fpr.overall_safe_fpr_pct is not None and rep_bad_fpr.overall_safe_fpr_pct > 5.0
    assert rep_bad_fpr.meets_fpr_target is False

    # 6) When detector=None, run_dashcam_benchmark creates ONE shared YoloBotSortDetector(config=cfg) across clips
    shared_det = ScriptedEvalDetector([[TrackedVehicle(1, VehicleClass.CAR, 0.9, far_box_a)]] * 6)
    with patch("src.eval.dashcam.YoloBotSortDetector", autospec=True, return_value=shared_det) as mock_yolo:
        rep_shared = run_dashcam_benchmark(
            [
                DashcamClipSpec(video_path=clip_hazard, scenario_name="Clip A", is_safe_clip=False, max_frames=3),
                DashcamClipSpec(video_path=clip_safe, scenario_name="Clip B", is_safe_clip=True, max_frames=3),
            ],
            config=cfg,
            detector=None,
        )
    mock_yolo.assert_called_once_with(config=cfg)
    assert shared_det.reset_calls == 2
    assert len(rep_shared.clips) == 2

    # 7) Invalid clip sequences & upfront missing-video failure BEFORE model load
    with pytest.raises(EvaluationError):
        run_dashcam_benchmark([], config=cfg, detector=det_safe)
    with pytest.raises(EvaluationError):
        run_dashcam_benchmark("not-a-sequence", config=cfg, detector=det_safe)  # type: ignore[arg-type]
    with pytest.raises(EvaluationError):
        run_dashcam_benchmark(["bad-item"], config=cfg, detector=det_safe)  # type: ignore[list-item]
    with patch("src.eval.dashcam.YoloBotSortDetector", autospec=True) as mock_unused:
        with pytest.raises(VideoIOError):
            run_dashcam_benchmark(
                [DashcamClipSpec(video_path=tmp_path / "missing.mp4", scenario_name="Missing")],
                config=cfg,
                detector=None,
            )
    mock_unused.assert_not_called()


# ---------------------------------------------------------------------------
# AC-3 & AC-4: Markdown / JSON / Formula-Safe CSV Exporters, Atomic Rollback & CLI
# ---------------------------------------------------------------------------


def test_ac3_report_exporters_atomic_rollback_formula_safety_and_cli(tmp_path: Path) -> None:
    dataset = tmp_path / "kitti_cli"
    _write_kitti_sample(
        dataset,
        "=CMD_001",
        [_kitti_line("Car", 500, 180, 600, 234.0, 20.0)],
        fx=720.0,
        fy=720.0,
    )

    cmp_rep = compare_pinhole_modes(dataset)
    md_kitti = format_kitti_markdown(cmp_rep)
    assert "HEIGHT" in md_kitti and "WIDTH" in md_kitti and "MAE" in md_kitti

    kitti_out = export_kitti_report(cmp_rep, tmp_path / "kitti_reports")
    assert set(kitti_out.keys()) == {"markdown", "json", "csv"}
    parsed_json = json.loads(kitti_out["json"].read_text(encoding="utf-8"))
    assert parsed_json["recommended_mode"] in ("height", "width")
    csv_rows = list(csv.DictReader(io.StringIO(kitti_out["csv"].read_text(encoding="utf-8"))))
    assert len(csv_rows) == 2 and csv_rows[0]["sample_id"].startswith("'=")

    # Atomic export rollback: simulated os.replace failure leaves zero .tmp files & raises EvaluationError
    rollback_dir = tmp_path / "atomic_fail"
    with patch("src.eval.report.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(EvaluationError):
            export_kitti_report(cmp_rep, rollback_dir)
    assert list(rollback_dir.glob("*.tmp")) == []

    # Dashcam report export with multiple CSV formula bypass variants & malicious video_name
    clip_formula = _create_sample_video(tmp_path / "+formula_clip.mp4", num_frames=4)
    det_dash = ScriptedEvalDetector(
        [[TrackedVehicle(1, VehicleClass.CAR, 0.9, BoundingBox(590, 460, 690, 510))]] * 4
    )
    dash_rep = run_dashcam_benchmark(
        [
            DashcamClipSpec(video_path=clip_formula, scenario_name="\ufeff=EVIL", is_safe_clip=True),
            DashcamClipSpec(video_path=clip_formula, scenario_name="@SUM(1,1)", is_safe_clip=False),
            DashcamClipSpec(video_path=clip_formula, scenario_name="\t-2+3", is_safe_clip=False),
        ],
        config=PipelineConfig(device="cpu"),
        detector=det_dash,
    )
    md_dash = format_dashcam_markdown(dash_rep)
    assert "FPS" in md_dash and "Stability" in md_dash
    dash_out = export_dashcam_report(dash_rep, tmp_path / "dash_reports")
    dash_json = json.loads(dash_out["json"].read_text(encoding="utf-8"))
    assert len(dash_json["clips"]) == 3 and dash_json["overall_safe_fpr_pct"] == pytest.approx(0.0)
    dash_rows = list(csv.DictReader(io.StringIO(dash_out["csv"].read_text(encoding="utf-8"))))
    assert dash_rows[0]["scenario_name"] == "'\ufeff=EVIL"
    assert dash_rows[1]["scenario_name"] == "'@SUM(1,1)"
    assert dash_rows[2]["scenario_name"] == "'-2+3"
    assert dash_rows[0]["video_name"] == "'+formula_clip.mp4"
    assert list((tmp_path / "dash_reports").glob("*.tmp")) == []

    # Direct tab-prefixed DashcamClipMetrics cell is also neutralized by export_dashcam_report
    tab_clip = DashcamClipMetrics(
        scenario_name="\tplain_tab",
        video_name="\tclip.mp4",
        is_safe_clip=True,
        device_used="cpu",
        total_frames=1,
        avg_fps=25.0,
        avg_inference_ms=4.0,
        lead_frames=0,
        lead_id_switches=0,
        lead_stability_pct=100.0,
        warning_frames=0,
        danger_frames=0,
        alert_events_count=0,
        false_positive_rate_pct=0.0,
        min_lead_distance_m=None,
        min_ttc_sec=None,
    )
    tab_out = export_dashcam_report(
        DashcamBenchmarkReport((tab_clip,), 25.0, 100.0, 0.0, True, True, True),
        tmp_path / "tab_reports",
    )
    tab_rows = list(csv.DictReader(io.StringIO(tab_out["csv"].read_text(encoding="utf-8"))))
    assert tab_rows[0]["scenario_name"] == "'\tplain_tab"
    assert tab_rows[0]["video_name"] == "'\tclip.mp4"

    # CLI subcommand: kitti (oracle mode)
    cli_kitti_dir = tmp_path / "cli_kitti_out"
    assert eval_cli_main(["kitti", "--dataset-dir", str(dataset), "--mode", "oracle", "--output-dir", str(cli_kitti_dir)]) == 0
    assert (cli_kitti_dir / "kitti_report.md").is_file()

    # CLI subcommand: kitti --mode detector with autospec=True verifies YoloBotSortDetector(config=cfg) signature!
    det_kitti_cli = ScriptedEvalDetector(
        [[TrackedVehicle(1, VehicleClass.CAR, 0.9, BoundingBox(500, 180, 600, 234.0))]],
        rewind_on_reset=False,
    )
    with patch("src.eval.cli.YoloBotSortDetector", autospec=True, return_value=det_kitti_cli) as mock_kitti_yolo:
        rc_kitti_det = eval_cli_main(
            ["kitti", "--dataset-dir", str(dataset), "--mode", "detector", "--device", "cpu"]
        )
    assert rc_kitti_det == 0
    mock_kitti_yolo.assert_called_once()
    assert isinstance(mock_kitti_yolo.call_args.kwargs["config"], PipelineConfig)

    # CLI subcommand: dashcam with autospec=True verifies YoloBotSortDetector(config=cfg) signature!
    cli_dash_dir = tmp_path / "cli_dash_out"
    with patch("src.eval.cli.YoloBotSortDetector", autospec=True, return_value=det_dash) as mock_dash_yolo:
        rc_dash = eval_cli_main(
            [
                "dashcam",
                "--safe-videos",
                str(clip_formula),
                "--device",
                "cpu",
                "--output-dir",
                str(cli_dash_dir),
            ]
        )
    assert rc_dash == 0
    mock_dash_yolo.assert_called_once()
    assert isinstance(mock_dash_yolo.call_args.kwargs["config"], PipelineConfig)
    assert (cli_dash_dir / "dashcam_report.md").is_file()

    # CLI fail-fast & security rejections (MUST NOT instantiate YoloBotSortDetector!)
    file_as_out = tmp_path / "not_a_dir.txt"
    file_as_out.write_text("x", encoding="utf-8")
    with patch("src.eval.cli.YoloBotSortDetector", autospec=True) as mock_never_called:
        assert eval_cli_main(["kitti", "--dataset-dir", str(tmp_path / "missing"), "--mode", "detector"]) == 1
        assert eval_cli_main(["kitti", "--dataset-dir", str(dataset), "--min-dist", "30", "--max-dist", "10", "--mode", "detector"]) == 1
        assert eval_cli_main(["kitti", "--dataset-dir", str(dataset), "--mode", "detector", "--model", "https://evil.example/m.pt"]) == 1
        assert eval_cli_main(["kitti", "--dataset-dir", str(dataset), "--mode", "detector", "--model", "../evil.pt"]) == 1
        assert eval_cli_main(["kitti", "--dataset-dir", str(dataset), "--mode", "detector", "--output-dir", str(file_as_out)]) == 1
        assert eval_cli_main(["kitti", "--dataset-dir", str(dataset), "--mode", "detector", "--output-dir", str(file_as_out / "sub")]) == 1
        assert eval_cli_main(["dashcam"]) == 1
        assert eval_cli_main(["dashcam", "--videos", ""]) == 1
        assert eval_cli_main(["dashcam", "--safe-videos", "   "]) == 1
        assert eval_cli_main(["dashcam", "--safe-videos", str(clip_formula), "--model", "evil.pkl"]) == 1
        assert eval_cli_main(["dashcam", "--safe-videos", str(tmp_path / "missing.mp4")]) == 1
    mock_never_called.assert_not_called()


# ---------------------------------------------------------------------------
# AC-5: Architecture Boundaries, Zero typing.Any (incl. Aliases) & README Check
# ---------------------------------------------------------------------------


def test_ac5_eval_typing_discipline_and_readme_deliverables() -> None:
    eval_files = sorted((PROJECT_ROOT / "src" / "eval").rglob("*.py"))
    assert len(eval_files) >= 5
    for path in eval_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        typing_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit")
                    if alias.name == "typing":
                        typing_aliases.add(alias.asname or "typing")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit")
                if node.module == "typing":
                    for alias in node.names:
                        assert alias.name != "Any", f"typing.Any imported in {path}"
            elif (
                isinstance(node, ast.Attribute)
                and node.attr == "Any"
                and isinstance(node.value, ast.Name)
                and node.value.id in (typing_aliases | {"typing"})
            ):
                raise AssertionError(f"typing.Any referenced via {node.value.id}.Any in {path}")

    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "streamlit run src/app/dashboard.py" in readme_text
    assert "src.core.cli" in readme_text
    assert "src.eval.cli" in readme_text
    assert "src/storage/" in readme_text
    assert "src/eval/" in readme_text
    assert "models/" in readme_text
