"""Atomic Markdown, JSON, and formula-safe CSV benchmark report exporters."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Optional, Sequence, Union

from src.eval.dashcam import DashcamBenchmarkReport
from src.eval.kitti import (
    EvaluationError,
    KittiComparisonReport,
    KittiDepthEvalReport,
    KittiEvalReport,
    KittiThreeWayReport,
)
from src.storage.event_store import sanitize_csv_text

_KITTI_CSV_FIELDS: tuple[str, ...] = (
    "pinhole_mode",
    "sample_id",
    "vehicle_class",
    "gt_distance_m",
    "pred_distance_m",
    "abs_error_m",
    "signed_error_m",
    "iou",
)

_DASHCAM_CSV_FIELDS: tuple[str, ...] = (
    "scenario_name",
    "video_name",
    "is_safe_clip",
    "device_used",
    "total_frames",
    "avg_fps",
    "avg_inference_ms",
    "lead_frames",
    "lead_id_switches",
    "lead_stability_pct",
    "warning_frames",
    "danger_frames",
    "alert_events_count",
    "false_positive_rate_pct",
    "min_lead_distance_m",
    "min_ttc_sec",
)


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "\\`").replace("\r", " ").replace("\n", " ")


def _fmt_opt(
    value: Optional[float],
    digits: int = 2,
    suffix: str = "",
    *,
    signed: bool = False,
) -> str:
    if value is None:
        return "—"
    fmt = f"+.{digits}f" if signed else f".{digits}f"
    return f"{format(value, fmt)}{suffix}"


def validate_output_dir_arg(output_dir: Union[str, Path]) -> Path:
    """Validate an export output_dir argument without modifying the filesystem."""
    if not isinstance(output_dir, (str, Path)):
        raise EvaluationError(f"output_dir must be a str or Path, got {type(output_dir).__name__}.")
    raw = str(output_dir)
    if not raw.strip() or "\x00" in raw:
        raise EvaluationError("output_dir must be a non-empty valid path without null bytes.")
    root = Path(output_dir)
    try:
        for ancestor in (root, *root.parents):
            if ancestor.exists() or ancestor.is_symlink():
                if not ancestor.is_dir():
                    raise EvaluationError(f"output_dir path crosses a non-directory entry: {ancestor}")
                break
    except EvaluationError:
        raise
    except OSError as exc:
        raise EvaluationError(f"Invalid output_dir {root}: {exc}") from exc
    return root


def _prepare_output_dir(output_dir: Union[str, Path], filenames: Sequence[str]) -> Path:
    root = validate_output_dir_arg(output_dir)
    try:
        root.mkdir(parents=True, exist_ok=True)
        for name in filenames:
            target = root / name
            if target.is_dir():
                raise EvaluationError(f"Report path points to an existing directory: {target}")
    except EvaluationError:
        raise
    except OSError as exc:
        raise EvaluationError(f"Failed to prepare output directory {root}: {exc}") from exc
    return root


def _serialize_json(payload: dict[str, object]) -> str:
    try:
        return json.dumps(payload, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise EvaluationError(f"Failed to serialize benchmark report JSON: {exc}") from exc


def _atomic_write_text(dest: Path, content: str, *, newline: Optional[str] = None) -> Path:
    tmp_path: Optional[Path] = None
    try:
        if dest.is_dir():
            raise EvaluationError(f"Report path points to a directory: {dest}")
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline=newline,
            dir=str(dest.parent),
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
        os.replace(str(tmp_path), str(dest))
    except Exception as exc:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        if isinstance(exc, EvaluationError):
            raise
        raise EvaluationError(f"Failed to write report artifact {dest}: {exc}") from exc
    return dest


def _kitti_eval_to_dict(rep: KittiEvalReport) -> dict[str, object]:
    return {
        "pinhole_mode": rep.pinhole_mode.value,
        "detector_mode": rep.detector_mode,
        "samples_evaluated": rep.samples_evaluated,
        "gt_objects_in_range": rep.gt_objects_in_range,
        "matched_objects": rep.matched_objects,
        "recall": round(rep.recall, 6),
        "mae_m": round(rep.mae_m, 4) if rep.mae_m is not None else None,
        "rmse_m": round(rep.rmse_m, 4) if rep.rmse_m is not None else None,
        "median_ae_m": round(rep.median_ae_m, 4) if rep.median_ae_m is not None else None,
        "bias_m": round(rep.bias_m, 4) if rep.bias_m is not None else None,
        "per_class": [
            {
                "vehicle_class": c.vehicle_class.value,
                "count": c.count,
                "mae_m": round(c.mae_m, 4),
                "rmse_m": round(c.rmse_m, 4),
                "median_ae_m": round(c.median_ae_m, 4),
                "bias_m": round(c.bias_m, 4),
            }
            for c in rep.per_class
        ],
    }


def format_kitti_markdown(report: KittiComparisonReport) -> str:
    """Format a KITTI HEIGHT vs WIDTH comparison report as Markdown tables."""
    if not isinstance(report, KittiComparisonReport):
        raise EvaluationError("report must be a KittiComparisonReport instance.")

    rec_label = report.recommended_mode.value.upper() if report.recommended_mode is not None else "N/A"
    verdict = "PASS" if report.meets_target else "FAIL"

    lines: list[str] = [
        "# KITTI 3D Distance Evaluation Report (Pinhole HEIGHT vs WIDTH)",
        "",
        f"- **Evaluation Mode:** `{report.height_report.detector_mode}`",
        f"- **Samples Evaluated:** `{report.height_report.samples_evaluated}`",
        f"- **Target MAE:** `<= {report.target_mae_m:.2f} m` — **{verdict}**",
        f"- **Recommended Pinhole Mode:** `{rec_label}`",
        "",
        "## Overall Mode Comparison",
        "",
        "| Pinhole Mode | Matched / GT | Recall | MAE (m) | RMSE (m) | Median AE (m) | Bias (m) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rep in (report.height_report, report.width_report):
        lines.append(
            f"| **{rep.pinhole_mode.value.upper()}** "
            f"| {rep.matched_objects} / {rep.gt_objects_in_range} "
            f"| {rep.recall * 100.0:.1f}% "
            f"| {_fmt_opt(rep.mae_m)} "
            f"| {_fmt_opt(rep.rmse_m)} "
            f"| {_fmt_opt(rep.median_ae_m)} "
            f"| {_fmt_opt(rep.bias_m, signed=True)} |"
        )

    best_report = (
        report.width_report
        if report.recommended_mode == report.width_report.pinhole_mode
        else report.height_report
    )
    if best_report.per_class:
        lines.extend(
            [
                "",
                f"## Per-Class Breakdown ({best_report.pinhole_mode.value.upper()})",
                "",
                "| Vehicle Class | Count | MAE (m) | RMSE (m) | Median AE (m) | Bias (m) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for cls_m in best_report.per_class:
            lines.append(
                f"| `{cls_m.vehicle_class.value}` "
                f"| {cls_m.count} "
                f"| {cls_m.mae_m:.2f} "
                f"| {cls_m.rmse_m:.2f} "
                f"| {cls_m.median_ae_m:.2f} "
                f"| {cls_m.bias_m:+.2f} |"
            )

    return "\n".join(lines) + "\n"


def export_kitti_report(
    report: KittiComparisonReport,
    output_dir: Union[str, Path],
) -> dict[str, Path]:
    """Atomically write `kitti_report.md`, `kitti_metrics.json`, and `kitti_errors.csv`."""
    if not isinstance(report, KittiComparisonReport):
        raise EvaluationError("report must be a KittiComparisonReport instance.")
    root = _prepare_output_dir(
        output_dir,
        ("kitti_report.md", "kitti_metrics.json", "kitti_errors.csv"),
    )

    md_content = format_kitti_markdown(report)
    json_payload: dict[str, object] = {
        "recommended_mode": report.recommended_mode.value if report.recommended_mode is not None else None,
        "target_mae_m": report.target_mae_m,
        "meets_target": report.meets_target,
        "height": _kitti_eval_to_dict(report.height_report),
        "width": _kitti_eval_to_dict(report.width_report),
    }
    json_content = _serialize_json(json_payload)

    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=list(_KITTI_CSV_FIELDS))
    writer.writeheader()
    for rep in (report.height_report, report.width_report):
        for err in rep.errors:
            writer.writerow(
                {
                    "pinhole_mode": sanitize_csv_text(rep.pinhole_mode.value),
                    "sample_id": sanitize_csv_text(err.sample_id),
                    "vehicle_class": sanitize_csv_text(err.vehicle_class.value),
                    "gt_distance_m": round(err.gt_distance_m, 4),
                    "pred_distance_m": round(err.pred_distance_m, 4),
                    "abs_error_m": round(err.abs_error_m, 4),
                    "signed_error_m": round(err.signed_error_m, 4),
                    "iou": round(err.iou, 4),
                }
            )

    md_path = _atomic_write_text(root / "kitti_report.md", md_content)
    json_path = _atomic_write_text(root / "kitti_metrics.json", json_content)
    csv_path = _atomic_write_text(root / "kitti_errors.csv", csv_buf.getvalue(), newline="")
    return {"markdown": md_path, "json": json_path, "csv": csv_path}


def _kitti_depth_to_dict(rep: KittiDepthEvalReport) -> dict[str, object]:
    return {
        "method_name": rep.method_name,
        "model_id": rep.model_id,
        "detector_mode": rep.detector_mode,
        "samples_evaluated": rep.samples_evaluated,
        "gt_objects_in_range": rep.gt_objects_in_range,
        "matched_objects": rep.matched_objects,
        "recall": round(rep.recall, 6),
        "avg_depth_ms": round(rep.avg_depth_ms, 4),
        "mae_m": round(rep.mae_m, 4) if rep.mae_m is not None else None,
        "rmse_m": round(rep.rmse_m, 4) if rep.rmse_m is not None else None,
        "median_ae_m": round(rep.median_ae_m, 4) if rep.median_ae_m is not None else None,
        "bias_m": round(rep.bias_m, 4) if rep.bias_m is not None else None,
        "per_class": [
            {
                "vehicle_class": c.vehicle_class.value,
                "count": c.count,
                "mae_m": round(c.mae_m, 4),
                "rmse_m": round(c.rmse_m, 4),
                "median_ae_m": round(c.median_ae_m, 4),
                "bias_m": round(c.bias_m, 4),
            }
            for c in rep.per_class
        ],
    }


def format_kitti_three_way_markdown(report: KittiThreeWayReport) -> str:
    """Format a 3-way KITTI comparison (Pinhole HEIGHT vs WIDTH vs Depth Anything V2) as Markdown."""
    if not isinstance(report, KittiThreeWayReport):
        raise EvaluationError("report must be a KittiThreeWayReport instance.")

    rec_label = report.recommended_method.upper() if report.recommended_method is not None else "N/A"
    verdict = "PASS" if report.meets_target else "FAIL"
    depth_rep = report.depth_report

    lines: list[str] = [
        "# KITTI 3D Distance Evaluation Report (Pinhole HEIGHT vs WIDTH vs Depth Anything V2)",
        "",
        f"- **Evaluation Mode:** `{_escape_md_cell(report.height_report.detector_mode)}`",
        f"- **Depth Model:** `{_escape_md_cell(depth_rep.model_id)}`",
        f"- **Samples Evaluated:** `{report.height_report.samples_evaluated}`",
        f"- **Target MAE:** `<= {report.target_mae_m:.2f} m` — **{verdict}**",
        f"- **Recommended Method:** `{_escape_md_cell(rec_label)}`",
        "",
        "## 3-Way Accuracy & Latency Comparison",
        "",
        "| Method | Matched / GT | Recall | MAE (m) | RMSE (m) | Median AE (m) | Bias (m) | Depth Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **PINHOLE HEIGHT** "
            f"| {report.height_report.matched_objects} / {report.height_report.gt_objects_in_range} "
            f"| {report.height_report.recall * 100.0:.1f}% "
            f"| {_fmt_opt(report.height_report.mae_m)} "
            f"| {_fmt_opt(report.height_report.rmse_m)} "
            f"| {_fmt_opt(report.height_report.median_ae_m)} "
            f"| {_fmt_opt(report.height_report.bias_m, signed=True)} "
            f"| ~0.00 |"
        ),
        (
            f"| **PINHOLE WIDTH** "
            f"| {report.width_report.matched_objects} / {report.width_report.gt_objects_in_range} "
            f"| {report.width_report.recall * 100.0:.1f}% "
            f"| {_fmt_opt(report.width_report.mae_m)} "
            f"| {_fmt_opt(report.width_report.rmse_m)} "
            f"| {_fmt_opt(report.width_report.median_ae_m)} "
            f"| {_fmt_opt(report.width_report.bias_m, signed=True)} "
            f"| ~0.00 |"
        ),
        (
            f"| **DEPTH_ANYTHING_V2** "
            f"| {depth_rep.matched_objects} / {depth_rep.gt_objects_in_range} "
            f"| {depth_rep.recall * 100.0:.1f}% "
            f"| {_fmt_opt(depth_rep.mae_m)} "
            f"| {_fmt_opt(depth_rep.rmse_m)} "
            f"| {_fmt_opt(depth_rep.median_ae_m)} "
            f"| {_fmt_opt(depth_rep.bias_m, signed=True)} "
            f"| {depth_rep.avg_depth_ms:.2f} |"
        ),
    ]

    if report.recommended_method == "pinhole_height":
        breakdown_label = "PINHOLE_HEIGHT"
        breakdown_classes = report.height_report.per_class
    elif report.recommended_method == "pinhole_width":
        breakdown_label = "PINHOLE_WIDTH"
        breakdown_classes = report.width_report.per_class
    else:
        breakdown_label = "DEPTH_ANYTHING_V2"
        breakdown_classes = depth_rep.per_class

    if breakdown_classes:
        lines.extend(
            [
                "",
                f"## Per-Class Breakdown ({breakdown_label})",
                "",
                "| Vehicle Class | Count | MAE (m) | RMSE (m) | Median AE (m) | Bias (m) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for cls_m in breakdown_classes:
            lines.append(
                f"| `{cls_m.vehicle_class.value}` "
                f"| {cls_m.count} "
                f"| {cls_m.mae_m:.2f} "
                f"| {cls_m.rmse_m:.2f} "
                f"| {cls_m.median_ae_m:.2f} "
                f"| {cls_m.bias_m:+.2f} |"
            )

    return "\n".join(lines) + "\n"


def export_kitti_three_way_report(
    report: KittiThreeWayReport,
    output_dir: Union[str, Path],
) -> dict[str, Path]:
    """Atomically write `kitti_3way_report.md`, `kitti_3way_metrics.json`, and `kitti_3way_errors.csv`."""
    if not isinstance(report, KittiThreeWayReport):
        raise EvaluationError("report must be a KittiThreeWayReport instance.")
    root = _prepare_output_dir(
        output_dir,
        ("kitti_3way_report.md", "kitti_3way_metrics.json", "kitti_3way_errors.csv"),
    )

    md_content = format_kitti_three_way_markdown(report)
    json_payload: dict[str, object] = {
        "recommended_method": report.recommended_method,
        "target_mae_m": report.target_mae_m,
        "meets_target": report.meets_target,
        "height": _kitti_eval_to_dict(report.height_report),
        "width": _kitti_eval_to_dict(report.width_report),
        "depth": _kitti_depth_to_dict(report.depth_report),
    }
    json_content = _serialize_json(json_payload)

    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=["method", *_KITTI_CSV_FIELDS[1:]])
    writer.writeheader()
    method_pairs = (
        ("pinhole_height", report.height_report.errors),
        ("pinhole_width", report.width_report.errors),
        ("depth_anything_v2", report.depth_report.errors),
    )
    for method_label, err_list in method_pairs:
        for err in err_list:
            writer.writerow(
                {
                    "method": sanitize_csv_text(method_label),
                    "sample_id": sanitize_csv_text(err.sample_id),
                    "vehicle_class": sanitize_csv_text(err.vehicle_class.value),
                    "gt_distance_m": round(err.gt_distance_m, 4),
                    "pred_distance_m": round(err.pred_distance_m, 4),
                    "abs_error_m": round(err.abs_error_m, 4),
                    "signed_error_m": round(err.signed_error_m, 4),
                    "iou": round(err.iou, 4),
                }
            )

    md_path = _atomic_write_text(root / "kitti_3way_report.md", md_content)
    json_path = _atomic_write_text(root / "kitti_3way_metrics.json", json_content)
    csv_path = _atomic_write_text(root / "kitti_3way_errors.csv", csv_buf.getvalue(), newline="")
    return {"markdown": md_path, "json": json_path, "csv": csv_path}


def format_dashcam_markdown(report: DashcamBenchmarkReport) -> str:
    """Format a Highway Dashcam benchmark report as Markdown tables."""
    if not isinstance(report, DashcamBenchmarkReport):
        raise EvaluationError("report must be a DashcamBenchmarkReport instance.")

    fpr_summary = (
        f"`{report.overall_safe_fpr_pct:.2f}%` ({'PASS' if report.meets_fpr_target else 'FAIL'})"
        if report.overall_safe_fpr_pct is not None
        else "N/A (no safe clips provided)"
    )

    lines: list[str] = [
        "# Highway Dashcam Operational Benchmark Report",
        "",
        f"- **Overall Average FPS:** `{report.overall_avg_fps:.2f} FPS` ({'PASS' if report.meets_fps_target else 'FAIL'})",
        f"- **Overall Lead Track Stability:** `{report.overall_lead_stability_pct:.2f}%` ({'PASS' if report.meets_stability_target else 'FAIL'})",
        f"- **Overall Safe-Clip False Positive Rate (FPR):** {fpr_summary}",
        "",
        "## Per-Clip Breakdown",
        "",
        "| Scenario | Safe Clip | Device | Frames | Avg FPS | Infer (ms) | Lead Frames | ID Switches | Stability (%) | Danger Frames | FPR (%) | Min Dist (m) | Min TTC (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for clip in report.clips:
        lines.append(
            f"| {_escape_md_cell(clip.scenario_name)} "
            f"| {'Yes' if clip.is_safe_clip else 'No'} "
            f"| `{_escape_md_cell(clip.device_used)}` "
            f"| {clip.total_frames} "
            f"| {clip.avg_fps:.2f} "
            f"| {clip.avg_inference_ms:.2f} "
            f"| {clip.lead_frames} "
            f"| {clip.lead_id_switches} "
            f"| {clip.lead_stability_pct:.2f}% "
            f"| {clip.danger_frames} "
            f"| {_fmt_opt(clip.false_positive_rate_pct, suffix='%')} "
            f"| {_fmt_opt(clip.min_lead_distance_m)} "
            f"| {_fmt_opt(clip.min_ttc_sec)} |"
        )
    return "\n".join(lines) + "\n"


def export_dashcam_report(
    report: DashcamBenchmarkReport,
    output_dir: Union[str, Path],
) -> dict[str, Path]:
    """Atomically write `dashcam_report.md`, `dashcam_metrics.json`, and `dashcam_summary.csv`."""
    if not isinstance(report, DashcamBenchmarkReport):
        raise EvaluationError("report must be a DashcamBenchmarkReport instance.")
    root = _prepare_output_dir(
        output_dir,
        ("dashcam_report.md", "dashcam_metrics.json", "dashcam_summary.csv"),
    )

    md_content = format_dashcam_markdown(report)
    json_payload: dict[str, object] = {
        "overall_avg_fps": round(report.overall_avg_fps, 4),
        "overall_lead_stability_pct": round(report.overall_lead_stability_pct, 4),
        "overall_safe_fpr_pct": (
            round(report.overall_safe_fpr_pct, 4) if report.overall_safe_fpr_pct is not None else None
        ),
        "meets_fps_target": report.meets_fps_target,
        "meets_stability_target": report.meets_stability_target,
        "meets_fpr_target": report.meets_fpr_target,
        "clips": [
            {
                "scenario_name": c.scenario_name,
                "video_name": c.video_name,
                "is_safe_clip": c.is_safe_clip,
                "device_used": c.device_used,
                "total_frames": c.total_frames,
                "avg_fps": round(c.avg_fps, 4),
                "avg_inference_ms": round(c.avg_inference_ms, 4),
                "lead_frames": c.lead_frames,
                "lead_id_switches": c.lead_id_switches,
                "lead_stability_pct": round(c.lead_stability_pct, 4),
                "warning_frames": c.warning_frames,
                "danger_frames": c.danger_frames,
                "alert_events_count": c.alert_events_count,
                "false_positive_rate_pct": (
                    round(c.false_positive_rate_pct, 4) if c.false_positive_rate_pct is not None else None
                ),
                "min_lead_distance_m": (
                    round(c.min_lead_distance_m, 4) if c.min_lead_distance_m is not None else None
                ),
                "min_ttc_sec": round(c.min_ttc_sec, 4) if c.min_ttc_sec is not None else None,
            }
            for c in report.clips
        ],
    }
    json_content = _serialize_json(json_payload)

    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=list(_DASHCAM_CSV_FIELDS))
    writer.writeheader()
    for c in report.clips:
        writer.writerow(
            {
                "scenario_name": sanitize_csv_text(c.scenario_name),
                "video_name": sanitize_csv_text(c.video_name),
                "is_safe_clip": c.is_safe_clip,
                "device_used": sanitize_csv_text(c.device_used),
                "total_frames": c.total_frames,
                "avg_fps": round(c.avg_fps, 4),
                "avg_inference_ms": round(c.avg_inference_ms, 4),
                "lead_frames": c.lead_frames,
                "lead_id_switches": c.lead_id_switches,
                "lead_stability_pct": round(c.lead_stability_pct, 4),
                "warning_frames": c.warning_frames,
                "danger_frames": c.danger_frames,
                "alert_events_count": c.alert_events_count,
                "false_positive_rate_pct": (
                    "" if c.false_positive_rate_pct is None else round(c.false_positive_rate_pct, 4)
                ),
                "min_lead_distance_m": (
                    "" if c.min_lead_distance_m is None else round(c.min_lead_distance_m, 4)
                ),
                "min_ttc_sec": "" if c.min_ttc_sec is None else round(c.min_ttc_sec, 4),
            }
        )

    md_path = _atomic_write_text(root / "dashcam_report.md", md_content)
    json_path = _atomic_write_text(root / "dashcam_metrics.json", json_content)
    csv_path = _atomic_write_text(root / "dashcam_summary.csv", csv_buf.getvalue(), newline="")
    return {"markdown": md_path, "json": json_path, "csv": csv_path}
