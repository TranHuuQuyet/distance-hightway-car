"""Thin Streamlit Web Dashboard for HighwayGuard AI.

Run with:
    streamlit run src/app/dashboard.py
"""

from __future__ import annotations

from collections import deque
import contextlib
import inspect
import math
from pathlib import Path
import sys
import tempfile
from typing import Optional, Protocol, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import streamlit as st

from src.app.controller import (
    DEFAULT_MODELS_DIR,
    DEFAULT_VIDEOS_DIR,
    SUPPORTED_VIDEO_EXTENSIONS,
    DashboardSessionRunner,
    DashboardSettings,
    FrameTelemetryPoint,
    build_export_video_path,
    build_pipeline_config,
    create_session_id,
    discover_model_weights,
    discover_sample_videos,
    resolve_safe_export_video,
    save_uploaded_bytes,
)
from src.core.config import (
    DEFAULT_DEPTH_MODEL_ID,
    METRIC_DEPTH_MODELS,
    VALID_DEVICES,
    ConfigValidationError,
)
from src.core.models import AlertLevel, DistanceMethod, PinholeMode, SmootherMode
from src.core.video_io import VideoIOError
from src.storage.event_store import AlertEventStore, StorageError

DEFAULT_DB_PATH = REPO_ROOT / "outputs" / "highwayguard_alerts.db"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "outputs" / "snapshots"
DEFAULT_SAMPLES_DIR = REPO_ROOT / "data" / "samples"
LIVE_CHART_WINDOW = 150
LIVE_CHART_UPDATE_STRIDE = 5
_ALL_SESSIONS_OPTION = "(All Sessions)"
_ALL_LEVELS_OPTION = "(All Levels)"
_LAST_EXPORTED_VIDEO_KEY = "last_exported_video_path"


class _UploadedFileLike(Protocol):
    """Minimal protocol satisfied by Streamlit UploadedFile for lazy byte reads."""

    name: str

    def getvalue(self) -> bytes:
        ...


def _stretch_width_kwargs(fn: object) -> dict[str, object]:
    """Select container-stretch kwargs across Streamlit 1.35–1.39, 1.40–1.48, and >=1.49."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}

    width_param = params.get("width")
    if width_param is not None and isinstance(width_param.default, str):
        return {"width": "stretch"}
    if "use_container_width" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return {"use_container_width": True}
    if "use_column_width" in params:
        return {"use_column_width": True}
    return {}


def _render_image(
    target: object,
    image: object,
    *,
    caption: Optional[str] = None,
    channels: Optional[str] = None,
) -> None:
    """Render an image across Streamlit 1.35–1.39, 1.40–1.48, and >=1.49 (`width='stretch'`)."""
    image_fn = getattr(target, "image")
    kwargs: dict[str, object] = _stretch_width_kwargs(image_fn)
    if caption is not None:
        kwargs["caption"] = caption
    if channels is not None:
        kwargs["channels"] = channels
    image_fn(image, **kwargs)


def _render_dataframe(target: object, data: object) -> None:
    """Render a dataframe across Streamlit 1.35–1.48 (`use_container_width`) and >=1.49 (`width='stretch'`)."""
    dataframe_fn = getattr(target, "dataframe")
    dataframe_fn(data, **_stretch_width_kwargs(dataframe_fn))


def _resolve_safe_snapshot(snapshot_path: Optional[str], snapshots_dir: Path) -> Optional[Path]:
    """Ensure a snapshot path exists, is non-empty, and stays strictly inside `snapshots_dir`."""
    if not snapshot_path or "\x00" in snapshot_path:
        return None
    try:
        allowed_root = snapshots_dir.resolve()
        candidate = Path(snapshot_path).resolve()
        if not candidate.is_relative_to(allowed_root):
            return None
        if not candidate.is_file() or candidate.stat().st_size <= 0:
            return None
        return candidate
    except (OSError, ValueError):
        return None


def _update_live_charts(
    kin_chart_placeholder: object,
    density_chart_placeholder: object,
    recent_points: deque[FrameTelemetryPoint],
    latest_point: FrameTelemetryPoint,
) -> None:
    # Emit math.nan for missing floats so Pandas/PyArrow always infer numeric float64 dtypes
    kin_rows = [
        {
            "Time (s)": round(p.timestamp_sec, 3),
            "Distance (m)": round(p.smoothed_distance_m, 2) if p.smoothed_distance_m is not None else math.nan,
            "TTC (s)": round(p.ttc_sec, 2) if p.ttc_sec is not None else math.nan,
        }
        for p in recent_points
    ]
    getattr(kin_chart_placeholder, "line_chart")(
        kin_rows,
        x="Time (s)",
        y=["Distance (m)", "TTC (s)"],
    )

    density_rows = [
        {"Region": "1. Left", "Vehicles": latest_point.left_count},
        {"Region": "2. Center", "Vehicles": latest_point.center_count},
        {"Region": "3. Right", "Vehicles": latest_point.right_count},
    ]
    getattr(density_chart_placeholder, "bar_chart")(
        density_rows,
        x="Region",
        y="Vehicles",
    )


def _render_sidebar() -> tuple[DashboardSettings, Optional[Path], Optional[_UploadedFileLike]]:
    st.sidebar.header("Configuration")

    source_mode = st.sidebar.radio(
        "Video Source",
        options=("Upload Video", "Sample Clips"),
        horizontal=True,
    )
    selected_sample: Optional[Path] = None
    uploaded_file: Optional[_UploadedFileLike] = None

    if source_mode == "Upload Video":
        uploaded = st.sidebar.file_uploader(
            "Upload Highway Dashcam Video",
            type=[ext.lstrip(".") for ext in SUPPORTED_VIDEO_EXTENSIONS],
        )
        if uploaded is not None:
            uploaded_file = uploaded
    else:
        samples = discover_sample_videos(DEFAULT_SAMPLES_DIR)
        if not samples:
            st.sidebar.info(f"No sample videos found in `{DEFAULT_SAMPLES_DIR}`.")
        else:
            selected_sample = st.sidebar.selectbox(
                "Select Sample Clip",
                options=samples,
                format_func=lambda p: p.name,
            )

    st.sidebar.subheader("Detection & Tracking")
    model_options = discover_model_weights(DEFAULT_MODELS_DIR)
    default_model_idx = model_options.index("yolo11s.pt") if "yolo11s.pt" in model_options else 0
    model_path = st.sidebar.selectbox("YOLO Model Weights", options=model_options, index=default_model_idx)
    device = st.sidebar.selectbox("Compute Device", options=list(VALID_DEVICES), index=0)
    conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.35, 0.05)

    st.sidebar.subheader("Camera & Smoothing")
    distance_method_str = str(
        st.sidebar.selectbox(
            "Distance Method",
            options=[m.value for m in DistanceMethod],
            index=0,
        )
    )
    depth_model_id = DEFAULT_DEPTH_MODEL_ID
    depth_core_crop_ratio = 0.50
    depth_stride = 1
    if distance_method_str == DistanceMethod.DEPTH_ANYTHING.value:
        depth_model_id = str(
            st.sidebar.selectbox(
                "Depth Model",
                options=list(METRIC_DEPTH_MODELS),
                index=0,
            )
        )
        depth_core_crop_ratio = float(
            st.sidebar.slider("Depth Core Crop Ratio", 0.20, 1.00, 0.50, 0.05)
        )
        depth_stride = int(st.sidebar.slider("Depth Stride", 1, 10, 1, 1))

    pinhole_mode_str = st.sidebar.selectbox("Pinhole Mode", options=[m.value for m in PinholeMode], index=0)
    use_explicit_focal = st.sidebar.checkbox("Specify Explicit Focal Length (px)", value=False)
    focal_length_px: Optional[float] = None
    fov_deg = 70.0
    if use_explicit_focal:
        focal_length_px = st.sidebar.number_input("Focal Length (px)", min_value=50.0, max_value=5000.0, value=721.5, step=10.0)
    else:
        fov_deg = st.sidebar.slider("Camera FOV (deg)", 30.0, 140.0, 70.0, 1.0)

    smoother_str = st.sidebar.selectbox("Distance Smoother", options=[m.value for m in SmootherMode], index=0)
    ema_alpha = st.sidebar.slider(
        "EMA Alpha",
        0.05,
        1.0,
        0.35,
        0.05,
        disabled=(smoother_str != SmootherMode.EMA.value),
    )

    st.sidebar.subheader("Forward-Lane Trapezoid ROI")
    roi_top_y = st.sidebar.slider("ROI Top Y", 0.20, 0.85, 0.58, 0.01)
    roi_bottom_y = st.sidebar.slider("ROI Bottom Y", 0.40, 1.00, 0.95, 0.01)
    roi_top_width = st.sidebar.slider("ROI Top Width", 0.05, 0.80, 0.16, 0.01)
    roi_bottom_width = st.sidebar.slider("ROI Bottom Width", 0.20, 1.00, 0.70, 0.01)

    st.sidebar.subheader("Alert Thresholds")
    warning_distance_m = st.sidebar.slider("WARNING Distance (m)", 10.0, 60.0, 25.0, 1.0)
    danger_distance_m = st.sidebar.slider("DANGER Distance (m)", 3.0, 30.0, 12.0, 1.0)
    warning_ttc_sec = st.sidebar.slider("WARNING TTC (s)", 1.5, 8.0, 4.0, 0.1)
    danger_ttc_sec = st.sidebar.slider("DANGER TTC (s)", 0.5, 5.0, 2.2, 0.1)
    debounce_frames = st.sidebar.slider("Debounce Frames", 1, 10, 3, 1)
    cooldown_sec = st.sidebar.slider("Event Cooldown (s)", 0.5, 15.0, 4.0, 0.5)
    limit_frames = st.sidebar.number_input("Max Frames (0 = full video)", min_value=0, max_value=100000, value=0, step=50)
    export_annotated_video = st.sidebar.checkbox("Export Annotated Video (.mp4)", value=False)

    settings = DashboardSettings(
        model_path=str(model_path),
        device=str(device),
        conf_threshold=float(conf_threshold),
        pinhole_mode=PinholeMode(pinhole_mode_str),
        fov_deg=float(fov_deg),
        focal_length_px=float(focal_length_px) if focal_length_px is not None else None,
        smoother_mode=SmootherMode(smoother_str),
        ema_alpha=float(ema_alpha),
        roi_top_y=float(roi_top_y),
        roi_bottom_y=float(roi_bottom_y),
        roi_top_width=float(roi_top_width),
        roi_bottom_width=float(roi_bottom_width),
        warning_distance_m=float(warning_distance_m),
        danger_distance_m=float(danger_distance_m),
        warning_ttc_sec=float(warning_ttc_sec),
        danger_ttc_sec=float(danger_ttc_sec),
        debounce_frames=int(debounce_frames),
        cooldown_sec=float(cooldown_sec),
        max_frames=int(limit_frames) if int(limit_frames) > 0 else None,
        distance_method=DistanceMethod(distance_method_str),
        depth_model_id=str(depth_model_id),
        depth_core_crop_ratio=float(depth_core_crop_ratio),
        depth_stride=int(depth_stride),
        export_annotated_video=bool(export_annotated_video),
    )
    return settings, selected_sample, uploaded_file


def _render_exported_video_download(
    videos_dir: Path,
    exported_video_path: Optional[Union[str, Path]] = None,
) -> None:
    """Render a download button for a verified exported MP4 strictly inside `videos_dir`."""
    session_state = getattr(st, "session_state", None)
    candidate: Optional[Union[str, Path]] = exported_video_path
    if candidate is None and session_state is not None:
        raw_state_val = session_state.get(_LAST_EXPORTED_VIDEO_KEY)
        if isinstance(raw_state_val, (str, Path)):
            candidate = raw_state_val

    safe_video = resolve_safe_export_video(candidate, videos_dir)
    if safe_video is None:
        return

    download_fn = getattr(st, "download_button", None)
    if not callable(download_fn):
        return
    try:
        video_bytes = safe_video.read_bytes()
    except OSError:
        st.warning(f"Exported video unreadable on disk: {safe_video.name}")
        return
    if not video_bytes:
        return

    download_fn(
        label="Download Annotated Video (.mp4)",
        data=video_bytes,
        file_name=safe_video.name,
        mime="video/mp4",
    )


def _render_live_tab(
    settings: DashboardSettings,
    selected_sample: Optional[Path],
    uploaded_file: Optional[_UploadedFileLike],
    store: AlertEventStore,
    videos_dir: Path = DEFAULT_VIDEOS_DIR,
) -> None:
    start_clicked = st.button("Start Highway Analysis", type="primary")
    frame_placeholder = st.empty()
    kpi_cols = st.columns(5)
    kpi_fps = kpi_cols[0].empty()
    kpi_status = kpi_cols[1].empty()
    kpi_dist = kpi_cols[2].empty()
    kpi_ttc = kpi_cols[3].empty()
    kpi_traffic = kpi_cols[4].empty()

    chart_cols = st.columns(2)
    kin_chart_placeholder = chart_cols[0].empty()
    density_chart_placeholder = chart_cols[1].empty()

    if not start_clicked:
        st.info("Select or upload a highway dashcam video in the sidebar, then click **Start Highway Analysis**.")
        _render_exported_video_download(videos_dir)
        return

    if uploaded_file is None and selected_sample is None:
        st.warning("Please upload a video file or select a sample clip first.")
        return

    try:
        config = build_pipeline_config(settings, models_dir=DEFAULT_MODELS_DIR)
    except ConfigValidationError as exc:
        st.error(f"Invalid configuration: {exc}")
        return

    session_state = getattr(st, "session_state", None)
    if session_state is not None and hasattr(session_state, "pop"):
        session_state.pop(_LAST_EXPORTED_VIDEO_KEY, None)

    session_id = create_session_id("hw")
    recent_telemetry: deque[FrameTelemetryPoint] = deque(maxlen=LIVE_CHART_WINDOW)
    total_frames = 0
    saved_count = 0
    last_point: Optional[FrameTelemetryPoint] = None
    last_chart_frame = 0
    export_path: Optional[Path] = None

    try:
        if settings.export_annotated_video:
            export_path = build_export_video_path(session_id, videos_dir=videos_dir)

        with tempfile.TemporaryDirectory(prefix="highwayguard_upload_") as tmp_dir:
            if uploaded_file is not None:
                video_name = uploaded_file.name
                video_path = save_uploaded_bytes(video_name, uploaded_file.getvalue(), tmp_dir)
            elif selected_sample is not None:
                video_path = selected_sample
                video_name = selected_sample.name
            else:
                st.warning("Please upload a video file or select a sample clip first.")
                return

            runner = DashboardSessionRunner(config=config, store=store)
            with contextlib.closing(
                runner.iter_video(
                    video_path,
                    session_id=session_id,
                    video_name=video_name,
                    max_frames=settings.max_frames,
                    output_video_path=export_path,
                )
            ) as frame_stream:
                for result, annotated_bgr, saved_rec, point in frame_stream:
                    total_frames += 1
                    last_point = point
                    recent_telemetry.append(point)
                    if saved_rec is not None:
                        saved_count += 1

                    frame_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                    _render_image(frame_placeholder, frame_rgb, channels="RGB")

                    dist_str = f"{point.smoothed_distance_m:.1f} m" if point.smoothed_distance_m is not None else "—"
                    ttc_str = f"{point.ttc_sec:.1f} s" if point.ttc_sec is not None else "INF"

                    kpi_fps.metric("FPS", f"{point.fps:.1f}")
                    kpi_status.metric("Risk Status", point.alert_level.value)
                    kpi_dist.metric("Lead Distance", dist_str)
                    kpi_ttc.metric("TTC", ttc_str)
                    kpi_traffic.metric(
                        "Traffic (L/C/R)",
                        f"{result.density.total} ({point.left_count}/{point.center_count}/{point.right_count})",
                    )

                    if total_frames == 1 or total_frames % LIVE_CHART_UPDATE_STRIDE == 0:
                        _update_live_charts(
                            kin_chart_placeholder,
                            density_chart_placeholder,
                            recent_telemetry,
                            point,
                        )
                        last_chart_frame = total_frames

            if last_point is not None and last_chart_frame != total_frames:
                _update_live_charts(
                    kin_chart_placeholder,
                    density_chart_placeholder,
                    recent_telemetry,
                    last_point,
                )

        verified_export = (
            resolve_safe_export_video(export_path, videos_dir)
            if export_path is not None
            else None
        )
        if verified_export is not None:
            if session_state is not None:
                session_state[_LAST_EXPORTED_VIDEO_KEY] = str(verified_export)
            st.success(
                f"Completed session `{session_id}` — processed {total_frames} frames, "
                f"logged {saved_count} alert event(s), exported `{verified_export.name}`."
            )
            _render_exported_video_download(videos_dir, exported_video_path=verified_export)
        else:
            st.success(
                f"Completed session `{session_id}` — processed {total_frames} frames, "
                f"logged {saved_count} alert event(s)."
            )
    except (
        ConfigValidationError,
        VideoIOError,
        StorageError,
        OSError,
        cv2.error,
        ImportError,
        RuntimeError,
        ValueError,
    ) as exc:
        st.error(f"Analysis stopped: {exc}")


def _render_history_tab(store: AlertEventStore) -> None:
    st.subheader("Logged Collision Warnings & Snapshots")

    try:
        sessions = store.list_sessions()
        filter_cols = st.columns([2, 2, 1])
        selected_session = filter_cols[0].selectbox(
            "Session",
            options=[_ALL_SESSIONS_OPTION] + sessions,
            index=0,
        )
        selected_level = filter_cols[1].selectbox(
            "Alert Level",
            options=[_ALL_LEVELS_OPTION, AlertLevel.WARNING.value, AlertLevel.DANGER.value],
            index=0,
        )
        session_filter: Optional[str] = (
            None if selected_session == _ALL_SESSIONS_OPTION else str(selected_session)
        )
        level_filter: Optional[AlertLevel] = (
            None if selected_level == _ALL_LEVELS_OPTION else AlertLevel(str(selected_level))
        )

        stats = store.get_session_stats(session_id=session_filter)
        stat_cols = st.columns(5)
        stat_cols[0].metric("Total Events", stats.total_events)
        stat_cols[1].metric("WARNING", stats.warning_events)
        stat_cols[2].metric("DANGER", stats.danger_events)
        stat_cols[3].metric(
            "Min Distance",
            f"{stats.min_distance_m:.1f} m" if stats.min_distance_m is not None else "—",
        )
        stat_cols[4].metric(
            "Min TTC",
            f"{stats.min_ttc_sec:.1f} s" if stats.min_ttc_sec is not None else "—",
        )

        csv_data = (
            store.export_csv_string(session_id=session_filter, alert_level=level_filter)
            if stats.total_events > 0
            else AlertEventStore.empty_csv_string()
        )
        sess_tag = (session_filter or "all").lower()
        level_tag = level_filter.value.lower() if level_filter is not None else "all"
        filter_cols[2].download_button(
            label="Download CSV",
            data=csv_data,
            file_name=f"highwayguard_{sess_tag}_{level_tag}_alerts.csv",
            mime="text/csv",
        )

        records = store.list_events(session_id=session_filter, alert_level=level_filter, limit=200)
    except StorageError as exc:
        st.error(f"Failed to load alert history: {exc}")
        return

    if not records:
        st.info("No alert events recorded for the selected filters yet.")
        return

    # Keep every numeric column strictly float64 / PyArrow-homogeneous (math.nan instead of str/None)
    table_rows = [
        {
            "ID": r.record_id,
            "Session": r.session_id,
            "Video": r.video_name,
            "Frame": r.frame_index,
            "Time (s)": round(r.timestamp_sec, 2),
            "Track": r.track_id,
            "Class": r.vehicle_class.value,
            "Level": r.alert_level.value,
            "Distance (m)": round(r.distance_m, 2),
            "v_rel (m/s)": round(r.relative_velocity_mps, 2),
            "TTC (s)": round(r.ttc_sec, 2) if r.ttc_sec is not None else math.nan,
        }
        for r in records
    ]
    _render_dataframe(st, table_rows)

    st.subheader("Recent Event Snapshots")
    preview_records = records[:6]
    cols = st.columns(3)
    for idx, rec in enumerate(preview_records):
        with cols[idx % 3]:
            caption = (
                f"[{rec.alert_level.value}] Frame {rec.frame_index} | "
                f"#{rec.track_id} {rec.vehicle_class.value} | d={rec.distance_m:.1f}m"
            )
            safe_snapshot = _resolve_safe_snapshot(rec.snapshot_path, store.snapshots_dir)
            if safe_snapshot is None:
                st.warning(f"Snapshot unavailable on disk — {caption}")
                continue

            try:
                img_bgr = cv2.imread(str(safe_snapshot))
                if img_bgr is None or img_bgr.size == 0:
                    st.warning(f"Snapshot corrupted or unreadable — {caption}")
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                _render_image(st, img_rgb, caption=caption, channels="RGB")
            except (cv2.error, OSError, RuntimeError, ValueError):
                st.warning(f"Snapshot unreadable — {caption}")


def render_dashboard(
    db_path: Path = DEFAULT_DB_PATH,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    videos_dir: Path = DEFAULT_VIDEOS_DIR,
) -> None:
    """Main Streamlit Dashboard entry point."""
    st.set_page_config(
        page_title="HighwayGuard AI — Highway Safety Dashboard",
        layout="wide",
    )
    st.title("HighwayGuard AI — Highway Collision Warning & Traffic Analytics")

    settings, selected_sample, uploaded_file = _render_sidebar()

    try:
        with AlertEventStore(db_path=db_path, snapshots_dir=snapshots_dir) as store:
            tab_live, tab_history = st.tabs(["Live Analysis & Telemetry", "Alert History & Export"])
            with tab_live:
                _render_live_tab(settings, selected_sample, uploaded_file, store, videos_dir=videos_dir)
            with tab_history:
                _render_history_tab(store)
    except StorageError as exc:
        st.error(f"Storage initialization error: {exc}")


if __name__ == "__main__":
    render_dashboard()
