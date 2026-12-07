"""Streamlit Web Dashboard and UI-decoupled controller for HighwayGuard AI."""

from src.app.controller import (
    ALLOWED_MODEL_NAMES,
    DEFAULT_MAX_TELEMETRY_POINTS,
    DEFAULT_MODELS_DIR,
    REPO_ROOT,
    SUPPORTED_VIDEO_EXTENSIONS,
    DashboardSessionRunner,
    DashboardSettings,
    FrameTelemetryPoint,
    SessionRunResult,
    build_pipeline_config,
    create_session_id,
    discover_model_weights,
    discover_sample_videos,
    save_uploaded_bytes,
    validate_model_path,
)

__all__ = [
    "ALLOWED_MODEL_NAMES",
    "DEFAULT_MAX_TELEMETRY_POINTS",
    "DEFAULT_MODELS_DIR",
    "DashboardSessionRunner",
    "DashboardSettings",
    "FrameTelemetryPoint",
    "REPO_ROOT",
    "SUPPORTED_VIDEO_EXTENSIONS",
    "SessionRunResult",
    "build_pipeline_config",
    "create_session_id",
    "discover_model_weights",
    "discover_sample_videos",
    "save_uploaded_bytes",
    "validate_model_path",
]
