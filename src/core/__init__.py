"""Core UI-agnostic vision and kinematics pipeline for HighwayGuard AI."""

from src.core.alerts import CollisionAlertEngine
from src.core.config import (
    ALLOWED_DEPTH_MODELS,
    DEFAULT_DEPTH_MODEL_ID,
    DEFAULT_VEHICLE_DIMENSIONS,
    METRIC_DEPTH_MODELS,
    RELATIVE_DEPTH_MODELS,
    AlertThresholds,
    CameraConfig,
    ConfigValidationError,
    PipelineConfig,
    is_relative_depth_model,
    resolve_device,
    validate_depth_model_id,
)
from src.core.depth import (
    DepthAnythingDistanceEstimator,
    DepthAnythingV2Backend,
    DepthBackendProtocol,
    DepthScaleCalibration,
    fit_depth_scale_calibration,
)
from src.core.detector import YoloBotSortDetector
from src.core.distance import PinholeDistanceEstimator
from src.core.models import (
    COCO_VEHICLE_CLASSES,
    AlertEvent,
    AlertLevel,
    BoundingBox,
    DetectorProtocol,
    DistanceMethod,
    FrameAnalysisResult,
    LeadKinematics,
    PinholeMode,
    SmootherMode,
    TrackedVehicle,
    VehicleClass,
    VehicleDimensions,
    VideoRunSummary,
    ZoneDensity,
)
from src.core.pipeline import HighwayPipeline
from src.core.roi import RoiTargetAnalyzer
from src.core.smoothing import DistanceSmoother
from src.core.video_io import VideoIOError, VideoReader, VideoWriter, resize_frame, validate_bgr_frame
from src.core.visualizer import FrameVisualizer

__all__ = [
    "ALLOWED_DEPTH_MODELS",
    "AlertEvent",
    "AlertLevel",
    "AlertThresholds",
    "BoundingBox",
    "COCO_VEHICLE_CLASSES",
    "CameraConfig",
    "CollisionAlertEngine",
    "ConfigValidationError",
    "DEFAULT_DEPTH_MODEL_ID",
    "DEFAULT_VEHICLE_DIMENSIONS",
    "DepthAnythingDistanceEstimator",
    "DepthAnythingV2Backend",
    "DepthBackendProtocol",
    "DepthScaleCalibration",
    "DetectorProtocol",
    "DistanceMethod",
    "DistanceSmoother",
    "FrameAnalysisResult",
    "FrameVisualizer",
    "HighwayPipeline",
    "LeadKinematics",
    "METRIC_DEPTH_MODELS",
    "PinholeDistanceEstimator",
    "PinholeMode",
    "PipelineConfig",
    "RELATIVE_DEPTH_MODELS",
    "RoiTargetAnalyzer",
    "SmootherMode",
    "TrackedVehicle",
    "VehicleClass",
    "VehicleDimensions",
    "VideoIOError",
    "VideoReader",
    "VideoRunSummary",
    "VideoWriter",
    "YoloBotSortDetector",
    "ZoneDensity",
    "fit_depth_scale_calibration",
    "is_relative_depth_model",
    "resize_frame",
    "resolve_device",
    "validate_bgr_frame",
    "validate_depth_model_id",
]
