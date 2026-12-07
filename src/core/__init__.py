"""Core UI-agnostic vision and kinematics pipeline for HighwayGuard AI."""

from src.core.alerts import CollisionAlertEngine
from src.core.config import (
    DEFAULT_VEHICLE_DIMENSIONS,
    AlertThresholds,
    CameraConfig,
    ConfigValidationError,
    PipelineConfig,
    resolve_device,
)
from src.core.detector import YoloBotSortDetector
from src.core.distance import PinholeDistanceEstimator
from src.core.models import (
    COCO_VEHICLE_CLASSES,
    AlertEvent,
    AlertLevel,
    BoundingBox,
    DetectorProtocol,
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
    "AlertEvent",
    "AlertLevel",
    "AlertThresholds",
    "BoundingBox",
    "COCO_VEHICLE_CLASSES",
    "CameraConfig",
    "CollisionAlertEngine",
    "ConfigValidationError",
    "DEFAULT_VEHICLE_DIMENSIONS",
    "DetectorProtocol",
    "DistanceSmoother",
    "FrameAnalysisResult",
    "FrameVisualizer",
    "HighwayPipeline",
    "LeadKinematics",
    "PinholeDistanceEstimator",
    "PinholeMode",
    "PipelineConfig",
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
    "resize_frame",
    "resolve_device",
    "validate_bgr_frame",
]
