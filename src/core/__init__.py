"""Core UI-agnostic vision and kinematics pipeline for HighwayGuard AI."""

from src.core.config import ConfigValidationError, PipelineConfig, resolve_device
from src.core.detector import YoloBotSortDetector
from src.core.models import (
    COCO_VEHICLE_CLASSES,
    BoundingBox,
    DetectorProtocol,
    FrameAnalysisResult,
    TrackedVehicle,
    VehicleClass,
    VideoRunSummary,
    ZoneDensity,
)
from src.core.pipeline import HighwayPipeline
from src.core.roi import RoiTargetAnalyzer
from src.core.video_io import VideoIOError, VideoReader, VideoWriter, resize_frame, validate_bgr_frame
from src.core.visualizer import FrameVisualizer

__all__ = [
    "BoundingBox",
    "COCO_VEHICLE_CLASSES",
    "ConfigValidationError",
    "DetectorProtocol",
    "FrameAnalysisResult",
    "FrameVisualizer",
    "HighwayPipeline",
    "PipelineConfig",
    "RoiTargetAnalyzer",
    "TrackedVehicle",
    "VehicleClass",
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
