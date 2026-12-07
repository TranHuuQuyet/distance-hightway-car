from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from src.core.cli import build_arg_parser, main as cli_main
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
from src.core.video_io import VideoIOError, VideoReader, VideoWriter, resize_frame
from src.core.visualizer import FrameVisualizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers / Mock Detectors
# ---------------------------------------------------------------------------


class MockDetector:
    """Deterministic offline detector conforming to DetectorProtocol."""

    def __init__(self, frame_outputs: list[list[TrackedVehicle]], device: str = "cpu") -> None:
        self._frame_outputs = frame_outputs
        self._device = device
        self._call_index = 0
        self.reset_calls = 0

    @property
    def device(self) -> str:
        return self._device

    def reset(self) -> None:
        self.reset_calls += 1
        self._call_index = 0

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[TrackedVehicle]:
        if self._call_index < len(self._frame_outputs):
            result = self._frame_outputs[self._call_index]
        else:
            result = []
        self._call_index += 1
        return list(result)


def _create_synthetic_video(
    path: Path,
    num_frames: int = 5,
    width: int = 640,
    height: int = 360,
    fps: float = 25.0,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to create synthetic test video"
    for idx in range(num_frames):
        frame = np.full((height, width, 3), (idx * 20) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _parse_non_comment_lines(text: str) -> list[str]:
    return [
        line.strip().lower()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


# ---------------------------------------------------------------------------
# AC-1: Packaging & Dependency Definitions
# ---------------------------------------------------------------------------


def test_ac1_requirements_and_pyproject_exist_and_declare_stack() -> None:
    req_path = PROJECT_ROOT / "requirements.txt"
    pyproject_path = PROJECT_ROOT / "pyproject.toml"
    assert req_path.is_file(), "requirements.txt is missing"
    assert pyproject_path.is_file(), "pyproject.toml is missing"

    req_lines = _parse_non_comment_lines(req_path.read_text(encoding="utf-8"))
    pyproject_text = pyproject_path.read_text(encoding="utf-8")

    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    pyproject_data = tomllib.loads(pyproject_text)
    project_cfg = pyproject_data["project"]
    assert project_cfg["requires-python"] == ">=3.10,<3.12"

    deps = [d.lower() for d in project_cfg["dependencies"]]
    dev_deps = [d.lower() for d in project_cfg["optional-dependencies"]["dev"]]
    all_pyproject_deps = deps + dev_deps

    for pkg in ("ultralytics", "supervision", "opencv-python", "numpy", "torch", "streamlit", "lap", "pytest"):
        assert any(line.startswith(pkg) for line in req_lines), f"{pkg} missing in requirements.txt"
        assert any(dep.startswith(pkg) for dep in all_pyproject_deps), f"{pkg} missing in pyproject.toml"
    assert any("tomli" in dep for dep in dev_deps)


# ---------------------------------------------------------------------------
# AC-2: PipelineConfig Validation & Device Resolution
# ---------------------------------------------------------------------------


def test_ac2_default_config_is_valid_and_normalizes_device() -> None:
    cfg = PipelineConfig(device="  AUTO  ")
    assert cfg.device == "auto"
    assert cfg.target_width == 1280
    assert cfg.target_height == 720
    assert cfg.model_path == "yolo11s.pt"
    assert cfg.tracker_config == "botsort.yaml"
    assert len(cfg.roi_polygon_ratios) == 4
    hash(cfg)

    # Inclusive boundary configs must succeed
    cfg_bounds = PipelineConfig(conf_threshold=1.0, iou_threshold=0.0)
    assert cfg_bounds.conf_threshold == 1.0 and cfg_bounds.iou_threshold == 0.0
    assert PipelineConfig(iou_threshold=1.0).iou_threshold == 1.0

    cfg_from_list = PipelineConfig(
        roi_polygon_ratios=[[0.1, 0.9], [0.4, 0.5], [0.6, 0.5], [0.9, 0.9]],  # type: ignore[arg-type]
        region_split_ratios=[0.3, 0.7],  # type: ignore[arg-type]
    )
    assert isinstance(cfg_from_list.roi_polygon_ratios, tuple)
    assert isinstance(cfg_from_list.region_split_ratios, tuple)
    hash(cfg_from_list)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_path": "   "},
        {"tracker_config": ""},
        {"roi_polygon_ratios": ((0.1, 0.9), (0.5, 0.5))},  # < 3 vertices
        {"roi_polygon_ratios": ((-0.1, 0.9), (0.4, 0.5), (0.6, 0.5))},  # x < 0
        {"roi_polygon_ratios": ((0.1, 1.2), (0.4, 0.5), (0.6, 0.5))},  # y > 1
        {"roi_polygon_ratios": ((0.1, 0.5), (0.5, 0.5), (0.9, 0.5))},  # collinear / zero-area
        {"roi_polygon_ratios": ((0.5, 0.5), (0.5, 0.5), (0.5, 0.5))},  # duplicate points
        {"roi_polygon_ratios": ((0.15, 0.95), (0.42, 0.58), (0.85, 0.95), (0.58, 0.58))},  # self-intersecting bowtie
        {"roi_polygon_ratios": ((0.1, 0.9, 0.0), (0.4, 0.5, 0.0), (0.6, 0.5, 0.0))},  # wrong arity
        {"roi_polygon_ratios": ((float("nan"), 0.9), (0.4, 0.5), (0.6, 0.5))},
        {"target_width": 0},
        {"target_width": True},
        {"target_height": -720},
        {"imgsz": 0},
        {"imgsz": False},
        {"conf_threshold": 0.0},
        {"conf_threshold": 1.1},
        {"conf_threshold": float("nan")},
        {"iou_threshold": -0.1},
        {"iou_threshold": 1.5},
        {"iou_threshold": float("inf")},
        {"region_split_ratios": (0.7, 0.3)},
        {"region_split_ratios": (0.5, 0.5)},  # equal split must be rejected
        {"region_split_ratios": (0.0, 0.5)},
        {"region_split_ratios": (0.3, 1.0)},
        {"region_split_ratios": (0.3,)},
        {"device": "tpu"},
    ],
)
def test_ac2_invalid_config_raises_validation_error(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ConfigValidationError):
        PipelineConfig(**kwargs)


def test_ac2_resolve_device_auto_priority_cuda_mps_cpu() -> None:
    assert resolve_device("auto", cuda_available=True, mps_available=True) == "cuda"
    assert resolve_device("auto", cuda_available=False, mps_available=True) == "mps"
    assert resolve_device("auto", cuda_available=False, mps_available=False) == "cpu"


def test_ac2_resolve_device_queries_torch_and_validates_explicit() -> None:
    assert resolve_device("cpu", cuda_available=True, mps_available=True) == "cpu"
    assert resolve_device("cuda", cuda_available=True, mps_available=False) == "cuda"
    assert resolve_device("mps", cuda_available=False, mps_available=True) == "mps"

    with pytest.raises(ConfigValidationError):
        resolve_device("cuda", cuda_available=False, mps_available=False)
    with pytest.raises(ConfigValidationError):
        resolve_device("mps", cuda_available=False, mps_available=False)
    with pytest.raises(ConfigValidationError):
        resolve_device("invalid_device", cuda_available=False, mps_available=False)

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    with patch.dict(sys.modules, {"torch": fake_torch}):
        assert resolve_device("auto") == "mps"

    with patch.dict(sys.modules, {"torch": None}):
        assert resolve_device("auto") == "cpu"


# ---------------------------------------------------------------------------
# AC-3: Detector Wrapper (COCO Filtering, Non-Finite Guards, Clamping, Reset)
# ---------------------------------------------------------------------------


def test_ac3_detector_filters_clamps_resets_and_rejects_bad_inputs() -> None:
    assert COCO_VEHICLE_CLASSES == {
        2: VehicleClass.CAR,
        3: VehicleClass.MOTORCYCLE,
        5: VehicleClass.BUS,
        7: VehicleClass.TRUCK,
    }

    class FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.detached = False

        def detach(self) -> FakeTensor:
            self.detached = True
            return self

        def cpu(self) -> FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    fake_boxes = SimpleNamespace(
        xyxy=FakeTensor(
            np.array(
                [
                    [-10.0, -5.0, 1400.0, 800.0],    # car (cls 2), out-of-bounds all edges -> clamp
                    [200.0, 200.0, 300.0, 350.0],     # person (cls 0) -> filter out
                    [-50.0, 100.0, -10.0, 200.0],     # completely off-screen -> zero width after clamp -> skip
                    [400.0, 250.0, 520.0, 450.0],     # truck (cls 7), track_id=-1 -> skip
                    [410.0, 250.0, 530.0, 450.0],     # truck (cls 7), track_id=inf -> skip
                    [420.0, 250.0, 540.0, 450.0],     # car (cls 2), conf=nan -> skip
                    [430.0, 250.0, 550.0, 450.0],     # car (cls 2), conf=-0.1 -> skip
                    [440.0, 250.0, 560.0, 450.0],     # car (cls 2), conf=1.2 -> skip
                    [450.0, 250.0, 450.0, 450.0],     # zero width x2 == x1 -> skip
                    [460.0, 350.0, 560.0, 300.0],     # inverted y2 < y1 -> skip
                    [470.0, 250.0, 570.0, 450.0],     # negative fractional id=-0.5 -> skip
                    [500.0, 300.0, 650.0, 500.0],     # bus (cls 5), id=42 -> keep
                    [700.0, 320.0, 760.0, 460.0],     # motorcycle (cls 3), id=99 -> keep
                    [820.0, 340.0, 960.0, 510.0],     # truck (cls 7), id=77 -> keep
                    [800.0, float("nan"), 900.0, 460.0],  # NaN coord -> skip
                    [850.0, 300.0, 790.0, 460.0],     # inverted x2 < x1 -> skip
                ],
                dtype=np.float32,
            )
        ),
        cls=FakeTensor(np.array([2.0, 0.0, 2.0, 7.0, 7.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 5.0, 3.0, 7.0, 2.0, 2.0], dtype=np.float32)),
        conf=FakeTensor(
            np.array([0.92, 0.88, 0.85, 0.81, 0.80, float("nan"), -0.1, 1.2, 0.8, 0.8, 0.8, 0.77, 0.66, 0.89, 0.70, 0.75], dtype=np.float32)
        ),
        id=FakeTensor(
            np.array([10.0, 11.0, 12.0, -1.0, float("inf"), 15.0, 16.0, 17.0, 18.0, 19.0, -0.5, 42.0, 99.0, 77.0, 20.0, 21.0], dtype=np.float32)
        ),
    )

    mock_tracker = MagicMock()
    mock_yolo_model = MagicMock()
    mock_yolo_model.predictor = SimpleNamespace(trackers=[mock_tracker])
    mock_yolo_model.track.return_value = [SimpleNamespace(boxes=fake_boxes)]

    # resolved_device=None resolves via resolve_device(config.device)
    cfg = PipelineConfig(device="cpu", conf_threshold=0.4, iou_threshold=0.5, imgsz=640)
    detector = YoloBotSortDetector(config=cfg, model=mock_yolo_model)
    assert isinstance(detector, DetectorProtocol)
    assert detector.device == "cpu"

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    vehicles = detector.detect_and_track(frame)

    mock_yolo_model.track.assert_called_once()
    call_kwargs = mock_yolo_model.track.call_args.kwargs
    assert call_kwargs["persist"] is True
    assert call_kwargs["tracker"] == "botsort.yaml"
    assert call_kwargs["conf"] == 0.4
    assert call_kwargs["iou"] == 0.5
    assert call_kwargs["imgsz"] == 640
    assert call_kwargs["device"] == "cpu"
    assert set(call_kwargs["classes"]) == set(COCO_VEHICLE_CLASSES.keys())

    assert [v.track_id for v in vehicles] == [10, 42, 99, 77]
    assert [v.vehicle_class for v in vehicles] == [
        VehicleClass.CAR,
        VehicleClass.BUS,
        VehicleClass.MOTORCYCLE,
        VehicleClass.TRUCK,
    ]
    assert vehicles[0].bbox == BoundingBox(0.0, 0.0, 1280.0, 720.0)
    assert fake_boxes.xyxy.detached is True

    # Reset handles active trackers as well as predictor=None / empty trackers
    detector.reset()
    mock_tracker.reset.assert_called_once()
    mock_yolo_model.predictor = None
    detector.reset()
    mock_yolo_model.predictor = SimpleNamespace(trackers=[])
    detector.reset()

    with pytest.raises(ConfigValidationError):
        YoloBotSortDetector(config=cfg, model=mock_yolo_model, resolved_device="tpu")
    with pytest.raises(ConfigValidationError):
        YoloBotSortDetector(config=cfg, model=mock_yolo_model, resolved_device=123)  # type: ignore[arg-type]

    # Edge cases: boxes=None, boxes.id=None, NaN cls, mismatched lengths, empty results
    mock_yolo_model.track.return_value = [SimpleNamespace(boxes=None)]
    assert detector.detect_and_track(frame) == []

    mock_yolo_model.track.return_value = [
        SimpleNamespace(boxes=SimpleNamespace(xyxy=fake_boxes.xyxy, cls=fake_boxes.cls, conf=fake_boxes.conf, id=None))
    ]
    assert detector.detect_and_track(frame) == []

    nan_cls_boxes = SimpleNamespace(
        xyxy=FakeTensor(np.array([[100.0, 100.0, 200.0, 200.0]], dtype=np.float32)),
        cls=FakeTensor(np.array([float("nan")], dtype=np.float32)),
        conf=FakeTensor(np.array([0.9], dtype=np.float32)),
        id=FakeTensor(np.array([1.0], dtype=np.float32)),
    )
    mock_yolo_model.track.return_value = [SimpleNamespace(boxes=nan_cls_boxes)]
    assert detector.detect_and_track(frame) == []

    mismatched_boxes = SimpleNamespace(
        xyxy=FakeTensor(np.array([[100.0, 100.0, 200.0, 200.0], [300.0, 100.0, 400.0, 200.0]], dtype=np.float32)),
        cls=FakeTensor(np.array([2.0], dtype=np.float32)),
        conf=FakeTensor(np.array([0.9], dtype=np.float32)),
        id=FakeTensor(np.array([1.0], dtype=np.float32)),
    )
    mock_yolo_model.track.return_value = [SimpleNamespace(boxes=mismatched_boxes)]
    with pytest.raises(ValueError):
        detector.detect_and_track(frame)

    mock_yolo_model.track.return_value = []
    assert detector.detect_and_track(frame) == []

    with pytest.raises(ValueError):
        detector.detect_and_track(np.zeros((720, 1280), dtype=np.uint8))
    with pytest.raises(ValueError):
        detector.detect_and_track(np.zeros((720, 1280, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        detector.detect_and_track(np.zeros((720, 1280, 3), dtype=np.float32))

    # Default model=None wiring via patched ultralytics.YOLO inside HighwayPipeline
    fake_yolo_ctor = MagicMock(return_value=mock_yolo_model)
    with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=fake_yolo_ctor)}):
        default_pipeline = HighwayPipeline(config=PipelineConfig(device="cpu", model_path="yolo11s.pt"))
        fake_yolo_ctor.assert_called_once_with("yolo11s.pt")
        assert default_pipeline.device_used == "cpu"


# ---------------------------------------------------------------------------
# AC-4: ROI PolygonZone Filtering, Lead Selection & 3-Region Density
# ---------------------------------------------------------------------------


def test_ac4_roi_filtering_lead_priority_tiebreak_clamping_and_density() -> None:
    cfg = PipelineConfig()
    analyzer = RoiTargetAnalyzer(
        roi_polygon_ratios=cfg.roi_polygon_ratios,
        region_split_ratios=cfg.region_split_ratios,
        frame_width=1280,
        frame_height=720,
    )

    poly_copy = analyzer.polygon_points
    poly_copy[0, 0] = 9999
    assert analyzer.polygon_points[0, 0] != 9999

    # Outside-ROI vehicle with larger y2=710 MUST NOT become lead over in-ROI vehicles
    v_outside_very_close = TrackedVehicle(
        track_id=12,
        vehicle_class=VehicleClass.CAR,
        confidence=0.95,
        bbox=BoundingBox(20.0, 560.0, 150.0, 710.0),  # bottom_center (85, 710) -> left, outside ROI
    )
    # Closer shorter in-ROI vehicle (y2=650, h=90) MUST beat farther taller in-ROI vehicle (y2=500, h=220)
    v_far_taller = TrackedVehicle(
        track_id=2,
        vehicle_class=VehicleClass.TRUCK,
        confidence=0.90,
        bbox=BoundingBox(560.0, 280.0, 720.0, 500.0),  # y2=500, h=220
    )
    v_near_shorter_winner = TrackedVehicle(
        track_id=3,
        vehicle_class=VehicleClass.MOTORCYCLE,
        confidence=0.88,
        bbox=BoundingBox(600.0, 560.0, 660.0, 650.0),  # y2=650, h=90 -> primary winner
    )
    v_left_clamped = TrackedVehicle(
        track_id=1,
        vehicle_class=VehicleClass.CAR,
        confidence=0.9,
        bbox=BoundingBox(-40.0, 400.0, 180.0, 520.0),
    )
    v_offscreen = TrackedVehicle(
        track_id=99,
        vehicle_class=VehicleClass.CAR,
        confidence=0.9,
        bbox=BoundingBox(-100.0, 300.0, -10.0, 420.0),
    )
    # Exact boundary tests: norm_x == 0.33 -> center; norm_x == 0.67 -> center; > 0.67 -> right
    split_x_left = 0.33 * 1280.0
    split_x_right = 0.67 * 1280.0
    v_boundary_left_center = TrackedVehicle(
        track_id=4,
        vehicle_class=VehicleClass.CAR,
        confidence=0.82,
        bbox=BoundingBox(split_x_left - 20.0, 300.0, split_x_left + 20.0, 380.0),
    )
    v_boundary_right_center = TrackedVehicle(
        track_id=6,
        vehicle_class=VehicleClass.CAR,
        confidence=0.84,
        bbox=BoundingBox(split_x_right - 20.0, 300.0, split_x_right + 20.0, 380.0),
    )
    v_right_outside = TrackedVehicle(
        track_id=5,
        vehicle_class=VehicleClass.BUS,
        confidence=0.8,
        bbox=BoundingBox(1050.0, 300.0, 1240.0, 500.0),
    )

    updated, lead, density = analyzer.analyze(
        [
            v_outside_very_close,
            v_far_taller,
            v_near_shorter_winner,
            v_left_clamped,
            v_offscreen,
            v_boundary_left_center,
            v_boundary_right_center,
            v_right_outside,
        ]
    )

    by_id = {v.track_id: v for v in updated}
    assert 99 not in by_id
    assert by_id[1].bbox.x1 == 0.0
    assert by_id[1].in_roi is False
    assert by_id[12].in_roi is False
    assert by_id[2].in_roi is True
    assert by_id[3].in_roi is True
    assert lead is not None and lead.track_id == 3
    assert by_id[3].is_lead is True
    assert sum(1 for v in updated if v.is_lead) == 1
    assert density == ZoneDensity(left=2, center=4, right=1)

    # Tie-break test: equal y2 -> taller bbox wins
    t1 = TrackedVehicle(10, VehicleClass.MOTORCYCLE, 0.85, BoundingBox(600.0, 500.0, 660.0, 620.0))
    t2 = TrackedVehicle(11, VehicleClass.TRUCK, 0.90, BoundingBox(560.0, 420.0, 740.0, 620.0))
    _, tie_lead, _ = analyzer.analyze([t1, t2])
    assert tie_lead is not None and tie_lead.track_id == 11


def test_ac4_roi_bottom_edge_y1_0_matches_clamped_y2_frame_height() -> None:
    bottom_edge_roi = RoiTargetAnalyzer(
        roi_polygon_ratios=((0.15, 1.0), (0.42, 0.58), (0.58, 0.58), (0.85, 1.0)),
        region_split_ratios=(0.33, 0.67),
        frame_width=1280,
        frame_height=720,
    )
    bottom_touching_car = TrackedVehicle(
        track_id=55,
        vehicle_class=VehicleClass.CAR,
        confidence=0.92,
        bbox=BoundingBox(580.0, 540.0, 720.0, 735.0),  # clamped y2 = 720.0
    )
    updated, lead, density = bottom_edge_roi.analyze([bottom_touching_car])
    assert len(updated) == 1
    assert updated[0].bbox.y2 == 720.0
    assert updated[0].in_roi is True
    assert lead is not None and lead.track_id == 55
    assert density == ZoneDensity(left=0, center=1, right=0)


def test_ac4_edge_cases_and_invalid_roi_analyzer_args() -> None:
    cfg = PipelineConfig()
    analyzer = RoiTargetAnalyzer(
        roi_polygon_ratios=cfg.roi_polygon_ratios,
        region_split_ratios=cfg.region_split_ratios,
        frame_width=1280,
        frame_height=720,
    )

    updated_empty, lead_empty, density_empty = analyzer.analyze([])
    assert updated_empty == ()
    assert lead_empty is None
    assert density_empty == ZoneDensity(left=0, center=0, right=0)

    v_far_left = TrackedVehicle(7, VehicleClass.CAR, 0.9, BoundingBox(10.0, 300.0, 120.0, 420.0))
    v_far_right = TrackedVehicle(8, VehicleClass.TRUCK, 0.9, BoundingBox(1120.0, 300.0, 1260.0, 420.0))
    updated, lead, density = analyzer.analyze([v_far_left, v_far_right])
    assert lead is None
    assert all(not v.in_roi and not v.is_lead for v in updated)
    assert density == ZoneDensity(left=1, center=0, right=1)

    with pytest.raises(ConfigValidationError):
        RoiTargetAnalyzer(cfg.roi_polygon_ratios, cfg.region_split_ratios, frame_width=0, frame_height=720)
    with pytest.raises(ConfigValidationError):
        RoiTargetAnalyzer(cfg.roi_polygon_ratios, cfg.region_split_ratios, frame_width=1280.5, frame_height=720)  # type: ignore[arg-type]
    with pytest.raises(ConfigValidationError):
        RoiTargetAnalyzer([], cfg.region_split_ratios, frame_width=1280, frame_height=720)
    with pytest.raises(ConfigValidationError):
        RoiTargetAnalyzer(cfg.roi_polygon_ratios, (0.8, 0.2), frame_width=1280, frame_height=720)
    with pytest.raises(ValueError):
        BoundingBox(float("nan"), 0.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        BoundingBox(100.0, 10.0, 50.0, 40.0)  # x2 < x1 rejected
    with pytest.raises(ValueError):
        TrackedVehicle(1, "car", 0.9, BoundingBox(0, 0, 10, 10))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ZoneDensity(left=-1, center=0, right=0)
    with pytest.raises(ValueError):
        ZoneDensity(left=True, center=0, right=0)


# ---------------------------------------------------------------------------
# AC-5: Video I/O, Visualizer, Pipeline & CLI End-to-End (Mocked)
# ---------------------------------------------------------------------------


def test_ac5_video_io_validation_and_lifecycle(tmp_path: Path) -> None:
    with pytest.raises(VideoIOError):
        VideoReader(tmp_path / "does_not_exist.mp4")
    with pytest.raises(VideoIOError):
        VideoReader(tmp_path)

    corrupt_file = tmp_path / "corrupt.mp4"
    corrupt_file.write_bytes(b"not a real mp4 file")
    with pytest.raises(VideoIOError):
        VideoReader(corrupt_file)

    sample_vid = _create_synthetic_video(tmp_path / "sample.mp4", num_frames=2, width=320, height=180)
    with VideoReader(sample_vid) as reader:
        frames_read = list(reader.frames())
        assert len(frames_read) == 2
        with pytest.raises(VideoIOError):
            list(reader.frames())

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized = resize_frame(frame, 1280, 720)
    assert resized.shape == (720, 1280, 3)

    with pytest.raises(VideoIOError):
        resize_frame(np.zeros((180, 320, 4), dtype=np.uint8), 1280, 720)
    with pytest.raises(VideoIOError):
        resize_frame(np.zeros((180, 320, 3), dtype=np.float32), 1280, 720)
    with pytest.raises(VideoIOError):
        resize_frame(frame, 1280.5, 720)  # type: ignore[arg-type]

    with pytest.raises(VideoIOError):
        VideoWriter(tmp_path / "bad_dim.mp4", width=0, height=720)
    with pytest.raises(VideoIOError):
        VideoWriter(tmp_path / "bad_float_dim.mp4", width=320.5, height=180)  # type: ignore[arg-type]
    with pytest.raises(VideoIOError):
        VideoWriter(tmp_path / "bad_fps.mp4", width=320, height=180, fps=float("inf"))
    regular_file = tmp_path / "existing_file.txt"
    regular_file.write_text("blocking parent", encoding="utf-8")
    with pytest.raises(VideoIOError):
        VideoWriter(regular_file / "out.mp4", width=320, height=180)

    out_path = tmp_path / "ok.mp4"
    with VideoWriter(out_path, width=320, height=180, fps=20.0) as out_writer:
        with pytest.raises(VideoIOError):
            out_writer.write(np.zeros((180, 320, 4), dtype=np.uint8))
        with pytest.raises(VideoIOError):
            out_writer.write(np.zeros((720, 1280, 3), dtype=np.uint8))
        # Non-contiguous BGR view is handled cleanly
        non_contig = np.zeros((180, 320, 3), dtype=np.uint8)[:, ::-1, :]
        out_writer.write(non_contig)

    with pytest.raises(VideoIOError):
        out_writer.write(np.zeros((180, 320, 3), dtype=np.uint8))


def test_ac5_visualizer_pipeline_contract_and_multi_video_reset(tmp_path: Path) -> None:
    video_in = _create_synthetic_video(tmp_path / "sample.mp4", num_frames=4, width=640, height=360)
    video_out = tmp_path / "annotated.mp4"

    # Frame 0 exercises >=2 vehicles in outside_roi AND in_roi_non_lead groups + lead_group
    det_frame_0 = [
        TrackedVehicle(100, VehicleClass.CAR, 0.85, BoundingBox(580.0, 380.0, 700.0, 480.0)),     # in ROI non-lead 1
        TrackedVehicle(103, VehicleClass.CAR, 0.82, BoundingBox(590.0, 400.0, 690.0, 510.0)),     # in ROI non-lead 2
        TrackedVehicle(101, VehicleClass.CAR, 0.93, BoundingBox(580.0, 430.0, 720.0, 620.0)),     # in ROI lead
        TrackedVehicle(102, VehicleClass.BUS, 0.78, BoundingBox(1050.0, 300.0, 1240.0, 500.0)),   # outside ROI 1
        TrackedVehicle(104, VehicleClass.TRUCK, 0.76, BoundingBox(40.0, 310.0, 190.0, 470.0)),    # outside ROI 2
    ]
    det_frame_1: list[TrackedVehicle] = []
    det_frame_2 = [
        TrackedVehicle(101, VehicleClass.CAR, 0.95, BoundingBox(570.0, 450.0, 730.0, 630.0)),
        TrackedVehicle(202, VehicleClass.TRUCK, 0.80, BoundingBox(50.0, 350.0, 200.0, 500.0)),
    ]

    cfg = PipelineConfig(device="cpu", target_width=1280, target_height=720)
    mock_detector = MockDetector([det_frame_0, det_frame_1, det_frame_2, []], device="cpu")
    pipeline = HighwayPipeline(config=cfg, detector=mock_detector)

    raw_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    raw_snapshot = raw_frame.copy()
    frame_res = pipeline.process_frame(raw_frame, frame_index=0, timestamp_sec=0.0)
    assert isinstance(frame_res, FrameAnalysisResult)
    assert frame_res.frame_width == 1280
    assert frame_res.frame_height == 720
    assert frame_res.lead_vehicle is not None and frame_res.lead_vehicle.track_id == 101
    assert sum(1 for v in frame_res.vehicles if v.in_roi and not v.is_lead) == 2

    annotated = pipeline.annotate_frame(raw_frame, frame_res)
    assert annotated.shape == (720, 1280, 3)
    assert np.array_equal(raw_frame, raw_snapshot)

    # Differential check: populated vehicles/HUD must alter pixels compared to empty result
    empty_res = FrameAnalysisResult(0, 0.0, 1280, 720, (), None, ZoneDensity(0, 0, 0), 1.0, 60.0)
    empty_annotated = pipeline.annotate_frame(raw_frame, empty_res)
    assert not np.array_equal(annotated, empty_annotated)

    # Visualizer validation checks (bad shape, float/NaN polygon dtype, mismatched frame res)
    with pytest.raises(ConfigValidationError):
        FrameVisualizer(roi_polygon=np.array([[0, 0], [10, 10]], dtype=np.int32), region_split_ratios=(0.33, 0.67))
    with pytest.raises(ConfigValidationError):
        FrameVisualizer(roi_polygon=np.array(cfg.roi_polygon_ratios), region_split_ratios=(0.33, 0.67))
    small_vis = FrameVisualizer(
        roi_polygon=np.array([[20, 180], [80, 100], [120, 100], [180, 180]], dtype=np.int32),
        region_split_ratios=(0.33, 0.67),
    )
    small_res = FrameAnalysisResult(0, 0.0, 200, 190, (), None, ZoneDensity(0, 0, 0), 1.0, 60.0)
    small_out = small_vis.annotate(np.zeros((190, 200, 3), dtype=np.uint8), small_res)
    assert small_out.shape == (190, 200, 3)
    with pytest.raises(VideoIOError):
        small_vis.annotate(np.zeros((720, 1280, 3), dtype=np.uint8), small_res)

    # Full video run with MP4 export + tracker reset verification across runs
    summary_1 = pipeline.process_video(input_path=video_in, output_path=video_out, display=False)
    assert isinstance(summary_1, VideoRunSummary)
    assert mock_detector.reset_calls == 1
    assert summary_1.input_path == str(video_in)
    assert summary_1.output_path == str(video_out)
    assert summary_1.total_frames == 4
    assert summary_1.device_used == "cpu"
    assert summary_1.unique_track_ids == 6
    assert summary_1.frames_with_lead_vehicle == 2
    assert summary_1.avg_fps > 0.0
    assert summary_1.avg_inference_ms > 0.0

    with VideoReader(video_out) as out_reader:
        out_frames = list(out_reader.frames())
        assert len(out_frames) == 4
        assert out_frames[0][2].shape == (720, 1280, 3)

    # Same input and output path MUST fail before truncating input video
    with pytest.raises(VideoIOError):
        pipeline.process_video(input_path=video_in, output_path=video_in, display=False)
    with VideoReader(video_in) as intact_reader:
        assert len(list(intact_reader.frames())) == 4

    summary_2 = pipeline.process_video(input_path=video_in, max_frames=2, display=False)
    assert mock_detector.reset_calls == 2
    assert summary_2.total_frames == 2

    # Minimal SPEC-001 DetectorProtocol implementation without reset() must work cleanly
    class MinimalDetector:
        @property
        def device(self) -> str:
            return "cpu"

        def detect_and_track(self, frame_bgr: np.ndarray) -> list[TrackedVehicle]:
            return []

    minimal_det = MinimalDetector()
    assert isinstance(minimal_det, DetectorProtocol)
    minimal_summary = HighwayPipeline(config=cfg, detector=minimal_det).process_video(
        input_path=video_in, max_frames=2, display=False
    )
    assert minimal_summary.total_frames == 2

    # display=True preview loop across Linux GTK (-1.0), Cocoa/Win32 close (1.0 -> 0.0), and 'q' key
    with patch("src.core.pipeline.cv2.imshow"), patch("src.core.pipeline.cv2.destroyAllWindows") as mock_destroy:
        # Linux GTK: WND_PROP_VISIBLE returns -1.0, WND_PROP_AUTOSIZE returns 1.0 -> runs all 4 frames!
        with patch("src.core.pipeline.cv2.waitKey", return_value=-1), patch(
            "src.core.pipeline.cv2.getWindowProperty",
            side_effect=lambda _w, prop: -1.0 if prop == cv2.WND_PROP_VISIBLE else 1.0,
        ):
            gtk_summary = HighwayPipeline(config=cfg, detector=minimal_det).process_video(
                input_path=video_in, display=True
            )
            assert gtk_summary.total_frames == 4
            assert mock_destroy.call_count == 1

        # Cocoa/Win32: visible=1.0 on frame 0, then closed (0.0) on frame 1 -> stops at 2 frames
        with patch("src.core.pipeline.cv2.waitKey", return_value=-1), patch(
            "src.core.pipeline.cv2.getWindowProperty",
            side_effect=[1.0, 0.0],
        ):
            cocoa_summary = HighwayPipeline(config=cfg, detector=minimal_det).process_video(
                input_path=video_in, display=True
            )
            assert cocoa_summary.total_frames == 2

        # User presses 'q' on frame 0 -> stops after 1 frame
        with patch("src.core.pipeline.cv2.waitKey", return_value=ord("q")):
            q_summary = HighwayPipeline(config=cfg, detector=minimal_det).process_video(
                input_path=video_in, display=True
            )
            assert q_summary.total_frames == 1

    with pytest.raises(ValueError):
        pipeline.process_video(input_path=video_in, max_frames=0, display=False)
    with pytest.raises(ValueError):
        pipeline.process_frame(raw_frame, frame_index=-1, timestamp_sec=0.0)
    with pytest.raises(ValueError):
        pipeline.process_frame(raw_frame, frame_index=1.5, timestamp_sec=0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        pipeline.process_frame(raw_frame, frame_index=0, timestamp_sec=-0.1)
    with pytest.raises(ValueError):
        pipeline.process_frame(raw_frame, frame_index=0, timestamp_sec=float("nan"))
    with pytest.raises(ValueError):
        pipeline.process_frame(raw_frame, frame_index=0, timestamp_sec=float("inf"))


def test_ac5_cli_parser_success_and_error_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(["--input", "video.mp4", "--device", "cpu", "--no-display", "--max-frames", "10"])
    assert args.input == "video.mp4"
    assert args.device == "cpu"
    assert args.no_display is True
    assert args.max_frames == 10

    assert cli_main(["--input", str(tmp_path / "missing.mp4"), "--device", "cpu", "--no-display"]) == 1

    sample_vid = _create_synthetic_video(tmp_path / "cli_sample.mp4", num_frames=2, width=320, height=180)
    corrupt_vid = tmp_path / "corrupt_cli.mp4"
    corrupt_vid.write_bytes(b"corrupt")
    with patch("src.core.cli.HighwayPipeline") as mock_pipeline_cls:
        assert cli_main(["--input", str(sample_vid), "--max-frames", "0", "--no-display"]) == 1
        assert cli_main(["--input", str(sample_vid), "--output", str(sample_vid), "--no-display"]) == 1
        assert cli_main(["--input", str(sample_vid), "--conf", "0.0", "--no-display"]) == 1
        assert cli_main(["--input", str(sample_vid), "--conf", "1.5", "--no-display"]) == 1
        assert cli_main(["--input", str(corrupt_vid), "--no-display"]) == 1
        mock_pipeline_cls.assert_not_called()

    with patch("src.core.cli.HighwayPipeline", side_effect=cv2.error("No display")):
        assert cli_main(["--input", str(sample_vid), "--device", "cpu"]) == 1

    out_vid = tmp_path / "cli_out.mp4"
    fake_summary = VideoRunSummary(
        input_path=str(sample_vid),
        output_path=str(out_vid),
        device_used="cpu",
        total_frames=2,
        avg_fps=25.0,
        avg_inference_ms=40.0,
        unique_track_ids=1,
        frames_with_lead_vehicle=1,
    )
    mock_instance = MagicMock()
    mock_instance.process_video.return_value = fake_summary
    with patch("src.core.cli.HighwayPipeline", return_value=mock_instance) as mock_pipeline_cls:
        code = cli_main(
            [
                "--input", str(sample_vid),
                "--output", str(out_vid),
                "--model", "custom.pt",
                "--device", "  CPU ",
                "--conf", "0.5",
                "--max-frames", "2",
                "--no-display",
            ]
        )
    assert code == 0
    passed_config = mock_pipeline_cls.call_args.kwargs["config"]
    assert passed_config.model_path == "custom.pt"
    assert passed_config.device == "cpu"
    assert passed_config.conf_threshold == 0.5
    mock_instance.process_video.assert_called_once_with(
        input_path=sample_vid,
        output_path=str(out_vid),
        max_frames=2,
        display=False,
    )
    captured = capsys.readouterr()
    assert "HighwayGuard AI Summary" in captured.out
    assert f"Annotated video saved to: {out_vid}" in captured.out


# ---------------------------------------------------------------------------
# AC-6: Constitution Compliance (No Streamlit or typing.Any in src/core)
# ---------------------------------------------------------------------------


def test_ac6_no_streamlit_imports_or_any_in_src_core() -> None:
    core_dir = PROJECT_ROOT / "src" / "core"
    py_files = list(core_dir.rglob("*.py"))
    assert len(py_files) >= 6, "Expected core modules in src/core/"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        typing_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), f"Streamlit imported in {py_file}"
                    if alias.name == "typing":
                        typing_aliases.add(alias.asname or alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    assert not node.module.startswith("streamlit"), f"Streamlit imported in {py_file}"
                if node.module == "typing":
                    for alias in node.names:
                        assert alias.name != "Any", f"typing.Any imported in {py_file}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.value.id in typing_aliases and node.attr == "Any":
                    raise AssertionError(f"typing.Any attribute used in {py_file}")
