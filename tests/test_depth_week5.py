from __future__ import annotations

import ast
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import sys
import types
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.core.config import (
    DEFAULT_VEHICLE_DIMENSIONS,
    CameraConfig,
    ConfigValidationError,
    PipelineConfig,
)
from src.core.depth import (
    ALLOWED_DEPTH_MODELS,
    DEFAULT_DEPTH_MODEL_ID,
    RELATIVE_DEPTH_MODELS,
    DepthAnythingDistanceEstimator,
    DepthAnythingV2Backend,
    DepthBackendProtocol,
    DepthScaleCalibration,
    fit_depth_scale_calibration,
    is_relative_depth_model,
    validate_depth_model_id,
)
from src.core.models import (
    BoundingBox,
    DistanceMethod,
    SmootherMode,
    TrackedVehicle,
    VehicleClass,
)
from src.core.pipeline import HighwayPipeline
from src.eval.cli import main as eval_cli_main
from src.eval.kitti import (
    EvaluationError,
    KittiDepthEvalReport,
    KittiThreeWayReport,
    compare_pinhole_and_depth,
)
from src.eval.report import (
    export_kitti_three_way_report,
    format_kitti_three_way_markdown,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ScriptedDepthBackend:
    """Offline synthetic depth backend returning deterministic 2D float32 depth maps."""

    def __init__(
        self,
        depth_maps: list[np.ndarray],
        device: str = "cpu",
        *,
        is_relative_depth: bool = False,
        model_id: str = DEFAULT_DEPTH_MODEL_ID,
    ) -> None:
        self._maps = depth_maps
        self._device = device
        self._is_relative_depth = is_relative_depth
        self._model_id = model_id
        self.calls = 0

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_relative_depth(self) -> bool:
        return self._is_relative_depth

    @property
    def model_id(self) -> str:
        return self._model_id

    def predict_depth_map(self, frame_bgr: np.ndarray) -> np.ndarray:
        idx = min(self.calls, len(self._maps) - 1)
        self.calls += 1
        return self._maps[idx].copy()


class ScriptedDetector:
    """Offline deterministic detector for Week 5 pipeline & 3-way KITTI tests."""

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
        out = self._frames[self._idx] if self._idx < len(self._frames) else []
        self._idx += 1
        return list(out)


def _create_sample_video(path: Path, num_frames: int = 4) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 180))
    assert writer.isOpened()
    for i in range(num_frames):
        writer.write(np.full((180, 320, 3), (i * 40) % 255, dtype=np.uint8))
    writer.release()
    return path


def _write_kitti_sample(
    root: Path,
    sample_id: str,
    label_lines: list[str],
    *,
    fx: float = 720.0,
    fy: float = 720.0,
    with_image: bool = True,
) -> None:
    (root / "calib").mkdir(parents=True, exist_ok=True)
    (root / "label_2").mkdir(parents=True, exist_ok=True)
    p2_vals = [fx, 0.0, 620.0, 0.0, 0.0, fy, 185.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    p2_str = " ".join(f"{v:.6f}" for v in p2_vals)
    (root / "calib" / f"{sample_id}.txt").write_text(f"P2: {p2_str}\n", encoding="utf-8")
    (root / "label_2" / f"{sample_id}.txt").write_text(
        "\n".join(label_lines) + ("\n" if label_lines else ""),
        encoding="utf-8",
    )
    if with_image:
        (root / "image_2").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "image_2" / f"{sample_id}.png"), np.full((375, 1242, 3), 90, dtype=np.uint8))


def _kitti_line(obj_type: str, x1: float, y1: float, x2: float, y2: float, loc_z: float) -> str:
    return (
        f"{obj_type} 0.00 0 0.00 "
        f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
        f"1.50 1.80 4.20 0.00 1.65 {loc_z:.2f} 0.00"
    )


class _FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._arr = array
        self.moved_to: list[str] = []

    def to(self, device: str) -> "_FakeTensor":
        self.moved_to.append(device)
        return self

    def detach(self) -> "_FakeTensor":
        return self

    def float(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


def _make_fake_torch(autocast_calls: list[tuple[str, object]]) -> types.ModuleType:
    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]

    amp_mod = types.ModuleType("torch.amp")

    def _fake_autocast(device_type: str, dtype: object = None) -> contextlib.AbstractContextManager[None]:
        autocast_calls.append((device_type, dtype))
        return contextlib.nullcontext()

    amp_mod.autocast = _fake_autocast  # type: ignore[attr-defined]
    fake_torch.amp = amp_mod  # type: ignore[attr-defined]
    return fake_torch


# ---------------------------------------------------------------------------
# AC-1 & AC-4: Allowlist, Relative Polarity Guard, NumPy Calibration, Core Crop & Backend Runtime
# ---------------------------------------------------------------------------


def test_ac1_depth_allowlist_relative_polarity_numpy_calibration_and_crop_guards() -> None:
    for allowed in ALLOWED_DEPTH_MODELS:
        assert validate_depth_model_id(allowed) == allowed
    assert is_relative_depth_model(RELATIVE_DEPTH_MODELS[0]) is True
    assert is_relative_depth_model(DEFAULT_DEPTH_MODEL_ID) is False

    for bad_id in (
        "",
        "   ",
        "https://evil.example/model",
        "../local/model",
        "org/unapproved-model",
        f"{DEFAULT_DEPTH_MODEL_ID}\x00",
        None,
    ):
        with pytest.raises(ConfigValidationError):
            validate_depth_model_id(bad_id)

    # Dual relative-polarity guard: BOTH model_id check and is_relative_depth flag fire independently!
    rel_by_flag = ScriptedDepthBackend(
        [np.full((180, 320), 5.0, dtype=np.float32)],
        is_relative_depth=True,
        model_id="custom/unlisted-relative",
    )
    with pytest.raises(ConfigValidationError, match="inverse disparity"):
        DepthAnythingDistanceEstimator(backend=rel_by_flag)

    rel_by_id = ScriptedDepthBackend(
        [np.full((180, 320), 5.0, dtype=np.float32)],
        is_relative_depth=False,
        model_id=f"  {RELATIVE_DEPTH_MODELS[0]}  ",
    )
    with pytest.raises(ConfigValidationError, match="inverse disparity"):
        DepthAnythingDistanceEstimator(backend=rel_by_id)

    rel_est = DepthAnythingDistanceEstimator(
        backend=rel_by_flag,
        calibration=DepthScaleCalibration(scale=100.0, shift=0.0, is_inverse_depth=True),
    )
    assert rel_est.estimate(
        np.zeros((180, 320, 3), dtype=np.uint8),
        TrackedVehicle(1, VehicleClass.CAR, 0.9, BoundingBox(100, 40, 220, 140)),
    ) == pytest.approx(20.0)

    # NumPy scalar (np.float32, np.int32) & 1D np.ndarray support + np.bool_ rejection
    cal_lin = fit_depth_scale_calibration(
        np.array([10.0, 20.0, 30.0], dtype=np.float32),
        np.array([11.0, 21.0, 31.0], dtype=np.float32),
        is_inverse_depth=False,
    )
    assert cal_lin.scale == pytest.approx(1.0) and cal_lin.shift == pytest.approx(1.0)
    assert cal_lin.apply(np.float32(15.0)) == pytest.approx(16.0)
    assert cal_lin.apply(np.int32(15)) == pytest.approx(16.0)
    assert cal_lin.apply(np.bool_(True)) is None  # type: ignore[arg-type]

    cal_inv = fit_depth_scale_calibration(
        [np.float32(10.0), np.float32(5.0), np.float32(2.5)],
        [12.0, 22.0, 42.0],
        is_inverse_depth=True,
    )
    assert cal_inv.scale == pytest.approx(100.0) and cal_inv.shift == pytest.approx(2.0)
    assert cal_inv.apply(np.float32(4.0)) == pytest.approx(27.0)
    assert cal_inv.apply(0.0) is None
    # Negative calibrated distance returns None cleanly
    assert DepthScaleCalibration(scale=1.0, shift=-50.0).apply(10.0) is None

    with pytest.raises(ValueError):
        fit_depth_scale_calibration([10.0], [10.0])
    with pytest.raises(ValueError):
        fit_depth_scale_calibration([10.0, 20.0], [10.0])
    with pytest.raises(ValueError):
        fit_depth_scale_calibration([5.0, 5.0, 5.0], [10.0, 20.0, 30.0])
    with pytest.raises(ValueError):
        fit_depth_scale_calibration([10.0, 20.0, 30.0], [30.0, 20.0, 10.0], is_inverse_depth=False)  # wrong polarity (scale <= 0)
    with pytest.raises(ValueError):
        fit_depth_scale_calibration([-1.0, 10.0], [10.0, 20.0])  # non-positive raw
    with pytest.raises(ValueError):
        fit_depth_scale_calibration([10.0, 20.0], [10.0, -5.0])  # non-positive gt
    with pytest.raises(ValueError):
        fit_depth_scale_calibration([float("nan"), 20.0], [10.0, 20.0])
    with pytest.raises(ValueError):
        fit_depth_scale_calibration([np.bool_(True), np.bool_(False)], [10.0, 20.0])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        fit_depth_scale_calibration(np.ones((2, 2), dtype=np.float32), np.ones(4, dtype=np.float32))

    # Core-crop median avoids noisy corners & mixed NaN/inf/<=0 pixels (>50% non-positive in crop still yields positive median)
    depth_map = np.full((180, 320), 150.0, dtype=np.float32)
    depth_map[60:120, 120:200] = -5.0
    depth_map[65:75, 125:140] = np.nan
    depth_map[75:80, 125:140] = np.inf
    depth_map[95:115, 140:180] = 18.0  # Minority positive pixels inside core crop -> MUST still return 18.0!
    depth_map[40:55, 100:220] = 180.0
    backend = ScriptedDepthBackend([depth_map])
    assert isinstance(backend, DepthBackendProtocol)

    est = DepthAnythingDistanceEstimator(backend=backend, core_crop_ratio=0.50)
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    car = TrackedVehicle(1, VehicleClass.CAR, 0.9, BoundingBox(100, 40, 220, 140))
    assert est.estimate(frame, car) == pytest.approx(18.0)
    assert est.estimate_from_depth_map(np.full((180, 320), -3.0, dtype=np.float32), car) is None
    assert est.estimate_from_depth_map(np.zeros((180, 320), dtype=np.float32), car) is None

    # [0.5, 200.0] clamping verified at both bounds
    assert est.estimate_from_depth_map(np.full((180, 320), 0.1, dtype=np.float32), car) == pytest.approx(0.5)
    assert est.estimate_from_depth_map(np.full((180, 320), 500.0, dtype=np.float32), car) == pytest.approx(200.0)

    # Tiny box, partially out-of-frame box, and completely out-of-frame box
    tiny_car = TrackedVehicle(2, VehicleClass.CAR, 0.8, BoundingBox(150, 100, 152, 102))
    assert est.estimate_from_depth_map(depth_map, tiny_car) == pytest.approx(18.0)
    partial_oob = TrackedVehicle(3, VehicleClass.CAR, 0.8, BoundingBox(-20, 40, 200, 140))
    partial_dist = est.estimate_from_depth_map(depth_map, partial_oob)
    assert partial_dist is not None and 0.5 <= partial_dist <= 200.0
    full_oob = TrackedVehicle(4, VehicleClass.CAR, 0.8, BoundingBox(400, 300, 450, 350))
    assert est.estimate_from_depth_map(depth_map, full_oob) is None

    # Symmetric polarity guard: metric checkpoint must NOT be paired with is_inverse_depth=True
    with pytest.raises(ConfigValidationError, match="is_inverse_depth=True"):
        DepthAnythingDistanceEstimator(
            backend=ScriptedDepthBackend([np.full((180, 320), 15.0, dtype=np.float32)], model_id=DEFAULT_DEPTH_MODEL_ID),
            calibration=DepthScaleCalibration(scale=100.0, shift=0.0, is_inverse_depth=True),
        )

    # All-NaN returns None; wrong dtype (bool, complex, object, str), 3D depth_map, and wrong shape raise ValueError
    assert est.estimate_from_depth_map(np.full((180, 320), np.nan, dtype=np.float32), car) is None
    for bad_map in (
        np.ones((180, 320), dtype=bool),
        np.ones((180, 320), dtype=np.complex64),
        np.full((180, 320), "10.0", dtype=object),
        np.full((180, 320), "10.0", dtype=str),
        np.ones((180, 320, 1), dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            est.estimate_from_depth_map(bad_map, car)
        with pytest.raises(ValueError):
            DepthAnythingDistanceEstimator(ScriptedDepthBackend([bad_map])).predict_depth_map(frame)

    with pytest.raises(ValueError):
        DepthAnythingDistanceEstimator(
            ScriptedDepthBackend([np.zeros((100, 100), dtype=np.float32)])
        ).predict_depth_map(frame)


def test_ac1_depth_backend_lazy_loading_trust_remote_code_and_runtime_inference() -> None:
    # Missing optional transformers produces actionable ImportError
    with patch.dict(sys.modules, {"transformers": None}):
        with pytest.raises(ImportError, match="transformers"):
            DepthAnythingV2Backend(model_id=DEFAULT_DEPTH_MODEL_ID, device="cpu")

    # Partial or non-callable DI rejected upfront with ConfigValidationError
    with pytest.raises(ConfigValidationError):
        DepthAnythingV2Backend(device="cpu", processor=lambda **kw: {}, model=None)
    with pytest.raises(ConfigValidationError):
        DepthAnythingV2Backend(device="cpu", processor=None, model=lambda **kw: None)
    with pytest.raises(ConfigValidationError):
        DepthAnythingV2Backend(device="cpu", processor="not-callable", model=lambda **kw: None)

    # Verify HuggingFace loading calls trust_remote_code=False, .to(device), and .eval()
    load_events: list[tuple[str, object]] = []

    class _FakeLoadedModel:
        def to(self, dev: str) -> "_FakeLoadedModel":
            load_events.append(("to", dev))
            return self

        def eval(self) -> "_FakeLoadedModel":
            load_events.append(("eval", True))
            return self

        def __call__(self, **kwargs: object) -> object:
            return types.SimpleNamespace(predicted_depth=_FakeTensor(np.ones((1, 8, 12), dtype=np.float32)))

    class _FakeAutoProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str, *, trust_remote_code: bool = True) -> object:
            load_events.append(("proc_from_pretrained", (model_id, trust_remote_code)))
            return lambda images, return_tensors: {"pixel_values": _FakeTensor(np.zeros((1, 3, 8, 12)))}

    class _FakeAutoModel:
        @classmethod
        def from_pretrained(cls, model_id: str, *, trust_remote_code: bool = True) -> _FakeLoadedModel:
            load_events.append(("model_from_pretrained", (model_id, trust_remote_code)))
            return _FakeLoadedModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoImageProcessor = _FakeAutoProcessor  # type: ignore[attr-defined]
    fake_transformers.AutoModelForDepthEstimation = _FakeAutoModel  # type: ignore[attr-defined]
    autocast_calls: list[tuple[str, object]] = []
    fake_torch = _make_fake_torch(autocast_calls)

    with patch.dict(sys.modules, {"transformers": fake_transformers, "torch": fake_torch}):
        hf_backend = DepthAnythingV2Backend(model_id=DEFAULT_DEPTH_MODEL_ID, device="cpu")
    assert hf_backend.is_relative_depth is False
    assert ("proc_from_pretrained", (DEFAULT_DEPTH_MODEL_ID, False)) in load_events
    assert ("model_from_pretrained", (DEFAULT_DEPTH_MODEL_ID, False)) in load_events
    assert ("to", "cpu") in load_events and ("eval", True) in load_events

    # Verify predict_depth_map: BGR->RGB swap, plain dict .to("cuda"), CUDA FP16 autocast, resize (32,48)->(60,80)
    seen_rgb_pixel: list[tuple[int, int, int]] = []
    input_tensor = _FakeTensor(np.zeros((1, 3, 32, 48), dtype=np.float32))

    def _fake_processor(*, images: object, return_tensors: str) -> dict[str, object]:
        arr = np.asarray(images)
        seen_rgb_pixel.append((int(arr[0, 0, 0]), int(arr[0, 0, 1]), int(arr[0, 0, 2])))
        return {"pixel_values": input_tensor}

    pred_out = np.full((1, 32, 48), 22.5, dtype=np.float32)

    def _fake_model(**kwargs: object) -> object:
        assert "pixel_values" in kwargs
        return types.SimpleNamespace(predicted_depth=_FakeTensor(pred_out))

    with patch("src.core.depth.resolve_device", return_value="cuda"):
        cuda_backend = DepthAnythingV2Backend(
            model_id=DEFAULT_DEPTH_MODEL_ID,
            device="cuda",
            processor=_fake_processor,
            model=_fake_model,
        )

    # BGR=(10, 20, 200) -> RGB must be (200, 20, 10)
    bgr_frame = np.zeros((60, 80, 3), dtype=np.uint8)
    bgr_frame[:, :] = (10, 20, 200)
    with patch.dict(sys.modules, {"torch": fake_torch}):
        dmap = cuda_backend.predict_depth_map(bgr_frame)
    assert seen_rgb_pixel == [(200, 20, 10)]
    assert input_tensor.moved_to == ["cuda"]
    assert autocast_calls == [("cuda", "float16")]
    assert dmap.shape == (60, 80) and dmap.dtype == np.float32 and dmap.flags["C_CONTIGUOUS"]
    assert float(dmap[30, 40]) == pytest.approx(22.5)

    # Edge shape (1, 1, 80) (height=1, width=80) must NOT be collapsed to 1D!
    narrow_backend = DepthAnythingV2Backend(
        model_id=DEFAULT_DEPTH_MODEL_ID,
        device="cpu",
        processor=lambda images, return_tensors: {"pixel_values": _FakeTensor(np.zeros((1, 3, 1, 80)))},
        model=lambda **kw: types.SimpleNamespace(predicted_depth=_FakeTensor(np.full((1, 1, 80), 12.0, dtype=np.float32))),
    )
    with patch.dict(sys.modules, {"torch": fake_torch}):
        narrow_dmap = narrow_backend.predict_depth_map(bgr_frame)
    assert narrow_dmap.shape == (60, 80) and float(narrow_dmap[0, 0]) == pytest.approx(12.0)
    # CPU backend MUST NOT enter CUDA FP16 autocast
    assert autocast_calls == [("cuda", "float16")]

    # Verify BatchFeature-like container with .to(device) AND 4D (1, 1, 32, 48) unwrap
    bf_moves: list[str] = []

    class _FakeBatchFeature(dict):  # type: ignore[type-arg]
        def to(self, dev: str) -> "_FakeBatchFeature":
            bf_moves.append(dev)
            return self

    with patch("src.core.depth.resolve_device", return_value="cuda"):
        bf_backend = DepthAnythingV2Backend(
            model_id=DEFAULT_DEPTH_MODEL_ID,
            device="cuda",
            processor=lambda images, return_tensors: _FakeBatchFeature(pixel_values=_FakeTensor(np.zeros((1, 3, 32, 48)))),
            model=lambda **kw: types.SimpleNamespace(predicted_depth=_FakeTensor(np.full((1, 1, 32, 48), 16.5, dtype=np.float32))),
        )
    with patch.dict(sys.modules, {"torch": fake_torch}):
        bf_dmap = bf_backend.predict_depth_map(bgr_frame)
    assert bf_moves == ["cuda"]
    assert bf_dmap.shape == (60, 80) and float(bf_dmap[10, 10]) == pytest.approx(16.5)

    # Missing predicted_depth or invalid multi-batch / multi-channel / empty spatial shapes raise RuntimeError
    bad_out_backend = DepthAnythingV2Backend(
        model_id=DEFAULT_DEPTH_MODEL_ID,
        device="cpu",
        processor=lambda images, return_tensors: {"pixel_values": _FakeTensor(np.zeros((1,)))},
        model=lambda **kw: types.SimpleNamespace(),
    )
    with patch.dict(sys.modules, {"torch": fake_torch}):
        with pytest.raises(RuntimeError, match="predicted_depth"):
            bad_out_backend.predict_depth_map(bgr_frame)
        for bad_shape in ((2, 32, 48), (1, 3, 32, 48), (1, 0, 48)):
            bad_shape_backend = DepthAnythingV2Backend(
                model_id=DEFAULT_DEPTH_MODEL_ID,
                device="cpu",
                processor=lambda images, return_tensors: {"pixel_values": _FakeTensor(np.zeros((1,)))},
                model=lambda s=bad_shape, **kw: types.SimpleNamespace(
                    predicted_depth=_FakeTensor(np.zeros(s, dtype=np.float32))
                ),
            )
            with pytest.raises(RuntimeError):
                bad_shape_backend.predict_depth_map(bgr_frame)


# ---------------------------------------------------------------------------
# AC-2: HighwayPipeline Integration (Stride, Empty-Frame Skip, Reset, Pinhole Fallback)
# ---------------------------------------------------------------------------


def test_ac2_pipeline_depth_anything_stride_empty_skip_video_reset_and_fallback(tmp_path: Path) -> None:
    dmap_a = np.full((720, 1280), 14.0, dtype=np.float32)
    dmap_nan = np.full((720, 1280), np.nan, dtype=np.float32)
    dmap_b = np.full((720, 1280), 19.0, dtype=np.float32)
    depth_backend = ScriptedDepthBackend([dmap_a, dmap_nan, dmap_b])
    depth_est = DepthAnythingDistanceEstimator(backend=depth_backend, core_crop_ratio=0.50)

    car_box = BoundingBox(590, 460, 690, 510)  # Pinhole (focal=1000) -> 30.0m
    det = ScriptedDetector(
        [
            [TrackedVehicle(1, VehicleClass.CAR, 0.9, car_box)],  # Frame 0: depth call #1 (14m)
            [TrackedVehicle(1, VehicleClass.CAR, 0.9, car_box)],  # Frame 1: cached (14m, stride=2)
            [TrackedVehicle(1, VehicleClass.CAR, 0.9, car_box)],  # Frame 2: depth call #2 (NaN -> Pinhole 30m)
            [],                                                   # Frame 3: empty -> skips depth & resets stride phase
            [TrackedVehicle(1, VehicleClass.CAR, 0.9, car_box)],  # Frame 4: fresh depth call #3 (19m)
            [TrackedVehicle(1, VehicleClass.CAR, 0.9, car_box)],  # Frame 5: MUST reuse Frame 4 cache (stride=2, no back-to-back!)
        ]
    )
    cfg = PipelineConfig(
        device="cpu",
        distance_method=DistanceMethod.DEPTH_ANYTHING,
        depth_stride=2,
        smoother_mode=SmootherMode.EMA,
        ema_alpha=1.0,
        camera=CameraConfig(focal_length_px=1000.0),
    )
    pipeline = HighwayPipeline(config=cfg, detector=det, depth_estimator=depth_est)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    r0 = pipeline.process_frame(frame, frame_index=0, timestamp_sec=0.0)
    r1 = pipeline.process_frame(frame, frame_index=1, timestamp_sec=0.1)
    r2 = pipeline.process_frame(frame, frame_index=2, timestamp_sec=0.2)
    r3 = pipeline.process_frame(frame, frame_index=3, timestamp_sec=0.3)
    r4 = pipeline.process_frame(frame, frame_index=4, timestamp_sec=0.4)
    r5 = pipeline.process_frame(frame, frame_index=5, timestamp_sec=0.5)

    assert depth_backend.calls == 3
    assert r0.lead_kinematics is not None and r0.lead_kinematics.raw_distance_m == pytest.approx(14.0)
    assert r1.lead_kinematics is not None and r1.lead_kinematics.raw_distance_m == pytest.approx(14.0)
    assert r2.lead_kinematics is not None and r2.lead_kinematics.raw_distance_m == pytest.approx(30.0)
    assert r3.lead_kinematics is None
    assert r4.lead_kinematics is not None and r4.lead_kinematics.raw_distance_m == pytest.approx(19.0)
    assert r5.lead_kinematics is not None and r5.lead_kinematics.raw_distance_m == pytest.approx(19.0)

    # Verify HighwayPipeline auto-instantiates DepthAnythingV2Backend when depth_estimator is omitted
    auto_backend = ScriptedDepthBackend([dmap_a])
    with patch("src.core.pipeline.DepthAnythingV2Backend", autospec=True, return_value=auto_backend) as mock_auto_depth:
        auto_pipe = HighwayPipeline(
            config=PipelineConfig(
                device="cpu",
                distance_method=DistanceMethod.DEPTH_ANYTHING,
                depth_core_crop_ratio=0.40,
            ),
            detector=det,
        )
    mock_auto_depth.assert_called_once_with(model_id=DEFAULT_DEPTH_MODEL_ID, device="cpu")
    assert auto_pipe._depth_estimator is not None and auto_pipe._depth_estimator.core_crop_ratio == pytest.approx(0.40)

    # process_video resets depth cache across consecutive runs and cleans up in finally
    vid = _create_sample_video(tmp_path / "clip.mp4", num_frames=2)
    vid_backend = ScriptedDepthBackend([dmap_a, dmap_b])
    vid_det = ScriptedDetector([[TrackedVehicle(1, VehicleClass.CAR, 0.9, car_box)]] * 2)
    vid_pipe = HighwayPipeline(
        config=cfg,
        detector=vid_det,
        depth_estimator=DepthAnythingDistanceEstimator(vid_backend),
    )
    vid_pipe.process_video(vid)
    assert vid_backend.calls == 1  # 2 frames with stride=2 -> 1 call
    assert vid_pipe._cached_depth_map is None  # Cleared in finally
    vid_pipe.process_video(vid)
    assert vid_backend.calls == 2  # Fresh cache on second run (not reused from first video)

    # Default PINHOLE mode NEVER instantiates DepthAnythingV2Backend even without transformers
    with patch.dict(sys.modules, {"transformers": None}):
        pinhole_pipe = HighwayPipeline(config=PipelineConfig(device="cpu"), detector=det)
        assert pinhole_pipe._depth_estimator is None

    # Uncalibrated relative model & bad depth_estimator fail fast BEFORE loading YoloBotSortDetector!
    with patch("src.core.pipeline.YoloBotSortDetector", autospec=True) as mock_yolo_never:
        with pytest.raises(ConfigValidationError, match="inverse disparity"):
            HighwayPipeline(
                config=PipelineConfig(
                    device="cpu",
                    distance_method=DistanceMethod.DEPTH_ANYTHING,
                    depth_model_id=RELATIVE_DEPTH_MODELS[0],
                ),
                detector=None,
            )
        with pytest.raises(ConfigValidationError):
            HighwayPipeline(config=PipelineConfig(device="cpu"), detector=None, depth_estimator="bad")  # type: ignore[arg-type]
    mock_yolo_never.assert_not_called()
    with pytest.raises(ConfigValidationError):
        PipelineConfig(depth_model_id="https://evil.com/depth")
    with pytest.raises(ConfigValidationError):
        PipelineConfig(depth_stride=0)
    with pytest.raises(ConfigValidationError):
        PipelineConfig(depth_core_crop_ratio=0.0)


# ---------------------------------------------------------------------------
# AC-3 & AC-4: Single-Pass 3-Way KITTI Evaluation (Oracle & Detector), Export & CLI
# ---------------------------------------------------------------------------


def test_ac3_three_way_kitti_oracle_detector_pinhole_win_error_and_cli(tmp_path: Path) -> None:
    dataset = tmp_path / "kitti_3way"
    car_dim = DEFAULT_VEHICLE_DIMENSIONS[VehicleClass.CAR]
    _write_kitti_sample(
        dataset,
        "000001",
        [_kitti_line("Car", 500, 180, 500 + car_dim.width_m * 720.0 / 12.0, 180 + car_dim.height_m * 720.0 / 14.0, 20.0)],
    )
    _write_kitti_sample(
        dataset,
        "=CMD_02",
        [_kitti_line("Car", 600, 180, 600 + car_dim.width_m * 720.0 / 10.0, 180 + car_dim.height_m * 720.0 / 21.0, 15.0)],
    )

    dmap1 = np.full((375, 1242), 20.0, dtype=np.float32)
    dmap2 = np.full((375, 1242), 15.0, dtype=np.float32)
    depth_backend = ScriptedDepthBackend([dmap1, dmap2])
    depth_est = DepthAnythingDistanceEstimator(backend=depth_backend)

    # 1) Oracle mode: Depth wins; omitting model_id inherits Base model_id from backend -> method_name="depth_anything_v2_base"
    base_model_id = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"
    depth_backend = ScriptedDepthBackend([dmap1, dmap2], model_id=base_model_id)
    depth_est = DepthAnythingDistanceEstimator(backend=depth_backend)
    rep = compare_pinhole_and_depth(
        dataset,
        depth_estimator=depth_est,
        target_mae_m=3.5,
    )
    assert isinstance(rep, KittiThreeWayReport)
    assert isinstance(rep.depth_report, KittiDepthEvalReport)
    assert rep.depth_report.model_id == base_model_id
    assert rep.depth_report.method_name == "depth_anything_v2_base"
    assert depth_backend.calls == 2
    assert rep.depth_report.matched_objects == 2
    assert rep.depth_report.mae_m == pytest.approx(0.0, abs=1e-4)
    assert rep.recommended_method == "depth_anything_v2"
    assert rep.meets_target is True

    md_text = format_kitti_three_way_markdown(rep)
    assert "DEPTH_ANYTHING_V2" in md_text and "HEIGHT" in md_text and "WIDTH" in md_text

    exported = export_kitti_three_way_report(rep, tmp_path / "out_3way")
    assert set(exported.keys()) == {"markdown", "json", "csv"}
    parsed_json = json.loads(exported["json"].read_text(encoding="utf-8"))
    assert parsed_json["recommended_method"] == "depth_anything_v2"
    assert parsed_json["depth"]["method_name"] == "depth_anything_v2_base"
    csv_rows = list(csv.DictReader(io.StringIO(exported["csv"].read_text(encoding="utf-8"))))
    assert len(csv_rows) == 6 and any(r["sample_id"] == "'=CMD_02" for r in csv_rows)

    # 2) Detector mode + Pinhole winning over noisy/NaN depth (sample 2 depth is NaN -> skipped for depth)
    # Match GT widths so IoU >= 0.70 while predicted heights give exact 0m Pinhole HEIGHT error
    det_kitti = ScriptedDetector(
        [
            [TrackedVehicle(1, VehicleClass.CAR, 0.9, BoundingBox(500, 180, 500 + car_dim.width_m * 720.0 / 12.0, 180 + car_dim.height_m * 720.0 / 20.0))],
            [TrackedVehicle(2, VehicleClass.CAR, 0.9, BoundingBox(600, 180, 600 + car_dim.width_m * 720.0 / 10.0, 180 + car_dim.height_m * 720.0 / 15.0))],
        ],
        rewind_on_reset=False,
    )
    noisy_depth = ScriptedDepthBackend(
        [
            np.full((375, 1242), 35.0, dtype=np.float32),  # 15m error
            np.full((375, 1242), np.nan, dtype=np.float32),  # None crop -> only 1 depth match
        ]
    )
    rep_det = compare_pinhole_and_depth(
        dataset,
        depth_estimator=DepthAnythingDistanceEstimator(noisy_depth),
        detector=det_kitti,
    )
    assert rep_det.depth_report.detector_mode == "detector"
    assert rep_det.height_report.matched_objects == 2
    assert rep_det.depth_report.matched_objects == 1
    assert rep_det.depth_report.mae_m == pytest.approx(15.0)
    assert rep_det.depth_report.bias_m == pytest.approx(15.0)
    assert rep_det.depth_report.avg_depth_ms >= 0.0
    assert rep_det.recommended_method == "pinhole_height"
    assert "Per-Class Breakdown (PINHOLE_HEIGHT)" in format_kitti_three_way_markdown(rep_det)
    assert det_kitti.reset_calls == 2

    # 2b) Analytical mixed +/- depth signed errors, meets_target=False, pinhole_width winner & atomic export rollback
    # Sample 1 (gt=20m): depth=24m (+4m); Sample 2 (gt=15m): depth=9m (-6m)
    # => MAE=5.0, RMSE=sqrt((16+36)/2)=sqrt(26), Median AE=5.0, Bias=-1.0
    signed_depth = ScriptedDepthBackend(
        [
            np.full((375, 1242), 24.0, dtype=np.float32),
            np.full((375, 1242), 9.0, dtype=np.float32),
        ]
    )
    rep_signed = compare_pinhole_and_depth(
        dataset,
        depth_estimator=DepthAnythingDistanceEstimator(signed_depth),
        target_mae_m=3.5,
    )
    assert rep_signed.depth_report.mae_m == pytest.approx(5.0)
    assert rep_signed.depth_report.rmse_m == pytest.approx(math.sqrt(26.0))
    assert rep_signed.depth_report.median_ae_m == pytest.approx(5.0)
    assert rep_signed.depth_report.bias_m == pytest.approx(-1.0)
    assert len(rep_signed.depth_report.per_class) == 1
    assert rep_signed.depth_report.per_class[0].bias_m == pytest.approx(-1.0)
    assert rep_signed.meets_target is False  # Best MAE (5.0m) > 3.5m

    # Verify pinhole_width winning & Per-Class Breakdown (PINHOLE_WIDTH) + atomic rollback on os.replace error
    ds_width_wins = tmp_path / "kitti_width_wins"
    _write_kitti_sample(
        ds_width_wins,
        "000001",
        [_kitti_line("Car", 500, 180, 500 + car_dim.width_m * 720.0 / 20.0, 180 + car_dim.height_m * 720.0 / 12.0, 20.0)],
    )
    rep_w = compare_pinhole_and_depth(
        ds_width_wins,
        depth_estimator=DepthAnythingDistanceEstimator(ScriptedDepthBackend([np.full((375, 1242), 30.0, dtype=np.float32)])),
    )
    assert rep_w.recommended_method == "pinhole_width"
    assert "Per-Class Breakdown (PINHOLE_WIDTH)" in format_kitti_three_way_markdown(rep_w)
    rb_dir = tmp_path / "rb_3way"
    with patch("src.eval.report.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(EvaluationError):
            export_kitti_three_way_report(rep_w, rb_dir)
    assert list(rb_dir.glob("*.tmp")) == []

    # 3) Backend failure wrapped cleanly in EvaluationError
    class _BrokenDepthBackend:
        @property
        def device(self) -> str:
            return "cpu"

        def predict_depth_map(self, frame_bgr: np.ndarray) -> np.ndarray:
            raise RuntimeError("GPU OOM")

    with pytest.raises(EvaluationError, match="Depth prediction failed"):
        compare_pinhole_and_depth(dataset, depth_estimator=DepthAnythingDistanceEstimator(_BrokenDepthBackend()))

    # 4) Zero-match 3-way KITTI report returns clean None metrics
    empty_ds = tmp_path / "kitti_empty_3way"
    _write_kitti_sample(empty_ds, "000001", [_kitti_line("Pedestrian", 100, 100, 130, 200, 15.0)])
    rep_empty = compare_pinhole_and_depth(
        empty_ds,
        depth_estimator=DepthAnythingDistanceEstimator(ScriptedDepthBackend([dmap1])),
    )
    assert rep_empty.depth_report.mae_m is None and rep_empty.recommended_method is None and rep_empty.meets_target is False

    # 5) CLI `--with-depth` verified with autospec=True on DepthAnythingV2Backend
    cli_out = tmp_path / "cli_3way_out"
    cli_backend = ScriptedDepthBackend([dmap1, dmap2])
    with patch("src.eval.cli.DepthAnythingV2Backend", autospec=True, return_value=cli_backend) as mock_depth_cls:
        rc = eval_cli_main(
            [
                "kitti",
                "--dataset-dir",
                str(dataset),
                "--mode",
                "oracle",
                "--with-depth",
                "--device",
                "cpu",
                "--output-dir",
                str(cli_out),
            ]
        )
    assert rc == 0
    mock_depth_cls.assert_called_once_with(model_id=DEFAULT_DEPTH_MODEL_ID, device="cpu")
    assert (cli_out / "kitti_3way_report.md").is_file()

    # 6) CLI fail-fast rejects unapproved model, uncalibrated relative model, bad crop ratio & missing image_2/ BEFORE loading backend
    no_img_ds = tmp_path / "kitti_no_img"
    _write_kitti_sample(no_img_ds, "000001", [_kitti_line("Car", 500, 180, 600, 234, 20.0)], with_image=False)
    with patch("src.eval.cli.DepthAnythingV2Backend", autospec=True) as mock_unused:
        assert eval_cli_main(
            ["kitti", "--dataset-dir", str(dataset), "--with-depth", "--depth-model", "https://evil/x"]
        ) == 1
        assert eval_cli_main(
            ["kitti", "--dataset-dir", str(dataset), "--with-depth", "--depth-model", RELATIVE_DEPTH_MODELS[0]]
        ) == 1
        assert eval_cli_main(
            ["kitti", "--dataset-dir", str(dataset), "--with-depth", "--depth-crop-ratio", "0"]
        ) == 1
        assert eval_cli_main(
            ["kitti", "--dataset-dir", str(no_img_ds), "--mode", "oracle", "--with-depth"]
        ) == 1
    mock_unused.assert_not_called()


# ---------------------------------------------------------------------------
# AC-5: Packaging, Docs, Architecture Boundaries & Zero typing.Any / Assert
# ---------------------------------------------------------------------------


def test_ac5_packaging_readme_and_all_modified_modules_discipline() -> None:
    pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "transformers" in pyproject_text and "depth" in pyproject_text

    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "--with-depth" in readme_text and "Depth Anything V2" in readme_text

    core_checked = [
        PROJECT_ROOT / "src" / "core" / "__init__.py",
        PROJECT_ROOT / "src" / "core" / "depth.py",
        PROJECT_ROOT / "src" / "core" / "models.py",
        PROJECT_ROOT / "src" / "core" / "config.py",
        PROJECT_ROOT / "src" / "core" / "pipeline.py",
    ]
    eval_checked = [
        PROJECT_ROOT / "src" / "eval" / "__init__.py",
        PROJECT_ROOT / "src" / "eval" / "kitti.py",
        PROJECT_ROOT / "src" / "eval" / "report.py",
        PROJECT_ROOT / "src" / "eval" / "cli.py",
    ]

    for path in core_checked + eval_checked:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        typing_aliases: set[str] = set()
        for node in ast.walk(tree):
            if path in core_checked:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith(("sqlite3", "streamlit")), f"Forbidden import in {path}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith(("sqlite3", "streamlit")), f"Forbidden import in {path}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "typing":
                        typing_aliases.add(alias.asname or "typing")
            elif isinstance(node, ast.ImportFrom) and node.module == "typing":
                for alias in node.names:
                    assert alias.name != "Any", f"typing.Any imported in {path}"
            elif (
                isinstance(node, ast.Attribute)
                and node.attr == "Any"
                and isinstance(node.value, ast.Name)
                and node.value.id in (typing_aliases | {"typing"})
            ):
                raise AssertionError(f"typing.Any referenced via {node.value.id}.Any in {path}")
            assert not isinstance(node, ast.Assert), f"Production assert found in {path}"
