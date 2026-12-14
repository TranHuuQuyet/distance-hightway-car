"""Offline CPU unit tests for SPEC-006 (CLI/Dashboard Depth Anything V2, MP4 export, repo polish)."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
from pathlib import Path
import sys
import types
from typing import Optional
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from src.app.controller import (
    DEFAULT_VIDEOS_DIR,
    DashboardSessionRunner,
    DashboardSettings,
    SessionRunResult,
    build_export_video_path,
    build_pipeline_config,
    resolve_safe_export_video,
)
from src.core.cli import build_arg_parser, main as cli_main
from src.core.config import (
    ALLOWED_DEPTH_MODELS,
    DEFAULT_DEPTH_MODEL_ID,
    METRIC_DEPTH_MODELS,
    RELATIVE_DEPTH_MODELS,
    ConfigValidationError,
    PipelineConfig,
)
from src.core.depth import DepthAnythingDistanceEstimator
from src.core.models import (
    BoundingBox,
    DistanceMethod,
    PinholeMode,
    SmootherMode,
    TrackedVehicle,
    VehicleClass,
    VideoRunSummary,
)
from src.core.video_io import VideoIOError, VideoReader
from src.storage.event_store import AlertEventStore, StorageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _ScriptedDetector:
    """Deterministic DetectorProtocol mock for offline CPU testing."""

    def __init__(self, frames: list[list[TrackedVehicle]], device: str = "cpu") -> None:
        self._frames = frames
        self._device = device
        self._idx = 0
        self.reset_calls = 0

    @property
    def device(self) -> str:
        return self._device

    def reset(self) -> None:
        self.reset_calls += 1
        self._idx = 0

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[TrackedVehicle]:
        out = self._frames[self._idx] if self._idx < len(self._frames) else []
        self._idx += 1
        return list(out)


class _ConstantDepthBackend:
    """Deterministic DepthBackendProtocol mock returning a constant metric depth map."""

    def __init__(self, depth_m: float = 15.0, device: str = "cpu") -> None:
        self._depth_m = depth_m
        self._device = device
        self.calls = 0

    @property
    def device(self) -> str:
        return self._device

    def predict_depth_map(self, frame_bgr: np.ndarray) -> np.ndarray:
        self.calls += 1
        h, w = frame_bgr.shape[:2]
        return np.full((h, w), self._depth_m, dtype=np.float32)


def _create_synthetic_video(
    path: Path,
    num_frames: int = 6,
    width: int = 320,
    height: int = 180,
    fps: float = 10.0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened()
    for i in range(num_frames):
        writer.write(np.full((height, width, 3), (i * 30) % 255, dtype=np.uint8))
    writer.release()
    return path


class _FakeUploadedFile:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.read_count = 0

    def getvalue(self) -> bytes:
        self.read_count += 1
        return self._data


class _FakeContextBlockV6:
    def __init__(self, st_mod: "_FakeStreamlitV6") -> None:
        self._st = st_mod

    def __enter__(self) -> "_FakeContextBlockV6":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        return None

    def empty(self) -> "_FakePlaceholderV6":
        return _FakePlaceholderV6(self._st)

    def metric(self, label: str, value: object) -> None:
        self._st.metrics.append((label, value))

    def selectbox(
        self,
        label: str,
        options: list[object],
        index: int = 0,
        format_func: Optional[object] = None,
    ) -> object:
        self._st.selectboxes[label] = list(options)
        if label in self._st.selectbox_overrides:
            return self._st.selectbox_overrides[label]
        return options[index]

    def download_button(
        self,
        *,
        label: str,
        data: object,
        file_name: str,
        mime: str,
    ) -> None:
        self._st.downloads.append((label, data, file_name, mime))


class _FakePlaceholderV6:
    def __init__(self, st_mod: "_FakeStreamlitV6") -> None:
        self._st = st_mod

    def image(
        self,
        image: object,
        caption: Optional[str] = None,
        channels: str = "RGB",
        use_container_width: bool = False,
    ) -> None:
        self._st.images.append((image, caption, channels, use_container_width))

    def metric(self, label: str, value: object) -> None:
        self._st.metrics.append((label, value))

    def line_chart(self, data: object, x: Optional[str] = None, y: Optional[object] = None) -> None:
        self._st.line_charts.append((data, x, y))

    def bar_chart(self, data: object, x: Optional[str] = None, y: Optional[object] = None) -> None:
        self._st.bar_charts.append((data, x, y))


class _FakeSidebarV6:
    def __init__(self, st_mod: "_FakeStreamlitV6") -> None:
        self._st = st_mod

    def header(self, text: str) -> None:
        return None

    def subheader(self, text: str) -> None:
        return None

    def info(self, text: str) -> None:
        self._st.infos.append(text)

    def radio(self, label: str, options: tuple[str, ...], horizontal: bool = False) -> str:
        return str(self._st.sidebar_overrides.get(label, options[0]))

    def file_uploader(self, label: str, type: list[str]) -> object:
        return self._st.sidebar_overrides.get(label, None)

    def selectbox(
        self,
        label: str,
        options: list[object],
        index: int = 0,
        format_func: Optional[object] = None,
    ) -> object:
        self._st.selectboxes[label] = list(options)
        return self._st.sidebar_overrides.get(label, options[index])

    def slider(
        self,
        label: str,
        min_value: float,
        max_value: float,
        value: float,
        step: float,
        disabled: bool = False,
    ) -> float:
        self._st.slider_disabled[label] = disabled
        return self._st.sidebar_overrides.get(label, value)  # type: ignore[return-value]

    def checkbox(self, label: str, value: bool = False) -> bool:
        self._st.checkboxes[label] = bool(self._st.sidebar_overrides.get(label, value))
        return self._st.checkboxes[label]

    def number_input(
        self,
        label: str,
        min_value: float,
        max_value: float,
        value: float,
        step: float,
    ) -> float:
        return self._st.sidebar_overrides.get(label, value)  # type: ignore[return-value]


class _FakeStreamlitV6(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("streamlit")
        self.sidebar = _FakeSidebarV6(self)
        self.session_state: dict[str, object] = {}
        self.button_clicked: bool = False
        self.selectbox_overrides: dict[str, object] = {}
        self.sidebar_overrides: dict[str, object] = {}
        self.selectboxes: dict[str, list[object]] = {}
        self.checkboxes: dict[str, bool] = {}
        self.slider_disabled: dict[str, bool] = {}
        self.metrics: list[tuple[str, object]] = []
        self.images: list[tuple[object, Optional[str], str, bool]] = []
        self.line_charts: list[tuple[object, Optional[str], Optional[object]]] = []
        self.bar_charts: list[tuple[object, Optional[str], Optional[object]]] = []
        self.dataframes: list[object] = []
        self.downloads: list[tuple[str, object, str, str]] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.successes: list[str] = []

    def set_page_config(self, page_title: str = "", layout: str = "wide") -> None:
        return None

    def title(self, text: str) -> None:
        return None

    def subheader(self, text: str) -> None:
        return None

    def tabs(self, labels: list[str]) -> list[_FakeContextBlockV6]:
        return [_FakeContextBlockV6(self) for _ in labels]

    def columns(self, spec: object) -> list[_FakeContextBlockV6]:
        count = spec if isinstance(spec, int) else len(spec)  # type: ignore[arg-type]
        return [_FakeContextBlockV6(self) for _ in range(count)]

    def button(self, label: str, type: str = "secondary") -> bool:
        return self.button_clicked

    def download_button(
        self,
        *,
        label: str,
        data: object,
        file_name: str,
        mime: str,
    ) -> None:
        self.downloads.append((label, data, file_name, mime))

    def empty(self) -> _FakePlaceholderV6:
        return _FakePlaceholderV6(self)

    def info(self, text: str) -> None:
        self.infos.append(text)

    def warning(self, text: str) -> None:
        self.warnings.append(text)

    def error(self, text: str) -> None:
        self.errors.append(text)

    def success(self, text: str) -> None:
        self.successes.append(text)

    def dataframe(self, data: object, use_container_width: bool = False) -> None:
        self.dataframes.append(data)

    def image(
        self,
        image: object,
        caption: Optional[str] = None,
        channels: str = "RGB",
        use_container_width: bool = False,
    ) -> None:
        self.images.append((image, caption, channels, use_container_width))


def _load_dashboard_with_fake_st(fake_st: _FakeStreamlitV6) -> types.ModuleType:
    dashboard_path = PROJECT_ROOT / "src" / "app" / "dashboard.py"
    spec = importlib.util.spec_from_file_location("_test_dashboard_week6", dashboard_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"streamlit": fake_st}):
        spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# AC-1 & AC-4: METRIC_DEPTH_MODELS & Standalone CLI Depth / Pinhole / Smoother Parity
# ---------------------------------------------------------------------------


def test_ac1_metric_depth_models_and_cli_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import src.core as core_pkg

    assert hasattr(core_pkg, "METRIC_DEPTH_MODELS")
    assert DEFAULT_DEPTH_MODEL_ID in METRIC_DEPTH_MODELS
    assert all(m in ALLOWED_DEPTH_MODELS for m in METRIC_DEPTH_MODELS)
    assert all(m not in RELATIVE_DEPTH_MODELS for m in METRIC_DEPTH_MODELS)

    parser = build_arg_parser()
    defaults = parser.parse_args(["--input", "clip.mp4"])
    assert defaults.pinhole_mode == "height"
    assert defaults.smoother == "kalman"
    assert defaults.distance_method == "pinhole"
    assert defaults.depth_model == DEFAULT_DEPTH_MODEL_ID
    assert defaults.depth_crop_ratio == pytest.approx(0.50)
    assert defaults.depth_stride == 1

    sample_vid = _create_synthetic_video(tmp_path / "cli_v6.mp4", num_frames=3)
    out_vid = tmp_path / "cli_v6_out.mp4"

    # Fail-fast edge cases: relative depth model, untrusted model, bad stride/crop
    with patch("src.core.cli.HighwayPipeline") as mock_pipeline_cls:
        assert (
            cli_main(
                [
                    "--input",
                    str(sample_vid),
                    "--distance-method",
                    "depth_anything",
                    "--depth-model",
                    "depth-anything/Depth-Anything-V2-Small-hf",
                    "--no-display",
                ]
            )
            == 1
        )
        assert (
            cli_main(
                [
                    "--input",
                    str(sample_vid),
                    "--distance-method",
                    "depth_anything",
                    "--depth-model",
                    "../evil-model",
                    "--no-display",
                ]
            )
            == 1
        )
        assert (
            cli_main(
                [
                    "--input",
                    str(sample_vid),
                    "--distance-method",
                    "depth_anything",
                    "--depth-stride",
                    "0",
                    "--no-display",
                ]
            )
            == 1
        )
        assert (
            cli_main(
                [
                    "--input",
                    str(sample_vid),
                    "--distance-method",
                    "depth_anything",
                    "--depth-crop-ratio",
                    "0.0",
                    "--no-display",
                ]
            )
            == 1
        )
        assert (
            cli_main(
                [
                    "--input",
                    str(sample_vid),
                    "--distance-method",
                    "depth_anything",
                    "--depth-crop-ratio",
                    "1.5",
                    "--no-display",
                ]
            )
            == 1
        )
        mock_pipeline_cls.assert_not_called()

    # Missing transformers surfaces clean ImportError -> rc=1
    with patch(
        "src.core.cli.HighwayPipeline",
        side_effect=ImportError("Missing optional depth dependencies. Install via pip install -e '.[depth]'"),
    ):
        rc_missing = cli_main(
            [
                "--input",
                str(sample_vid),
                "--distance-method",
                "depth_anything",
                "--no-display",
            ]
        )
    assert rc_missing == 1
    assert "Missing optional depth dependencies" in capsys.readouterr().err

    # Valid Depth Anything V2 + Pinhole width + EMA smoother CLI invocation
    fake_summary = VideoRunSummary(
        input_path=str(sample_vid),
        output_path=str(out_vid),
        device_used="cpu",
        total_frames=3,
        avg_fps=20.0,
        avg_inference_ms=45.0,
        unique_track_ids=1,
        frames_with_lead_vehicle=3,
    )
    mock_inst = MagicMock()
    mock_inst.process_video.return_value = fake_summary
    with patch("src.core.cli.HighwayPipeline", return_value=mock_inst) as mock_pipeline_cls:
        rc_ok = cli_main(
            [
                "--input",
                str(sample_vid),
                "--output",
                str(out_vid),
                "--device",
                "cpu",
                "--pinhole-mode",
                "width",
                "--smoother",
                "ema",
                "--distance-method",
                "depth_anything",
                "--depth-model",
                "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
                "--depth-crop-ratio",
                "0.60",
                "--depth-stride",
                "3",
                "--no-display",
            ]
        )
    assert rc_ok == 0
    passed_cfg = mock_pipeline_cls.call_args.kwargs["config"]
    assert isinstance(passed_cfg, PipelineConfig)
    assert passed_cfg.camera.pinhole_mode == PinholeMode.WIDTH
    assert passed_cfg.smoother_mode == SmootherMode.EMA
    assert passed_cfg.distance_method == DistanceMethod.DEPTH_ANYTHING
    assert passed_cfg.depth_model_id == "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"
    assert passed_cfg.depth_core_crop_ratio == pytest.approx(0.60)
    assert passed_cfg.depth_stride == 3


# ---------------------------------------------------------------------------
# AC-2 & AC-4: Controller Depth Config, Export Helpers, Depth Injection & MP4 Export
# ---------------------------------------------------------------------------


def test_ac2_controller_depth_settings_and_export_helpers(tmp_path: Path) -> None:
    import src.app as app_pkg

    assert hasattr(app_pkg, "DEFAULT_VIDEOS_DIR")
    assert hasattr(app_pkg, "build_export_video_path")
    assert hasattr(app_pkg, "resolve_safe_export_video")
    assert DEFAULT_VIDEOS_DIR.name == "videos"

    # Backward-compatible defaults
    default_settings = DashboardSettings()
    assert default_settings.distance_method == DistanceMethod.PINHOLE
    assert default_settings.depth_model_id == DEFAULT_DEPTH_MODEL_ID
    assert default_settings.depth_core_crop_ratio == pytest.approx(0.50)
    assert default_settings.depth_stride == 1
    assert default_settings.export_annotated_video is False

    # Valid Depth Anything V2 settings map cleanly to PipelineConfig
    depth_settings = DashboardSettings(
        device="cpu",
        distance_method=DistanceMethod.DEPTH_ANYTHING,
        depth_model_id="depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
        depth_core_crop_ratio=0.45,
        depth_stride=2,
        export_annotated_video=True,
    )
    cfg = build_pipeline_config(depth_settings)
    assert cfg.distance_method == DistanceMethod.DEPTH_ANYTHING
    assert cfg.depth_model_id == "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"
    assert cfg.depth_core_crop_ratio == pytest.approx(0.45)
    assert cfg.depth_stride == 2

    # Uncalibrated relative depth checkpoint rejected for live Dashboard
    with pytest.raises(ConfigValidationError):
        build_pipeline_config(
            DashboardSettings(
                distance_method=DistanceMethod.DEPTH_ANYTHING,
                depth_model_id="depth-anything/Depth-Anything-V2-Small-hf",
            )
        )

    # Invalid depth stride / crop ratio rejected
    for bad_stride in (0, -2, True):
        with pytest.raises(ConfigValidationError):
            build_pipeline_config(DashboardSettings(depth_stride=bad_stride))  # type: ignore[arg-type]
    for bad_ratio in (0.0, -0.1, 1.2, float("nan")):
        with pytest.raises(ConfigValidationError):
            build_pipeline_config(DashboardSettings(depth_core_crop_ratio=bad_ratio))

    # Non-bool export_annotated_video rejected
    with pytest.raises(ConfigValidationError):
        build_pipeline_config(DashboardSettings(export_annotated_video="yes"))  # type: ignore[arg-type]

    # Safe export video path builder & validator
    videos_dir = tmp_path / "videos"
    safe_path = build_export_video_path("hw_20261214_abc123", videos_dir=videos_dir)
    assert safe_path.suffix == ".mp4"
    assert safe_path.parent == videos_dir.resolve()

    for bad_session in ("", "../escape", "sub/dir", "bad\x00id"):
        with pytest.raises(StorageError):
            build_export_video_path(bad_session, videos_dir=videos_dir)

    # build_export_video_path rejects videos_dir pointing to a file, pre-existing symlink, or dir at dest
    regular_file_root = tmp_path / "not_a_dir.mp4"
    regular_file_root.write_bytes(b"data")
    with pytest.raises(VideoIOError):
        build_export_video_path("hw_valid_01", videos_dir=regular_file_root)

    videos_dir.mkdir(parents=True, exist_ok=True)
    inner_txt = videos_dir / "notes.txt"
    inner_txt.write_text("secret", encoding="utf-8")
    symlink_dest = videos_dir / "hw_sym_annotated.mp4"
    symlink_dest.symlink_to(inner_txt)
    with pytest.raises(VideoIOError):
        build_export_video_path("hw_sym", videos_dir=videos_dir)

    dir_dest = videos_dir / "hw_dir_annotated.mp4"
    dir_dest.mkdir()
    with pytest.raises(VideoIOError):
        build_export_video_path("hw_dir", videos_dir=videos_dir)

    # resolve_safe_export_video edge cases
    valid_mp4 = _create_synthetic_video(videos_dir / "hw_ok_annotated.mp4", num_frames=2)
    empty_mp4 = videos_dir / "empty.mp4"
    empty_mp4.write_bytes(b"")
    wrong_ext = videos_dir / "not_video.txt"
    wrong_ext.write_bytes(b"hello")
    outside_mp4 = _create_synthetic_video(tmp_path / "outside.mp4", num_frames=2)
    symlink_escape = videos_dir / "escape.mp4"
    symlink_escape.symlink_to(outside_mp4)
    symlink_inner_mp4 = videos_dir / "inner_link.mp4"
    symlink_inner_mp4.symlink_to(valid_mp4)

    assert resolve_safe_export_video(valid_mp4, videos_dir) == valid_mp4.resolve()
    assert resolve_safe_export_video(None, videos_dir) is None
    assert resolve_safe_export_video("", videos_dir) is None
    assert resolve_safe_export_video("bad\x00.mp4", videos_dir) is None
    assert resolve_safe_export_video(videos_dir / "missing.mp4", videos_dir) is None
    assert resolve_safe_export_video(empty_mp4, videos_dir) is None
    assert resolve_safe_export_video(wrong_ext, videos_dir) is None
    assert resolve_safe_export_video(outside_mp4, videos_dir) is None
    assert resolve_safe_export_video(symlink_escape, videos_dir) is None
    assert resolve_safe_export_video(symlink_inner_mp4, videos_dir) is None
    assert resolve_safe_export_video(str(videos_dir / "sub" / ".." / "hw_ok_annotated.mp4"), videos_dir) is None
    assert resolve_safe_export_video(regular_file_root, regular_file_root) is None


def test_ac2_runner_depth_injection_and_mp4_export_lifecycle(tmp_path: Path) -> None:
    video_in = _create_synthetic_video(tmp_path / "dash_in.mp4", num_frames=6, width=320, height=180)
    cfg = PipelineConfig(
        device="cpu",
        target_width=320,
        target_height=180,
        distance_method=DistanceMethod.DEPTH_ANYTHING,
        depth_stride=2,
    )
    # Place bbox inside default trapezoid ROI for 320x180 frame
    lead_box_small = BoundingBox(x1=135.0, y1=115.0, x2=185.0, y2=155.0)
    frame_dets = [
        [TrackedVehicle(track_id=7, vehicle_class=VehicleClass.CAR, confidence=0.9, bbox=lead_box_small)]
        for _ in range(6)
    ]

    detector = _ScriptedDetector(frame_dets, device="cpu")
    depth_backend = _ConstantDepthBackend(depth_m=14.25, device="cpu")
    depth_est = DepthAnythingDistanceEstimator(backend=depth_backend, core_crop_ratio=0.50)

    with AlertEventStore(tmp_path / "alerts.db", tmp_path / "snaps") as store:
        # Fail-fast in DashboardSessionRunner.__init__ for uncalibrated relative depth without estimator
        rel_cfg = PipelineConfig(
            device="cpu",
            distance_method=DistanceMethod.DEPTH_ANYTHING,
            depth_model_id="depth-anything/Depth-Anything-V2-Small-hf",
        )
        with pytest.raises(ConfigValidationError):
            DashboardSessionRunner(config=rel_cfg, store=store, detector=detector)

        runner = DashboardSessionRunner(
            config=cfg,
            store=store,
            detector=detector,
            depth_estimator=depth_est,
        )

        # Upfront output_video_path validation edge cases (traversal, symlink, non-mp4, same file, dir, null)
        symlink_target_txt = tmp_path / "important.txt"
        symlink_target_txt.write_text("do not overwrite", encoding="utf-8")
        symlink_out_mp4 = tmp_path / "evil_link.mp4"
        symlink_out_mp4.symlink_to(symlink_target_txt)

        with pytest.raises(VideoIOError):
            runner.run_video(video_in, session_id="bad_same", output_video_path=video_in)
        with pytest.raises(VideoIOError):
            runner.run_video(video_in, session_id="bad_ext", output_video_path=tmp_path / "out.txt")
        with pytest.raises(VideoIOError):
            runner.run_video(video_in, session_id="bad_avi", output_video_path=tmp_path / "out.avi")
        with pytest.raises(VideoIOError):
            runner.run_video(video_in, session_id="bad_dir", output_video_path=tmp_path)
        with pytest.raises(VideoIOError):
            runner.run_video(video_in, session_id="bad_trav", output_video_path="../evil.mp4")
        with pytest.raises(VideoIOError):
            runner.iter_video(video_in, session_id="bad_trav2", output_video_path="sub/../evil.mp4")
        with pytest.raises(VideoIOError):
            runner.run_video(video_in, session_id="bad_sym", output_video_path=symlink_out_mp4)
        with pytest.raises(VideoIOError):
            runner.iter_video(video_in, session_id="bad_null", output_video_path="out\x00.mp4")

        # Zero-overhead default: VideoWriter is NOT instantiated when output_video_path is None
        with patch("src.app.controller.VideoWriter") as mock_writer_cls:
            res_no_export = runner.run_video(video_in, session_id="no_export_run", max_frames=2)
            assert res_no_export.output_video_path is None
            mock_writer_cls.assert_not_called()

        # Pipeline init failure (e.g. missing transformers) does NOT create an orphaned MP4 on disk
        orphan_init_mp4 = tmp_path / "videos" / "orphan_init.mp4"
        with patch(
            "src.app.controller.HighwayPipeline",
            side_effect=ImportError("Missing optional depth dependencies"),
        ):
            with pytest.raises(ImportError):
                runner.run_video(video_in, session_id="fail_init", output_video_path=orphan_init_mp4)
        assert not orphan_init_mp4.exists()

        # Mid-stream RuntimeError unlinks partial corrupt MP4 cleanly after closing VideoWriter
        orphan_mid_mp4 = tmp_path / "videos" / "orphan_mid.mp4"

        class _BoomDetector(_ScriptedDetector):
            def detect_and_track(self, frame_bgr: np.ndarray) -> list[TrackedVehicle]:
                if self._idx >= 1:
                    raise RuntimeError("Simulated mid-stream detector failure")
                return super().detect_and_track(frame_bgr)

        boom_runner = DashboardSessionRunner(
            config=cfg,
            store=store,
            detector=_BoomDetector(frame_dets, device="cpu"),
            depth_estimator=depth_est,
        )
        with pytest.raises(RuntimeError, match="Simulated mid-stream"):
            boom_runner.run_video(video_in, session_id="fail_mid", output_video_path=orphan_mid_mp4)
        assert not orphan_mid_mp4.exists()

        # Reset depth backend call count before measuring full stride=2 run
        depth_backend.calls = 0

        # Full run_video with MP4 export + Depth Anything V2 stride=2 (6 frames -> 3 depth calls)
        out_full = tmp_path / "videos" / "full_annotated.mp4"
        run_res = runner.run_video(
            video_in,
            session_id="run_depth_mp4",
            output_video_path=out_full,
        )
        assert isinstance(run_res, SessionRunResult)
        assert run_res.total_frames == 6
        assert run_res.output_video_path == str(out_full)
        assert depth_backend.calls == 3
        assert run_res.telemetry[0].smoothed_distance_m == pytest.approx(14.25, abs=0.5)
        assert out_full.is_file() and out_full.stat().st_size > 0
        with VideoReader(out_full) as verify_reader:
            exported_frames = list(verify_reader.frames())
        assert len(exported_frames) == 6
        assert exported_frames[0][2].shape == (180, 320, 3)

        # Partial iter_video closed early after 2 frames still finalizes a readable 2-frame MP4
        out_partial = tmp_path / "videos" / "partial_annotated.mp4"
        seen = 0
        with contextlib.closing(
            runner.iter_video(video_in, session_id="iter_partial", output_video_path=out_partial)
        ) as stream:
            for _item in stream:
                seen += 1
                if seen == 2:
                    break
        assert seen == 2
        assert out_partial.is_file() and out_partial.stat().st_size > 0
        with VideoReader(out_partial) as verify_partial:
            partial_frames = list(verify_partial.frames())
        assert len(partial_frames) == 2


# ---------------------------------------------------------------------------
# AC-3 & AC-4: Dashboard Sidebar Depth Controls & Annotated MP4 Download UI
# ---------------------------------------------------------------------------


def test_ac3_dashboard_depth_controls_and_video_download(tmp_path: Path) -> None:
    # 1) Default sidebar (pinhole) hides Depth controls
    fake_st_default = _FakeStreamlitV6()
    dash_default = _load_dashboard_with_fake_st(fake_st_default)
    settings_default, _sample, _upload = dash_default._render_sidebar()
    assert settings_default.distance_method == DistanceMethod.PINHOLE
    assert settings_default.export_annotated_video is False
    assert "Depth Model" not in fake_st_default.selectboxes

    # 2) Selecting depth_anything exposes METRIC_DEPTH_MODELS & stride/crop controls
    fake_st_depth = _FakeStreamlitV6()
    fake_st_depth.sidebar_overrides["Distance Method"] = DistanceMethod.DEPTH_ANYTHING.value
    fake_st_depth.sidebar_overrides["Depth Model"] = METRIC_DEPTH_MODELS[-1]
    fake_st_depth.sidebar_overrides["Depth Core Crop Ratio"] = 0.65
    fake_st_depth.sidebar_overrides["Depth Stride"] = 3
    fake_st_depth.sidebar_overrides["Export Annotated Video (.mp4)"] = True
    dash_depth = _load_dashboard_with_fake_st(fake_st_depth)
    settings_depth, _sample2, _upload2 = dash_depth._render_sidebar()
    assert fake_st_depth.selectboxes["Depth Model"] == list(METRIC_DEPTH_MODELS)
    assert settings_depth.distance_method == DistanceMethod.DEPTH_ANYTHING
    assert settings_depth.depth_model_id == METRIC_DEPTH_MODELS[-1]
    assert settings_depth.depth_core_crop_ratio == pytest.approx(0.65)
    assert settings_depth.depth_stride == 3
    assert settings_depth.export_annotated_video is True

    # 3) Live tab with export_annotated_video=True creates MP4 and exposes Download button + session persistence
    video_in = _create_synthetic_video(tmp_path / "ui_live.mp4", num_frames=4, width=320, height=180)
    raw_bytes = video_in.read_bytes()
    videos_dir = tmp_path / "exported_videos"

    fake_st_export = _FakeStreamlitV6()
    fake_st_export.button_clicked = True
    dash_export = _load_dashboard_with_fake_st(fake_st_export)
    scripted = _ScriptedDetector([[] for _ in range(4)], device="cpu")

    class _PatchedRunner(DashboardSessionRunner):
        def __init__(
            self,
            config: PipelineConfig,
            store: AlertEventStore,
            detector: object = None,
            depth_estimator: object = None,
        ) -> None:
            super().__init__(config=config, store=store, detector=scripted)

    with AlertEventStore(tmp_path / "ui.db", tmp_path / "ui_snaps") as store:
        with patch.object(dash_export, "DashboardSessionRunner", _PatchedRunner):
            dash_export._render_live_tab(
                DashboardSettings(device="cpu", export_annotated_video=True),
                None,
                _FakeUploadedFile("ui_live.mp4", raw_bytes),
                store,
                videos_dir=videos_dir,
            )

        assert len(fake_st_export.errors) == 0
        mp4_downloads = [d for d in fake_st_export.downloads if d[3] == "video/mp4"]
        assert len(mp4_downloads) == 1
        _lbl, mp4_bytes, mp4_fname, _mime = mp4_downloads[0]
        assert isinstance(mp4_bytes, bytes) and len(mp4_bytes) > 0
        assert mp4_fname.endswith(".mp4")

        # Subsequent idle rerun preserves download button via session_state without re-running analysis
        fake_st_export.button_clicked = False
        fake_st_export.downloads.clear()
        dash_export._render_live_tab(
            DashboardSettings(device="cpu", export_annotated_video=True),
            None,
            None,
            store,
            videos_dir=videos_dir,
        )
        assert len([d for d in fake_st_export.downloads if d[3] == "video/mp4"]) == 1

        # Subsequent non-export run clears stale last_exported_video_path so reruns do NOT resurrect old MP4
        fake_st_export.button_clicked = True
        fake_st_export.downloads.clear()
        with patch.object(dash_export, "DashboardSessionRunner", _PatchedRunner):
            dash_export._render_live_tab(
                DashboardSettings(device="cpu", export_annotated_video=False),
                video_in,
                None,
                store,
                videos_dir=videos_dir,
            )
        assert "last_exported_video_path" not in fake_st_export.session_state
        fake_st_export.button_clicked = False
        fake_st_export.downloads.clear()
        dash_export._render_live_tab(
            DashboardSettings(device="cpu", export_annotated_video=False),
            None,
            None,
            store,
            videos_dir=videos_dir,
        )
        assert len(fake_st_export.downloads) == 0

        # Tampered outside-root path in session_state is rejected safely
        outside_mp4 = _create_synthetic_video(tmp_path / "secret.mp4", num_frames=2)
        fake_st_export.session_state["last_exported_video_path"] = str(outside_mp4)
        fake_st_export.downloads.clear()
        dash_export._render_live_tab(
            DashboardSettings(device="cpu", export_annotated_video=True),
            None,
            None,
            store,
            videos_dir=videos_dir,
        )
        assert len(fake_st_export.downloads) == 0

        # Relative depth model rejected cleanly in live tab with st.error
        fake_st_rel = _FakeStreamlitV6()
        fake_st_rel.button_clicked = True
        dash_rel = _load_dashboard_with_fake_st(fake_st_rel)
        dash_rel._render_live_tab(
            DashboardSettings(
                device="cpu",
                distance_method=DistanceMethod.DEPTH_ANYTHING,
                depth_model_id="depth-anything/Depth-Anything-V2-Small-hf",
            ),
            video_in,
            None,
            store,
            videos_dir=videos_dir,
        )
        assert len(fake_st_rel.errors) == 1
        assert "relative depth" in fake_st_rel.errors[0].lower()

        # Missing transformers ImportError raised at real HighwayPipeline boundary with export=True leaves no orphan MP4
        err_videos_dir = tmp_path / "err_exported_videos"
        fake_st_err = _FakeStreamlitV6()
        fake_st_err.button_clicked = True
        dash_err = _load_dashboard_with_fake_st(fake_st_err)
        with patch(
            "src.app.controller.HighwayPipeline",
            side_effect=ImportError("Install optional depth extra: pip install -e '.[depth]'"),
        ):
            dash_err._render_live_tab(
                DashboardSettings(
                    device="cpu",
                    distance_method=DistanceMethod.DEPTH_ANYTHING,
                    export_annotated_video=True,
                ),
                video_in,
                None,
                store,
                videos_dir=err_videos_dir,
            )
        assert len(fake_st_err.errors) == 1
        assert "optional depth" in fake_st_err.errors[0].lower()
        assert not list(err_videos_dir.glob("*.mp4")) if err_videos_dir.exists() else True


# ---------------------------------------------------------------------------
# AC-5: Repo Delivery Polish & Constitution Hygiene
# ---------------------------------------------------------------------------


def test_ac5_repo_delivery_polish_and_constitution_hygiene() -> None:
    # Obsolete placeholder removed
    assert not (PROJECT_ROOT / "src" / ".gitkeep").exists()

    # MIT License present
    license_path = PROJECT_ROOT / "LICENSE"
    assert license_path.is_file()
    license_text = license_path.read_text(encoding="utf-8")
    assert "MIT License" in license_text

    # GitHub Actions CI workflow covers Python 3.10 & 3.11 CPU torch+torchvision + pytest + least-privilege permissions
    ci_path = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    ci_text = ci_path.read_text(encoding="utf-8")
    assert "3.10" in ci_text and "3.11" in ci_text
    assert "pytest" in ci_text
    assert "requirements.txt" in ci_text
    assert "torchvision" in ci_text
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in ci_text
    assert "contents: read" in ci_text

    # README.md & docs/SRS.md document new features, dataset prep & benchmark template
    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "--distance-method" in readme_text
    assert "--depth-stride" in readme_text
    assert "Export Annotated Video" in readme_text
    assert "data/kitti" in readme_text and "data/samples" in readme_text
    assert "MAE" in readme_text and "FPS" in readme_text

    srs_text = (PROJECT_ROOT / "docs" / "SRS.md").read_text(encoding="utf-8")
    assert "--distance-method" in srs_text
    assert "outputs/videos" in srs_text

    # Strict typing & architecture boundary audit across all src/ modules
    for py_file in (PROJECT_ROOT / "src").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        typing_aliases: set[str] = set()
        is_core = (PROJECT_ROOT / "src" / "core") in py_file.parents
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if is_core:
                        assert not alias.name.startswith(("streamlit", "sqlite3")), (
                            f"Forbidden UI/storage import in {py_file}"
                        )
                    if alias.name == "typing":
                        typing_aliases.add(alias.asname or alias.name)
            elif isinstance(node, ast.ImportFrom):
                if is_core and node.module:
                    assert not node.module.startswith(("streamlit", "sqlite3")), (
                        f"Forbidden UI/storage import in {py_file}"
                    )
                if node.module == "typing":
                    for alias in node.names:
                        assert alias.name != "Any", f"typing.Any imported in {py_file}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.value.id in typing_aliases and node.attr == "Any":
                    raise AssertionError(f"typing.Any used in {py_file}")
