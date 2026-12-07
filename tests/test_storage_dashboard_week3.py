from __future__ import annotations

import ast
import csv
import importlib.util
import io
import math
from pathlib import Path
import sqlite3
import sys
import types
from typing import Optional
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.app.controller import (
    ALLOWED_MODEL_NAMES,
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
from src.core.config import ConfigValidationError
from src.core.models import (
    AlertEvent,
    AlertLevel,
    BoundingBox,
    FrameAnalysisResult,
    PinholeMode,
    SmootherMode,
    TrackedVehicle,
    VehicleClass,
)
from src.core.video_io import VideoIOError
from src.storage.event_store import (
    AlertEventStore,
    SessionAlertStats,
    StorageError,
    StoredAlertRecord,
    sanitize_csv_text,
    sanitize_video_name,
    validate_session_id,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ScriptedDetector:
    """Offline deterministic detector for testing Week 3 controller + storage end-to-end."""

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


class _FakeContextBlock:
    def __init__(self, st_mod: "_FakeStreamlit") -> None:
        self._st = st_mod

    def __enter__(self) -> "_FakeContextBlock":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        return None

    def empty(self) -> "_FakePlaceholder":
        return _FakePlaceholder(self._st)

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
        data: str,
        file_name: str,
        mime: str,
    ) -> None:
        self._st.downloads.append((label, data, file_name, mime))


class _FakePlaceholder:
    def __init__(self, st_mod: "_FakeStreamlit") -> None:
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


class _FakeSidebar:
    def __init__(self, st_mod: "_FakeStreamlit") -> None:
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
        return self._st.sidebar_overrides.get(label, value)

    def checkbox(self, label: str, value: bool = False) -> bool:
        return bool(self._st.sidebar_overrides.get(label, value))

    def number_input(
        self,
        label: str,
        min_value: float,
        max_value: float,
        value: float,
        step: float,
    ) -> float:
        return self._st.sidebar_overrides.get(label, value)


class _FakeStreamlit(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("streamlit")
        self.sidebar = _FakeSidebar(self)
        self.button_clicked: bool = False
        self.selectbox_overrides: dict[str, object] = {}
        self.sidebar_overrides: dict[str, object] = {}
        self.selectboxes: dict[str, list[object]] = {}
        self.slider_disabled: dict[str, bool] = {}
        self.metrics: list[tuple[str, object]] = []
        self.images: list[tuple[object, Optional[str], str, bool]] = []
        self.line_charts: list[tuple[object, Optional[str], Optional[object]]] = []
        self.bar_charts: list[tuple[object, Optional[str], Optional[object]]] = []
        self.dataframes: list[object] = []
        self.downloads: list[tuple[str, str, str, str]] = []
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

    def tabs(self, labels: list[str]) -> list[_FakeContextBlock]:
        return [_FakeContextBlock(self) for _ in labels]

    def columns(self, spec: object) -> list[_FakeContextBlock]:
        count = spec if isinstance(spec, int) else len(spec)  # type: ignore[arg-type]
        return [_FakeContextBlock(self) for _ in range(count)]

    def button(self, label: str, type: str = "secondary") -> bool:
        return self.button_clicked

    def empty(self) -> _FakePlaceholder:
        return _FakePlaceholder(self)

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


class _FakeUploadedFile:
    def __init__(self, name: str, payload: bytes) -> None:
        self.name = name
        self._payload = payload
        self.read_count = 0

    def getvalue(self) -> bytes:
        self.read_count += 1
        return self._payload


def _load_dashboard_with_fake_st(fake_st: _FakeStreamlit) -> types.ModuleType:
    dashboard_file = PROJECT_ROOT / "src" / "app" / "dashboard.py"
    spec = importlib.util.spec_from_file_location("_test_dashboard_mod", dashboard_file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"streamlit": fake_st}):
        spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# AC-1 & AC-4: AlertEventStore (SQLite, Snapshots, Filtering, Stats, CSV, Security)
# ---------------------------------------------------------------------------


def test_ac1_empty_store_init_validation_and_closed_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "events.db"
    snap_dir = tmp_path / "snapshots"
    ev = AlertEvent(1, 0.1, 1, VehicleClass.CAR, AlertLevel.WARNING, 15.0, 2.0, 7.5)

    # Invalid init paths raise StorageError cleanly (not raw TypeError/ValueError)
    for bad_path in (None, "", "   ", "bad\x00path.db", 123):
        with pytest.raises(StorageError):
            AlertEventStore(db_path=bad_path, snapshots_dir=snap_dir)  # type: ignore[arg-type]
        with pytest.raises(StorageError):
            AlertEventStore(db_path=db_path, snapshots_dir=bad_path)  # type: ignore[arg-type]

    # Directory as db_path & file as snapshots_dir rejected
    dir_as_db = tmp_path / "a_dir"
    dir_as_db.mkdir()
    file_as_snaps = tmp_path / "a_file"
    file_as_snaps.write_text("x", encoding="utf-8")
    with pytest.raises(StorageError):
        AlertEventStore(db_path=dir_as_db, snapshots_dir=snap_dir)
    with pytest.raises(StorageError):
        AlertEventStore(db_path=db_path, snapshots_dir=file_as_snaps)

    # Corrupt non-SQLite database file fails cleanly without leaking connection
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"definitely-not-a-sqlite-file")
    with pytest.raises(StorageError):
        AlertEventStore(db_path=corrupt_db, snapshots_dir=snap_dir)

    with AlertEventStore(db_path=db_path, snapshots_dir=snap_dir) as store:
        assert store.db_path == db_path
        assert store.snapshots_dir == snap_dir
        assert store.list_events() == []
        assert store.list_sessions() == []
        assert store.get_session_stats() == SessionAlertStats(
            total_events=0,
            warning_events=0,
            danger_events=0,
            min_distance_m=None,
            min_ttc_sec=None,
        )
        csv_text = store.export_csv_string()
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert rows == []
        assert "session_id" in csv_text and "alert_level" in csv_text

        for bad_limit in (None, 0, -5, True, "10"):
            with pytest.raises(StorageError):
                store.list_events(limit=bad_limit)  # type: ignore[arg-type]

        # Reject AlertLevel.SAFE and invalid event objects
        safe_ev = AlertEvent(1, 0.1, 1, VehicleClass.CAR, AlertLevel.SAFE, 45.0, 0.0, None)
        with pytest.raises(StorageError):
            store.save_event("sess_ok", "clip.mp4", safe_ev)
        with pytest.raises(StorageError):
            store.save_event("sess_ok", "clip.mp4", "not-an-event")  # type: ignore[arg-type]

        # Reject invalid export_csv paths
        for bad_out in (None, "", "a\x00b.csv", dir_as_db):
            with pytest.raises(StorageError):
                store.export_csv(bad_out)  # type: ignore[arg-type]

    # ALL operations on closed store raise StorageError (including __enter__)
    with pytest.raises(StorageError):
        store.ensure_open()
    with pytest.raises(StorageError):
        with store:
            pass
    with pytest.raises(StorageError):
        store.save_event("sess_01", "clip.mp4", ev)
    with pytest.raises(StorageError):
        store.list_events()
    with pytest.raises(StorageError):
        store.get_session_stats()
    with pytest.raises(StorageError):
        store.list_sessions()
    with pytest.raises(StorageError):
        store.export_csv_string()
    with pytest.raises(StorageError):
        store.export_csv(tmp_path / "closed.csv")


def test_ac1_save_query_ordering_stats_collision_rollback_and_filtered_csv(tmp_path: Path) -> None:
    db_path = tmp_path / "alerts.db"
    snap_dir = tmp_path / "snaps"
    frame = np.full((180, 320, 3), 120, dtype=np.uint8)

    ev_warn = AlertEvent(10, 1.0, 5, VehicleClass.CAR, AlertLevel.WARNING, 18.5, 4.0, 4.625)
    ev_danger = AlertEvent(25, 2.5, 5, VehicleClass.CAR, AlertLevel.DANGER, 9.2, 6.5, 1.415)
    ev_other_sess = AlertEvent(4, 0.4, 9, VehicleClass.TRUCK, AlertLevel.WARNING, 21.0, -1.2, None)

    with AlertEventStore(db_path=db_path, snapshots_dir=snap_dir) as store:
        rec1 = store.save_event("sess_001", "highway_a.mp4", ev_warn, snapshot_bgr=frame)
        # Same frame_index & track_id triggers snapshot collision suffix (_1.jpg)
        rec1_dup = store.save_event("sess_001", "highway_a.mp4", ev_warn, snapshot_bgr=frame)
        rec2 = store.save_event("sess_001", "highway_a.mp4", ev_danger, snapshot_bgr=frame)
        rec3 = store.save_event("sess_002", "highway_b.mp4", ev_other_sess, snapshot_bgr=None)

        assert rec1.record_id == 1 and rec1_dup.record_id == 2 and rec2.record_id == 3
        assert rec1.snapshot_path is not None and rec1_dup.snapshot_path is not None
        assert rec1.snapshot_path != rec1_dup.snapshot_path
        assert Path(rec1_dup.snapshot_path).name.endswith("_1.jpg")
        assert Path(rec1.snapshot_path).resolve().is_relative_to(snap_dir.resolve())
        assert rec3.snapshot_path is None

        # Ordering is strictly newest -> oldest (id DESC), and limit=1 returns newest
        all_events = store.list_events()
        assert [r.record_id for r in all_events] == [4, 3, 2, 1]
        latest_one = store.list_events(limit=1)
        assert len(latest_one) == 1 and latest_one[0].record_id == 4

        # Filtering by session & alert_level
        danger_only = store.list_events(session_id="sess_001", alert_level=AlertLevel.DANGER)
        assert [r.record_id for r in danger_only] == [rec2.record_id]

        # Multi-session aggregate vs single-session stats
        stats_all = store.get_session_stats()
        assert stats_all == SessionAlertStats(
            total_events=4,
            warning_events=3,
            danger_events=1,
            min_distance_m=pytest.approx(9.2),
            min_ttc_sec=pytest.approx(1.415),
        )
        stats_s1 = store.get_session_stats(session_id="sess_001")
        assert stats_s1.total_events == 3 and stats_s1.warning_events == 2 and stats_s1.danger_events == 1
        stats_s2 = store.get_session_stats(session_id="sess_002")
        assert stats_s2 == SessionAlertStats(1, 1, 0, pytest.approx(21.0), None)

        # list_sessions ordered by most recent alert
        assert store.list_sessions() == ["sess_002", "sess_001"]

        # CSV export respects BOTH session_id and alert_level filters and writes chronological order
        csv_danger_str = store.export_csv_string(session_id="sess_001", alert_level=AlertLevel.DANGER)
        danger_rows = list(csv.DictReader(io.StringIO(csv_danger_str)))
        assert len(danger_rows) == 1 and danger_rows[0]["alert_level"] == "DANGER"

        csv_out = store.export_csv(
            tmp_path / "exports" / "report.csv",
            session_id="sess_001",
            alert_level=AlertLevel.WARNING,
        )
        assert csv_out.is_file()
        parsed = list(csv.DictReader(csv_out.read_text(encoding="utf-8").splitlines()))
        assert [int(r["record_id"]) for r in parsed] == [1, 2]

        # Rollback cleanup: if SQLite INSERT fails after snapshot write, snapshot JPEG is unlinked
        before_snaps = set((snap_dir / "sess_001").glob("*.jpg"))
        store._conn.execute("DROP TABLE alert_events")  # type: ignore[union-attr]
        with pytest.raises(StorageError):
            store.save_event(
                "sess_001",
                "highway_a.mp4",
                AlertEvent(99, 9.9, 7, VehicleClass.CAR, AlertLevel.DANGER, 7.0, 5.0, 1.4),
                snapshot_bgr=frame,
            )
        after_snaps = set((snap_dir / "sess_001").glob("*.jpg"))
        assert after_snaps == before_snaps


def test_ac4_storage_security_formula_bypasses_symlink_and_corrupt_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "sec.db"
    snap_dir = tmp_path / "snaps"
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    ev = AlertEvent(1, 0.1, 1, VehicleClass.CAR, AlertLevel.DANGER, 8.0, -2.5, None)

    # Direct unit checks on sanitize_csv_text covering ASCII, control, Unicode NBSP, and UTF-8 BOM bypasses
    for payload in (
        "=CMD('calc')",
        "+1+1",
        "-2+3",
        "@SUM(1,1)",
        "\t=1+1",
        "\tplain",
        "\rplain",
        "\nplain",
        "   =CMD('calc')",
        " \t +1+1",
        "  -evil",
        "  @HYPERLINK('x')",
        "\u00a0=CMD('calc')",
        "\ufeff=1+1",
        " \ufeff +1+1",
        "\ufeff \ufeff=CMD('calc')",
        "\ufeff\tplain",
        "\u200b=1+1",
        " \u200b \ufeff @SUM(1,1)",
    ):
        assert sanitize_csv_text(payload).startswith("'"), f"Failed to neutralize {payload!r}"
    assert sanitize_csv_text("normal_clip.mp4") == "normal_clip.mp4"
    assert sanitize_csv_text(None) == ""

    # sanitize_video_name strips whitespace & invisible chars AFTER Path.name and rejects invisible-only names
    assert sanitize_video_name("dir/ =evil.mp4") == "=evil.mp4"
    assert sanitize_video_name("a\\b\\  \n+1+1.mp4") == "+1+1.mp4"
    assert sanitize_video_name("dir/\u00a0=nbsp.mp4") == "=nbsp.mp4"
    assert sanitize_video_name("dir/\ufeff=bom.mp4") == "=bom.mp4"
    assert sanitize_video_name("dir/\ufeff \ufeff=evil.mp4") == "=evil.mp4"
    with pytest.raises(StorageError):
        sanitize_video_name("dir/\ufeff \ufeff ")
    with pytest.raises(StorageError):
        sanitize_video_name("clip\ninjected.mp4")
    with pytest.raises(StorageError):
        sanitize_video_name("dir/   ")

    with AlertEventStore(db_path=db_path, snapshots_dir=snap_dir) as store:
        # Path traversal in session_id rejected
        for bad_sid in ("../../etc/passwd", "a/b", "a\\b", "", "   ", "bad..id", "bad\x00id"):
            with pytest.raises(StorageError):
                store.save_event(bad_sid, "clip.mp4", ev, snapshot_bgr=frame)

        # Corrupt / wrong-channel snapshot rejected without leaving DB row
        with pytest.raises(StorageError):
            store.save_event("safe_sess", "clip.mp4", ev, snapshot_bgr=np.zeros((180, 320, 4), dtype=np.uint8))
        assert store.list_events() == []

        # cv2.imwrite failure wrapped in StorageError
        with patch("src.storage.event_store.cv2.imwrite", side_effect=cv2.error("encode fail")):
            with pytest.raises(StorageError):
                store.save_event("safe_sess", "clip.mp4", ev, snapshot_bgr=frame)
        assert store.list_events() == []

        # Broken symlink at target snapshot filename skipped safely without overwrite
        sess_snap_dir = snap_dir / "sym_sess"
        sess_snap_dir.mkdir(parents=True, exist_ok=True)
        broken_link = sess_snap_dir / "frame_000001_id1.jpg"
        broken_link.symlink_to(tmp_path / "nonexistent_target.jpg")
        rec_sym = store.save_event("sym_sess", "clip.mp4", ev, snapshot_bgr=frame)
        assert rec_sym.snapshot_path is not None
        assert Path(rec_sym.snapshot_path).name == "frame_000001_id1_1.jpg"

        # Symlinked session_id subdirectory escaping snapshots_dir MUST be rejected
        outside_dir = tmp_path / "outside_snap_target"
        outside_dir.mkdir()
        (snap_dir / "escaped_sess").symlink_to(outside_dir, target_is_directory=True)
        with pytest.raises(StorageError):
            store.save_event("escaped_sess", "clip.mp4", ev, snapshot_bgr=frame)
        assert list(outside_dir.iterdir()) == []

        # Formula payloads across video_name (leading space after dir/, +, -, @, =) and session_id (-neg)
        store.save_event("-neg_sess", "dir/ =CMD('calc')'; DROP TABLE alert_events;--.mp4", ev)
        store.save_event("safe_sess", "+1+1.mp4", ev)
        store.save_event("safe_sess", "-2+3.mp4", ev)
        store.save_event("safe_sess", "@SUM(1,1).mp4", ev)
        rec_trav = store.save_event("safe_sess", "../../secret/dash.mp4", ev, snapshot_bgr=frame)
        assert rec_trav.video_name == "dash.mp4"

        # Externally inserted raw DB row with leading space / newline still neutralized in CSV
        with store._conn:  # type: ignore[union-attr]
            store._conn.execute(  # type: ignore[union-attr]
                """
                INSERT INTO alert_events (
                    session_id, created_at_utc, video_name, frame_index, timestamp_sec,
                    track_id, vehicle_class, alert_level, distance_m, relative_velocity_mps,
                    ttc_sec, snapshot_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "safe_sess",
                    "2026-01-01T00:00:00+00:00",
                    "  =EXT_INJECT()",
                    2,
                    0.2,
                    2,
                    "car",
                    "WARNING",
                    15.0,
                    -2.5,
                    None,
                    None,
                ),
            )

        csv_str = store.export_csv_string()
        rows = list(csv.DictReader(io.StringIO(csv_str)))
        by_video = {r["video_name"]: r for r in rows}
        assert "'=CMD('calc')'; DROP TABLE alert_events;--.mp4" in by_video
        assert by_video["'=CMD('calc')'; DROP TABLE alert_events;--.mp4"]["session_id"] == "'-neg_sess"
        assert "'+1+1.mp4" in by_video
        assert "'-2+3.mp4" in by_video
        assert "'@SUM(1,1).mp4" in by_video
        assert "'  =EXT_INJECT()" in by_video
        # Numeric negative column stays raw numeric
        assert by_video["'+1+1.mp4"]["relative_velocity_mps"] == "-2.5"

        # Corrupt DB rows (invalid enum, non-finite float 9e999, SAFE alert_level) raise StorageError
        # and atomic export_csv preserves existing destination without leaving stray .tmp files
        existing_csv = tmp_path / "keep_me.csv"
        existing_csv.write_text("original-csv-content", encoding="utf-8")

        with store._conn:  # type: ignore[union-attr]
            store._conn.execute("UPDATE alert_events SET distance_m = 9e999 WHERE id = 1")  # type: ignore[union-attr]
        with pytest.raises(StorageError):
            store.list_events()
        with pytest.raises(StorageError):
            store.export_csv(existing_csv)
        assert existing_csv.read_text(encoding="utf-8") == "original-csv-content"
        assert list(tmp_path.glob("*.tmp")) == []

        with store._conn:  # type: ignore[union-attr]
            store._conn.execute("UPDATE alert_events SET distance_m = 10.0, alert_level = 'SAFE' WHERE id = 1")  # type: ignore[union-attr]
        with pytest.raises(StorageError):
            store.list_events()

        with store._conn:  # type: ignore[union-attr]
            store._conn.execute("UPDATE alert_events SET alert_level = 'DANGER', vehicle_class = 'spaceship' WHERE id = 1")  # type: ignore[union-attr]
        with pytest.raises(StorageError):
            store.list_events()


# ---------------------------------------------------------------------------
# AC-2: DashboardSettings, Model Allowlist, Sample Discovery, Upload Staging & Runner
# ---------------------------------------------------------------------------


def test_ac2_settings_model_validation_and_file_helpers(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    local_weight = models_dir / "highway_custom.pt"
    local_weight.write_bytes(b"pt-bytes")
    outside_weight = tmp_path / "outside.pt"
    outside_weight.write_bytes(b"pt-bytes")
    escaping_link = models_dir / "escape.pt"
    escaping_link.symlink_to(outside_weight)
    readme_in_models = models_dir / "readme.txt"
    readme_in_models.write_text("not weights", encoding="utf-8")
    (models_dir / "fake_ext.pt").symlink_to(readme_in_models)

    discovered_models = discover_model_weights(models_dir)
    for allowed in ALLOWED_MODEL_NAMES:
        assert allowed in discovered_models
    assert str(local_weight.resolve()) in discovered_models
    assert all("escape.pt" not in m for m in discovered_models)
    assert all("fake_ext.pt" not in m for m in discovered_models)

    assert validate_model_path("yolo11s.pt", models_dir=models_dir) == "yolo11s.pt"
    assert validate_model_path("highway_custom.pt", models_dir=models_dir) == str(local_weight.resolve())

    # Empty, whitespace, None, or null-byte models_dir must never collapse to CWD or raise TypeError
    for bad_models_dir in ("", "   ", None, "bad\x00dir"):
        assert discover_model_weights(bad_models_dir) == list(ALLOWED_MODEL_NAMES)  # type: ignore[arg-type]
        with pytest.raises(ConfigValidationError):
            validate_model_path("highway_custom.pt", models_dir=bad_models_dir)  # type: ignore[arg-type]
        with pytest.raises(ConfigValidationError):
            validate_model_path("yolo11s.pt", models_dir=bad_models_dir)  # type: ignore[arg-type]

    # Reject remote URLs, path traversal, arbitrary paths, symlinks escaping models_dir, non-.pt
    for bad_model in (
        "https://evil.example/model.pt",
        "http://127.0.0.1/m.pt",
        "../../evil.pt",
        str(outside_weight),
        "escape.pt",
        "unknown_weight.pt",
        "yolo11s.pkl",
        "",
        "yolo11s.pt\x00",
    ):
        with pytest.raises(ConfigValidationError):
            build_pipeline_config(DashboardSettings(model_path=bad_model), models_dir=models_dir)

    settings = DashboardSettings(
        model_path="yolo11n.pt",
        device="cpu",
        pinhole_mode=PinholeMode.WIDTH,
        fov_deg=65.0,
        smoother_mode=SmootherMode.EMA,
        roi_top_y=0.55,
        roi_bottom_y=0.92,
        roi_top_width=0.20,
        roi_bottom_width=0.72,
    )
    cfg = build_pipeline_config(settings, models_dir=models_dir)
    assert cfg.model_path == "yolo11n.pt"
    assert cfg.device == "cpu"
    assert cfg.camera.pinhole_mode == PinholeMode.WIDTH
    assert cfg.camera.fov_deg == 65.0
    assert cfg.smoother_mode == SmootherMode.EMA
    assert cfg.roi_polygon_ratios == (
        pytest.approx((0.14, 0.92)),
        pytest.approx((0.40, 0.55)),
        pytest.approx((0.60, 0.55)),
        pytest.approx((0.86, 0.92)),
    )

    with pytest.raises(ConfigValidationError):
        build_pipeline_config(DashboardSettings(roi_top_y=0.95, roi_bottom_y=0.50))
    with pytest.raises(ConfigValidationError):
        build_pipeline_config(DashboardSettings(danger_distance_m=30.0, warning_distance_m=20.0))
    with pytest.raises(ConfigValidationError):
        build_pipeline_config(DashboardSettings(roi_top_width=0.0))
    with pytest.raises(ConfigValidationError):
        build_pipeline_config(DashboardSettings(max_frames=0))

    # Sample discovery skips non-videos & symlinks escaping samples_dir, handles OSError gracefully
    assert discover_sample_videos(tmp_path / "nonexistent") == []
    assert discover_sample_videos("bad\x00dir") == []
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    (samples_dir / "b.MP4").write_bytes(b"x")
    (samples_dir / "a.avi").write_bytes(b"x")
    (samples_dir / "notes.txt").write_text("ignore", encoding="utf-8")
    outside_clip = tmp_path / "secret.mp4"
    outside_clip.write_bytes(b"secret")
    (samples_dir / "escape.mp4").symlink_to(outside_clip)
    (samples_dir / "fake_video.mp4").symlink_to(samples_dir / "notes.txt")
    found = discover_sample_videos(samples_dir)
    assert [p.name for p in found] == ["a.avi", "b.MP4"]

    # Upload staging sanitizes traversal names, truncates long stems, accepts memoryview, validates inputs
    long_name = "../../evil/" + ("a" * 120) + ".mp4"
    staged = save_uploaded_bytes(long_name, memoryview(b"fake-bytes"), tmp_path / "uploads")
    assert staged.is_file() and staged.parent == (tmp_path / "uploads").resolve()
    assert staged.suffix == ".mp4"
    assert len(staged.stem) <= 64 + 1 + 8
    with pytest.raises(VideoIOError):
        save_uploaded_bytes("script.exe", b"mz", tmp_path / "uploads")
    with pytest.raises(VideoIOError):
        save_uploaded_bytes("empty.mp4", b"", tmp_path / "uploads")
    with pytest.raises(VideoIOError):
        save_uploaded_bytes("ok.mp4", b"data", "bad\x00dir")

    sid = create_session_id("x" * 100)
    assert len(sid) <= 64 + 1 + 15 + 1 + 6 and "/" not in sid and ".." not in sid


def test_ac2_session_runner_upfront_validation_iter_bounded_telemetry_and_persistence(
    tmp_path: Path,
) -> None:
    video_in = _create_sample_video(tmp_path / "clip.mp4", num_frames=8)
    corrupt_vid = tmp_path / "corrupt.mp4"
    corrupt_vid.write_bytes(b"corrupt")

    settings = DashboardSettings(
        device="cpu",
        focal_length_px=1000.0,
        pinhole_mode=PinholeMode.HEIGHT,
        smoother_mode=SmootherMode.EMA,
        ema_alpha=0.85,
        debounce_frames=2,
        cooldown_sec=5.0,
    )
    cfg = build_pipeline_config(settings)

    far_box = BoundingBox(590, 460, 690, 510)    # h=50 -> 30m (SAFE)
    close_box = BoundingBox(560, 420, 720, 570)  # h=150 -> 10m (DANGER)
    frames_det = [
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, far_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
        [TrackedVehicle(1, VehicleClass.CAR, 0.9, close_box)],
    ]
    detector = ScriptedDetector(frames_det)
    empty_detector = ScriptedDetector([])

    with AlertEventStore(tmp_path / "db.sqlite", tmp_path / "snaps") as store:
        runner = DashboardSessionRunner(config=cfg, store=store, detector=detector)

        # Upfront validation rejects bad session_id, bad max_frames, bad max_telemetry_points immediately
        with pytest.raises(StorageError):
            runner.iter_video(video_in, session_id="../../escape")
        with pytest.raises(ValueError):
            runner.iter_video(video_in, session_id="ok_1", max_frames=0)
        with pytest.raises(ValueError):
            runner.iter_video(video_in, session_id="ok_1", max_frames=True)
        with pytest.raises(ValueError):
            runner.run_video(video_in, session_id="ok_1", max_telemetry_points=0)
        with pytest.raises(ValueError):
            runner.run_video(video_in, session_id="ok_1", max_telemetry_points=None)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            runner.run_video(video_in, session_id="ok_1", max_telemetry_points=True)
        with pytest.raises(VideoIOError):
            runner.run_video(corrupt_vid, session_id="bad_run")

        # Direct iter_video consumption verifies yielded tuple structure
        iter_items = list(
            runner.iter_video(video_in, session_id="iter_001", video_name="../../dir/clip.mp4", max_frames=3)
        )
        assert len(iter_items) == 3
        first_res, first_img, _first_rec, first_pt = iter_items[0]
        assert isinstance(first_res, FrameAnalysisResult)
        assert isinstance(first_img, np.ndarray) and first_img.ndim == 3
        assert isinstance(first_pt, FrameTelemetryPoint)

        # Full run with bounded telemetry cap (cap=3 over 8 frames) + sanitized video_name
        run_result = runner.run_video(
            video_in,
            session_id="run_001",
            video_name="../../evil/clip.mp4",
            max_telemetry_points=3,
        )
        assert isinstance(run_result, SessionRunResult)
        assert run_result.session_id == "run_001"
        assert run_result.video_name == "clip.mp4"
        assert run_result.total_frames == 8
        assert len(run_result.telemetry) == 3
        assert [p.frame_index for p in run_result.telemetry] == [5, 6, 7]
        assert run_result.warning_frames >= 1
        assert run_result.danger_frames >= 1
        assert len(run_result.saved_events) == 2

        stored = store.list_events(session_id="run_001")
        assert len(stored) == 2
        for rec in stored:
            assert rec.snapshot_path is not None and Path(rec.snapshot_path).is_file()
        assert detector.reset_calls >= 2

    # Closed store fails upfront EVEN on a 0-alert video
    closed_runner = DashboardSessionRunner(config=cfg, store=store, detector=empty_detector)
    with pytest.raises(StorageError):
        closed_runner.iter_video(video_in, session_id="closed_iter")
    with pytest.raises(StorageError):
        closed_runner.run_video(video_in, session_id="closed_run")


# ---------------------------------------------------------------------------
# AC-3 & AC-4: Dashboard Runtime Tests (Mocked Streamlit, PyArrow Safety, Snapshots, Charts)
# ---------------------------------------------------------------------------


def test_ac3_dashboard_sys_path_bootstrap_and_image_compat(tmp_path: Path) -> None:
    fake_st = _FakeStreamlit()

    # Verify dashboard.py bootstraps REPO_ROOT onto sys.path even when run outside repo root
    stripped_path = [p for p in sys.path if Path(p).resolve() != PROJECT_ROOT.resolve()]
    with patch.object(sys, "path", stripped_path):
        dash_mod = _load_dashboard_with_fake_st(fake_st)
        assert str(PROJECT_ROOT) in sys.path

    # Verify _render_image & _render_dataframe compatibility across Streamlit 1.35-1.39, 1.40-1.48, and >=1.49
    calls_135: list[dict[str, object]] = []

    class _Target135:
        def image(self, img: object, caption: Optional[str] = None, use_column_width: bool = False) -> None:
            calls_135.append({"caption": caption, "use_column_width": use_column_width})

        def dataframe(self, data: object, use_container_width: bool = False) -> None:
            calls_135.append({"df_use_container_width": use_container_width})

    dash_mod._render_image(_Target135(), "img_data", caption="cap")
    dash_mod._render_dataframe(_Target135(), [])
    assert calls_135 == [
        {"caption": "cap", "use_column_width": True},
        {"df_use_container_width": True},
    ]

    calls_140: list[dict[str, object]] = []

    class _Target140:
        def image(
            self,
            img: object,
            caption: Optional[str] = None,
            width: Optional[int] = None,
            use_container_width: bool = False,
        ) -> None:
            calls_140.append({"caption": caption, "use_container_width": use_container_width})

        def dataframe(self, data: object, width: Optional[int] = None, use_container_width: bool = False) -> None:
            calls_140.append({"df_use_container_width": use_container_width})

    dash_mod._render_image(_Target140(), "img_data", caption="cap")
    dash_mod._render_dataframe(_Target140(), [])
    assert calls_140 == [
        {"caption": "cap", "use_container_width": True},
        {"df_use_container_width": True},
    ]

    calls_149: list[dict[str, object]] = []

    class _Target149:
        def image(
            self,
            img: object,
            caption: Optional[str] = None,
            width: str = "content",
            use_container_width: Optional[bool] = None,
        ) -> None:
            calls_149.append(
                {
                    "caption": caption,
                    "width": width,
                    "use_container_width": use_container_width,
                }
            )

        def dataframe(
            self,
            data: object,
            width: str = "stretch",
            use_container_width: Optional[bool] = None,
        ) -> None:
            calls_149.append({"df_width": width, "use_container_width": use_container_width})

    dash_mod._render_image(_Target149(), "img_data", caption="cap")
    dash_mod._render_dataframe(_Target149(), [])
    assert calls_149 == [
        {"caption": "cap", "width": "stretch", "use_container_width": None},
        {"df_width": "stretch", "use_container_width": None},
    ]


def test_ac3_dashboard_history_tab_pyarrow_safety_filtered_csv_and_snapshot_defenses(
    tmp_path: Path,
) -> None:
    fake_st = _FakeStreamlit()
    dash_mod = _load_dashboard_with_fake_st(fake_st)

    db_path = tmp_path / "hist.db"
    snap_dir = tmp_path / "snaps"
    valid_frame = np.full((60, 80, 3), 180, dtype=np.uint8)

    # Create an outside image that MUST NOT be readable by the dashboard snapshot viewer
    outside_img = tmp_path / "outside_secret.jpg"
    cv2.imwrite(str(outside_img), valid_frame)

    with AlertEventStore(db_path=db_path, snapshots_dir=snap_dir) as store:
        # Include a session literally named "ALL" to verify no sentinel collision
        rec_valid = store.save_event(
            "ALL",
            "clip.mp4",
            AlertEvent(1, 0.1, 1, VehicleClass.CAR, AlertLevel.DANGER, 9.0, 4.0, 2.25),
            snapshot_bgr=valid_frame,
        )
        rec_none_ttc = store.save_event(
            "ALL",
            "clip.mp4",
            AlertEvent(2, 0.2, 2, VehicleClass.TRUCK, AlertLevel.WARNING, 18.0, -1.0, None),
            snapshot_bgr=valid_frame,
        )
        rec_corrupt_snap = store.save_event(
            "ALL",
            "clip.mp4",
            AlertEvent(3, 0.3, 3, VehicleClass.CAR, AlertLevel.DANGER, 8.5, 5.0, 1.7),
            snapshot_bgr=valid_frame,
        )
        rec_outside_snap = store.save_event(
            "ALL",
            "clip.mp4",
            AlertEvent(4, 0.4, 4, VehicleClass.CAR, AlertLevel.DANGER, 7.5, 5.5, 1.36),
            snapshot_bgr=None,
        )

        # Delete rec_none_ttc snapshot, corrupt rec_corrupt_snap, inject outside path into rec_outside_snap
        assert rec_none_ttc.snapshot_path is not None and rec_corrupt_snap.snapshot_path is not None
        Path(rec_none_ttc.snapshot_path).unlink()
        Path(rec_corrupt_snap.snapshot_path).write_bytes(b"corrupt-non-jpeg-bytes")
        with store._conn:  # type: ignore[union-attr]
            store._conn.execute(  # type: ignore[union-attr]
                "UPDATE alert_events SET snapshot_path = ? WHERE id = ?",
                (str(outside_img), rec_outside_snap.record_id),
            )

        # 1) Unfiltered History tab: verifies mixed float/NaN TTC stays strictly float64 / PyArrow-safe
        dash_mod._render_history_tab(store)
        assert fake_st.selectboxes["Session"] == ["(All Sessions)", "ALL"]
        assert len(fake_st.dataframes) == 1
        table_rows = fake_st.dataframes[0]
        assert isinstance(table_rows, list) and len(table_rows) == 4
        ttc_values = [row["TTC (s)"] for row in table_rows]
        assert all(isinstance(v, float) for v in ttc_values)
        assert any(math.isnan(v) for v in ttc_values) and any(math.isfinite(v) for v in ttc_values)

        # Only the single valid in-bounds snapshot was passed to st.image; missing/corrupt/outside warned
        assert len(fake_st.images) == 1
        assert len(fake_st.warnings) == 3

        # 2) Filtered History tab (AlertLevel.DANGER): Download CSV reflects the active alert filter
        fake_st_filtered = _FakeStreamlit()
        fake_st_filtered.selectbox_overrides["Alert Level"] = AlertLevel.DANGER.value
        dash_mod_f = _load_dashboard_with_fake_st(fake_st_filtered)
        dash_mod_f._render_history_tab(store)
        assert len(fake_st_filtered.downloads) == 1
        _lbl, csv_data, csv_fname, _mime = fake_st_filtered.downloads[0]
        assert "danger" in csv_fname
        exported_rows = list(csv.DictReader(io.StringIO(csv_data)))
        assert len(exported_rows) == 3
        assert all(r["alert_level"] == "DANGER" for r in exported_rows)
        assert rec_valid.snapshot_path is not None

        # 3) Filtered to WARNING only (where ALL rows have missing TTC): TTC column stays float (math.nan)
        fake_st_warn = _FakeStreamlit()
        fake_st_warn.selectbox_overrides["Alert Level"] = AlertLevel.WARNING.value
        dash_mod_w = _load_dashboard_with_fake_st(fake_st_warn)
        dash_mod_w._render_history_tab(store)
        warn_rows = fake_st_warn.dataframes[0]
        assert isinstance(warn_rows, list) and len(warn_rows) == 1
        assert isinstance(warn_rows[0]["TTC (s)"], float) and math.isnan(warn_rows[0]["TTC (s)"])


def test_ac3_dashboard_live_tab_charts_lazy_upload_and_error_handling(tmp_path: Path) -> None:
    video_in = _create_sample_video(tmp_path / "seven_frames.mp4", num_frames=7)
    raw_video_bytes = video_in.read_bytes()

    # 1) Lazy upload check: when Start is NOT clicked, uploaded_file.getvalue() is NEVER called
    fake_st_idle = _FakeStreamlit()
    fake_st_idle.button_clicked = False
    uploaded_idle = _FakeUploadedFile("seven_frames.mp4", raw_video_bytes)
    dash_idle = _load_dashboard_with_fake_st(fake_st_idle)
    with AlertEventStore(tmp_path / "idle.db", tmp_path / "idle_snaps") as store:
        dash_idle._render_live_tab(DashboardSettings(device="cpu"), None, uploaded_idle, store)
    assert uploaded_idle.read_count == 0
    assert len(fake_st_idle.infos) == 1

    # 2) Active live run on 7 frames (not divisible by 5): verifies labeled density chart + final chart flush
    fake_st_run = _FakeStreamlit()
    fake_st_run.button_clicked = True
    uploaded_run = _FakeUploadedFile("seven_frames.mp4", raw_video_bytes)
    dash_run = _load_dashboard_with_fake_st(fake_st_run)

    far_box = BoundingBox(590, 460, 690, 510)
    scripted = ScriptedDetector([[TrackedVehicle(1, VehicleClass.CAR, 0.9, far_box)]] * 7)

    class _PatchedRunner(DashboardSessionRunner):
        def __init__(self, config: object, store: AlertEventStore, detector: object = None) -> None:
            super().__init__(config=config, store=store, detector=scripted)  # type: ignore[arg-type]

    with AlertEventStore(tmp_path / "live.db", tmp_path / "live_snaps") as store:
        with patch.object(dash_run, "DashboardSessionRunner", _PatchedRunner):
            dash_run._render_live_tab(DashboardSettings(device="cpu"), None, uploaded_run, store)

    assert uploaded_run.read_count == 1
    assert len(fake_st_run.errors) == 0
    assert any("processed 7 frames" in msg for msg in fake_st_run.successes)
    # Charts updated on frame 1, frame 5, and final flush on frame 7 => 3 updates
    assert len(fake_st_run.line_charts) == 3
    assert len(fake_st_run.bar_charts) == 3
    # Frame 1 chart (all TTC missing) MUST emit float math.nan, never None (avoids object/nominal Y-axis)
    frame1_kin_data, _f1_x, _f1_y = fake_st_run.line_charts[0]
    assert isinstance(frame1_kin_data, list) and len(frame1_kin_data) == 1
    assert isinstance(frame1_kin_data[0]["TTC (s)"], float) and math.isnan(frame1_kin_data[0]["TTC (s)"])
    assert isinstance(frame1_kin_data[0]["Distance (m)"], float)

    last_kin_data, kin_x, kin_y = fake_st_run.line_charts[-1]
    assert kin_x == "Time (s)" and kin_y == ["Distance (m)", "TTC (s)"]
    assert isinstance(last_kin_data, list) and len(last_kin_data) == 7
    assert all(
        isinstance(r["Distance (m)"], float) and isinstance(r["TTC (s)"], float)
        for r in last_kin_data
    )
    last_dens_data, dens_x, dens_y = fake_st_run.bar_charts[-1]
    assert dens_x == "Region" and dens_y == "Vehicles"
    assert [row["Region"] for row in last_dens_data] == ["1. Left", "2. Center", "3. Right"]

    # 3) Corrupt upload renders st.error instead of unhandled exception
    fake_st_err = _FakeStreamlit()
    fake_st_err.button_clicked = True
    dash_err = _load_dashboard_with_fake_st(fake_st_err)
    with AlertEventStore(tmp_path / "err.db", tmp_path / "err_snaps") as store:
        dash_err._render_live_tab(
            DashboardSettings(device="cpu"),
            None,
            _FakeUploadedFile("broken.mp4", b"not-a-valid-video"),
            store,
        )
    assert len(fake_st_err.errors) == 1

    # 4) Full render_dashboard smoke test (sidebar + both tabs + EMA slider disabled for kalman)
    fake_st_full = _FakeStreamlit()
    dash_full = _load_dashboard_with_fake_st(fake_st_full)
    dash_full.render_dashboard(db_path=tmp_path / "full.db", snapshots_dir=tmp_path / "full_snaps")
    assert fake_st_full.slider_disabled.get("EMA Alpha") is True
    assert len(fake_st_full.errors) == 0


# ---------------------------------------------------------------------------
# AC-5: Architecture Boundaries (Zero sqlite3/streamlit in src/core/, Zero typing.Any)
# ---------------------------------------------------------------------------


def test_ac5_architecture_boundaries_and_no_typing_any() -> None:
    core_files = sorted((PROJECT_ROOT / "src" / "core").rglob("*.py"))
    assert len(core_files) >= 8
    for core_file in core_files:
        tree = ast.parse(core_file.read_text(encoding="utf-8"), filename=str(core_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("sqlite3"), f"sqlite3 imported in {core_file}"
                    assert not alias.name.startswith("streamlit"), f"streamlit imported in {core_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("sqlite3"), f"sqlite3 imported in {core_file}"
                assert not node.module.startswith("streamlit"), f"streamlit imported in {core_file}"

    # Controller must NOT import streamlit
    controller_path = PROJECT_ROOT / "src" / "app" / "controller.py"
    ctrl_tree = ast.parse(controller_path.read_text(encoding="utf-8"), filename=str(controller_path))
    for node in ast.walk(ctrl_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("streamlit")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("streamlit")

    # Zero typing.Any imports or typing.Any attribute access across src/storage/ and src/app/
    checked_files = sorted((PROJECT_ROOT / "src" / "storage").rglob("*.py")) + sorted(
        (PROJECT_ROOT / "src" / "app").rglob("*.py")
    )
    assert len(checked_files) >= 4
    for path in checked_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "typing":
                for alias in node.names:
                    assert alias.name != "Any", f"typing.Any imported in {path}"
            elif (
                isinstance(node, ast.Attribute)
                and node.attr == "Any"
                and isinstance(node.value, ast.Name)
                and node.value.id == "typing"
            ):
                raise AssertionError(f"typing.Any referenced in {path}")
