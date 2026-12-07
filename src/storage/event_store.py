"""SQLite alert event logger, JPEG snapshot archiver, and safe CSV exporter."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Optional, Union

import cv2
import numpy as np

from src.core.models import AlertEvent, AlertLevel, VehicleClass
from src.core.video_io import validate_bgr_frame

_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}$")
_FORMULA_LEADING_CHARS: tuple[str, ...] = ("=", "+", "-", "@")
_FORMULA_CONTROL_PREFIXES: tuple[str, ...] = ("\t", "\r", "\n")
_INVISIBLE_PREFIX_CHARS: frozenset[str] = frozenset("\ufeff\u200b\u200c\u200d\u2060")
CSV_FIELDNAMES: tuple[str, ...] = (
    "record_id",
    "session_id",
    "created_at_utc",
    "video_name",
    "frame_index",
    "timestamp_sec",
    "track_id",
    "vehicle_class",
    "alert_level",
    "distance_m",
    "relative_velocity_mps",
    "ttc_sec",
    "snapshot_path",
)


class StorageError(RuntimeError):
    """Raised when SQLite storage, snapshot archiving, or CSV export fails."""


@dataclass(frozen=True)
class StoredAlertRecord:
    """Persisted alert record retrieved from SQLite."""

    record_id: int
    session_id: str
    created_at_utc: str
    video_name: str
    frame_index: int
    timestamp_sec: float
    track_id: int
    vehicle_class: VehicleClass
    alert_level: AlertLevel
    distance_m: float
    relative_velocity_mps: float
    ttc_sec: Optional[float]
    snapshot_path: Optional[str]


@dataclass(frozen=True)
class SessionAlertStats:
    """Aggregate alert statistics across a session or entire database."""

    total_events: int
    warning_events: int
    danger_events: int
    min_distance_m: Optional[float]
    min_ttc_sec: Optional[float]


def _validate_path_arg(path: object, name: str) -> Path:
    if not isinstance(path, (str, Path)):
        raise StorageError(f"{name} must be a str or Path, got {type(path).__name__}.")
    raw = str(path)
    if not raw.strip() or "\x00" in raw:
        raise StorageError(f"{name} must be a non-empty path without null bytes.")
    try:
        return Path(path)
    except (TypeError, ValueError) as exc:
        raise StorageError(f"Invalid {name}: {exc}") from exc


def validate_session_id(session_id: object) -> str:
    """Validate and return a path-safe session identifier."""
    if not isinstance(session_id, str):
        raise StorageError(f"session_id must be a string, got {session_id!r}.")
    stripped = session_id.strip()
    if not stripped or ".." in stripped or "/" in stripped or "\\" in stripped or "\x00" in stripped:
        raise StorageError(f"Invalid or unsafe session_id: {session_id!r}.")
    if not _SAFE_SESSION_RE.match(stripped):
        raise StorageError(
            f"session_id must match {_SAFE_SESSION_RE.pattern}, got {session_id!r}."
        )
    return stripped


def _strip_leading_invisible(value: str) -> str:
    idx = 0
    length = len(value)
    while idx < length and value[idx] in _INVISIBLE_PREFIX_CHARS:
        idx += 1
    return value[idx:]


def _strip_ws_and_invisible(value: str, *, both_sides: bool = True) -> str:
    start = 0
    end = len(value)
    while start < end and (value[start].isspace() or value[start] in _INVISIBLE_PREFIX_CHARS):
        start += 1
    if both_sides:
        while end > start and (value[end - 1].isspace() or value[end - 1] in _INVISIBLE_PREFIX_CHARS):
            end -= 1
    return value[start:end]


def sanitize_video_name(video_name: object) -> str:
    """Strip directory components, surrounding whitespace/invisible chars, and reject unsafe names."""
    if not isinstance(video_name, str) or "\x00" in video_name:
        raise StorageError(f"video_name must be a non-empty string, got {video_name!r}.")
    normalized = video_name.replace("\\", "/")
    basename = _strip_ws_and_invisible(Path(normalized).name, both_sides=True)
    if not basename or basename in (".", ".."):
        raise StorageError(f"Invalid video_name: {video_name!r}.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in basename):
        raise StorageError(f"video_name contains illegal control characters: {video_name!r}.")
    if len(basename) > 255:
        raise StorageError("video_name exceeds maximum allowed length of 255 characters.")
    return basename


def sanitize_csv_text(value: Optional[str]) -> str:
    """Neutralize spreadsheet formula prefixes across ASCII/Unicode whitespace, BOM, and control chars."""
    if value is None:
        return ""
    if value.startswith(_FORMULA_CONTROL_PREFIXES):
        return "'" + value
    if _strip_leading_invisible(value).startswith(_FORMULA_CONTROL_PREFIXES):
        return "'" + value
    if _strip_ws_and_invisible(value, both_sides=False).startswith(_FORMULA_LEADING_CHARS):
        return "'" + value
    return value


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return num


def _row_to_record(row: tuple[object, ...]) -> StoredAlertRecord:
    try:
        if not isinstance(row[1], str) or not isinstance(row[2], str) or not isinstance(row[3], str):
            raise ValueError("Text metadata columns must be non-null strings.")
        if row[12] is not None and not isinstance(row[12], str):
            raise ValueError("snapshot_path column must be a string or NULL.")

        alert_level = AlertLevel(str(row[8]))
        if alert_level == AlertLevel.SAFE:
            raise ValueError("alert_events row cannot have alert_level='SAFE'.")

        timestamp_sec = _require_finite_float(row[5], "timestamp_sec")
        distance_m = _require_finite_float(row[9], "distance_m")
        relative_velocity_mps = _require_finite_float(row[10], "relative_velocity_mps")
        ttc_sec = _require_finite_float(row[11], "ttc_sec") if row[11] is not None else None
        if timestamp_sec < 0.0 or distance_m <= 0.0 or (ttc_sec is not None and ttc_sec <= 0.0):
            raise ValueError("Kinematic numeric fields out of valid domain.")

        return StoredAlertRecord(
            record_id=int(row[0]),
            session_id=row[1],
            created_at_utc=row[2],
            video_name=row[3],
            frame_index=int(row[4]),
            timestamp_sec=timestamp_sec,
            track_id=int(row[6]),
            vehicle_class=VehicleClass(str(row[7])),
            alert_level=alert_level,
            distance_m=distance_m,
            relative_velocity_mps=relative_velocity_mps,
            ttc_sec=ttc_sec,
            snapshot_path=row[12],
        )
    except (IndexError, TypeError, ValueError) as exc:
        raise StorageError(f"Corrupt alert_events row in SQLite: {exc}") from exc


class AlertEventStore:
    """SQLite-backed alert event repository with JPEG snapshot saving and safe CSV export."""

    def __init__(
        self,
        db_path: Union[str, Path],
        snapshots_dir: Union[str, Path],
    ) -> None:
        self._db_path = _validate_path_arg(db_path, "db_path")
        self._snapshots_dir = _validate_path_arg(snapshots_dir, "snapshots_dir")
        self._closed = True
        self._conn: Optional[sqlite3.Connection] = None

        try:
            if self._db_path.is_dir():
                raise StorageError(f"db_path points to a directory: {self._db_path}")
            if self._snapshots_dir.is_file():
                raise StorageError(f"snapshots_dir points to a regular file: {self._snapshots_dir}")

            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._snapshots_dir.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        except StorageError:
            raise
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise StorageError(f"Failed to initialize AlertEventStore: {exc}") from exc

        try:
            self._initialize_schema(conn)
            self._conn = conn
        except (OSError, sqlite3.Error) as exc:
            conn.close()
            self._conn = None
            raise StorageError(f"Failed to initialize AlertEventStore schema: {exc}") from exc

        self._closed = False

    @property
    def db_path(self) -> Path:
        """Path to the backing SQLite database file."""
        return self._db_path

    @property
    def snapshots_dir(self) -> Path:
        """Root directory where alert JPEG snapshots are archived."""
        return self._snapshots_dir

    def ensure_open(self) -> None:
        """Raise StorageError if this store has been closed."""
        if self._closed or self._conn is None:
            raise StorageError("Cannot operate on a closed AlertEventStore.")

    def _require_conn(self) -> sqlite3.Connection:
        if self._closed or self._conn is None:
            raise StorageError("Cannot operate on a closed AlertEventStore.")
        return self._conn

    @staticmethod
    def _initialize_schema(conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=WAL")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    track_id INTEGER NOT NULL,
                    vehicle_class TEXT NOT NULL,
                    alert_level TEXT NOT NULL,
                    distance_m REAL NOT NULL,
                    relative_velocity_mps REAL NOT NULL,
                    ttc_sec REAL,
                    snapshot_path TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_alert_events_session_frame
                ON alert_events (session_id, frame_index)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_alert_events_level
                ON alert_events (alert_level)
                """
            )

    def _save_snapshot(
        self,
        session_id: str,
        frame_index: int,
        track_id: int,
        snapshot_bgr: np.ndarray,
    ) -> Path:
        validated = validate_bgr_frame(snapshot_bgr, error_cls=StorageError)
        base_root = self._snapshots_dir.resolve()
        session_dir = (base_root / session_id).resolve()
        if not session_dir.is_relative_to(base_root):
            raise StorageError(f"Resolved snapshot directory escapes snapshots_dir: {session_dir}")

        try:
            session_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(f"Cannot create snapshot directory {session_dir}: {exc}") from exc

        base_stem = f"frame_{frame_index:06d}_id{track_id}"
        dest = session_dir / f"{base_stem}.jpg"
        suffix = 1
        while dest.exists() or dest.is_symlink():
            dest = session_dir / f"{base_stem}_{suffix}.jpg"
            suffix += 1

        resolved_dest = dest.resolve()
        if not resolved_dest.is_relative_to(base_root):
            raise StorageError(f"Resolved snapshot file escapes snapshots_dir: {resolved_dest}")

        try:
            ok = cv2.imwrite(
                str(resolved_dest),
                np.ascontiguousarray(validated),
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )
        except (cv2.error, OSError) as exc:
            try:
                if resolved_dest.is_file():
                    resolved_dest.unlink()
            except OSError:
                pass
            raise StorageError(f"Failed to encode snapshot JPEG to {resolved_dest}: {exc}") from exc

        try:
            if not ok or not resolved_dest.is_file() or resolved_dest.stat().st_size <= 0:
                try:
                    if resolved_dest.is_file():
                        resolved_dest.unlink()
                except OSError:
                    pass
                raise StorageError(f"Failed to write snapshot JPEG to {resolved_dest}.")
        except OSError as exc:
            raise StorageError(f"Failed to verify snapshot JPEG at {resolved_dest}: {exc}") from exc

        return resolved_dest

    def save_event(
        self,
        session_id: str,
        video_name: str,
        event: AlertEvent,
        snapshot_bgr: Optional[np.ndarray] = None,
    ) -> StoredAlertRecord:
        """Persist a WARNING/DANGER AlertEvent and optional annotated JPEG snapshot into SQLite."""
        conn = self._require_conn()
        safe_session = validate_session_id(session_id)
        safe_video = sanitize_video_name(video_name)
        if not isinstance(event, AlertEvent):
            raise StorageError(f"event must be an AlertEvent instance, got {event!r}.")
        if event.alert_level == AlertLevel.SAFE:
            raise StorageError("Only WARNING or DANGER AlertEvents may be persisted.")

        created_at = datetime.now(timezone.utc).isoformat()
        saved_snapshot_path: Optional[Path] = None
        if snapshot_bgr is not None:
            saved_snapshot_path = self._save_snapshot(
                session_id=safe_session,
                frame_index=event.frame_index,
                track_id=event.track_id,
                snapshot_bgr=snapshot_bgr,
            )

        snapshot_str = str(saved_snapshot_path) if saved_snapshot_path is not None else None
        try:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO alert_events (
                        session_id,
                        created_at_utc,
                        video_name,
                        frame_index,
                        timestamp_sec,
                        track_id,
                        vehicle_class,
                        alert_level,
                        distance_m,
                        relative_velocity_mps,
                        ttc_sec,
                        snapshot_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        safe_session,
                        created_at,
                        safe_video,
                        event.frame_index,
                        float(event.timestamp_sec),
                        event.track_id,
                        event.vehicle_class.value,
                        event.alert_level.value,
                        float(event.distance_m),
                        float(event.relative_velocity_mps),
                        float(event.ttc_sec) if event.ttc_sec is not None else None,
                        snapshot_str,
                    ),
                )
                if cursor.lastrowid is None:
                    raise sqlite3.OperationalError("SQLite INSERT did not return a valid row id.")
                record_id = int(cursor.lastrowid)
        except (sqlite3.Error, OverflowError) as exc:
            if saved_snapshot_path is not None and saved_snapshot_path.is_file():
                try:
                    saved_snapshot_path.unlink()
                except OSError:
                    pass
            raise StorageError(f"Failed to persist alert event into SQLite: {exc}") from exc

        return StoredAlertRecord(
            record_id=record_id,
            session_id=safe_session,
            created_at_utc=created_at,
            video_name=safe_video,
            frame_index=event.frame_index,
            timestamp_sec=float(event.timestamp_sec),
            track_id=event.track_id,
            vehicle_class=event.vehicle_class,
            alert_level=event.alert_level,
            distance_m=float(event.distance_m),
            relative_velocity_mps=float(event.relative_velocity_mps),
            ttc_sec=float(event.ttc_sec) if event.ttc_sec is not None else None,
            snapshot_path=snapshot_str,
        )

    def list_events(
        self,
        *,
        session_id: Optional[str] = None,
        alert_level: Optional[AlertLevel] = None,
        limit: int = 200,
    ) -> list[StoredAlertRecord]:
        """Return filtered alert records ordered from newest to oldest."""
        conn = self._require_conn()
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise StorageError(f"limit must be a positive integer, got {limit!r}.")
        if alert_level is not None and not isinstance(alert_level, AlertLevel):
            raise StorageError(f"alert_level must be an AlertLevel enum, got {alert_level!r}.")

        clauses: list[str] = []
        params: list[object] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(validate_session_id(session_id))
        if alert_level is not None:
            clauses.append("alert_level = ?")
            params.append(alert_level.value)

        query = (
            "SELECT id, session_id, created_at_utc, video_name, frame_index, timestamp_sec, "
            "track_id, vehicle_class, alert_level, distance_m, relative_velocity_mps, ttc_sec, snapshot_path "
            "FROM alert_events"
        )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        try:
            rows = conn.execute(query, params).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to query alert events: {exc}") from exc

        return [_row_to_record(row) for row in rows]

    def get_session_stats(
        self,
        *,
        session_id: Optional[str] = None,
    ) -> SessionAlertStats:
        """Compute aggregate alert statistics for one session or across all sessions."""
        conn = self._require_conn()
        query = (
            "SELECT "
            "COUNT(*), "
            "COALESCE(SUM(CASE WHEN alert_level = ? THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(CASE WHEN alert_level = ? THEN 1 ELSE 0 END), 0), "
            "MIN(distance_m), "
            "MIN(ttc_sec) "
            "FROM alert_events"
        )
        params: list[object] = [AlertLevel.WARNING.value, AlertLevel.DANGER.value]
        if session_id is not None:
            query += " WHERE session_id = ?"
            params.append(validate_session_id(session_id))

        try:
            row = conn.execute(query, params).fetchone()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to compute session statistics: {exc}") from exc

        if row is None or int(row[0]) == 0:
            return SessionAlertStats(
                total_events=0,
                warning_events=0,
                danger_events=0,
                min_distance_m=None,
                min_ttc_sec=None,
            )

        try:
            min_dist = float(row[3]) if row[3] is not None and math.isfinite(float(row[3])) else None
            min_ttc = float(row[4]) if row[4] is not None and math.isfinite(float(row[4])) else None
            return SessionAlertStats(
                total_events=int(row[0]),
                warning_events=int(row[1]),
                danger_events=int(row[2]),
                min_distance_m=min_dist,
                min_ttc_sec=min_ttc,
            )
        except (TypeError, ValueError) as exc:
            raise StorageError(f"Corrupt aggregate statistics row in SQLite: {exc}") from exc

    def list_sessions(self) -> list[str]:
        """List distinct session IDs ordered by most recent alert."""
        conn = self._require_conn()
        try:
            rows = conn.execute(
                "SELECT session_id FROM alert_events GROUP BY session_id ORDER BY MAX(id) DESC"
            ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list sessions: {exc}") from exc
        return [str(row[0]) for row in rows]

    def _write_csv_stream(
        self,
        stream: io.TextIOBase,
        *,
        session_id: Optional[str] = None,
        alert_level: Optional[AlertLevel] = None,
    ) -> None:
        """Stream matching records in chronological (id ASC) order directly into a CSV writer."""
        conn = self._require_conn()
        if alert_level is not None and not isinstance(alert_level, AlertLevel):
            raise StorageError(f"alert_level must be an AlertLevel enum, got {alert_level!r}.")

        clauses: list[str] = []
        params: list[object] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(validate_session_id(session_id))
        if alert_level is not None:
            clauses.append("alert_level = ?")
            params.append(alert_level.value)

        query = (
            "SELECT id, session_id, created_at_utc, video_name, frame_index, timestamp_sec, "
            "track_id, vehicle_class, alert_level, distance_m, relative_velocity_mps, ttc_sec, snapshot_path "
            "FROM alert_events"
        )
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id ASC"

        writer = csv.DictWriter(stream, fieldnames=list(CSV_FIELDNAMES))
        writer.writeheader()
        try:
            cursor = conn.execute(query, params)
            for row in cursor:
                rec = _row_to_record(row)
                writer.writerow(
                    {
                        "record_id": rec.record_id,
                        "session_id": sanitize_csv_text(rec.session_id),
                        "created_at_utc": sanitize_csv_text(rec.created_at_utc),
                        "video_name": sanitize_csv_text(rec.video_name),
                        "frame_index": rec.frame_index,
                        "timestamp_sec": rec.timestamp_sec,
                        "track_id": rec.track_id,
                        "vehicle_class": sanitize_csv_text(rec.vehicle_class.value),
                        "alert_level": sanitize_csv_text(rec.alert_level.value),
                        "distance_m": rec.distance_m,
                        "relative_velocity_mps": rec.relative_velocity_mps,
                        "ttc_sec": "" if rec.ttc_sec is None else rec.ttc_sec,
                        "snapshot_path": sanitize_csv_text(rec.snapshot_path),
                    }
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to stream alert events for CSV export: {exc}") from exc

    @staticmethod
    def empty_csv_string() -> str:
        """Return a valid header-only UTF-8 CSV string matching export_csv_string()."""
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(CSV_FIELDNAMES))
        writer.writeheader()
        return buffer.getvalue()

    def export_csv_string(
        self,
        *,
        session_id: Optional[str] = None,
        alert_level: Optional[AlertLevel] = None,
    ) -> str:
        """Serialize matching alert records to a UTF-8 CSV string with formula neutralization."""
        buffer = io.StringIO()
        self._write_csv_stream(buffer, session_id=session_id, alert_level=alert_level)
        return buffer.getvalue()

    def export_csv(
        self,
        output_path: Union[str, Path],
        *,
        session_id: Optional[str] = None,
        alert_level: Optional[AlertLevel] = None,
    ) -> Path:
        """Atomically stream matching alert records directly to a CSV file on disk in O(1) memory."""
        self.ensure_open()
        dest = _validate_path_arg(output_path, "output_path")
        try:
            if dest.is_dir():
                raise StorageError(f"output_path points to a directory: {dest}")
        except OSError as exc:
            raise StorageError(f"Invalid output_path {dest}: {exc}") from exc

        # Validate filters upfront before creating temporary output file
        if session_id is not None:
            validate_session_id(session_id)
        if alert_level is not None and not isinstance(alert_level, AlertLevel):
            raise StorageError(f"alert_level must be an AlertLevel enum, got {alert_level!r}.")

        tmp_path: Optional[Path] = None
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=str(dest.parent),
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_handle:
                tmp_path = Path(tmp_handle.name)
                self._write_csv_stream(tmp_handle, session_id=session_id, alert_level=alert_level)
            os.replace(str(tmp_path), str(dest))
        except Exception as exc:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if isinstance(exc, StorageError):
                raise
            raise StorageError(f"Failed to export CSV to {dest}: {exc}") from exc
        return dest

    def close(self) -> None:
        if not self._closed and self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
                self._closed = True

    def __enter__(self) -> AlertEventStore:
        self.ensure_open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
