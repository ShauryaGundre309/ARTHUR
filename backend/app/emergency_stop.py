"""Persistent emergency stop for all registered tool execution."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.security import record_audit_event

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "arthur_memory.db"
_EXECUTION_LOCK = threading.RLock()


class EmergencyStopActive(PermissionError):
    """Raised when execution is blocked by the emergency stop."""


def initialize_emergency_stop() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH, timeout=10) as connection:
        connection.execute("PRAGMA busy_timeout = 10000")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS emergency_stop (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                active INTEGER NOT NULL CHECK (active IN (0, 1)),
                updated_at TEXT NOT NULL
            )
        """)
        connection.execute(
            """INSERT OR IGNORE INTO emergency_stop (id, active, updated_at)
               VALUES (1, 0, ?)""",
            (_now(),),
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_active() -> bool:
    initialize_emergency_stop()
    with sqlite3.connect(DB_PATH, timeout=10) as connection:
        row = connection.execute(
            "SELECT active FROM emergency_stop WHERE id = 1"
        ).fetchone()
    return bool(row[0]) if row else True


def is_emergency_stop_active() -> bool:
    with _EXECUTION_LOCK:
        return _read_active()


def ensure_execution_allowed() -> None:
    if _read_active():
        raise EmergencyStopActive(
            "Emergency stop is active. Tool execution is blocked until it is released."
        )


@contextmanager
def execution_guard():
    """Serialize tool execution against stop activation and release."""
    with _EXECUTION_LOCK:
        ensure_execution_allowed()
        yield


def activate_emergency_stop() -> dict:
    with _EXECUTION_LOCK:
        initialize_emergency_stop()
        with sqlite3.connect(DB_PATH, timeout=10) as connection:
            connection.execute(
                "UPDATE emergency_stop SET active = 1, updated_at = ? WHERE id = 1",
                (_now(),),
            )
    record_audit_event(
        tool_name="emergency_stop",
        outcome="activated",
        duration_ms=0,
    )
    return get_emergency_stop_status()


def deactivate_emergency_stop() -> dict:
    with _EXECUTION_LOCK:
        initialize_emergency_stop()
        with sqlite3.connect(DB_PATH, timeout=10) as connection:
            connection.execute(
                "UPDATE emergency_stop SET active = 0, updated_at = ? WHERE id = 1",
                (_now(),),
            )
    record_audit_event(
        tool_name="emergency_stop",
        outcome="deactivated",
        duration_ms=0,
    )
    return get_emergency_stop_status()


def get_emergency_stop_status() -> dict:
    initialize_emergency_stop()
    with sqlite3.connect(DB_PATH, timeout=10) as connection:
        row = connection.execute(
            "SELECT active, updated_at FROM emergency_stop WHERE id = 1"
        ).fetchone()
    return {"active": bool(row[0]), "updated_at": row[1]}
