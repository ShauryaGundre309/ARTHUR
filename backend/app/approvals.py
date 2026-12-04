"""Persistent, one-time human approval requests for A.R.T.H.U.R."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.security import record_audit_event

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "arthur_memory.db"
DEFAULT_TTL_SECONDS = 600
MAX_TTL_SECONDS = 3600


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Stored approval timestamps must include a timezone.")
    return parsed.astimezone(timezone.utc)


@contextmanager
def _connection():
    connection = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 10000")
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
    finally:
        connection.close()


def initialize_approval_tables() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with _connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS approval_requests (
                id TEXT PRIMARY KEY,
                tool_name TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN (
                    'pending', 'approved', 'rejected', 'expired', 'consumed'
                )),
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                decided_at TEXT,
                consumed_at TEXT,
                execution_mode TEXT NOT NULL DEFAULT 'direct'
            )
        """)
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(approval_requests)")}
        if "execution_mode" not in columns:
            connection.execute(
                "ALTER TABLE approval_requests ADD COLUMN execution_mode TEXT NOT NULL DEFAULT 'direct'"
            )
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_approval_status_expiry
            ON approval_requests(status, expires_at)
        """)


def _public_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "tool_name": row["tool_name"],
        "arguments": json.loads(row["arguments_json"]),
        "status": row["status"],
        "created_at": row["created_at"],
        "expires_at": row["expires_at"],
        "decided_at": row["decided_at"],
        "consumed_at": row["consumed_at"],
        "execution_mode": row["execution_mode"],
    }


def create_approval_request(
    tool_name: str,
    arguments: dict[str, Any],
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    execution_mode: str = "direct",
) -> dict[str, Any]:
    """Persist the exact proposed call and its authorized execution path."""
    if not isinstance(tool_name, str) or not tool_name.strip() or len(tool_name) > 100:
        raise ValueError("A valid tool name is required.")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object.")
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int):
        raise ValueError("Approval lifetime must be an integer.")
    if not 1 <= ttl_seconds <= MAX_TTL_SECONDS:
        raise ValueError(f"Approval lifetime must be between 1 and {MAX_TTL_SECONDS} seconds.")
    if execution_mode not in {"direct", "mission"}:
        raise ValueError("Execution mode must be 'direct' or 'mission'.")

    try:
        arguments_json = json.dumps(
            arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Tool arguments must be JSON-serializable.") from exc

    now = _now()
    request_id = str(uuid4())
    created_at = now.isoformat()
    expires_at = (now + timedelta(seconds=ttl_seconds)).isoformat()

    with _connection() as connection:
        connection.execute(
            """INSERT INTO approval_requests
               (id, tool_name, arguments_json, status, created_at, expires_at, execution_mode)
               VALUES (?, ?, ?, 'pending', ?, ?, ?)""",
            (request_id, tool_name.strip(), arguments_json, created_at, expires_at, execution_mode),
        )

    try:
        record_audit_event(
            tool_name=tool_name.strip(), outcome="approval_requested",
            duration_ms=0, argument_keys=sorted(arguments.keys()),
        )
    except OSError:
        pass

    return get_approval_request(request_id)


def get_approval_request(request_id: str) -> dict[str, Any] | None:
    expired_tool = None
    expired_keys: list[str] = []

    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT * FROM approval_requests WHERE id = ?", (request_id,)
        ).fetchone()

        if (
            row is not None
            and row["status"] == "pending"
            and _parse_time(row["expires_at"]) <= _now()
        ):
            expired_tool = row["tool_name"]
            expired_keys = list(json.loads(row["arguments_json"]))
            connection.execute(
                """UPDATE approval_requests SET status = 'expired'
                   WHERE id = ? AND status = 'pending'""",
                (request_id,),
            )
            row = connection.execute(
                "SELECT * FROM approval_requests WHERE id = ?", (request_id,)
            ).fetchone()

        connection.commit()

    if expired_tool is not None:
        try:
            record_audit_event(
                tool_name=expired_tool,
                outcome="approval_expired",
                duration_ms=0,
                argument_keys=expired_keys,
            )
        except OSError:
            pass

    return _public_record(row) if row else None


def list_approval_requests(
    status: str | None = "pending", limit: int = 50
) -> list[dict[str, Any]]:
    if status not in {None, "pending", "approved", "rejected", "expired", "consumed"}:
        raise ValueError("Invalid approval status filter.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError("Limit must be between 1 and 200.")

    with _connection() as connection:
        if status is None:
            rows = connection.execute(
                "SELECT * FROM approval_requests ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = connection.execute(
                """SELECT * FROM approval_requests WHERE status = ?
                   ORDER BY created_at DESC LIMIT ?""",
                (status, limit),
            ).fetchall()
    return [_public_record(row) for row in rows]


def decide_approval_request(request_id: str, decision: str) -> dict[str, Any]:
    """Approve or reject a pending, unexpired request exactly once."""
    if decision not in {"approve", "reject"}:
        raise ValueError("Decision must be 'approve' or 'reject'.")

    now = _now()
    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT * FROM approval_requests WHERE id = ?", (request_id,)
        ).fetchone()
        if row is None:
            connection.rollback()
            raise LookupError("Approval request not found.")
        if row["status"] != "pending":
            connection.rollback()
            raise ValueError(f"Approval request is already {row['status']}.")
        if _parse_time(row["expires_at"]) <= now:
            connection.execute(
                "UPDATE approval_requests SET status = 'expired' WHERE id = ? AND status = 'pending'",
                (request_id,),
            )
            connection.commit()
            try:
                record_audit_event(tool_name=row["tool_name"], outcome="approval_expired",
                                   duration_ms=0, argument_keys=list(json.loads(row["arguments_json"])))
            except OSError:
                pass
            raise ValueError("Approval request has expired.")

        new_status = "approved" if decision == "approve" else "rejected"
        connection.execute(
            """UPDATE approval_requests SET status = ?, decided_at = ?
               WHERE id = ? AND status = 'pending'""",
            (new_status, now.isoformat(), request_id),
        )
        updated = connection.execute(
            "SELECT * FROM approval_requests WHERE id = ?", (request_id,)
        ).fetchone()
        connection.commit()

    try:
        record_audit_event(
            tool_name=updated["tool_name"],
            outcome=("approval_approved" if decision == "approve" else "approval_rejected"),
            duration_ms=0,
            argument_keys=list(json.loads(updated["arguments_json"])),
        )
    except OSError:
        pass
    return _public_record(updated)


def consume_approved_request(request_id: str) -> dict[str, Any]:
    """Atomically consume an approval once and return its immutable call data."""
    now = _now()
    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT * FROM approval_requests WHERE id = ?", (request_id,)
        ).fetchone()
        if row is None:
            connection.rollback()
            raise LookupError("Approval request not found.")
        if row["status"] != "approved":
            connection.rollback()
            raise ValueError("Approval request is not approved or was already used.")
        if _parse_time(row["expires_at"]) <= now:
            connection.execute(
                "UPDATE approval_requests SET status = 'expired' WHERE id = ? AND status = 'approved'",
                (request_id,),
            )
            connection.commit()
            try:
                record_audit_event(tool_name=row["tool_name"], outcome="approval_expired",
                                   duration_ms=0, argument_keys=list(json.loads(row["arguments_json"])))
            except OSError:
                pass
            raise ValueError("Approval request has expired.")

        connection.execute(
            """UPDATE approval_requests SET status = 'consumed', consumed_at = ?
               WHERE id = ? AND status = 'approved'""",
            (now.isoformat(), request_id),
        )
        updated = connection.execute(
            "SELECT * FROM approval_requests WHERE id = ?", (request_id,)
        ).fetchone()
        connection.commit()

    return _public_record(updated)
