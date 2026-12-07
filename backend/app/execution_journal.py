"""Durable execution-attempt journal for A.R.T.H.U.R. tools.

Only argument keys and a one-way fingerprint are stored; raw argument values
and tool outputs are deliberately excluded from this operational journal.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "arthur_memory.db"
ATTEMPT_STATUSES = {"started", "succeeded", "failed", "interrupted"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA busy_timeout = 10000")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_execution_journal() -> None:
    """Create the journal without altering existing application tables."""
    with _connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS execution_attempts (
                id TEXT PRIMARY KEY,
                mission_id TEXT,
                step_id INTEGER,
                tool_name TEXT NOT NULL,
                argument_keys_json TEXT NOT NULL,
                arguments_sha256 TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN (
                    'started', 'succeeded', 'failed', 'interrupted'
                )),
                started_at TEXT NOT NULL,
                finished_at TEXT,
                error_type TEXT,
                interruption_reason TEXT,
                resolution TEXT,
                resolution_note TEXT,
                resolved_at TEXT
            )
        """)
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(execution_attempts)"
            ).fetchall()
        }
        for column, definition in (
            ("resolution", "TEXT"),
            ("resolution_note", "TEXT"),
            ("resolved_at", "TEXT"),
        ):
            if column not in columns:
                connection.execute(
                    f"ALTER TABLE execution_attempts ADD COLUMN {column} {definition}"
                )
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_execution_attempts_started
            ON execution_attempts(status, started_at)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_execution_attempts_mission
            ON execution_attempts(mission_id, step_id, started_at)
        """)


def _public_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "mission_id": row["mission_id"],
        "step_id": row["step_id"],
        "tool_name": row["tool_name"],
        "argument_keys": json.loads(row["argument_keys_json"]),
        "arguments_sha256": row["arguments_sha256"],
        "status": row["status"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "error_type": row["error_type"],
        "interruption_reason": row["interruption_reason"],
        "resolution": row["resolution"],
        "resolution_note": row["resolution_note"],
        "resolved_at": row["resolved_at"],
    }


def start_execution_attempt(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    mission_id: str | None = None,
    step_id: int | None = None,
) -> dict[str, Any]:
    """Persist a started marker before invoking a tool."""
    initialize_execution_journal()
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("A valid tool name is required.")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object.")
    if mission_id is not None and not isinstance(mission_id, str):
        raise ValueError("Mission ID must be a string.")
    if step_id is not None and (
        isinstance(step_id, bool) or not isinstance(step_id, int) or step_id < 1
    ):
        raise ValueError("Step ID must be a positive integer.")

    try:
        canonical = json.dumps(
            arguments, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Tool arguments must be JSON-serializable.") from exc

    attempt_id = str(uuid4())
    started_at = _now()
    keys = sorted(key for key in arguments if isinstance(key, str))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    with _connection() as connection:
        connection.execute(
            """INSERT INTO execution_attempts
               (id, mission_id, step_id, tool_name, argument_keys_json,
                arguments_sha256, status, started_at)
               VALUES (?, ?, ?, ?, ?, ?, 'started', ?)""",
            (
                attempt_id, mission_id, step_id, tool_name.strip(),
                json.dumps(keys), digest, started_at,
            ),
        )
        row = connection.execute(
            "SELECT * FROM execution_attempts WHERE id = ?", (attempt_id,)
        ).fetchone()
    return _public_record(row)


def finish_execution_attempt(
    attempt_id: str,
    status: str,
    *,
    error_type: str | None = None,
) -> dict[str, Any]:
    """Move a started attempt to one terminal state exactly once."""
    if status not in {"succeeded", "failed"}:
        raise ValueError("An attempt can finish only as succeeded or failed.")
    with _connection() as connection:
        cursor = connection.execute(
            """UPDATE execution_attempts
               SET status = ?, finished_at = ?, error_type = ?
               WHERE id = ? AND status = 'started'""",
            (status, _now(), error_type[:200] if isinstance(error_type, str) else None, attempt_id),
        )
        if cursor.rowcount != 1:
            raise ValueError("Execution attempt was not found or is no longer active.")
        row = connection.execute(
            "SELECT * FROM execution_attempts WHERE id = ?", (attempt_id,)
        ).fetchone()
    return _public_record(row)


def recover_interrupted_attempts() -> int:
    """Mark attempts left started by a previous process as interrupted."""
    with _connection() as connection:
        cursor = connection.execute(
            """UPDATE execution_attempts
               SET status = 'interrupted', finished_at = ?,
                   interruption_reason = 'process_restart'
               WHERE status = 'started'""",
            (_now(),),
        )
        return cursor.rowcount


def get_execution_attempt(attempt_id: str) -> dict[str, Any] | None:
    """Fetch one attempt by its opaque identifier."""
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM execution_attempts WHERE id = ?", (attempt_id,)
        ).fetchone()
    return _public_record(row) if row else None


def resolve_execution_attempt(
    attempt_id: str,
    decision: str,
    note: str,
    *,
    retry_safe: bool = False,
) -> dict[str, Any]:
    """Resolve an interrupted attempt or a successful call stranded mid-step.

    Mission-linked decisions update the step in the same SQLite transaction.
    A retry authorization resets the step to pending but never executes it.
    Successful attempts may be retried after either an interrupted running step
    or a failed verification step, but only with explicit human authorization
    and a tool policy that marks the operation retry-safe.
    """
    allowed = {"confirmed_completed", "confirmed_failed", "retry_authorized"}
    if decision not in allowed:
        raise ValueError("Invalid execution resolution decision.")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("A non-empty human resolution note is required.")
    note = note.strip()[:1000]
    if decision == "retry_authorized" and retry_safe is not True:
        raise PermissionError("This tool is not explicitly classified as safe to retry.")

    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM execution_attempts WHERE id = ?", (attempt_id,)
        ).fetchone()
        if row is None:
            raise LookupError("Execution attempt not found.")
        mission_id = row["mission_id"]
        step_id = row["step_id"]
        eligible_statuses = {"interrupted"}
        # A tool may have returned successfully before either a process crash
        # or a verifier failure. A successful tool call is not proof that the
        # mission step achieved its goal; retry requires human authorization
        # and a tool policy that marks the operation retry-safe.
        if mission_id is not None and step_id is not None:
            eligible_statuses.add("succeeded")
        if row["status"] not in eligible_statuses:
            raise ValueError(
                "Only interrupted attempts or successful mission-linked "
                "attempts can be resolved."
            )
        if row["resolution"] is not None:
            raise ValueError("This execution attempt has already been resolved.")
        if mission_id is not None:
            if step_id is None:
                raise ValueError("Mission-linked attempt is missing its step ID.")
            mission = connection.execute(
                "SELECT status FROM missions WHERE id = ?", (mission_id,)
            ).fetchone()
            if mission is None:
                raise LookupError("Linked mission not found.")
            step = connection.execute(
                """SELECT status, error FROM mission_steps
                   WHERE id = ? AND mission_id = ?""",
                (step_id, mission_id),
            ).fetchone()
            if step is None:
                raise LookupError("Linked mission step not found.")
            interrupted_recovery = (
                mission["status"] == "paused"
                and step["status"] == "running"
            )
            verification_retry = (
                decision == "retry_authorized"
                and row["status"] == "succeeded"
                and mission["status"] == "failed"
                and step["status"] == "failed"
            )
            if not interrupted_recovery and not verification_retry:
                raise ValueError(
                    "The linked mission and step are not in a supported "
                    "human-recovery state."
                )

            if verification_retry:
                other_incomplete = connection.execute(
                    """SELECT COUNT(*) AS count FROM mission_steps
                       WHERE mission_id = ? AND id != ?
                         AND status IN ('running', 'failed')""",
                    (mission_id, step_id),
                ).fetchone()["count"]
                if other_incomplete:
                    raise ValueError(
                        "Resolve other failed or interrupted mission steps first."
                    )

            now = _now()
            if decision == "confirmed_completed":
                if not interrupted_recovery:
                    raise ValueError(
                        "A failed verification step cannot be marked completed "
                        "through execution-attempt recovery."
                    )
                connection.execute(
                    """UPDATE mission_steps
                       SET status = 'completed', result = ?, error = NULL,
                           updated_at = ? WHERE id = ? AND mission_id = ?""",
                    (
                        json.dumps(
                            {"resolution": "human_confirmed_completed", "note": note},
                            ensure_ascii=False,
                        ),
                        now, step_id, mission_id,
                    ),
                )
            elif decision == "confirmed_failed":
                if not interrupted_recovery:
                    raise ValueError(
                        "A failed verification step can only be retried, "
                        "not resolved as an interrupted action."
                    )
                connection.execute(
                    """UPDATE mission_steps
                       SET status = 'failed', result = NULL, error = ?,
                           updated_at = ? WHERE id = ? AND mission_id = ?""",
                    (note, now, step_id, mission_id),
                )
                connection.execute(
                    """UPDATE missions SET status = 'failed', updated_at = ?
                       WHERE id = ? AND status = 'paused'""",
                    (now, mission_id),
                )
            else:
                connection.execute(
                    """UPDATE mission_steps
                       SET status = 'pending', result = NULL, error = NULL,
                           updated_at = ? WHERE id = ? AND mission_id = ?""",
                    (now, step_id, mission_id),
                )
                if verification_retry:
                    connection.execute(
                        """UPDATE missions SET status = 'paused', updated_at = ?
                           WHERE id = ? AND status = 'failed'""",
                        (now, mission_id),
                    )
            connection.execute(
                "UPDATE missions SET updated_at = ? WHERE id = ?",
                (now, mission_id),
            )

        now = _now()
        cursor = connection.execute(
            """UPDATE execution_attempts
               SET resolution = ?, resolution_note = ?, resolved_at = ?
               WHERE id = ? AND status IN ('interrupted', 'succeeded')
                 AND resolution IS NULL""",
            (decision, note, now, attempt_id),
        )
        if cursor.rowcount != 1:
            raise ValueError("This interrupted attempt has already been resolved.")
        saved = connection.execute(
            "SELECT * FROM execution_attempts WHERE id = ?", (attempt_id,)
        ).fetchone()
    return _public_record(saved)


def list_execution_attempts(
    *,
    status: str | None = None,
    mission_id: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return newest attempts with strict filters and bounded result size."""
    if status is not None and status not in ATTEMPT_STATUSES:
        raise ValueError("Invalid execution-attempt status filter.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError("Limit must be between 1 and 200.")

    clauses = []
    params: list[Any] = []
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    if mission_id is not None:
        if not isinstance(mission_id, str) or not mission_id.strip():
            raise ValueError("Mission ID filter must be a non-empty string.")
        clauses.append("mission_id = ?")
        params.append(mission_id)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)

    with _connection() as connection:
        rows = connection.execute(
            "SELECT * FROM execution_attempts" + where
            + " ORDER BY started_at DESC LIMIT ?",
            params,
        ).fetchall()
    return [_public_record(row) for row in rows]
