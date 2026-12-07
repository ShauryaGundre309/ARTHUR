
"""Persistent mission and step lifecycle management for ARTHUR."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "arthur_memory.db"

MISSION_STATUSES = {
    "pending", "running", "paused", "completed", "failed", "cancelled"
}
STEP_STATUSES = {
    "pending", "running", "completed", "failed", "skipped"
}


@contextmanager
def _connection():
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row

    try:
        connection.execute("PRAGMA busy_timeout = 10000")
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_mission_tables():
    """Create mission tables while preserving existing database tables."""
    with _connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS missions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                goal TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(status IN (
                        'pending', 'running', 'paused',
                        'completed', 'failed', 'cancelled'
                    )),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS mission_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mission_id TEXT NOT NULL,
                position INTEGER NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                dependencies_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(status IN (
                        'pending', 'running', 'completed',
                        'failed', 'skipped'
                    )),
                result TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(mission_id, position),
                FOREIGN KEY(mission_id)
                    REFERENCES missions(id) ON DELETE CASCADE
            )
        """)

        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(mission_steps)")
        }
        if "dependencies_json" not in columns:
            connection.execute(
                "ALTER TABLE mission_steps ADD COLUMN dependencies_json TEXT NOT NULL DEFAULT '[]'"
            )
            # Preserve the old executor's strict positional ordering for all
            # missions created before dependency-aware planning existed.
            mission_rows = connection.execute(
                "SELECT DISTINCT mission_id FROM mission_steps"
            ).fetchall()
            for mission_row in mission_rows:
                step_rows = connection.execute(
                    "SELECT position FROM mission_steps WHERE mission_id = ? ORDER BY position",
                    (mission_row["mission_id"],),
                ).fetchall()
                for step_row in step_rows:
                    position = step_row["position"]
                    dependencies = list(range(1, position))
                    connection.execute(
                        """UPDATE mission_steps SET dependencies_json = ?
                           WHERE mission_id = ? AND position = ?""",
                        (
                            json.dumps(dependencies),
                            mission_row["mission_id"],
                            position,
                        ),
                    )

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_missions_updated
            ON missions(updated_at DESC)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_mission_steps_order
            ON mission_steps(mission_id, position)
        """)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _get_mission(connection, mission_id):
    row = connection.execute(
        "SELECT * FROM missions WHERE id = ?",
        (mission_id,),
    ).fetchone()

    if row is None:
        return None

    mission = dict(row)

    steps = connection.execute(
        """SELECT id, position, title, description, dependencies_json, status,
                  result, error, created_at, updated_at
           FROM mission_steps
           WHERE mission_id = ?
           ORDER BY position""",
        (mission_id,),
    ).fetchall()

    mission["steps"] = []
    for row in steps:
        step = dict(row)
        raw_dependencies = step.pop("dependencies_json", "[]")
        try:
            step["depends_on"] = json.loads(raw_dependencies or "[]")
        except (TypeError, ValueError):
            raise ValueError("A saved mission step has invalid dependency data.")
        mission["steps"].append(step)
    return mission


def create_mission(title, goal, steps):
    title = title.strip()
    goal = goal.strip()

    if not title:
        raise ValueError("Mission title cannot be empty.")

    if not goal:
        raise ValueError("Mission goal cannot be empty.")

    if not isinstance(steps, list) or not steps:
        raise ValueError("Provide at least one mission step.")

    if len(steps) > 50:
        raise ValueError("A mission can contain at most 50 steps.")

    cleaned_steps = []
    dependency_lists = []

    for position, item in enumerate(steps, start=1):
        if not isinstance(item, dict):
            raise ValueError("Each step must be an object.")

        step_title = str(item.get("title", "")).strip()
        description = str(item.get("description", "")).strip()
        dependencies = item.get("depends_on")

        if not step_title:
            raise ValueError("Every step must have a title.")

        if len(step_title) > 200 or len(description) > 2000:
            raise ValueError("A step title or description is too long.")

        # Omitted dependencies retain the legacy sequential behaviour.
        if dependencies is None:
            dependencies = list(range(1, position))
        if not isinstance(dependencies, list):
            raise ValueError("Step dependencies must be a list of step positions.")
        if any(type(value) is not int for value in dependencies):
            raise ValueError("Step dependencies must contain integer step positions.")
        if len(dependencies) != len(set(dependencies)):
            raise ValueError("A step cannot depend on the same step more than once.")
        if any(value < 1 or value > len(steps) for value in dependencies):
            raise ValueError("A step dependency references a missing step position.")
        if position in dependencies:
            raise ValueError("A step cannot depend on itself.")

        cleaned_steps.append((step_title, description))
        dependency_lists.append(dependencies)

    # A depth-first traversal rejects cycles before anything is persisted.
    visiting = set()
    visited = set()

    def visit(position):
        if position in visiting:
            raise ValueError("Mission step dependencies contain a cycle.")
        if position in visited:
            return
        visiting.add(position)
        for dependency in dependency_lists[position - 1]:
            visit(dependency)
        visiting.remove(position)
        visited.add(position)

    for position in range(1, len(steps) + 1):
        visit(position)

    mission_id = str(uuid4())
    now = _now()

    with _connection() as connection:
        connection.execute(
            """INSERT INTO missions
               (id, title, goal, status, created_at, updated_at)
               VALUES (?, ?, ?, 'pending', ?, ?)""",
            (mission_id, title[:200], goal[:4000], now, now),
        )

        for position, (step_title, description) in enumerate(
            cleaned_steps, start=1
        ):
            connection.execute(
                """INSERT INTO mission_steps
                   (mission_id, position, title, description, dependencies_json,
                    status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)""",
                (
                    mission_id,
                    position,
                    step_title,
                    description,
                    json.dumps(dependency_lists[position - 1]),
                    now,
                    now,
                ),
            )

        return _get_mission(connection, mission_id)


def get_mission(mission_id):
    with _connection() as connection:
        return _get_mission(connection, mission_id)


def list_missions(limit=50):
    with _connection() as connection:
        rows = connection.execute(
            """SELECT id FROM missions
               ORDER BY updated_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()

        return [
            _get_mission(connection, row["id"])
            for row in rows
        ]


def claim_mission_for_execution(mission_id):
    """Atomically claim a pending/paused mission for a single executor."""
    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        mission = _get_mission(connection, mission_id)
        if mission is None:
            return None
        if mission["status"] not in {"pending", "paused"}:
            raise ValueError(
                "Only pending or paused missions can be claimed for execution."
            )
        if any(step["status"] == "running" for step in mission["steps"]):
            raise ValueError(
                "This mission has an interrupted running step; resolve it before resuming."
            )
        if any(step["status"] == "failed" for step in mission["steps"]):
            raise ValueError(
                "This mission contains a failed step and cannot currently resume."
            )
        cursor = connection.execute(
            """UPDATE missions SET status = 'running', updated_at = ?
               WHERE id = ? AND status IN ('pending', 'paused')""",
            (_now(), mission_id),
        )
        if cursor.rowcount != 1:
            raise ValueError("Another request already claimed this mission.")
        return _get_mission(connection, mission_id)


def cancel_mission(mission_id):
    """Cancel only a mission that is not actively executing."""
    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        mission = _get_mission(connection, mission_id)
        if mission is None:
            return None
        if mission["status"] not in {"pending", "paused"}:
            raise ValueError(
                "Only pending or paused missions can be cancelled directly. "
                "Stop active execution first."
            )
        connection.execute(
            "UPDATE missions SET status = 'cancelled', updated_at = ? WHERE id = ?",
            (_now(), mission_id),
        )
        return _get_mission(connection, mission_id)


def change_mission_status(mission_id, new_status):
    if new_status not in MISSION_STATUSES:
        raise ValueError("Invalid mission status.")

    allowed = {
        "pending": {"running", "cancelled"},
        "running": {"paused", "completed", "failed", "cancelled"},
        "paused": {"running", "cancelled"},
        "completed": set(),
        "failed": set(),
        "cancelled": set(),
    }

    with _connection() as connection:
        mission = _get_mission(connection, mission_id)

        if mission is None:
            return None

        old_status = mission["status"]

        if new_status == old_status:
            return mission

        if new_status not in allowed[old_status]:
            raise ValueError(
                f"Cannot change mission status from "
                f"'{old_status}' to '{new_status}'."
            )

        if new_status == "completed":
            incomplete = connection.execute(
                """SELECT COUNT(*) AS count FROM mission_steps
                   WHERE mission_id = ? AND status != 'completed'""",
                (mission_id,),
            ).fetchone()["count"]

            if incomplete:
                raise ValueError(
                    "Complete every step before completing the mission."
                )

        connection.execute(
            """UPDATE missions SET status = ?, updated_at = ?
               WHERE id = ?""",
            (new_status, _now(), mission_id),
        )

        return _get_mission(connection, mission_id)


def change_step_status(
    mission_id,
    step_id,
    new_status,
    result=None,
    error=None,
):
    if new_status not in STEP_STATUSES:
        raise ValueError("Invalid step status.")

    with _connection() as connection:
        mission = _get_mission(connection, mission_id)

        if mission is None:
            return None

        if mission["status"] != "running":
            raise ValueError(
                "Steps can only be updated while the mission is running."
            )

        step = connection.execute(
            """SELECT * FROM mission_steps
               WHERE id = ? AND mission_id = ?""",
            (step_id, mission_id),
        ).fetchone()

        if step is None:
            return None

        current_status = step["status"]

        if current_status in {"completed", "failed", "skipped"}:
            if current_status == new_status:
                return _get_mission(connection, mission_id)

            raise ValueError(
                "A terminal step cannot be changed to another status."
            )

        if new_status == "running":
            dependencies = json.loads(step["dependencies_json"] or "[]")
            if dependencies:
                placeholders = ",".join("?" for _ in dependencies)
                dependency_rows = connection.execute(
                    f"""SELECT position, status FROM mission_steps
                        WHERE mission_id = ? AND position IN ({placeholders})""",
                    (mission_id, *dependencies),
                ).fetchall()
                completed_positions = {
                    row["position"]
                    for row in dependency_rows
                    if row["status"] == "completed"
                }
                if completed_positions != set(dependencies):
                    raise ValueError(
                        "Complete every dependency before starting this step."
                    )

        now = _now()

        connection.execute(
            """UPDATE mission_steps
               SET status = ?, result = ?, error = ?, updated_at = ?
               WHERE id = ? AND mission_id = ?""",
            (
                new_status,
                result[:5000] if isinstance(result, str) else result,
                error[:2000] if isinstance(error, str) else error,
                now,
                step_id,
                mission_id,
            ),
        )

        connection.execute(
            "UPDATE missions SET updated_at = ? WHERE id = ?",
            (now, mission_id),
        )

        return _get_mission(connection, mission_id)


def pause_running_missions():
    """Pause every mission currently marked as running."""
    with _connection() as connection:
        now = _now()
        cursor = connection.execute(
            "UPDATE missions SET status = 'paused', updated_at = ? WHERE status = 'running'",
            (now,),
        )
        return cursor.rowcount



def recover_interrupted_missions():
    """Pause missions left running by a process crash; never replay active steps."""
    with _connection() as connection:
        rows = connection.execute(
            "SELECT id FROM missions WHERE status = 'running' ORDER BY updated_at"
        ).fetchall()
        if not rows:
            return []
        now = _now()
        mission_ids = [row["id"] for row in rows]
        connection.execute(
            "UPDATE missions SET status = 'paused', updated_at = ? WHERE status = 'running'",
            (now,),
        )
        return mission_ids


def list_missions_needing_recovery(limit=50):
    """List paused missions containing a step whose execution was interrupted."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100.")
    with _connection() as connection:
        rows = connection.execute(
            """SELECT DISTINCT m.id FROM missions m
               JOIN mission_steps s ON s.mission_id = m.id
               WHERE m.status = 'paused' AND s.status = 'running'
               ORDER BY m.updated_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [_get_mission(connection, row["id"]) for row in rows]
