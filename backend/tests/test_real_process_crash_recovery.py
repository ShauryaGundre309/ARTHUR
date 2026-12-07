"""Real subprocess crash/restart coverage for mission execution recovery."""

import json
import os
from pathlib import Path
import subprocess
import sys


def _run_python(script: str, *, database: Path, marker: Path, backend_dir: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(backend_dir)
    env["ARTHUR_AUDIT_LOG_PATH"] = str(marker.with_suffix(".audit.jsonl"))
    return subprocess.run(
        [sys.executable, "-c", script, str(database), str(marker)],
        cwd=backend_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_real_process_crash_then_restart_preserves_unknown_action(
    tmp_path,
):
    backend_dir = Path(__file__).resolve().parents[1]
    database = tmp_path / "arthur-crash-recovery.db"
    marker = tmp_path / "external-side-effect.txt"

    crash_script = r"""
import asyncio
import os
import sys
from pathlib import Path

database = Path(sys.argv[1])
marker = Path(sys.argv[2])

from app import approvals, emergency_stop, execution_journal, main, memory, missions, tools

memory.DB_PATH = database
missions.DB_PATH = database
approvals.DB_PATH = database
emergency_stop.DB_PATH = database
execution_journal.DB_PATH = database
asyncio.run(main.startup())

mission = missions.create_mission(
    "Crash during tool execution",
    "Prove that an uncertain external action is never replayed automatically",
    [{"title": "Perform external action", "description": "This action may complete before process death"}],
)
missions.change_mission_status(mission["id"], "running")
missions.change_step_status(
    mission["id"], mission["steps"][0]["id"], "running"
)

def side_effect_then_crash(expression):
    with marker.open("a", encoding="utf-8") as handle:
        handle.write(expression + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os._exit(73)

tools.TOOLS["calculator"] = side_effect_then_crash
tools.execute_tool(
    "calculator",
    {"expression": "external-action-sentinel"},
    execution_mode="mission",
    mission_id=mission["id"],
    step_id=mission["steps"][0]["id"],
)

# Reaching this line means the crash simulation failed.
os._exit(99)
"""
    crashed = _run_python(
        crash_script, database=database, marker=marker, backend_dir=backend_dir
    )

    assert crashed.returncode == 73, (
        f"Crash child returned {crashed.returncode}. "
        f"stdout={crashed.stdout!r}; stderr={crashed.stderr!r}"
    )
    assert marker.read_text(encoding="utf-8").splitlines() == [
        "external-action-sentinel"
    ]

    restart_script = r"""
import asyncio
import json
import sys
from pathlib import Path

database = Path(sys.argv[1])
marker = Path(sys.argv[2])

from app import approvals, emergency_stop, execution_journal, main, memory, mission_executor, missions

memory.DB_PATH = database
missions.DB_PATH = database
approvals.DB_PATH = database
emergency_stop.DB_PATH = database
execution_journal.DB_PATH = database

# Capture durable in-flight records before invoking the actual app startup hook.
missions.initialize_mission_tables()
execution_journal.initialize_execution_journal()
started_before = len(
    execution_journal.list_execution_attempts(status="started", limit=10)
)
running_before = [
    item["id"] for item in missions.list_missions() if item["status"] == "running"
]

asyncio.run(main.startup())

# Startup should have converted every started attempt and running mission.
recovered_attempts = started_before
recovered_missions = [
    item["id"] for item in missions.list_missions_needing_recovery()
]

attempts = execution_journal.list_execution_attempts(
    status="interrupted", limit=10
)
mission_id = attempts[0]["mission_id"]
mission = missions.get_mission(mission_id)

try:
    mission_executor.execute_mission(mission_id)
except mission_executor.MissionExecutionError as exc:
    replay_blocked = "Automatic replay is blocked" in str(exc)
else:
    replay_blocked = False

# Startup recovery is idempotent; it must not manufacture new attempts.
second_attempt_recovery = execution_journal.recover_interrupted_attempts()
second_mission_recovery = missions.recover_interrupted_missions()

print(json.dumps({
    "recovered_attempts": recovered_attempts,
    "recovered_missions": recovered_missions,
    "running_before": running_before,
    "attempt_count": len(attempts),
    "attempt_status": attempts[0]["status"],
    "interruption_reason": attempts[0]["interruption_reason"],
    "mission_status": mission["status"],
    "step_status": mission["steps"][0]["status"],
    "replay_blocked": replay_blocked,
    "second_attempt_recovery": second_attempt_recovery,
    "second_mission_recovery": second_mission_recovery,
}))
"""
    restarted = _run_python(
        restart_script, database=database, marker=marker, backend_dir=backend_dir
    )
    assert restarted.returncode == 0, (
        f"Restart child failed with {restarted.returncode}. "
        f"stdout={restarted.stdout!r}; stderr={restarted.stderr!r}"
    )

    result = json.loads(restarted.stdout.strip().splitlines()[-1])
    assert result["recovered_attempts"] == 1
    assert len(result["recovered_missions"]) == 1
    assert result["recovered_missions"] == result["running_before"]
    assert result["attempt_count"] == 1
    assert result["attempt_status"] == "interrupted"
    assert result["interruption_reason"] == "process_restart"
    assert result["mission_status"] == "paused"
    assert result["step_status"] == "running"
    assert result["replay_blocked"] is True
    assert result["second_attempt_recovery"] == 0
    assert result["second_mission_recovery"] == []
    assert marker.read_text(encoding="utf-8").splitlines() == [
        "external-action-sentinel"
    ]
