import pytest

from app import mission_executor, missions


@pytest.fixture
def isolated_missions(monkeypatch, tmp_path):
    monkeypatch.setattr(missions, "DB_PATH", tmp_path / "planning.db")
    missions.initialize_mission_tables()


def _plan(monkeypatch, response):
    monkeypatch.setattr(mission_executor, "_ollama_json", lambda messages: response)


def test_ready_plan_is_saved_with_assumptions(isolated_missions, monkeypatch):
    _plan(monkeypatch, {
        "status": "ready",
        "title": "Calculate total",
        "assumptions": ["All quantities use the same unit."],
        "clarifying_questions": [],
        "unsupported_capabilities": [],
        "steps": [
            {"title": "Calculate total", "description": "Calculate 12 * 150."}
        ],
    })

    mission = mission_executor.plan_mission("Calculate 12 times 150")
    assert mission["status"] == "pending"
    assert mission["planning_assumptions"] == [
        "All quantities use the same unit."
    ]
    assert len(mission["steps"]) == 1


def test_missing_essential_information_requests_clarification_without_saving(
    isolated_missions, monkeypatch
):
    _plan(monkeypatch, {
        "status": "needs_clarification",
        "title": "",
        "assumptions": [],
        "clarifying_questions": ["Which date range should I use?"],
        "unsupported_capabilities": [],
        "steps": [],
    })

    with pytest.raises(mission_executor.MissionPlanningError) as error:
        mission_executor.plan_mission("Analyze my performance")

    assert error.value.code == "clarification_required"
    assert error.value.details == ["Which date range should I use?"]
    assert missions.list_missions() == []


def test_unavailable_capability_is_rejected_without_saving(
    isolated_missions, monkeypatch
):
    _plan(monkeypatch, {
        "status": "unsupported",
        "title": "",
        "assumptions": [],
        "clarifying_questions": [],
        "unsupported_capabilities": ["Directly edit files on my laptop"],
        "steps": [],
    })

    with pytest.raises(mission_executor.MissionPlanningError) as error:
        mission_executor.plan_mission("Edit a file on my laptop")

    assert error.value.code == "unsupported_goal"
    assert error.value.details == [
        "local file-system access and file management"
    ]
    assert missions.list_missions() == []


def test_ready_plan_rejects_duplicate_steps_instead_of_silently_dropping_them(
    isolated_missions, monkeypatch
):
    _plan(monkeypatch, {
        "status": "ready",
        "title": "Duplicate plan",
        "assumptions": [],
        "clarifying_questions": [],
        "unsupported_capabilities": [],
        "steps": [
            {"title": "Search", "description": "Search for sources."},
            {"title": " Search ", "description": " Search for sources. "},
        ],
    })

    with pytest.raises(mission_executor.MissionExecutionError, match="duplicate"):
        mission_executor.plan_mission("Research a topic")

    assert missions.list_missions() == []


@pytest.mark.parametrize("bad_response", [
    {},
    {"status": "ready", "title": "No steps", "steps": []},
])
def test_invalid_planner_contract_fails_closed(
    isolated_missions, monkeypatch, bad_response
):
    _plan(monkeypatch, bad_response)

    with pytest.raises(mission_executor.MissionExecutionError):
        mission_executor.plan_mission("Do something")

    assert missions.list_missions() == []

def test_missing_clarification_question_uses_safe_fallback_without_saving(
    isolated_missions, monkeypatch
):
    _plan(monkeypatch, {
        "status": "needs_clarification",
        "title": "",
        "clarifying_questions": [],
        "steps": [],
    })

    with pytest.raises(mission_executor.MissionPlanningError) as error:
        mission_executor.plan_mission("Analyze my performance")

    assert error.value.code == "clarification_required"
    assert error.value.details == [
        "What specific aspect of your performance should I analyze, "
        "and what data or time period should I use?"
    ]
    assert missions.list_missions() == []


def test_malformed_clarification_entries_are_filtered(
    isolated_missions, monkeypatch
):
    _plan(monkeypatch, {
        "status": "needs_clarification",
        "clarifying_questions": [None, "  ", "Which semester should I analyze?"],
        "steps": [],
    })

    with pytest.raises(mission_executor.MissionPlanningError) as error:
        mission_executor.plan_mission("Analyze my academic performance")

    assert error.value.code == "clarification_required"
    assert error.value.details == ["Which semester should I analyze?"]
    assert missions.list_missions() == []




def test_local_file_management_is_rejected_before_model_clarification(
    isolated_missions, monkeypatch
):
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda messages: pytest.fail("Planner must not run after capability preflight"),
    )

    with pytest.raises(mission_executor.MissionPlanningError) as error:
        mission_executor.plan_mission(
            "Open my laptop's file explorer, inspect every file on my computer, "
            "identify duplicate files, delete unnecessary duplicates, and "
            "organize the remaining files into folders."
        )

    assert error.value.code == "unsupported_goal"
    assert error.value.details == [
        "local file-system access and file management"
    ]
    assert missions.list_missions() == []


def test_file_capability_preflight_respects_registered_file_tool(
    isolated_missions, monkeypatch
):
    monkeypatch.setattr(
        mission_executor,
        "list_tools",
        lambda: [
            {
                "name": "local_file_manager",
                "description": (
                    "Read, inspect, move, delete, and organize local files "
                    "and folders on the user's computer."
                ),
            }
        ],
    )
    _plan(monkeypatch, {
        "status": "needs_clarification",
        "title": "",
        "assumptions": [],
        "clarifying_questions": ["Which folders should be included?"],
        "unsupported_capabilities": [],
        "steps": [],
    })

    with pytest.raises(mission_executor.MissionPlanningError) as error:
        mission_executor.plan_mission(
            "Inspect files on my computer and organize them into folders."
        )

    # The deterministic gate allows the request through because a matching
    # capability is registered; the planner can then ask task-specific questions.
    assert error.value.code == "clarification_required"
    assert error.value.details == ["Which folders should be included?"]
    assert missions.list_missions() == []
