"""Validation and execution tests for dependency-aware mission steps."""

import json
import sqlite3

import pytest

from app import emergency_stop, execution_journal, mission_executor, missions, tools


@pytest.fixture
def dependency_database(monkeypatch, tmp_path):
    database = tmp_path / "mission-dependencies.db"
    monkeypatch.setattr(missions, "DB_PATH", database)
    monkeypatch.setattr(execution_journal, "DB_PATH", database)
    monkeypatch.setattr(emergency_stop, "DB_PATH", database)
    monkeypatch.setenv("ARTHUR_AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl"))
    missions.initialize_mission_tables()
    execution_journal.initialize_execution_journal()
    emergency_stop.initialize_emergency_stop()
    yield database


def test_database_migration_preserves_existing_sequential_missions(
    monkeypatch, tmp_path
):
    database = tmp_path / "legacy-missions.db"
    monkeypatch.setattr(missions, "DB_PATH", database)
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE missions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            goal TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE mission_steps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mission_id TEXT NOT NULL,
            position INTEGER NOT NULL,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            result TEXT,
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(mission_id, position),
            FOREIGN KEY(mission_id) REFERENCES missions(id) ON DELETE CASCADE
        );
        INSERT INTO missions VALUES (
            'legacy-1', 'Legacy', 'Old mission', 'pending', 'now', 'now'
        );
        INSERT INTO mission_steps (
            mission_id, position, title, description, status, created_at, updated_at
        ) VALUES
            ('legacy-1', 1, 'First', '', 'pending', 'now', 'now'),
            ('legacy-1', 2, 'Second', '', 'pending', 'now', 'now'),
            ('legacy-1', 3, 'Third', '', 'pending', 'now', 'now');
        """
    )
    connection.commit()
    connection.close()

    missions.initialize_mission_tables()
    saved = missions.get_mission("legacy-1")

    assert [step["depends_on"] for step in saved["steps"]] == [[], [1], [1, 2]]


def test_omitted_dependencies_preserve_legacy_sequential_order(dependency_database):
    mission = missions.create_mission(
        "Legacy order",
        "Old-style mission creation should remain sequential",
        [
            {"title": "First", "description": "First step"},
            {"title": "Second", "description": "Second step"},
            {"title": "Third", "description": "Third step"},
        ],
    )

    assert [step["depends_on"] for step in mission["steps"]] == [[], [1], [1, 2]]


def test_explicit_dependencies_are_persisted_and_can_reference_later_steps(
    dependency_database,
):
    mission = missions.create_mission(
        "Reverse prerequisite",
        "The first listed step depends on the second listed step",
        [
            {"title": "Dependent", "description": "", "depends_on": [2]},
            {"title": "Prerequisite", "description": "", "depends_on": []},
        ],
    )

    saved = missions.get_mission(mission["id"])
    assert saved["steps"][0]["depends_on"] == [2]
    assert saved["steps"][1]["depends_on"] == []


@pytest.mark.parametrize(
    "steps, message",
    [
        (
            [
                {"title": "A", "depends_on": [1]},
            ],
            "cannot depend on itself",
        ),
        (
            [
                {"title": "A", "depends_on": [3]},
                {"title": "B", "depends_on": []},
            ],
            "missing step position",
        ),
        (
            [
                {"title": "A", "depends_on": [2]},
                {"title": "B", "depends_on": [1]},
            ],
            "cycle",
        ),
        (
            [
                {"title": "A", "depends_on": [2, 2]},
                {"title": "B", "depends_on": []},
            ],
            "more than once",
        ),
        (
            [
                {"title": "A", "depends_on": [True]},
            ],
            "integer step positions",
        ),
    ],
)
def test_invalid_dependency_graphs_are_rejected(
    dependency_database, steps, message
):
    with pytest.raises(ValueError, match=message):
        missions.create_mission("Invalid graph", "Reject unsafe graph", steps)

    assert missions.list_missions() == []


def test_step_cannot_start_until_all_dependencies_are_completed(dependency_database):
    mission = missions.create_mission(
        "Dependency gate",
        "A must wait for B",
        [
            {"title": "A", "depends_on": [2]},
            {"title": "B", "depends_on": []},
        ],
    )
    missions.change_mission_status(mission["id"], "running")
    dependent, prerequisite = mission["steps"]

    with pytest.raises(ValueError, match="Complete every dependency"):
        missions.change_step_status(mission["id"], dependent["id"], "running")

    missions.change_step_status(mission["id"], prerequisite["id"], "running")
    missions.change_step_status(
        mission["id"], prerequisite["id"], "completed", result=json.dumps({"ok": True})
    )
    missions.change_step_status(mission["id"], dependent["id"], "running")


def test_executor_runs_later_position_prerequisite_before_dependent(
    dependency_database, monkeypatch
):
    execution_order = []
    monkeypatch.setitem(
        tools.TOOLS,
        "calculator",
        lambda expression: {"result": 2},
    )

    def select_action(_mission, step, _context):
        execution_order.append(step["title"])
        return {"tool": "calculator", "arguments": {"expression": "1 + 1"}}

    monkeypatch.setattr(mission_executor, "_select_action", select_action)
    monkeypatch.setattr(
        mission_executor,
        "_verify_result",
        lambda **_kwargs: {"verdict": "verified", "reason": "Test evidence verified."},
    )

    mission = missions.create_mission(
        "Dependency scheduling",
        "Run prerequisites before dependent steps",
        [
            {"title": "Dependent", "description": "Needs prerequisite", "depends_on": [2]},
            {"title": "Prerequisite", "description": "Must run first", "depends_on": []},
        ],
    )

    result = mission_executor.execute_mission(mission["id"])

    assert result["status"] == "completed"
    assert execution_order == ["Prerequisite", "Dependent"]
    assert [step["status"] for step in result["steps"]] == ["completed", "completed"]


def test_failed_prerequisite_prevents_dependent_step_execution(
    dependency_database, monkeypatch
):
    execution_order = []
    monkeypatch.setitem(
        tools.TOOLS,
        "calculator",
        lambda expression: {"result": 2},
    )

    def select_action(_mission, step, _context):
        execution_order.append(step["title"])
        return {"tool": "calculator", "arguments": {"expression": "1 + 1"}}

    monkeypatch.setattr(mission_executor, "_select_action", select_action)
    monkeypatch.setattr(
        mission_executor,
        "_verify_result",
        lambda **_kwargs: {"verdict": "not_verified", "reason": "Deliberate test failure."},
    )

    mission = missions.create_mission(
        "Failed prerequisite",
        "A must not run if B fails",
        [
            {"title": "Dependent", "description": "", "depends_on": [2]},
            {"title": "Prerequisite", "description": "", "depends_on": []},
        ],
    )

    result = mission_executor.execute_mission(mission["id"])

    assert result["status"] == "failed"
    assert execution_order == ["Prerequisite"]
    assert result["mission"]["steps"][0]["status"] == "pending"
    assert result["mission"]["steps"][1]["status"] == "failed"


def test_planner_rejects_cyclic_dependencies_without_saving(
    dependency_database, monkeypatch
):
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda _messages: {
            "status": "ready",
            "title": "Cyclic plan",
            "assumptions": [],
            "clarifying_questions": [],
            "unsupported_capabilities": [],
            "steps": [
                {"title": "A", "description": "", "depends_on": [2]},
                {"title": "B", "description": "", "depends_on": [1]},
            ],
        },
    )

    with pytest.raises(mission_executor.MissionExecutionError, match="cycle"):
        mission_executor.plan_mission("Do A and B")

    assert missions.list_missions() == []


def test_dependency_validator_identifies_invalid_dependency_value_type():
    error = mission_executor._dependency_validation_error(
        [
            {"title": "Research", "depends_on": []},
            {"title": "Compare", "depends_on": [1, "3"]},
        ]
    )

    assert error == (
        "Step 2 dependency at index 1 must be an integer step position, not str."
    )


def test_dependency_validator_identifies_exact_out_of_range_reference():
    error = mission_executor._dependency_validation_error(
        [
            {"title": "Research", "depends_on": []},
            {"title": "Compare", "depends_on": [1, 7]},
            {"title": "Recommend", "depends_on": [2]},
        ]
    )

    assert error == (
        "Step 2 references missing step position(s) [7]; "
        "valid positions are 1 through 3."
    )


def test_planner_falls_back_to_sequential_order_for_missing_dependency_position(
    dependency_database, monkeypatch
):
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda _messages: {
            "status": "ready",
            "title": "Laptop research",
            "assumptions": [],
            "clarifying_questions": [],
            "unsupported_capabilities": [],
            "steps": [
                {
                    "title": "Research laptops",
                    "description": "Collect three laptop options from credible sources and verify key claims",
                    "depends_on": [4],
                },
                {
                    "title": "Compare laptops",
                    "description": "Compare the collected options using gathered evidence and criteria",
                    "depends_on": [1, 7],
                },
                {
                    "title": "Recommend a laptop",
                    "description": "Recommend the strongest option based on evidence and explain trade-offs",
                    "depends_on": [2],
                },
            ],
        },
    )

    mission = mission_executor.plan_mission("Research and compare laptops")

    assert [step["depends_on"] for step in mission["steps"]] == [[], [1], [1, 2]]
    assert mission["planning_assumptions"] == []


def test_planner_repairs_invalid_dependencies_once_and_preserves_independent_steps(
    dependency_database, monkeypatch
):
    responses = iter([
        {
            "status": "ready",
            "title": "Laptop research",
            "assumptions": [],
            "clarifying_questions": [],
            "unsupported_capabilities": [],
            "steps": [
                {"title": "Research laptops", "description": "Find three options from credible sources and verify key claims", "depends_on": [5]},
                {"title": "Evaluate CPU and GPU", "description": "Compare compute performance", "depends_on": [1, 9]},
                {"title": "Evaluate memory and display", "description": "Compare memory and screens", "depends_on": [1, 9]},
                {"title": "Compare finalists", "description": "Compare the researched options", "depends_on": [1, 2, 3]},
                {"title": "Recommend", "description": "Recommend the best fit based on evidence and explain trade-offs", "depends_on": [4]},
            ],
        },
        {
            "steps": [
                {
                    "title": "Research laptops",
                    "description": "Find three options from credible sources and verify key claims",
                    "depends_on": [],
                },
                {
                    "title": "Evaluate CPU and GPU",
                    "description": "Compare compute performance",
                    "depends_on": [1],
                },
                {
                    "title": "Evaluate memory and display",
                    "description": "Compare memory and screens",
                    "depends_on": [1],
                },
                {
                    "title": "Compare finalists",
                    "description": "Compare the researched options",
                    "depends_on": [2, 3],
                },
                {
                    "title": "Recommend",
                    "description": "Recommend the best fit based on evidence and explain trade-offs",
                    "depends_on": [4],
                },
            ]
        },
    ])
    calls = []

    def fake_ollama(messages):
        calls.append(messages)
        return next(responses)

    monkeypatch.setattr(mission_executor, "_ollama_json", fake_ollama)
    mission = mission_executor.plan_mission("Research and compare laptops")

    assert len(calls) == 2
    assert [step["title"] for step in mission["steps"]] == [
        "Research laptops",
        "Evaluate CPU and GPU",
        "Evaluate memory and display",
        "Compare finalists",
        "Recommend",
    ]
    assert [step["depends_on"] for step in mission["steps"]] == [
        [],
        [1],
        [1],
        [2, 3],
        [4],
    ]
    assert mission["planning_assumptions"] == []



@pytest.mark.parametrize(
    "repair_response, expected_reason",
    [
        ({}, "did not contain a steps list"),
        ({"steps": []}, "different number of steps"),
        ({"steps": [{"title": "A"}]}, "omitted depends_on"),
        (
            {"steps": [{"depends_on": [], "unexpected": "value"}]},
            "contained unexpected fields",
        ),
        (
            {"steps": [{"title": "Changed", "depends_on": []}]},
            "changed the title",
        ),
        (
            {"steps": [{"depends_on": [True]}]},
            "repaired graph remained invalid",
        ),
    ],
)
def test_dependency_repair_reports_specific_safe_failure_reason(
    monkeypatch, repair_response, expected_reason
):
    monkeypatch.setattr(
        mission_executor, "_ollama_json", lambda _messages: repair_response
    )
    steps = [{"title": "A", "description": "Original step", "depends_on": [2]}]

    repaired, failure_reason = (
        mission_executor._repair_plan_dependencies_with_diagnostic(
            steps, "A references a missing step."
        )
    )

    assert repaired is None
    assert expected_reason in failure_reason


def test_dependency_repair_accepts_valid_dependencies_and_preserves_original_text(
    monkeypatch,
):
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda _messages: {
            "steps": [
                {
                    "title": "A",
                    "description": "Original step",
                    "depends_on": [],
                }
            ]
        },
    )
    original = [{"title": "A", "description": "Original step", "depends_on": [2]}]

    repaired, failure_reason = (
        mission_executor._repair_plan_dependencies_with_diagnostic(
            original, "A references a missing step."
        )
    )

    assert failure_reason is None
    assert repaired == [
        {"title": "A", "description": "Original step", "depends_on": []}
    ]

def test_planner_persists_explicit_step_dependencies(dependency_database, monkeypatch):
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda _messages: {
            "status": "ready",
            "title": "Research and compare",
            "assumptions": [],
            "clarifying_questions": [],
            "unsupported_capabilities": [],
            "steps": [
                {
                    "title": "Compare results",
                    "description": "Compare the collected results using credible sources and evidence",
                    "depends_on": [2],
                },
                {
                    "title": "Collect results",
                    "description": "Collect the required results from credible sources and verify key claims",
                    "depends_on": [],
                },
            ],
        },
    )

    mission = mission_executor.plan_mission("Collect results and compare them")

    assert mission["steps"][0]["depends_on"] == [2]
    assert mission["steps"][1]["depends_on"] == []

def _verify_web_result(monkeypatch, responses):
    calls = []

    def fake_ollama_json(messages):
        calls.append(messages)
        return responses.pop(0)

    monkeypatch.setattr(mission_executor, "_ollama_json", fake_ollama_json)
    return calls, mission_executor._verify_result(
        mission={"goal": "Research laptop specifications."},
        step={
            "title": "Collect specifications",
            "description": "Collect source-backed laptop specifications.",
        },
        tool_name="web_search",
        tool_result={"results": [{"title": "Example", "url": "https://example.com"}]},
        completed_context=[],
        tool_arguments={"query": "laptop specifications"},
    )


def test_verifier_retries_once_with_exact_verdict_choices(monkeypatch):
    calls, result = _verify_web_result(
        monkeypatch,
        [
            {
                "verdict": "verified|not_verified|uncertain",
                "reason": "The model repeated the available choices.",
            },
            {"verdict": "verified", "reason": "The evidence supports this step."},
        ],
    )

    assert result == {
        "verdict": "verified",
        "reason": "The evidence supports this step.",
    }
    assert len(calls) == 2
    assert "MUST be exactly one" in calls[0][0]["content"]
    assert "Choose ONE value only" in calls[1][0]["content"]


def test_verifier_fails_closed_when_retry_is_still_invalid(monkeypatch):
    calls = []

    def fake_ollama_json(messages):
        calls.append(messages)
        return {"verdict": "maybe", "reason": "Cannot determine."}

    monkeypatch.setattr(mission_executor, "_ollama_json", fake_ollama_json)

    with pytest.raises(
        mission_executor.MissionExecutionError,
        match="invalid verdict after one retry",
    ):
        mission_executor._verify_result(
            mission={"goal": "Research laptop specifications."},
            step={
                "title": "Collect specifications",
                "description": "Collect source-backed laptop specifications.",
            },
            tool_name="web_search",
            tool_result={"results": []},
            completed_context=[],
            tool_arguments={"query": "laptop specifications"},
        )

    assert len(calls) == 2



def test_ollama_json_requests_larger_context_and_parses_object(monkeypatch):
    captured = {}
    request = mission_executor.httpx.Request(
        "POST", "http://127.0.0.1:11434/api/chat"
    )
    response = mission_executor.httpx.Response(
        200,
        json={
            "message": {
                "content": '{"verdict":"verified","reason":"Evidence supports the step."}'
            }
        },
        request=request,
    )

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return response

    monkeypatch.setattr(mission_executor.httpx, "post", fake_post)

    result = mission_executor._ollama_json(
        [{"role": "user", "content": "Check the evidence."}]
    )

    assert result["verdict"] == "verified"
    assert captured["json"]["options"]["num_ctx"] == 8192
    assert captured["json"]["format"] == "json"


def test_ollama_json_reports_malformed_model_content_safely(monkeypatch):
    request = mission_executor.httpx.Request(
        "POST", "http://127.0.0.1:11434/api/chat"
    )
    response = mission_executor.httpx.Response(
        200,
        json={"message": {"content": "not-json"}},
        request=request,
    )
    monkeypatch.setattr(
        mission_executor.httpx, "post", lambda *_args, **_kwargs: response
    )

    with pytest.raises(
        mission_executor.MissionExecutionError,
        match=r"model output was not valid JSON \(content_length=8\)",
    ):
        mission_executor._ollama_json(
            [{"role": "user", "content": "Check the evidence."}]
        )


def test_ollama_json_distinguishes_empty_model_content(monkeypatch):
    request = mission_executor.httpx.Request(
        "POST", "http://127.0.0.1:11434/api/chat"
    )
    response = mission_executor.httpx.Response(
        200, json={"message": {"content": ""}}, request=request
    )
    monkeypatch.setattr(
        mission_executor.httpx, "post", lambda *_args, **_kwargs: response
    )

    with pytest.raises(
        mission_executor.MissionExecutionError,
        match="empty or non-text model content",
    ):
        mission_executor._ollama_json(
            [{"role": "user", "content": "Check the evidence."}]
        )


def test_final_recommendation_step_is_detected_as_internal_synthesis():
    context = [{"step_number": 1, "saved_result": '{"result": "evidence"}'}]

    assert mission_executor._is_synthesis_step(
        {"title": "Recommend the best option", "description": "Use evidence."},
        context,
    )
    assert not mission_executor._is_synthesis_step(
        {"title": "Research options", "description": "Find sources."},
        context,
    )
    assert not mission_executor._is_synthesis_step(
        {"title": "Recommend the best option", "description": "Use evidence."},
        [],
    )


def test_synthesis_rejects_source_urls_not_present_in_saved_evidence(monkeypatch):
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda _messages: {
            "answer": "A recommendation based on evidence.",
            "sources_used": [{
                "url": "https://invented.example/specs",
                "supported_claims": ["A specification"],
            }],
            "limitations": ["Some details remain unverified."],
        },
    )
    context = [{
        "step_number": 1,
        "saved_result": '{"url": "https://official.example/specs"}',
    }]

    with pytest.raises(
        mission_executor.MissionExecutionError,
        match="URL that was not present in saved evidence",
    ):
        mission_executor._synthesize_from_context(
            {"goal": "Recommend an option."},
            {"title": "Recommend", "description": "Use saved evidence."},
            context,
        )


def test_executor_uses_internal_synthesis_for_final_recommendation(
    dependency_database, monkeypatch
):
    selector_calls = []
    monkeypatch.setitem(
        tools.TOOLS,
        "calculator",
        lambda expression: {"expression": expression, "result": 2},
    )

    def select_action(_mission, step, _context):
        selector_calls.append(step["title"])
        return {"tool": "calculator", "arguments": {"expression": "1 + 1"}}

    synthesis_result = {
        "answer": "The evidence supports option A, subject to the listed limitations.",
        "sources_used": [],
        "limitations": ["The source set is incomplete."],
    }
    monkeypatch.setattr(mission_executor, "_select_action", select_action)
    monkeypatch.setattr(
        mission_executor,
        "_synthesize_from_context",
        lambda _mission, _step, _context: synthesis_result,
    )
    monkeypatch.setattr(
        mission_executor,
        "_verify_result",
        lambda **_kwargs: {
            "verdict": "verified",
            "reason": "The calculation was independently verified.",
        },
    )

    mission = missions.create_mission(
        "Synthesis regression",
        "Collect evidence and recommend the best option.",
        [
            {
                "title": "Collect evidence",
                "description": "Collect the initial evidence.",
                "depends_on": [],
            },
            {
                "title": "Recommend the best option",
                "description": "Synthesize completed evidence and explain limitations.",
                "depends_on": [1],
            },
        ],
    )

    result = mission_executor.execute_mission(mission["id"])

    assert result["status"] == "completed"
    assert selector_calls == ["Collect evidence"]
    final_step = result["steps"][1]
    assert final_step["status"] == "completed"
    saved = json.loads(final_step["result"])
    assert saved["tool"] == "mission_synthesis"
    assert saved["result"] == synthesis_result
    assert saved["verification"]["verdict"] == "verified"


def test_research_verifier_rejects_retailer_only_evidence_for_official_and_independent_step(
    monkeypatch,
):
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda *_args, **_kwargs: pytest.fail(
            "LLM verifier must not override deterministic source requirements"
        ),
    )

    result = mission_executor._verify_result(
        mission={"goal": "Research laptops using official specs and independent reviews."},
        step={
            "title": "Verify Official Specifications and Independent Reviews",
            "description": "Use official manufacturer specifications and independent reviews.",
        },
        tool_name="web_extract",
        tool_result={
            "results": [
                {
                    "url": "https://www.flipkart.com/laptop",
                    "content": "Retailer product listing",
                },
                {
                    "url": "https://www.amazon.in/laptop",
                    "content": "Retailer product listing",
                },
            ]
        },
        completed_context=[],
        tool_arguments={"urls": ["https://www.flipkart.com/laptop"]},
    )

    assert result["verdict"] == "uncertain"
    assert "official manufacturer documentation" in result["reason"]
    assert "independent review coverage" in result["reason"]


def test_research_verifier_accepts_required_source_mix_for_llm_review(monkeypatch):
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda *_args, **_kwargs: {
            "verdict": "verified",
            "reason": "Both required source categories are present.",
        },
    )

    result = mission_executor._verify_result(
        mission={"goal": "Research laptop specifications and reviews."},
        step={
            "title": "Verify Official Specifications and Independent Reviews",
            "description": "Use official manufacturer specifications and independent reviews.",
        },
        tool_name="web_extract",
        tool_result={
            "results": [
                {
                    "url": "https://www.asus.com/laptops/specs",
                    "content": "Manufacturer specifications",
                },
                {
                    "url": "https://www.notebookcheck.net/review",
                    "content": "Independent review",
                },
            ]
        },
        completed_context=[],
        tool_arguments={"urls": []},
    )

    assert result["verdict"] == "verified"


def test_synthesis_refuses_recommendation_without_official_and_independent_sources(
    monkeypatch,
):
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda *_args, **_kwargs: pytest.fail(
            "Synthesis must reject inadequate evidence before calling the model"
        ),
    )
    context = [{
        "step_number": 1,
        "saved_result": json.dumps({
            "results": [
                {"url": "https://www.flipkart.com/laptop", "content": "Retailer listing"},
                {"url": "https://www.amazon.in/laptop", "content": "Retailer listing"},
            ]
        }),
    }]

    with pytest.raises(
        mission_executor.MissionExecutionError,
        match="missing official manufacturer documentation and independent review coverage",
    ):
        mission_executor._synthesize_from_context(
            {
                "goal": (
                    "Research laptops using official specifications and independent reviews, "
                    "then recommend the best option."
                )
            },
            {"title": "Recommend", "description": "Use completed evidence."},
            context,
        )
