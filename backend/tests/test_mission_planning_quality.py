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


def test_recommendation_plan_without_final_recommendation_is_repaired(
    isolated_missions, monkeypatch
):
    responses = iter([
        {
            "title": "Laptop Research",
            "steps": [
                {
                    "title": "Research candidate laptops",
                    "description": "Find three current models within the stated budget using credible manufacturer and retailer sources; record source URLs and dated specifications and prices.",
                    "depends_on": [],
                },
                {
                    "title": "Compare specifications",
                    "description": "Compare CPU, GPU, dedicated VRAM and its impact on local AI/ML workloads, "
                    "CUDA and GPU software compatibility, RAM, storage, display, thermals, "
                    "cooling, sustained performance, upgradeability, and value for the stated workloads.",
                    "depends_on": [1],
                },
                {
                    "title": "Final recommendation",
                    "description": "Recommend the best laptop using verified findings and comparison criteria; explain the trade-offs and reasons.",
                    "depends_on": [2],
                },
            ],
        }
    ])
    calls = []

    def fake_ollama(messages):
        calls.append(messages)
        if len(calls) == 1:
            return {
                "status": "ready",
                "title": "Laptop Research",
                "assumptions": [],
                "clarifying_questions": [],
                "unsupported_capabilities": [],
                "steps": [
                    {
                        "title": "Research candidate laptops",
                        "description": "Find three current models within the stated budget using credible manufacturer and retailer sources; record source URLs and dated specifications and prices.",
                        "depends_on": [],
                    },
                    {
                        "title": "Compare specifications",
                        "description": "Compare CPU, GPU, RAM, storage, display, thermals, "
                        "upgradeability, and value for the stated workloads.",
                        "depends_on": [1],
                    },
                ],
            }
        return next(responses)

    monkeypatch.setattr(mission_executor, "_ollama_json", fake_ollama)
    goal = (
        "Research three laptops under ₹1,00,000 for AI/ML, programming, gaming, "
        "and college productivity. Compare their specifications and recommend the best."
    )
    mission = mission_executor.plan_mission(goal)

    assert len(calls) == 2
    assert len(mission["steps"]) == 6
    assert [step["depends_on"] for step in mission["steps"]] == [
        [], [1], [1, 2], [1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5]
    ]
    assert "laptop_source_search_batch" in mission["steps"][1]["description"]
    assert "one source per role" in mission["steps"][2]["description"]
    assert "recommend" in (
        mission["steps"][-1]["title"] + " " + mission["steps"][-1]["description"]
    ).casefold()
    assert mission["planning_assumptions"] == []


def test_quality_repair_failure_does_not_save_incomplete_recommendation_plan(
    isolated_missions, monkeypatch
):
    calls = 0

    def fake_ollama(messages):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "status": "ready",
                "title": "Laptop Research",
                "assumptions": [],
                "steps": [
                    {
                        "title": "Compare laptops",
                        "description": "Compare the available models.",
                        "depends_on": [],
                    }
                ],
            }
        return {}

    monkeypatch.setattr(mission_executor, "_ollama_json", fake_ollama)
    goal = "Compare three laptops and recommend the best one."

    with pytest.raises(
        mission_executor.MissionExecutionError, match="quality-repair attempt"
    ):
        mission_executor.plan_mission(goal)

    assert calls == 2
    assert missions.list_missions() == []


def test_quality_check_does_not_require_recommendation_for_plain_research():
    steps = [
        {
            "title": "Research the topic",
            "description": "Gather current sources and summarize the findings.",
        }
    ]
    assert mission_executor._plan_quality_issues(
        "Research the history of computing", steps
    ) == []


def test_quality_check_flags_over_fragmented_plan():
    steps = [
        {"title": f"Research item {number}", "description": "Gather evidence."}
        for number in range(1, 8)
    ]
    issues = mission_executor._plan_quality_issues("Research these items", steps)
    assert any("more than six steps" in issue for issue in issues)




def test_quality_check_requires_sources_for_research_and_comparison():
    steps = [
        {
            "title": "Research candidate options",
            "description": "Find three options within the budget.",
        },
        {
            "title": "Compare options",
            "description": "Compare their features and value.",
        },
        {
            "title": "Recommend the best",
            "description": "Recommend the best option and explain the trade-offs.",
        },
    ]
    issues = mission_executor._plan_quality_issues(
        "Research and compare three options, then recommend the best.",
        steps,
    )
    assert any("credible sources" in issue for issue in issues)
    assert not any("justified" in issue for issue in issues)  # Trade-offs are an accepted rationale.


def test_ai_ml_laptop_quality_check_requires_workload_relevant_gpu_criteria():
    steps = [
        {
            "title": "Research current laptop models",
            "description": "Use credible sources and record dated prices and specifications.",
        },
        {
            "title": "Compare performance and value",
            "description": "Compare CPU, RAM, storage, battery life, and display quality.",
        },
        {
            "title": "Recommend the best laptop",
            "description": "Recommend the best option using verified findings and explain trade-offs.",
        },
    ]
    issues = mission_executor._plan_quality_issues(
        "Research and compare the best laptops for AI and machine learning development.",
        steps,
    )
    assert any("VRAM" in issue for issue in issues)
    assert any("GPU compute compatibility" in issue for issue in issues)
    assert any("sustained performance" in issue for issue in issues)


def test_ai_ml_laptop_quality_check_flags_unrequested_hardware_model_numbers():
    steps = [
        {
            "title": "Research current specifications",
            "description": (
                "Compare Intel Core i7-13700H laptops with NVIDIA GeForce GTX 1660 "
                "and RTX 3070 GPUs, including 16 GB and 32 GB RAM options. "
                "Verify dated prices using credible sources."
            ),
        },
        {
            "title": "Compare performance",
            "description": (
                "Compare performance, GPU VRAM, CUDA compatibility, cooling, "
                "and sustained workloads."
            ),
        },
        {
            "title": "Recommend the best laptop",
            "description": (
                "Recommend the best option using verified findings and explain trade-offs."
            ),
        },
    ]
    issues = mission_executor._plan_quality_issues(
        "Research and compare the best laptops for AI and machine learning development.",
        steps,
    )
    assert any("model numbers" in issue for issue in issues)


def test_ai_ml_laptop_quality_check_accepts_relevant_non_anchored_plan():
    steps = [
        {
            "title": "Research current laptop configurations",
            "description": (
                "Use manufacturer and credible independent sources. Record dated "
                "prices, exact configurations, GPU VRAM, and available RAM and storage."
            ),
        },
        {
            "title": "Evaluate AI/ML workload suitability",
            "description": (
                "Assess CUDA and GPU compute compatibility, model-size limits from "
                "VRAM, sustained performance, cooling, and thermal throttling."
            ),
        },
        {
            "title": "Compare value and recommend",
            "description": (
                "Compare performance, portability, battery life, and value. Recommend "
                "the best option using verified findings and explain trade-offs."
            ),
        },
    ]
    assert mission_executor._plan_quality_issues(
        "Research and compare the best laptops for AI and machine learning development.",
        steps,
    ) == []


def test_quality_check_accepts_evidence_based_recommendation_plan():
    steps = [
        {
            "title": "Research candidate options",
            "description": "Find three options using credible official sources; record URLs and verify key claims.",
        },
        {
            "title": "Compare options",
            "description": "Compare features, costs, and suitability using the gathered evidence.",
        },
        {
            "title": "Recommend the best",
            "description": "Recommend the best option based on verified findings and criteria; explain trade-offs and reasons.",
        },
    ]
    assert mission_executor._plan_quality_issues(
        "Research and compare three options, then recommend the best.",
        steps,
    ) == []


def test_unverified_freshness_assumption_is_replaced_with_verification_requirement():
    result = mission_executor._sanitize_planning_assumptions([
        "Current market prices and specifications are up-to-date.",
        "The user has a budget of ₹1,00,000.",
    ])
    assert "Current market prices and specifications are up-to-date." not in result
    assert "The user has a budget of ₹1,00,000." in result
    assert any("not presumed current" in item for item in result)


@pytest.mark.parametrize("invalid_steps", [[], [None] * 11])
def test_invalid_step_count_is_repaired_once_without_saving_bad_plan(
    isolated_missions, monkeypatch, invalid_steps
):
    calls = []

    def fake_ollama(messages):
        calls.append(messages)
        if len(calls) == 1:
            return {
                "status": "ready",
                "title": "Simple Task",
                "assumptions": [],
                "clarifying_questions": [],
                "unsupported_capabilities": [],
                "steps": invalid_steps,
            }
        return {
            "steps": [
                {
                    "title": "Complete the task",
                    "description": "Carry out the requested task and check the result.",
                    "depends_on": [],
                }
            ]
        }

    monkeypatch.setattr(mission_executor, "_ollama_json", fake_ollama)
    mission = mission_executor.plan_mission("Complete a simple task.")

    assert len(calls) == 2
    assert mission["status"] == "pending"
    assert len(mission["steps"]) == 1
    assert mission["planning_assumptions"] == []


def test_invalid_step_count_repair_failure_does_not_save_mission(
    isolated_missions, monkeypatch
):
    calls = []

    def fake_ollama(messages):
        calls.append(messages)
        if len(calls) == 1:
            return {
                "status": "ready",
                "title": "Broken Plan",
                "assumptions": [],
                "steps": [],
            }
        return {"steps": []}

    monkeypatch.setattr(mission_executor, "_ollama_json", fake_ollama)
    with pytest.raises(
        mission_executor.MissionExecutionError, match="one recovery attempt"
    ):
        mission_executor.plan_mission("Complete a simple task.")

    assert len(calls) == 2
    assert missions.list_missions() == []


def test_quality_repair_accepts_omitted_dependencies_using_sequential_default(
    monkeypatch,
):
    monkeypatch.setattr(mission_executor, "_ollama_json", lambda messages: {
        "title": "Evidence-Based Comparison",
        "steps": [
            {
                "title": "Research options",
                "description": "Find credible official sources and verify important claims.",
            },
            {
                "title": "Compare options",
                "description": "Compare the options using the gathered sources and criteria.",
            },
            {
                "title": "Recommend the best option",
                "description": "Recommend the best option using evidence and explain the trade-offs.",
            },
        ],
    })

    repaired, failure = mission_executor._repair_plan_quality_with_diagnostic(
        "Research and compare three options, then recommend the best.",
        "Initial plan",
        [{"title": "Initial", "description": "Find options."}],
        ["The plan needs a final evidence-based recommendation."],
    )

    assert failure is None
    assert repaired is not None
    assert [step["depends_on"] for step in repaired[1]] == [[], [1], [1, 2]]


def test_quality_repair_reports_the_exact_remaining_quality_issue(monkeypatch):
    monkeypatch.setattr(mission_executor, "_ollama_json", lambda messages: {
        "title": "Incomplete Comparison",
        "steps": [
            {
                "title": "Research options",
                "description": "Find credible sources and verify claims.",
            },
            {
                "title": "Compare options",
                "description": "Compare features and value.",
            },
            {
                "title": "Recommend the best option",
                "description": "Choose the best option.",
            },
        ],
    })

    repaired, failure = mission_executor._repair_plan_quality_with_diagnostic(
        "Research and compare three options, then recommend the best.",
        "Initial plan",
        [{"title": "Initial", "description": "Find options."}],
        ["The final recommendation needs evidence."],
    )

    assert repaired is None
    assert failure is not None
    assert "final recommendation must be justified" in failure



def test_ai_laptop_quality_repair_normalizes_omitted_gpu_software_compatibility(monkeypatch):
    monkeypatch.setattr(mission_executor, "_ollama_json", lambda messages: {
        "title": "Laptop Research",
        "steps": [
            {
                "title": "Research current laptop options",
                "description": "Find credible official sources and verify current prices, VRAM, cooling, and sustained performance.",
                "depends_on": [],
            },
            {
                "title": "Compare and recommend",
                "description": "Compare the options using verified findings, criteria, and trade-offs; recommend the best option.",
                "depends_on": [1],
            },
        ],
    })

    repaired, failure = mission_executor._repair_plan_quality_with_diagnostic(
        "Research and compare laptops for AI/ML development, then recommend the best.",
        "Initial plan",
        [{"title": "Initial", "description": "Find laptop options."}],
        ["Assess GPU compute compatibility and the relevant software ecosystem."],
    )

    assert failure is None
    assert repaired is not None
    combined = " ".join(step["description"] for step in repaired[1]).casefold()
    assert "cuda support where applicable" in combined
    assert "ai/ml frameworks" in combined



def test_laptop_research_normalizer_preserves_explicit_deliverables():
    goal = (
        "Research the best laptops under ₹1,00,000 in India for AI/ML development. "
        "Compare current prices, CPU, GPU, GPU VRAM, RAM, storage, display, battery life, "
        "cooling, and upgradeability. Prioritize official manufacturer specifications "
        "and credible independent reviews. Identify at least three suitable laptops, "
        "verify important claims using multiple sources, explain trade-offs, and "
        "recommend the best overall option. Clearly identify information that could "
        "not be verified."
    )
    steps = [
        {
            "title": "Research laptop options",
            "description": "Search for suitable laptop configurations.",
            "depends_on": [],
        },
        {
            "title": "Compare specifications",
            "description": "Compare performance and features.",
            "depends_on": [1],
        },
        {
            "title": "Recommend the best laptop",
            "description": "Choose the best option.",
            "depends_on": [1, 2],
        },
    ]

    normalized = mission_executor._normalize_explicit_research_requirements(
        goal, steps
    )
    research = normalized[0]["description"].casefold()
    comparison = normalized[1]["description"].casefold()
    recommendation = normalized[2]["description"].casefold()

    assert "at least three" in research
    assert "current prices" in research
    assert "official manufacturer" in research
    assert "independent reviews" in research
    assert "multiple sources" in research
    assert "source urls" in research
    for criterion in (
        "cpu", "gpu", "gpu vram", "ram", "storage", "display",
        "battery life", "cooling", "upgradeability",
    ):
        assert criterion in comparison
    assert "best-overall recommendation" in recommendation
    assert "could not be verified" in recommendation


def test_dependency_repair_failure_is_not_exposed_as_planning_assumption(
    isolated_missions, monkeypatch
):
    _plan(monkeypatch, {
        "status": "ready",
        "title": "Two-Step Task",
        "assumptions": ["The task uses the supplied input."],
        "clarifying_questions": [],
        "unsupported_capabilities": [],
        "steps": [
            {
                "title": "First step",
                "description": "Complete the first part.",
                "depends_on": [99],
            },
            {
                "title": "Second step",
                "description": "Complete the second part.",
                "depends_on": [],
            },
        ],
    })
    monkeypatch.setattr(
        mission_executor,
        "_repair_plan_dependencies_with_diagnostic",
        lambda steps, error: (None, "repair model returned malformed JSON"),
    )

    mission = mission_executor.plan_mission("Complete a two-step task.")

    assert mission["planning_assumptions"] == [
        "The task uses the supplied input."
    ]
    assert [step["depends_on"] for step in mission["steps"]] == [[], [1]]
    assert all(
        "malformed" not in item.casefold()
        for item in mission["planning_assumptions"]
    )
