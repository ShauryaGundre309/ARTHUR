import json

import pytest

from app import mission_executor


def _saved(tool, result, title=""):
    return {
        "step_title": title,
        "saved_result": json.dumps({"tool": tool, "result": result}),
    }


def _candidate_data():
    values = [
        ("Lenovo LOQ 15IRX9", "lenovo", "83DV01BHIN", "lenovo"),
        ("Acer Nitro V16 ANV16-41-R5AT", "acer", "ANV16-41-R5AT", "acer"),
        ("Dell G16 7630", "dell", "GN763089XGY001OMNZ", "dell"),
    ]
    candidates = []
    extracted = []
    for model, brand, identifier, host in values:
        roles = []
        for role, url in (
            ("official", f"https://www.{host}.com/specs/{identifier}"),
            ("independent_review", f"https://www.notebookcheck.net/{identifier}-review"),
            ("price", f"https://www.amazon.in/{identifier}-price"),
        ):
            roles.append({
                "source_role": role,
                "candidate_count": 1,
                "results": [{"title": f"{model} {role}", "url": url, "snippet": model}],
            })
            extracted.append({
                "url": url,
                "content": (
                    f"{model} {identifier} Intel Core i7-13650HX NVIDIA GeForce RTX 4060 "
                    "Graphics Memory 8GB GDDR6 Standard Memory 16GB "
                    "SSD Storage 1TB Display 1920x1080 144Hz Battery Capacity 60Wh "
                    "Price INR ₹99,990"
                ),
            })
        candidates.append({
            "candidate_id": f"CAND-{len(candidates) + 1:02d}",
            "model": model,
            "brand": brand,
            "research_by_role": roles,
        })
    return candidates, extracted


def test_fixed_ai_laptop_workflow_has_six_ordered_steps_and_explicit_sources():
    steps = mission_executor._build_laptop_research_workflow(
        "Find laptops for AI/ML, programming and gaming."
    )
    assert len(steps) == 6
    assert [step["depends_on"] for step in steps] == [
        [], [1], [1, 2], [1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5]
    ]
    assert "exactly three" in steps[0]["description"]
    assert "laptop_source_search_batch" in steps[1]["description"]
    assert "one source per role" in steps[2]["description"]
    assert "GPU compute" in steps[3]["title"]
    assert "web_extract" in steps[4]["description"]
    assert "recommend" in steps[5]["title"].casefold()


def test_comparison_step_is_recognized_as_final_synthesis():
    assert mission_executor._is_synthesis_step(
        {"title": "Compare the evidence and recommend the best option", "description": ""},
        [{"step_number": 1}],
    )


def test_candidate_must_appear_in_previous_web_search_results():
    search = _saved(
        "web_search",
        {
            "results": [
                {
                    "title": "Lenovo LOQ 15IRX9 review",
                    "snippet": "Lenovo LOQ 15IRX9 gaming laptop",
                    "url": "https://www.lenovo.com/loq",
                }
            ]
        },
    )
    assert mission_executor._candidate_appears_in_search_evidence(
        "Lenovo LOQ 15IRX9", "lenovo", [search]
    )
    assert not mission_executor._candidate_appears_in_search_evidence(
        "Invented Laptop 9000", "lenovo", [search]
    )


def test_batch_source_index_and_nine_url_selection_are_candidate_and_role_specific():
    candidates, _ = _candidate_data()
    context = [
        _saved("laptop_source_search_batch", {"candidate_count": 3, "candidates": candidates})
    ]
    source_index, indexed_candidates = mission_executor._laptop_batch_source_index(context)
    assert len(indexed_candidates) == 3
    assert len(source_index) == 9
    urls = mission_executor._extract_laptop_urls_for_all_candidates(context)
    assert len(urls) == 9
    assert len(set(urls)) == 9
    for candidate in indexed_candidates:
        roles = {
            metadata["source_role"]
            for metadata in source_index.values()
            if metadata["candidate_key"] == candidate["candidate_key"]
        }
        assert roles == {"official", "independent_review", "price"}


def test_gpu_compatibility_selection_uses_only_official_framework_sources():
    search = _saved(
        "web_search",
        {
            "results": [
                {"url": "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html"},
                {"url": "https://docs.pytorch.org/docs/stable/notes/cuda.html"},
                {"url": "https://rocm.docs.amd.com/en/latest/"},
                {"url": "https://www.notebookcheck.net/random-review"},
                {"url": "https://www.amazon.in/random-product"},
            ]
        },
        title="Research GPU compute and AI/ML software compatibility",
    )
    urls = mission_executor._extract_gpu_compatibility_urls([search])
    assert len(urls) == 3
    assert all(
        any(domain in url for domain in ("nvidia.com", "amd.com", "pytorch.org"))
        for url in urls
    )


def test_laptop_extraction_and_gpu_search_steps_are_deterministic(monkeypatch):
    candidates, _ = _candidate_data()
    batch = _saved(
        "laptop_source_search_batch",
        {"candidate_count": 3, "candidates": candidates},
    )
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda _messages: pytest.fail("Deterministic steps must not call the selector model"),
    )
    mission = {"goal": "Research laptops for AI/ML and programming"}

    discovery_step = {
        "title": "Discover three suitable laptop candidates",
        "description": "Search for exactly three current laptop models.",
    }
    discovery_action = mission_executor._select_action(
        mission, discovery_step, []
    )
    assert discovery_action["tool"] == "web_search"
    assert "AI ML" in discovery_action["arguments"]["query"]
    assert len(discovery_action["arguments"]["query"]) <= 400

    gpu_query = mission_executor._laptop_gpu_compatibility_query([
        _saved(
            "web_extract",
            {
                "results": [
                    {"content": "NVIDIA GeForce RTX 4060 Laptop GPU 8GB GDDR6"},
                    {"content": "AMD Radeon RX 7600S graphics"},
                ]
            },
        )
    ])
    assert "RTX 4060" in gpu_query
    assert "RX 7600S" in gpu_query
    assert "NVIDIA CUDA" in gpu_query
    assert "AMD ROCm" in gpu_query

    extract_step = {
        "title": "Extract nine candidate-specific evidence pages",
        "description": "Use web_extract; extract one source per role.",
    }
    extract_action = mission_executor._select_action(mission, extract_step, [batch])
    assert extract_action["tool"] == "web_extract"
    assert len(extract_action["arguments"]["urls"]) == 9

    gpu_step = {
        "title": "Research GPU compute and AI/ML software compatibility",
        "description": "Use web_search for official software compatibility.",
    }
    gpu_action = mission_executor._select_action(mission, gpu_step, [])
    assert gpu_action["tool"] == "web_search"
    assert "CUDA" in gpu_action["arguments"]["query"]

    gpu_sources = _saved(
        "web_search",
        {
            "results": [
                {"url": "https://docs.nvidia.com/cuda/index.html"},
                {"url": "https://docs.pytorch.org/docs/stable/notes/cuda.html"},
            ]
        },
        title="Research GPU compute and AI/ML software compatibility",
    )
    docs_step = {
        "title": "Extract official GPU compatibility documentation",
        "description": "Use web_extract on official documentation.",
    }
    docs_action = mission_executor._select_action(mission, docs_step, [gpu_sources])
    assert docs_action["tool"] == "web_extract"
    assert len(docs_action["arguments"]["urls"]) == 2


def test_laptop_evidence_extraction_integrates_three_roles_per_candidate(monkeypatch):
    candidates, pages = _candidate_data()
    context = [
        _saved(
            "laptop_source_search_batch",
            {"candidate_count": 3, "candidates": candidates},
        ),
        _saved(
            "web_extract",
            {"results": pages, "failed_count": 0},
            title="Extract nine candidate-specific evidence pages",
        ),
        _saved(
            "web_extract",
            {
                "results": [{
                    "url": "https://docs.pytorch.org/docs/stable/notes/cuda.html",
                    "content": "Official PyTorch documentation for CUDA compatibility.",
                }],
                "failed_count": 0,
            },
            title="Extract official GPU compatibility documentation",
        ),
    ]

    def fake_ollama(messages):
        payload = json.loads(messages[1]["content"])
        identifier = next(
            token for token in ("83DV01BHIN", "ANV16-41-R5AT", "GN763089XGY001OMNZ")
            if token in payload["source_page_text"]
        )
        if payload["source_role"] == "price":
            specs = {"price_inr": "₹99,990"}
        else:
            specs = {
                "cpu": "Intel Core i7-13650HX",
                "gpu": "NVIDIA GeForce RTX 4060",
                "vram_gb": 8,
                "ram_gb": 16,
                "storage": "1TB SSD",
                "display": {
                    "resolution": "1920x1080",
                    "refresh_rate_hz": 144,
                },
                "battery_wh": 60,
                "price_inr": None,
            }
        return {
            "laptop_name": payload["target_candidate_name_for_disambiguation_only"],
            "model_identifier": identifier,
            "source_date": None,
            "specs": specs,
        }

    monkeypatch.setattr(mission_executor, "_ollama_json", fake_ollama)
    records, gate = mission_executor._extract_structured_laptop_evidence(context)

    assert gate["passed"] is True
    assert gate["eligible_laptop_count"] == 3
    assert gate["extraction_diagnostics"]["sources_attempted"] == 9
    assert gate["extraction_diagnostics"]["sources_with_observations"] == 9
    assert len({item["candidate_key"] for item in records}) == 3
    assert len(gate["supporting_sources"]) == 1
    assert gate["supporting_sources"][0]["source_role"] == "official_gpu_software_documentation"


def test_laptop_evidence_extraction_fails_closed_when_candidate_role_is_missing(monkeypatch):
    candidates, pages = _candidate_data()
    candidates[1]["research_by_role"] = [
        bucket for bucket in candidates[1]["research_by_role"]
        if bucket["source_role"] != "independent_review"
    ]
    context = [
        _saved(
            "laptop_source_search_batch",
            {"candidate_count": 3, "candidates": candidates},
        ),
        _saved("web_extract", {"results": pages, "failed_count": 0}),
    ]
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda _messages: pytest.fail("Incomplete candidate source map must fail before extraction"),
    )
    with pytest.raises(mission_executor.MissionExecutionError, match="incomplete"):
        mission_executor._extract_structured_laptop_evidence(context)



def test_verifier_requires_three_real_candidate_discovery_results():
    mission = {"goal": "Research laptops for AI/ML and programming"}
    step = {"title": "Discover three suitable laptop candidates", "description": "Search"}
    valid = {
        "results": [
            {"title": "Lenovo LOQ 15IRX9", "url": "https://www.lenovo.com/loq", "snippet": "Lenovo gaming laptop"},
            {"title": "Acer Nitro V16", "url": "https://www.acer.com/nitro", "snippet": "Acer gaming laptop"},
            {"title": "Dell G16", "url": "https://www.dell.com/g16", "snippet": "Dell gaming laptop"},
        ]
    }
    verdict = mission_executor._verify_result(
        mission, step, "web_search", valid, [], {"query": "laptops India"}
    )
    assert verdict["verdict"] == "verified"
    insufficient = mission_executor._verify_result(
        mission,
        step,
        "web_search",
        {"results": valid["results"][:2]},
        [],
        {"query": "laptops India"},
    )
    assert insufficient["verdict"] == "uncertain"


def test_verifier_requires_official_gpu_software_search_results():
    mission = {"goal": "Research laptops for AI/ML and programming"}
    step = {
        "title": "Research GPU compute and AI/ML software compatibility",
        "description": "Search official GPU docs",
    }
    valid = mission_executor._verify_result(
        mission,
        step,
        "web_search",
        {
            "results": [
                {"title": "CUDA Guide", "url": "https://docs.nvidia.com/cuda/index.html", "snippet": "CUDA docs"},
                {"title": "PyTorch CUDA", "url": "https://docs.pytorch.org/docs/stable/notes/cuda.html", "snippet": "PyTorch docs"},
            ]
        },
        [],
        {"query": "CUDA"},
    )
    assert valid["verdict"] == "verified"
    invalid = mission_executor._verify_result(
        mission,
        step,
        "web_search",
        {"results": [{"title": "Review", "url": "https://www.notebookcheck.net/review", "snippet": "GPU"}]},
        [],
        {"query": "CUDA"},
    )
    assert invalid["verdict"] == "uncertain"



def test_laptop_discovery_query_preserves_budget_and_workload_constraints():
    query = mission_executor._laptop_discovery_query(
        "Research the best laptops under ₹1,00,000 in India for AI/ML, "
        "programming, gaming and college use."
    )
    assert "₹100,000" in query
    assert "India" in query
    assert "AI ML" in query
    assert "gaming" in query
    assert "programming" in query
    assert len(query) <= 400


def test_laptop_discovery_query_understands_lakh_budgets():
    query = mission_executor._laptop_discovery_query(
        "Find gaming laptops under 1 lakh for machine learning."
    )
    assert "₹100,000" in query



def test_candidate_model_and_brand_must_appear_in_the_same_search_result():
    context = [
        _saved(
            "web_search",
            {
                "results": [
                    {"title": "Lenovo gaming laptops", "snippet": "LOQ series", "url": "https://www.lenovo.com"},
                    {"title": "Acer Nitro V16", "snippet": "RTX gaming notebook", "url": "https://www.acer.com"},
                ]
            },
        )
    ]
    assert not mission_executor._candidate_appears_in_search_evidence(
        "Acer Nitro V16", "lenovo", context
    )
    assert mission_executor._candidate_appears_in_search_evidence(
        "Acer Nitro V16", "acer", context
    )
