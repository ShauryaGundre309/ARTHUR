"""Run Research Benchmark v2 against live source retrieval + local extraction.

Run from backend with the virtual environment active:
    python run_research_benchmark_v2.py

The scoring fixture is frozen; page retrieval is live and therefore diagnostics
must be retained alongside every result.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.mission_executor import _ollama_json
from app.research_benchmark_v2 import score_research_benchmark_v2
from app.research_extraction import extract_source_observations
from app.tools import classify_research_source, web_extract


FIXTURE_PATH = Path(__file__).parent / "tests" / "fixtures" / "research_benchmark_v2.json"


def load_benchmark() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def run_benchmark() -> dict[str, Any]:
    benchmark = load_benchmark()
    requested: list[dict[str, Any]] = []
    for candidate in benchmark["candidates"]:
        for source in candidate["sources"]:
            requested.append({
                **source,
                "candidate_key": candidate["benchmark_id"],
                "candidate_name": candidate["laptop_name"],
                "model_number": candidate["model_number"],
            })

    urls = list(dict.fromkeys(item["url"] for item in requested))
    extracted_by_url: dict[str, dict[str, Any]] = {}
    failed_by_url: dict[str, dict[str, Any]] = {}
    for offset in range(0, len(urls), 5):
        result = web_extract(urls[offset:offset + 5])
        for item in result.get("results", []):
            if isinstance(item, dict) and isinstance(item.get("url"), str):
                extracted_by_url[item["url"]] = item
        for item in result.get("failed_results", []):
            if isinstance(item, dict) and isinstance(item.get("url"), str):
                failed_by_url[item["url"]] = item

    retrieval = []
    sources = []
    role_mismatches = []
    for index, expected in enumerate(requested, start=1):
        page = extracted_by_url.get(expected["url"])
        if not isinstance(page, dict) or not isinstance(page.get("content"), str) or not page["content"].strip():
            failure = failed_by_url.get(expected["url"], {})
            retrieval.append({
                "url": expected["url"],
                "candidate_key": expected["candidate_key"],
                "status": "provider_failed" if failure else "not_returned",
                "error": failure.get("error"),
            })
            continue

        actual_type = classify_research_source(expected["url"])
        actual_role = {
            "official": "official",
            "independent_review": "independent_review",
            "retailer": "price",
        }.get(actual_type, "unclassified")
        if actual_role != expected["role"]:
            role_mismatches.append({
                "url": expected["url"],
                "expected_role": expected["role"],
                "actual_role": actual_role,
            })
            retrieval.append({
                "url": expected["url"],
                "candidate_key": expected["candidate_key"],
                "status": "source_role_mismatch",
            })
            continue

        content = page["content"]
        retrieval.append({
            "url": expected["url"],
            "candidate_key": expected["candidate_key"],
            "status": "extracted",
            "content_chars": len(content),
            "retrieval_method": page.get("retrieval_method", "extract"),
            "fallback_attempted": bool(page.get("fallback_attempted", False)),
            "fallback_status": page.get("fallback_status", "not_needed"),
            "configuration_scope": expected["configuration_scope"],
        })
        sources.append({
            "source_id": f"BENCH-V2-{index:03d}",
            "url": expected["url"],
            "source_type": expected["role"],
            "content": content,
            "candidate_key": expected["candidate_key"],
            "candidate_name": expected["candidate_name"],
        })

    observations: list[dict[str, Any]] = []
    extraction: dict[str, Any] = {
        "sources_attempted": 0,
        "sources_with_observations": 0,
        "accepted_observation_count": 0,
        "rejected_observation_count": 0,
    }
    if sources:
        observations, extraction = extract_source_observations(
            sources, _ollama_json, max_source_chars=6500
        )

    score = score_research_benchmark_v2(benchmark, observations)
    return {
        "benchmark": benchmark["dataset_id"],
        "benchmark_version": benchmark["version"],
        "provider": "local_ollama",
        "sources_requested": len(urls),
        "sources_retrieved_for_extraction": len(sources),
        "retrieval": retrieval,
        "source_role_mismatches": role_mismatches,
        "extraction": extraction,
        "score": score,
        "observations": observations,
        "limitations": [
            "Source retrieval is live; use retrieval diagnostics when comparing runs.",
            "Only source records explicitly marked exact can earn exact-configuration attribution.",
            "This three-laptop fixture is not a general-purpose research-quality certification.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), ensure_ascii=False, indent=2))
