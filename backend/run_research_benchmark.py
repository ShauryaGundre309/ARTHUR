"""Run ARTHUR's fixed three-laptop per-source extraction benchmark.

Run from backend with the virtual environment active:
    python run_research_benchmark.py

Uses Tavily extraction and local Ollama only; it does not call cloud AI.
"""
from __future__ import annotations

import json

from app.mission_executor import _ollama_json
from app.research_benchmark import LAPTOP_BENCHMARK, score_laptop_benchmark
from app.research_extraction import extract_source_observations
from app.tools import classify_research_source, web_extract


def run_benchmark() -> dict:
    requested: list[dict] = []
    for laptop in LAPTOP_BENCHMARK:
        for expected_role, url in laptop["sources"].items():
            requested.append({
                "url": url,
                "candidate_key": laptop["benchmark_id"],
                "candidate_name": laptop["laptop_name"],
                "expected_role": expected_role,
                "model_number_reference": laptop["model_number"],
            })

    requested_urls = list(dict.fromkeys(item["url"] for item in requested))
    extracted_by_url: dict[str, dict] = {}
    failed_by_url: dict[str, dict] = {}
    failed_count = 0
    for offset in range(0, len(requested_urls), 5):
        batch_urls = requested_urls[offset:offset + 5]
        result = web_extract(batch_urls)
        failed_count += result.get("failed_count", 0)
        for source in result.get("results", []):
            if isinstance(source, dict) and isinstance(source.get("url"), str):
                extracted_by_url[source["url"]] = source
        for failure in result.get("failed_results", []):
            if isinstance(failure, dict) and isinstance(failure.get("url"), str):
                failed_by_url[failure["url"]] = failure

    retrieval_diagnostics = []
    for expected in requested:
        url = expected["url"]
        extracted = extracted_by_url.get(url)
        failure = failed_by_url.get(url)
        if isinstance(extracted, dict):
            content = extracted.get("content")
            retrieval_diagnostics.append({
                "url": url,
                "candidate_key": expected["candidate_key"],
                "expected_role": expected["expected_role"],
                "status": "extracted",
                "content_chars": extracted.get("content_chars", len(content)) if isinstance(content, str) else 0,
                "truncated": bool(extracted.get("truncated", False)),
                "retrieval_method": extracted.get("retrieval_method", "extract"),
                "fallback_attempted": bool(extracted.get("fallback_attempted", False)),
                "fallback_status": extracted.get("fallback_status", "not_needed"),
            })
        elif isinstance(failure, dict):
            retrieval_diagnostics.append({
                "url": url,
                "candidate_key": expected["candidate_key"],
                "expected_role": expected["expected_role"],
                "status": "provider_failed",
                "error": failure.get("error"),
                "error_code": failure.get("error_code"),
            })
        else:
            retrieval_diagnostics.append({
                "url": url,
                "candidate_key": expected["candidate_key"],
                "expected_role": expected["expected_role"],
                "status": "not_returned",
                "note": "Tavily returned neither extracted content nor a failure record for this requested URL.",
            })

    sources = []
    source_role_mismatches = []
    for index, expected in enumerate(requested, start=1):
        extracted = extracted_by_url.get(expected["url"])
        if not isinstance(extracted, dict):
            continue
        content = extracted.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        actual_type = classify_research_source(expected["url"])
        role = {
            "official": "official",
            "independent_review": "independent_review",
            "retailer": "price",
        }.get(actual_type, "unclassified")
        if role != expected["expected_role"] and not (
            expected["expected_role"] == "independent_review" and role == "independent_review"
        ):
            source_role_mismatches.append({
                "url": expected["url"],
                "expected_role": expected["expected_role"],
                "actual_role": role,
            })
            continue
        sources.append({
            "source_id": f"BENCH-SRC-{index:03d}",
            "url": expected["url"],
            "source_type": role,
            "content": content,
            "candidate_key": expected["candidate_key"],
            "candidate_name": expected["candidate_name"],
        })

    if not sources:
        raise RuntimeError(
            "Benchmark sources could not be extracted. Check TAVILY_API_KEY and network access."
        )

    observations, diagnostics = extract_source_observations(
        sources,
        _ollama_json,
        max_source_chars=6500,
    )
    scored = score_laptop_benchmark(observations)
    return {
        "benchmark": "fixed_three_laptop_per_source_extraction",
        "provider": "local_ollama",
        "model_count": len(LAPTOP_BENCHMARK),
        "sources_requested": len(requested_urls),
        "sources_extracted": len(sources),
        "failed_source_count": failed_count,
        "retrieval_diagnostics": retrieval_diagnostics,
        "source_role_mismatches": source_role_mismatches,
        "extraction": diagnostics,
        "score": scored,
        "observations": observations,
        "limitations": [
            "Each page is extracted independently to reduce cross-source contamination and prompt overload.",
            "Benchmark candidate-to-URL associations are fixed trusted fixture data; they are not inferred by the model.",
            "A correct field score measures extraction against this fixed reference set, not general research ability.",
            "Family-level independent reviews can corroborate a SKU only when their extracted configuration fields match the official source.",
            "Live retailer prices are excluded from this benchmark and are tested separately by the mission quality gate.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), ensure_ascii=False, indent=2))
