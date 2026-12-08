"""Run ARTHUR's fixed three-laptop extraction benchmark against live source pages.

Run from backend with the virtual environment active:
    python run_research_benchmark.py

This uses Tavily extraction and local Ollama only. It does not call the cloud model.
"""
from __future__ import annotations

import json

from app.mission_executor import _ollama_json
from app.research_benchmark import LAPTOP_BENCHMARK, score_laptop_benchmark
from app.research_evidence import normalize_observations
from app.tools import classify_research_source, web_extract


def run_benchmark() -> dict:
    requested_urls = []
    for laptop in LAPTOP_BENCHMARK:
        requested_urls.extend(laptop["sources"].values())
    requested_urls = list(dict.fromkeys(requested_urls))

    extracted_sources = []
    failures = []
    for offset in range(0, len(requested_urls), 5):
        batch = requested_urls[offset:offset + 5]
        result = web_extract(batch)
        extracted_sources.extend(result.get("results", []))
        failures.append(result.get("failed_count", 0))

    source_map = {}
    source_payload = []
    for index, source in enumerate(extracted_sources, start=1):
        url = source.get("url")
        content = source.get("content")
        if not isinstance(url, str) or not isinstance(content, str) or not content.strip():
            continue
        detected = classify_research_source(url)
        role = {
            "official": "official",
            "independent_review": "independent_review",
            "retailer": "price",
        }.get(detected, "unclassified")
        source_id = f"BENCH-SRC-{index:03d}"
        source_map[url] = {
            "source_type": role,
            "source_id": source_id,
            "source_text": content[:3000],
        }
        source_payload.append({
            "source_id": source_id,
            "source_url": url,
            "source_role": role,
            "page_text": content[:3000],
        })

    if not source_payload:
        raise RuntimeError(
            "Benchmark sources could not be extracted. Check TAVILY_API_KEY and network access."
        )

    extraction = _ollama_json([
        {
            "role": "system",
            "content": (
                "You are a factual specification extractor. Extract only values explicitly "
                "present in the supplied source text. Return JSON with exactly one key: "
                "observations. Each observation must contain laptop_name, model_number, "
                "field, value, source_url, source_date. Allowed fields: cpu, gpu, vram_gb, "
                "ram_gb, storage, display, battery_wh. Do not extract prices in this "
                "benchmark because no retailer price sources are supplied. Set source_date "
                "to null unless the page explicitly states a complete ISO date (YYYY-MM-DD). "
                "Use the exact model or "
                "platform identifier shown in that individual source; do not copy an "
                "identifier from another source. Omit absent fields. Never invent a price, "
                "date, URL, model number, or specification."
            ),
        },
        {
            "role": "user",
            "content": json.dumps({"sources": source_payload}, ensure_ascii=False),
        },
    ])
    raw = extraction.get("observations")
    if not isinstance(raw, list):
        raise RuntimeError("Ollama benchmark extraction did not return an observations list.")

    accepted = []
    rejected_count = 0
    rejection_reasons: dict[str, int] = {}
    for item in raw:
        try:
            accepted.extend(normalize_observations([item], source_map))
        except (TypeError, ValueError) as exc:
            rejected_count += 1
            reason = str(exc)
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
    for index, item in enumerate(accepted, start=1):
        item["record_id"] = f"BENCH-OBS-{index:04d}"

    score = score_laptop_benchmark(accepted)
    return {
        "benchmark": "fixed_three_laptop_spec_extraction",
        "provider": "local_ollama",
        "model_count": len(LAPTOP_BENCHMARK),
        "sources_requested": len(requested_urls),
        "sources_extracted": len(source_payload),
        "failed_source_count": sum(value for value in failures if isinstance(value, int)),
        "raw_observation_count": len(raw),
        "accepted_observation_count": len(accepted),
        "rejected_observations": rejected_count,
        "rejection_reasons": rejection_reasons,
        "score": score,
        "observations": accepted,
        "limitations": [
            "This benchmark measures extraction against a small fixed reference set, not general research ability.",
            "The price field is intentionally expected to remain unknown because live prices are volatile.",
            "A correct field score does not independently prove the source page is authoritative.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), ensure_ascii=False, indent=2))
