"""Research Benchmark v2 with reproducible retrieval snapshots.

Run from backend:
    python run_research_benchmark_v2.py
    python run_research_benchmark_v2.py --offline
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any

from app.mission_executor import _ollama_json
from app.product_identity import annotate_observation_scopes
from app.evidence_resolution import resolve_evidence
from app.research_benchmark_v2 import score_research_benchmark_v2
from app.research_extraction import extract_source_observations
from app.research_snapshots import load_research_snapshots, save_research_snapshot
from app.tools import classify_research_source, web_extract

FIXTURE_PATH = Path(__file__).parent / "tests" / "fixtures" / "research_benchmark_v2.json"
SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "snapshots"


def load_benchmark() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def run_benchmark(*, offline: bool = False, snapshot_dir: str | Path = SNAPSHOT_DIR) -> dict[str, Any]:
    benchmark = load_benchmark()
    requested = []
    for candidate in benchmark["candidates"]:
        for source in candidate["sources"]:
            requested.append({
                **source, "candidate_key": candidate["benchmark_id"],
                "candidate_name": candidate["laptop_name"],
                "model_number": candidate["model_number"],
            })
    urls = list(dict.fromkeys(item["url"] for item in requested))
    extracted_by_url: dict[str, dict[str, Any]] = {}
    failed_by_url: dict[str, dict[str, Any]] = {}
    snapshot_paths: list[str] = []

    if offline:
        saved = load_research_snapshots(snapshot_dir)
        for url in urls:
            snapshot = saved.get(url)
            if snapshot is None:
                failed_by_url[url] = {"url": url, "error": "No saved snapshot; run once online first."}
            elif snapshot.get("content"):
                retrieval = snapshot.get("retrieval", {})
                extracted_by_url[url] = {
                    "url": url, "content": snapshot["content"],
                    "retrieval_method": retrieval.get("retrieval_method", "snapshot"),
                    "fallback_attempted": retrieval.get("fallback_attempted", False),
                    "fallback_status": retrieval.get("fallback_status", "snapshot"),
                    "provider_response": snapshot.get("provider_response", {}),
                }
            else:
                failed_by_url[url] = {
                    "url": url, "error": snapshot.get("retrieval", {}).get("error", "Saved extraction failed."),
                }
    else:
        for offset in range(0, len(urls), 5):
            result = web_extract(urls[offset:offset + 5], include_provider_response=True)
            for item in result.get("results", []):
                if isinstance(item, dict) and isinstance(item.get("url"), str):
                    extracted_by_url[item["url"]] = item
            for item in result.get("failed_results", []):
                if isinstance(item, dict) and isinstance(item.get("url"), str):
                    failed_by_url[item["url"]] = item

        by_url = {item["url"]: item for item in requested}
        for url in urls:
            expected = by_url[url]
            page, failure = extracted_by_url.get(url), failed_by_url.get(url)
            path = save_research_snapshot(
                snapshot_dir, url=url, content=page.get("content", "") if page else "",
                candidate_key=expected["candidate_key"], source_role=expected["role"],
                retrieval={
                    "status": "extracted" if page else "provider_failed",
                    "retrieval_method": page.get("retrieval_method") if page else None,
                    "fallback_attempted": page.get("fallback_attempted", False) if page else False,
                    "fallback_status": page.get("fallback_status", "failed") if page else (
                        failure.get("fallback_status", "failed") if failure else "not_returned"
                    ),
                    "error": failure.get("error") if failure else None,
                },
                provider_response=page.get("provider_response", {}) if page else {
                    "provider": "tavily", "failed_result": failure or {"status": "not_returned"}
                },
            )
            snapshot_paths.append(str(path))

    retrieval, sources, role_mismatches = [], [], []
    for index, expected in enumerate(requested, start=1):
        page = extracted_by_url.get(expected["url"])
        if not isinstance(page, dict) or not isinstance(page.get("content"), str) or not page["content"].strip():
            failure = failed_by_url.get(expected["url"], {})
            retrieval.append({
                "url": expected["url"], "candidate_key": expected["candidate_key"],
                "status": "snapshot_missing" if offline and not failure else (
                    "provider_failed" if failure else "not_returned"
                ),
                "error": failure.get("error"),
            })
            continue
        actual = {
            "official": "official", "independent_review": "independent_review",
            "retailer": "price",
        }.get(classify_research_source(expected["url"]), "unclassified")
        if actual != expected["role"]:
            role_mismatches.append({
                "url": expected["url"], "expected_role": expected["role"], "actual_role": actual,
            })
            retrieval.append({"url": expected["url"], "candidate_key": expected["candidate_key"],
                              "status": "source_role_mismatch"})
            continue
        retrieval.append({
            "url": expected["url"], "candidate_key": expected["candidate_key"],
            "status": "extracted", "content_chars": len(page["content"]),
            "retrieval_method": page.get("retrieval_method", "snapshot" if offline else "extract"),
            "fallback_attempted": bool(page.get("fallback_attempted", False)),
            "fallback_status": page.get("fallback_status", "snapshot" if offline else "not_needed"),
        })
        sources.append({
            "source_id": f"BENCH-V2-{index:03d}", "url": expected["url"],
            "source_type": expected["role"], "content": page["content"],
            "candidate_key": expected["candidate_key"], "candidate_name": expected["candidate_name"],
        })

    observations: list[dict[str, Any]] = []
    extraction: dict[str, Any] = {"sources_attempted": 0, "sources_with_observations": 0,
                                  "accepted_observation_count": 0, "rejected_observation_count": 0}
    identity_diagnostics, resolution_diagnostics = {}, {}
    if sources:
        observations, extraction = extract_source_observations(
            sources, _ollama_json, max_source_chars=6500
        )
        observations, identity_diagnostics = annotate_observation_scopes(observations, sources)
        observations, resolution_diagnostics = resolve_evidence(observations)

    return {
        "benchmark": benchmark["dataset_id"], "benchmark_version": benchmark["version"],
        "provider": "local_ollama", "retrieval_mode": "offline_snapshots" if offline else "live_tavily",
        "sources_requested": len(urls), "sources_retrieved_for_extraction": len(sources),
        "snapshot_directory": str(snapshot_dir), "snapshots_written": snapshot_paths,
        "retrieval": retrieval, "source_role_mismatches": role_mismatches,
        "extraction": extraction, "identity": identity_diagnostics,
        "resolution": resolution_diagnostics,
        "score": score_research_benchmark_v2(benchmark, observations),
        "observations": observations,
        "limitations": [
            "Offline mode skips Tavily but still requires local Ollama for model extraction.",
            "Scope is assigned from the evidence block containing each fact, not from page-wide SKU mentions.",
            "The three-laptop fixture is not a general-purpose research-quality certification.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ARTHUR Research Benchmark v2")
    parser.add_argument("--offline", action="store_true", help="Use saved snapshots; do not call Tavily.")
    parser.add_argument("--snapshot-dir", type=Path, default=SNAPSHOT_DIR)
    args = parser.parse_args()
    print(json.dumps(run_benchmark(offline=args.offline, snapshot_dir=args.snapshot_dir),
                     ensure_ascii=False, indent=2))
