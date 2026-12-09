"""Deterministic, source-aware research benchmark v2.

This module scores frozen benchmark predictions. It does not retrieve pages or call
an LLM; keeping scoring deterministic makes regressions reproducible.
"""
from __future__ import annotations

import re
from typing import Any

STATUSES = ("correct", "wrong", "unknown", "not_applicable")


def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else None


def _storage_gb(value: Any) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(tb|gb)", str(value or "").casefold())
    if not match:
        return None
    amount = float(match.group(1))
    return amount * 1024 if match.group(2) == "tb" else amount


def _display(value: Any) -> tuple[str | None, int | None]:
    text = str(value or "").casefold().replace(",", "")
    match = re.search(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", text)
    resolution = f"{int(match.group(1))}x{int(match.group(2))}" if match else None
    if resolution is None:
        for alias, dimensions in {
            "fhd": "1920x1080", "wuxga": "1920x1200",
            "qhd": "2560x1440", "wqxga": "2560x1600",
        }.items():
            if alias in _norm(text):
                resolution = dimensions
                break
    refresh_match = re.search(r"(\d{2,3})\s*hz", text)
    return resolution, int(refresh_match.group(1)) if refresh_match else None


def _matches(field: str, actual: Any, expected: Any) -> bool:
    if field in {"ram_gb", "vram_gb", "battery_wh"}:
        return _number(actual) is not None and _number(actual) == _number(expected)
    if field == "storage":
        return _storage_gb(actual) is not None and _storage_gb(actual) == _storage_gb(expected)
    if field in {"cpu", "gpu"}:
        # Compare the meaningful chip/model token, not vendor marketing prefixes.
        pattern = r"i[3579]\d{4,5}[a-z]{0,3}|ryzen[3579]\d{4}[a-z]{0,3}|rtx\d{4}(?:ti)?|rx\d{3,4}[a-z]{0,2}"
        a, e = re.search(pattern, _norm(actual)), re.search(pattern, _norm(expected))
        return bool(a and e and a.group() == e.group())
    if field == "display":
        a, e = _display(actual), _display(expected)
        return all(a) and a == e
    return _norm(actual) == _norm(expected)


def _source_map(candidate: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        source["url"]: source
        for source in candidate.get("sources", [])
        if isinstance(source, dict) and isinstance(source.get("url"), str)
    }


def score_research_benchmark_v2(
    benchmark: dict[str, Any],
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score factual correctness and source/configuration attribution separately.

    Each observation must carry candidate_key, model_number, field, value,
    source_url and source_role. Missing observations count as unknown.
    """
    if not isinstance(benchmark, dict) or not isinstance(benchmark.get("candidates"), list):
        raise ValueError("Benchmark must contain a candidates list.")
    if not isinstance(observations, list):
        raise ValueError("Observations must be a list.")

    totals = {"correct": 0, "wrong": 0, "unknown": 0, "not_applicable": 0}
    attribution = {"correct": 0, "wrong": 0, "unknown": 0}
    unsupported_claims = 0
    candidate_reports = []
    known_candidate_keys = {_norm(c["benchmark_id"]) for c in benchmark["candidates"]}
    for item in observations:
        if not isinstance(item, dict) or _norm(item.get("candidate_key")) not in known_candidate_keys:
            unsupported_claims += 1

    for candidate in benchmark["candidates"]:
        key = candidate["benchmark_id"]
        fields = candidate.get("expected", {})
        sources = _source_map(candidate)
        candidate_items = [
            item for item in observations
            if isinstance(item, dict) and _norm(item.get("candidate_key")) == _norm(key)
        ]
        field_reports = {}

        for field, spec in fields.items():
            expected = spec.get("value")
            if expected is None:
                totals["not_applicable"] += 1
                field_reports[field] = {"status": "not_applicable", "expected": None, "predicted": []}
                continue

            items = [item for item in candidate_items if item.get("field") == field]
            usable = [
                item for item in items
                if item.get("value") is not None
                and str(item.get("value")).strip().casefold()
                not in {"", "null", "none", "n/a", "na", "unknown", "not available"}
            ]
            if not usable:
                status = "unknown"
                totals[status] += 1
                attribution["unknown"] += 1
                field_reports[field] = {"status": status, "expected": expected, "predicted": []}
                continue

            field_correct = all(_matches(field, item.get("value"), expected) for item in usable)
            status = "correct" if field_correct else "wrong"
            totals[status] += 1

            item_attribution = []
            for item in usable:
                url = item.get("source_url")
                source = sources.get(url) if isinstance(url, str) else None
                model_ok = _norm(item.get("model_number")) in {
                    _norm(v) for v in candidate.get("accepted_identifiers", [])
                }
                role_ok = bool(source) and item.get("source_role") == source.get("role")
                field_supported = bool(source) and field in source.get("supports_fields", [])
                identity_ok = (
                    item.get("configuration_scope") == "exact"
                    and item.get("evidence_scope") in {"exact_sku", "same_config"}
                )
                attribution_ok = model_ok and role_ok and field_supported and identity_ok
                item_attribution.append(attribution_ok)
                if not attribution_ok:
                    unsupported_claims += 1

            # A factual match from an ineligible/family-level source is not a
            # source-attributed correct fact.
            attr_status = "correct" if all(item_attribution) else "wrong"
            attribution[attr_status] += 1
            field_reports[field] = {
                "status": status,
                "attribution_status": attr_status,
                "expected": expected,
                "predicted": [item.get("value") for item in usable],
                "source_urls": [item.get("source_url") for item in usable],
            }

        candidate_reports.append({
            "benchmark_id": key,
            "model_number": candidate.get("model_number"),
            "fields": field_reports,
        })

    applicable = totals["correct"] + totals["wrong"] + totals["unknown"]
    known = totals["correct"] + totals["wrong"]
    attr_total = attribution["correct"] + attribution["wrong"]
    return {
        "benchmark_version": benchmark.get("version", "unspecified"),
        "candidate_count": len(benchmark["candidates"]),
        "field_count": sum(len(c.get("expected", {})) for c in benchmark["candidates"]),
        "counts": totals,
        "accuracy": totals["correct"] / known if known else None,
        "coverage": known / applicable if applicable else 0.0,
        "unknown_rate": totals["unknown"] / applicable if applicable else 0.0,
        "attribution_counts": attribution,
        "attribution_accuracy": attribution["correct"] / attr_total if attr_total else None,
        "unsupported_claim_count": unsupported_claims,
        "candidates": candidate_reports,
    }
