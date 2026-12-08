"""Fixed laptop extraction benchmark with component-aware field scoring."""
from __future__ import annotations

import re
from typing import Any

BENCHMARK_FIELDS = (
    "cpu", "gpu", "vram_gb", "ram_gb", "storage", "display", "battery_wh",
    "price_inr",
)

LAPTOP_BENCHMARK = (
    {
        "benchmark_id": "lenovo-loq-15irx9",
        "laptop_name": "Lenovo LOQ 15IRX9",
        "model_number": "83DV01BHIN",
        "sources": {
            "official": "https://psref.lenovo.com/Detail/LOQ_15IRX9?M=83DV01BHIN",
            "independent_review": "https://www.notebookcheck.net/Lenovo-LOQ-15-review-The-FHD-gaming-laptop-with-an-RTX-4060-from-around-US-1-000.860325.0.html",
        },
        "expected": {
            "cpu": "i7-13650HX", "gpu": "RTX 4060", "vram_gb": 8,
            "ram_gb": 16, "storage": "1TB", "display": "FHD 144Hz",
            "battery_wh": 60, "price_inr": None,
        },
    },
    {
        "benchmark_id": "acer-nitro-v16-anv16-41",
        "laptop_name": "Acer Nitro V 16 ANV16-41",
        "model_number": "ANV16-41",
        "sources": {
            "official": "https://blog.acer.com/en/discussion/2067/nitro-v-16-the-swift-and-reliable-gaming-laptop",
            "independent_review": "https://www.notebookcheck.net/Acer-Nitro-V-16-ANV16-41-review-An-affordable-gaming-laptop-with-a-hitch.928048.0.html",
        },
        "expected": {
            "cpu": "AMD Ryzen 7 8845HS", "gpu": "NVIDIA GeForce RTX 4060",
            "vram_gb": 8, "ram_gb": 16, "storage": "1TB",
            "display": "1920x1200 165Hz", "battery_wh": 57, "price_inr": None,
        },
    },
    {
        "benchmark_id": "dell-g16-7630",
        "laptop_name": "Dell G16 7630",
        "model_number": "G16 7630",
        "sources": {
            "official": "https://www.dell.com/en-uk/shop/game-laptops/g16/spd/g-series-16-7630-laptop",
            "independent_review": "https://www.notebookcheck.net/Dell-G16-2024-laptop-review-An-affordable-Alienware-alternative-from-the-same-manufacturer.803280.0.html",
        },
        "expected": {
            "cpu": "Intel Core i7-13650HX", "gpu": "NVIDIA GeForce RTX 4060",
            "vram_gb": 8, "ram_gb": 16, "storage": "1TB",
            "display": "2560x1600 165Hz", "battery_wh": 86, "price_inr": None,
        },
    },
)


def _normalized_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().casefold()
    if text in {"", "null", "none", "n/a", "na", "unknown", "not available"}:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(match.group()) if match else None


def _storage_gb(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).casefold().replace(",", "")
    if text.strip() in {"", "null", "none", "n/a", "na", "unknown"}:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)\s*(tb|gb)", text)
    if not match:
        return None
    amount = float(match.group(1))
    return amount * 1024 if match.group(2) == "tb" else amount


def _display_components(value: Any) -> tuple[str | None, int | None]:
    """Return resolution and refresh rate; partial values are not complete specs."""
    text = str(value or "").casefold().replace(",", "")
    resolution_match = re.search(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", text)
    resolution = (
        f"{int(resolution_match.group(1))}x{int(resolution_match.group(2))}"
        if resolution_match else None
    )
    if resolution is None:
        aliases = {
            "fhd": "1920x1080", "fullhd": "1920x1080",
            "wuxga": "1920x1200", "qhd": "2560x1440",
            "wqxga": "2560x1600", "uhd": "3840x2160",
        }
        compact = _normalized_text(text)
        for alias, dimensions in aliases.items():
            if alias in compact:
                resolution = dimensions
                break
    refresh_match = re.search(r"(\d{2,3})\s*hz", text)
    refresh = int(refresh_match.group(1)) if refresh_match else None
    return resolution, refresh


def _model_core(value: Any) -> str:
    compact = _normalized_text(value)
    patterns = (
        r"i[3579]\\d{4,5}[a-z]{0,3}|"
        r"ryzen[3579]\\d{4}[a-z]{0,3}|"
        r"ultra[3579]\\d{3}[a-z]{0,2}|"
        r"rtx\\d{4}(?:ti)?|gtx\\d{4}(?:ti)?|"
        r"rx\\d{3,4}[a-z]{0,2}|arc[a-z]?\\d{3,4}[a-z]?"
    )
    match = re.search(patterns, compact)
    return match.group() if match else compact


def _field_matches(field: str, predicted: Any, expected: Any) -> bool:
    if expected is None:
        return predicted is None or predicted == ""
    if field in {"vram_gb", "ram_gb", "battery_wh"}:
        actual_number = _numeric(predicted)
        expected_number = _numeric(expected)
        return actual_number is not None and actual_number == expected_number
    if field == "storage":
        actual_size = _storage_gb(predicted)
        expected_size = _storage_gb(expected)
        return actual_size is not None and actual_size == expected_size
    if field in {"cpu", "gpu"}:
        actual_core = _model_core(predicted)
        expected_core = _model_core(expected)
        return bool(actual_core and actual_core == expected_core)
    if field == "display":
        actual_resolution, actual_refresh = _display_components(predicted)
        expected_resolution, expected_refresh = _display_components(expected)
        return (
            actual_resolution is not None and actual_refresh is not None
            and actual_resolution == expected_resolution
            and actual_refresh == expected_refresh
        )
    expected_text = _normalized_text(expected)
    actual_text = _normalized_text(predicted)
    return bool(expected_text and expected_text in actual_text)


def _is_partial_display(value: Any) -> bool:
    resolution, refresh = _display_components(value)
    return (resolution is not None) != (refresh is not None)


def _matches_candidate(item: dict[str, Any], laptop: dict[str, Any]) -> bool:
    candidate_key = item.get("candidate_key")
    if isinstance(candidate_key, str) and candidate_key.strip():
        return _normalized_text(candidate_key) == _normalized_text(laptop["benchmark_id"])
    model_number = item.get("model_number")
    if not isinstance(model_number, str):
        return False
    actual = _normalized_text(model_number)
    expected = _normalized_text(laptop["model_number"])
    return actual == expected or expected in actual


def score_laptop_benchmark(predicted_observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Score complete field values; partial display data remains unknown, not wrong."""
    if not isinstance(predicted_observations, list):
        raise ValueError("Predicted benchmark observations must be a list.")
    counts = {"correct": 0, "wrong": 0, "unknown": 0, "not_applicable": 0}
    partial_count = 0
    laptop_results = []
    for laptop in LAPTOP_BENCHMARK:
        candidates = [
            item for item in predicted_observations
            if isinstance(item, dict) and _matches_candidate(item, laptop)
        ]
        field_results = {}
        for field in BENCHMARK_FIELDS:
            expected = laptop["expected"][field]
            values = [
                item.get("value") for item in candidates
                if item.get("field") == field
                and item.get("value") is not None
                and not (
                    isinstance(item.get("value"), str)
                    and item["value"].strip().casefold()
                    in {"", "null", "none", "n/a", "na", "unknown", "not available"}
                )
            ]
            source_refs = [
                {
                    "url": item.get("source_url"),
                    "role": item.get("source_role"),
                }
                for item in candidates if item.get("field") == field
            ]
            completeness = "complete"
            if expected is None:
                status = "wrong" if values else "not_applicable"
                predicted = values
            elif not values:
                status = "unknown"
                predicted = None
            elif field == "display" and all(_is_partial_display(value) for value in values):
                status = "unknown"
                completeness = "partial"
                partial_count += 1
                predicted = values
            elif all(_field_matches(field, value, expected) for value in values):
                status = "correct"
                predicted = values
            elif any(_field_matches(field, value, expected) for value in values):
                status = "wrong"
                predicted = values
            else:
                status = "wrong"
                predicted = values
            counts[status] += 1
            field_results[field] = {
                "status": status,
                "completeness": completeness,
                "expected": expected,
                "predicted": predicted,
                "sources": source_refs,
            }
        laptop_results.append({
            "benchmark_id": laptop["benchmark_id"],
            "laptop_name": laptop["laptop_name"],
            "model_number": laptop["model_number"],
            "sources": laptop["sources"],
            "fields": field_results,
        })

    total = sum(counts.values())
    scored_total = counts["correct"] + counts["wrong"] + counts["unknown"]
    known = counts["correct"] + counts["wrong"]
    return {
        "laptop_count": len(LAPTOP_BENCHMARK),
        "field_count": total,
        "scored_field_count": scored_total,
        "not_applicable_field_count": counts["not_applicable"],
        "partial_field_count": partial_count,
        "counts": counts,
        "accuracy": counts["correct"] / known if known else None,
        "coverage": known / scored_total if scored_total else 0.0,
        "unknown_rate": counts["unknown"] / scored_total if scored_total else 0.0,
        "laptops": laptop_results,
    }
