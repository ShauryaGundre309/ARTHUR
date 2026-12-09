import json
from pathlib import Path

import pytest

from app.research_benchmark_v2 import score_research_benchmark_v2


FIXTURE = Path(__file__).parent / "fixtures" / "research_benchmark_v2.json"
BENCHMARK = json.loads(FIXTURE.read_text(encoding="utf-8"))


def _perfect_predictions():
    result = []
    for candidate in BENCHMARK["candidates"]:
        for field, spec in candidate["expected"].items():
            value = spec["value"]
            if value is None:
                continue
            source = next(
                source for source in candidate["sources"]
                if source["configuration_scope"] == "exact"
                and field in source["supports_fields"]
            )
            result.append({
                "candidate_key": candidate["benchmark_id"],
                "model_number": candidate["model_number"],
                "field": field,
                "value": value,
                "source_url": source["url"],
                "source_role": source["role"],
                "configuration_scope": "exact",
                "evidence_scope": "exact_sku",
            })
    return result


def test_v2_fixture_has_valid_exact_sources_for_every_scored_field():
    for candidate in BENCHMARK["candidates"]:
        exact_urls = {
            source["url"] for source in candidate["sources"]
            if source["configuration_scope"] == "exact"
        }
        for field, spec in candidate["expected"].items():
            if spec["value"] is None:
                continue
            assert any(
                source["url"] in exact_urls and field in source["supports_fields"]
                for source in candidate["sources"]
            ), (candidate["benchmark_id"], field)


def test_perfect_predictions_score_correct_and_attributed():
    result = score_research_benchmark_v2(BENCHMARK, _perfect_predictions())
    assert result["candidate_count"] == 3
    assert result["counts"]["wrong"] == 0
    assert result["counts"]["unknown"] == 0
    assert result["accuracy"] == 1.0
    assert result["coverage"] == 1.0
    assert result["attribution_accuracy"] == 1.0
    assert result["unsupported_claim_count"] == 0


def test_wrong_value_is_separate_from_correct_source_attribution():
    predictions = _perfect_predictions()
    target = next(item for item in predictions if item["field"] == "gpu")
    target["value"] = "NVIDIA GeForce RTX 4050"
    result = score_research_benchmark_v2(BENCHMARK, predictions)
    assert result["counts"]["wrong"] == 1
    assert result["attribution_counts"]["correct"] == len(predictions)
    assert result["accuracy"] < 1.0


def test_family_review_cannot_claim_exact_configuration_attribution():
    predictions = _perfect_predictions()
    candidate = BENCHMARK["candidates"][0]
    family_review = next(s for s in candidate["sources"] if s["configuration_scope"] == "family")
    target = next(
        item for item in predictions
        if item["candidate_key"] == candidate["benchmark_id"] and item["field"] == "gpu"
    )
    target["source_url"] = family_review["url"]
    target["source_role"] = family_review["role"]
    target["configuration_scope"] = "family"
    target["evidence_scope"] = "family"
    result = score_research_benchmark_v2(BENCHMARK, predictions)
    assert result["attribution_counts"]["wrong"] == 1
    assert result["unsupported_claim_count"] == 1


def test_wrong_candidate_identity_is_not_accepted_as_attributed():
    predictions = _perfect_predictions()
    predictions[0]["model_number"] = "UNRELATED-SKU"
    result = score_research_benchmark_v2(BENCHMARK, predictions)
    assert result["attribution_counts"]["wrong"] == 1
    assert result["unsupported_claim_count"] == 1


def test_missing_fact_counts_as_unknown_not_correct():
    predictions = _perfect_predictions()
    predictions.pop()
    result = score_research_benchmark_v2(BENCHMARK, predictions)
    assert result["counts"]["unknown"] == 1
    assert result["coverage"] < 1.0


def test_conflicting_duplicate_fact_fails_fact_accuracy():
    predictions = _perfect_predictions()
    duplicate = dict(next(item for item in predictions if item["field"] == "gpu"))
    duplicate["value"] = "NVIDIA GeForce RTX 4050"
    predictions.append(duplicate)
    result = score_research_benchmark_v2(BENCHMARK, predictions)
    assert result["counts"]["wrong"] == 1


def test_invalid_inputs_raise_clear_errors():
    with pytest.raises(ValueError, match="candidates"):
        score_research_benchmark_v2({}, [])
    with pytest.raises(ValueError, match="Observations"):
        score_research_benchmark_v2(BENCHMARK, {})


def test_unknown_candidate_key_is_counted_as_unsupported_claim():
    predictions = _perfect_predictions()
    predictions[0]["candidate_key"] = "candidate-not-in-benchmark"
    result = score_research_benchmark_v2(BENCHMARK, predictions)
    assert result["unsupported_claim_count"] == 1


def test_unregistered_source_url_is_not_attributed():
    predictions = _perfect_predictions()
    predictions[0]["source_url"] = "https://untrusted.example/specs"
    result = score_research_benchmark_v2(BENCHMARK, predictions)
    assert result["attribution_counts"]["wrong"] == 1
    assert result["unsupported_claim_count"] == 1


def test_missing_live_scope_cannot_borrow_exact_scope_from_static_fixture():
    predictions = _perfect_predictions()
    predictions[0].pop("evidence_scope")
    predictions[0].pop("configuration_scope")
    result = score_research_benchmark_v2(BENCHMARK, predictions)
    assert result["attribution_counts"]["wrong"] == 1
    assert result["unsupported_claim_count"] == 1
