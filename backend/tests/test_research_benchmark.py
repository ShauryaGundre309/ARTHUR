import copy

from app.research_benchmark import (
    BENCHMARK_FIELDS,
    LAPTOP_BENCHMARK,
    score_laptop_benchmark,
)


def _perfect_predictions():
    predictions = []
    for laptop in LAPTOP_BENCHMARK:
        for field in BENCHMARK_FIELDS:
            value = laptop["expected"][field]
            if value is not None:
                predictions.append({
                    "model_number": laptop["model_number"],
                    "field": field,
                    "value": value,
                })
    return predictions


def test_fixed_benchmark_has_three_laptops_and_scores_per_field():
    result = score_laptop_benchmark(_perfect_predictions())
    assert result["laptop_count"] == 3
    assert result["field_count"] == 24
    assert result["scored_field_count"] == 21
    assert result["not_applicable_field_count"] == 3
    assert result["counts"] == {"correct": 21, "wrong": 0, "unknown": 0, "not_applicable": 3}
    assert result["accuracy"] == 1.0
    assert result["coverage"] == 1.0


def test_benchmark_reports_wrong_unknown_accuracy_and_coverage_separately():
    predictions = _perfect_predictions()
    predictions = [
        item for item in predictions
        if not (
            item["model_number"] == "83DV01BHIN"
            and item["field"] == "gpu"
        )
    ]
    predictions.append({
        "model_number": "83DV01BHIN",
        "field": "cpu",
        "value": "Intel Core i5-13450HX",
    })

    result = score_laptop_benchmark(predictions)
    assert result["counts"] == {"correct": 19, "wrong": 1, "unknown": 1, "not_applicable": 3}
    assert result["accuracy"] == 19 / 20
    assert result["coverage"] == 20 / 21
    assert result["unknown_rate"] == 1 / 21


def test_benchmark_marks_invented_live_price_as_wrong():
    predictions = _perfect_predictions()
    predictions.append({
        "model_number": "83DV01BHIN",
        "field": "price_inr",
        "value": 111990,
    })
    result = score_laptop_benchmark(predictions)
    assert result["counts"]["wrong"] == 1
    assert result["laptops"][0]["fields"]["price_inr"]["status"] == "wrong"


def test_empty_extraction_has_no_accuracy_and_zero_coverage():
    result = score_laptop_benchmark([])
    assert result["accuracy"] is None
    assert result["coverage"] == 0.0
    assert result["unknown_rate"] == 1.0
    assert result["counts"] == {"correct": 0, "wrong": 0, "unknown": 21, "not_applicable": 3}
