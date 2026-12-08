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
    assert result["counts"] == {"correct": 24, "wrong": 0, "unknown": 0}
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
    assert result["counts"] == {"correct": 22, "wrong": 1, "unknown": 1}
    assert result["accuracy"] == 22 / 23
    assert result["coverage"] == 23 / 24
    assert result["unknown_rate"] == 1 / 24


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
