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
            item["model_number"] == "83DV00FXUS"
            and item["field"] == "gpu"
        )
    ]
    predictions.append({
        "model_number": "83DV00FXUS",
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
        "model_number": "83DV00FXUS",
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



def test_display_requires_both_resolution_and_refresh_rate():
    partial = [{
        "model_number": "83DV00FXUS",
        "field": "display",
        "value": "1920x1080",
    }]
    result = score_laptop_benchmark(partial)
    display = result["laptops"][0]["fields"]["display"]
    assert display["status"] == "unknown"
    assert display["completeness"] == "partial"
    assert display["predicted"] == ["1920x1080"]
    assert result["partial_field_count"] == 1
    assert result["counts"]["wrong"] == 0


def test_display_resolution_and_refresh_rate_are_compared_as_a_compound_spec():
    predictions = [{
        "model_number": "83DV00FXUS",
        "field": "display",
        "value": "15.6-inch FHD (1920x1080) 144Hz IPS",
    }]
    result = score_laptop_benchmark(predictions)
    assert result["laptops"][0]["fields"]["display"]["status"] == "correct"


def test_null_like_strings_are_not_scored_as_wrong_specifications():
    predictions = [{
        "model_number": "83DV00FXUS",
        "field": "battery_wh",
        "value": "null",
    }]
    result = score_laptop_benchmark(predictions)
    assert result["laptops"][0]["fields"]["battery_wh"]["status"] == "unknown"
    assert result["counts"]["wrong"] == 0


def test_benchmark_uses_trusted_candidate_key_when_source_identifiers_differ():
    predictions = [{
        "candidate_key": "lenovo-loq-15-gen-9",
        "model_number": "83DV00FXUS",
        "field": "cpu",
        "value": "Intel Core i7-13650HX",
        "source_url": "https://psref.lenovo.com/Detail/LOQ_15IRX9?M=83DV00FXUS",
        "source_role": "official",
    }]
    result = score_laptop_benchmark(predictions)
    assert result["laptops"][0]["fields"]["cpu"]["status"] == "correct"



def test_benchmark_matches_cpu_and_gpu_core_ids_without_vendor_prefix():
    predictions = [
        {
            "model_number": "ANV16-41-R5J0",
            "field": "cpu",
            "value": "Ryzen 7 8845HS",
        },
        {
            "model_number": "ANV16-41-R5J0",
            "field": "gpu",
            "value": "RTX 4060 Laptop GPU",
        },
    ]
    result = score_laptop_benchmark(predictions)
    fields = result["laptops"][1]["fields"]
    assert fields["cpu"]["status"] == "correct"
    assert fields["gpu"]["status"] == "correct"
