from datetime import datetime, timezone

import pytest

from app.research_evidence import normalize_observations, evaluate_laptop_quality_gate


def _source_map():
    return {
        "https://www.asus.com/specs": {"source_type": "official", "source_id": "S1", "source_text": "ROG-ABC123 LEGION-XYZ456 PREDATOR-DEF789"},
        "https://www.notebookcheck.net/review": {"source_type": "independent_review", "source_id": "S2", "source_text": "ROG-ABC123 LEGION-XYZ456 PREDATOR-DEF789"},
        "https://www.amazon.in/listing": {"source_type": "price", "source_id": "S3", "source_text": "ROG-ABC123 LEGION-XYZ456 PREDATOR-DEF789"},
    }


def _observations(model="ROG-ABC123", price_date="2026-12-07"):
    items = []
    for field, value, url in [
        ("cpu", "Intel Core Ultra 9", "https://www.asus.com/specs"),
        ("gpu", "RTX 5060", "https://www.asus.com/specs"),
        ("vram_gb", 8, "https://www.asus.com/specs"),
        ("cpu", "Intel Core Ultra 9", "https://www.notebookcheck.net/review"),
        ("gpu", "RTX 5060", "https://www.notebookcheck.net/review"),
        ("vram_gb", 8, "https://www.notebookcheck.net/review"),
        ("price_inr", 99999, "https://www.amazon.in/listing"),
    ]:
        items.append({
            "laptop_name": "Test Laptop",
            "model_number": model,
            "field": field,
            "value": value,
            "source_url": url,
            "source_date": price_date if field == "price_inr" else None,
        })
    return items


def test_normalize_observations_derives_role_and_source_id_from_provenance():
    records = normalize_observations(
        _observations(),
        _source_map(),
        datetime(2026, 12, 8, tzinfo=timezone.utc),
    )
    assert records[0]["source_role"] == "official"
    assert records[0]["source_id"] == "S1"
    assert records[-1]["source_role"] == "price"
    assert records[-1]["value"] == 99999


def test_normalize_rejects_sku_copied_from_another_source():
    items = _observations()
    items[3]["model_number"] = "DIFFERENT-SKU-999"
    with pytest.raises(ValueError, match="not explicitly present"):
        normalize_observations(items, _source_map())


def test_normalize_rejects_model_invented_source_urls():
    items = _observations()
    items[0]["source_url"] = "https://fake.example/specs"
    with pytest.raises(ValueError, match="unextracted source URL"):
        normalize_observations(items, _source_map())


def test_normalize_rejects_retailer_as_technical_spec_source():
    items = _observations()
    items[0]["source_url"] = "https://www.amazon.in/listing"
    with pytest.raises(ValueError, match="cannot establish technical specs"):
        normalize_observations(items, _source_map())


def test_quality_gate_requires_three_complete_laptops_and_fresh_price():
    all_items = []
    for model in ("ROG-ABC123", "LEGION-XYZ456", "PREDATOR-DEF789"):
        all_items.extend(_observations(model))
    records = normalize_observations(
        all_items,
        _source_map(),
        datetime(2026, 12, 8, tzinfo=timezone.utc),
    )
    result = evaluate_laptop_quality_gate(
        records, now=datetime(2026, 12, 8, tzinfo=timezone.utc)
    )
    assert result["passed"] is True
    assert result["eligible_laptop_count"] == 3


def test_quality_gate_rejects_old_price_and_missing_review():
    items = _observations(price_date="2026-11-01")
    items = [item for item in items if item["source_url"] != "https://www.notebookcheck.net/review"]
    records = normalize_observations(
        items, _source_map(),
        datetime(2026, 12, 8, tzinfo=timezone.utc) - __import__("datetime").timedelta(days=10),
    )
    result = evaluate_laptop_quality_gate(
        records, now=datetime(2026, 12, 8, tzinfo=timezone.utc)
    )
    assert result["passed"] is False
    assert any("independent review" in " ".join(x["missing_requirements"]) for x in result["laptops"])
    assert any("price dated within 7 days" in " ".join(x["missing_requirements"]) for x in result["laptops"])


def test_quality_gate_requires_three_overlapping_configuration_fields():
    items = _observations()
    items = [
        item for item in items
        if not (
            item["source_url"] == "https://www.notebookcheck.net/review"
            and item["field"] == "vram_gb"
        )
    ]
    records = normalize_observations(items, _source_map())
    result = evaluate_laptop_quality_gate(
        records, now=datetime(2026, 12, 8, tzinfo=timezone.utc)
    )
    assert result["passed"] is False
    assert result["laptops"][0]["configuration_match"] is False
    assert "exact configuration match between official and review sources" in (
        result["laptops"][0]["missing_requirements"]
    )


def test_quality_gate_flags_conflicting_values():
    items = _observations()
    items.append({
        "laptop_name": "Test Laptop",
        "model_number": "ROG-ABC123",
        "field": "vram_gb",
        "value": 12,
        "source_url": "https://www.notebookcheck.net/review",
        "source_date": None,
    })
    records = normalize_observations(items, _source_map())
    result = evaluate_laptop_quality_gate(
        records, now=datetime(2026, 12, 8, tzinfo=timezone.utc)
    )
    assert result["passed"] is False
    assert "vram_gb" in result["laptops"][0]["conflicting_fields"]


def test_normalize_treats_malformed_optional_source_date_as_unknown():
    items = _observations()
    items[0]["source_date"] = "Published sometime in 2024"
    items[1]["source_date"] = "not-a-date"
    items[2]["source_date"] = 2026
    records = normalize_observations(
        items,
        _source_map(),
        datetime(2026, 12, 8, tzinfo=timezone.utc),
    )
    assert records[0]["source_date"] is None
    assert records[1]["source_date"] is None
    assert records[2]["source_date"] is None
    assert len(records) == len(items)
