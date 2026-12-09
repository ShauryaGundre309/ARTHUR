from datetime import datetime, timezone

import pytest

from app.research_evidence import normalize_observations, evaluate_laptop_quality_gate


def _source_map():
    return {
        "https://www.asus.com/specs": {"source_type": "official", "source_id": "S1", "source_text": "ROG-ABC123 LEGION-XYZ456 PREDATOR-DEF789", "configuration_scope": "exact"},
        "https://www.notebookcheck.net/review": {"source_type": "independent_review", "source_id": "S2", "source_text": "ROG-ABC123 LEGION-XYZ456 PREDATOR-DEF789", "configuration_scope": "exact"},
        "https://www.amazon.in/listing": {"source_type": "price", "source_id": "S3", "source_text": "ROG-ABC123 LEGION-XYZ456 PREDATOR-DEF789", "configuration_scope": "exact"},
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
    assert any("price retrieved within 7 days" in " ".join(x["missing_requirements"]) for x in result["laptops"])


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
    assert "matching CPU, GPU, and at least one additional configuration field across official and review sources" in (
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



def test_normalize_rejects_null_like_strings_as_values():
    items = _observations()
    items[0]["value"] = "null"
    with pytest.raises(ValueError, match="null-like"):
        normalize_observations(items, _source_map())


def test_quality_gate_groups_source_specific_identifiers_by_trusted_candidate_key():
    source_map = _source_map()
    for metadata in source_map.values():
        metadata["candidate_key"] = "Lenovo LOQ 15IRX9"
        metadata["candidate_name"] = "Lenovo LOQ 15IRX9"
        metadata["source_text"] += (
            " 83DV01BHIN LOQ-15IRX9-REVIEW LOQ-15IRX9-PRICE"
        )
    items = _observations()
    items[0]["model_number"] = "83DV01BHIN"
    items[1]["model_number"] = "83DV01BHIN"
    items[2]["model_number"] = "83DV01BHIN"
    items[3]["model_number"] = "LOQ-15IRX9-REVIEW"
    items[4]["model_number"] = "LOQ-15IRX9-REVIEW"
    items[5]["model_number"] = "LOQ-15IRX9-REVIEW"
    items[6]["model_number"] = "LOQ-15IRX9-PRICE"
    records = normalize_observations(
        items,
        source_map,
        datetime(2026, 12, 8, tzinfo=timezone.utc),
    )
    result = evaluate_laptop_quality_gate(
        records,
        minimum_laptops=1,
        now=datetime(2026, 12, 8, tzinfo=timezone.utc),
    )
    assert result["passed"] is True
    assert result["laptops"][0]["candidate_key"] == "Lenovo LOQ 15IRX9"
    assert result["laptops"][0]["configuration_match"] is True


def test_quality_gate_does_not_treat_different_retail_prices_as_spec_conflicts():
    items = _observations()
    items.append({
        "laptop_name": "Test Laptop",
        "model_number": "ROG-ABC123",
        "field": "price_inr",
        "value": 104999,
        "source_url": "https://www.amazon.in/listing",
        "source_date": None,
    })
    records = normalize_observations(
        items,
        _source_map(),
        datetime(2026, 12, 8, tzinfo=timezone.utc),
    )
    result = evaluate_laptop_quality_gate(
        records,
        minimum_laptops=1,
        now=datetime(2026, 12, 8, tzinfo=timezone.utc),
    )
    assert "price_inr" not in result["laptops"][0]["conflicting_fields"]
    assert result["laptops"][0]["price_range_inr"] == [99999.0, 104999.0]



def test_quality_gate_normalizes_display_aliases_and_vendor_prefixes():
    source_map = _source_map()
    for metadata in source_map.values():
        metadata["candidate_key"] = "Acer Nitro V16"
        metadata["candidate_name"] = "Acer Nitro V16"
        metadata["source_text"] += (
            " Acer Nitro V16 ANV16-41 Ryzen 7 8845HS AMD Ryzen 7 8845HS "
            "NVIDIA GeForce RTX 4060 Graphics Memory 8GB "
            "Display WUXGA 165Hz ANV16-41-PRICE"
        )
    # The review's exact regional SKU must appear in that review's own text.
    source_map["https://www.notebookcheck.net/review"]["source_text"] += " ANV16-41-R5AT"
    items = [
        {
            "laptop_name": "Acer Nitro V16",
            "model_number": model,
            "field": field,
            "value": value,
            "source_url": url,
            "source_date": None,
        }
        for model, url, values in [
            ("ANV16-41", "https://www.asus.com/specs", {
                "cpu": "AMD Ryzen 7 8845HS",
                "gpu": "NVIDIA GeForce RTX 4060",
                "display": "1920x1200 165Hz",
            }),
            ("ANV16-41-R5AT", "https://www.notebookcheck.net/review", {
                "cpu": "Ryzen 7 8845HS",
                "gpu": "RTX 4060",
                "display": "WUXGA 165Hz",
            }),
        ]
        for field, value in values.items()
    ]
    # Include a valid price to make the single-candidate test eligible.
    items.append({
        "laptop_name": "Acer Nitro V16",
        "model_number": "ANV16-41-PRICE",
        "field": "price_inr",
        "value": 99999,
        "source_url": "https://www.amazon.in/listing",
        "source_date": None,
    })
    records = normalize_observations(
        items,
        source_map,
        datetime(2026, 12, 8, tzinfo=timezone.utc),
    )
    result = evaluate_laptop_quality_gate(
        records,
        minimum_laptops=1,
        now=datetime(2026, 12, 8, tzinfo=timezone.utc),
    )
    assert result["laptops"][0]["configuration_match"] is True
    assert "display" in result["laptops"][0]["matched_configuration_fields"]


def test_exact_sku_scope_keeps_family_review_as_context_but_not_exact_evidence():
    from app.research_evidence import apply_exact_sku_scope

    sources = [
        {
            "url": "https://www.lenovo.com/specs", "source_type": "official",
            "candidate_key": "Lenovo LOQ 15IRX9", "content":
            "Lenovo LOQ 15IRX9 Part Number 83DV00FXUS Intel Core i7-13650HX "
            "NVIDIA GeForce RTX 4060 8GB Graphics Memory 16GB RAM 512GB SSD",
        },
        {
            "url": "https://www.techradar.com/review", "source_type": "independent_review",
            "candidate_key": "Lenovo LOQ 15IRX9", "content":
            "Lenovo LOQ 15 Gen 9 review Intel Core i7-13650HX NVIDIA RTX 4060 "
            "8GB Graphics Memory 16GB RAM 512GB SSD",
        },
        {
            "url": "https://www.amazon.in/listing", "source_type": "price",
            "candidate_key": "Lenovo LOQ 15IRX9", "content":
            "Lenovo LOQ 15 Gen 9 gaming laptop price INR 99999",
        },
    ]
    observations = [
        {"candidate_key": "Lenovo LOQ 15IRX9", "model_number": "83DV00FXUS",
         "source_role": "official", "source_url": sources[0]["url"],
         "field": "gpu", "value": "RTX 4060", "record_id": "O1"},
        {"candidate_key": "Lenovo LOQ 15IRX9", "model_number": "LOQ 15 Gen 9",
         "source_role": "independent_review", "source_url": sources[1]["url"],
         "field": "gpu", "value": "RTX 4060", "record_id": "O2"},
        {"candidate_key": "Lenovo LOQ 15IRX9", "model_number": "LOQ 15 Gen 9",
         "source_role": "price", "source_url": sources[2]["url"],
         "field": "price_inr", "value": 99999, "record_id": "O3"},
    ]
    scoped, diagnostics = apply_exact_sku_scope(observations, sources)
    assert [item["configuration_scope"] for item in scoped] == ["exact", "family", "family"]
    assert diagnostics["source_scope_counts"] == {"exact": 1, "family": 2, "unverified": 0}


def test_quality_gate_does_not_use_family_level_review_or_price_as_exact_sku_evidence():
    source_map = _source_map()
    source_map["https://www.notebookcheck.net/review"]["configuration_scope"] = "family"
    source_map["https://www.amazon.in/listing"]["configuration_scope"] = "family"
    records = normalize_observations(_observations(), source_map)
    result = evaluate_laptop_quality_gate(
        records, minimum_laptops=1, now=datetime(2026, 12, 8, tzinfo=timezone.utc)
    )
    assert result["passed"] is False
    assert "independent_review" not in result["laptops"][0]["source_roles"]
    assert "exact-SKU independent review" in result["laptops"][0]["missing_requirements"]
    assert "exact-SKU price evidence" in result["laptops"][0]["missing_requirements"]
