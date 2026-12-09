from app.evidence_resolution import resolve_evidence


def _item(role, scope, field, value, url, context):
    return {"candidate_key": "a", "source_role": role, "evidence_scope": scope,
            "configuration_scope": "exact" if scope == "exact_sku" else "family",
            "field": field, "value": value, "source_url": url, "identity_context": context}


def test_as_tested_review_requires_cpu_and_gpu_match_with_official():
    official = "Part Number ABCD1234\nCPU i7-13650HX\nGPU RTX 4060"
    tested = "As tested configuration\nCPU i7-13650HX\nGPU RTX 4060\nRAM 16GB"
    items = [
        _item("official", "exact_sku", "cpu", "Intel Core i7-13650HX", "https://o.example", official),
        _item("official", "exact_sku", "gpu", "RTX 4060", "https://o.example", official),
        _item("independent_review", "family", "cpu", "i7-13650HX", "https://r.example", tested),
        _item("independent_review", "family", "gpu", "RTX 4060", "https://r.example", tested),
        _item("independent_review", "family", "ram_gb", 16, "https://r.example", tested),
    ]
    resolved, diagnostics = resolve_evidence(items)
    review = [i for i in resolved if i["source_role"] == "independent_review"]
    assert all(i["evidence_scope"] == "same_config" for i in review)
    assert diagnostics["promoted_same_config_observations"] == 3


def test_different_gpu_prevents_same_config_promotion():
    tested = "As tested configuration\nCPU i7-13650HX\nGPU RTX 4050"
    items = [
        _item("official", "exact_sku", "cpu", "i7-13650HX", "https://o.example", "Part Number ABCD1234"),
        _item("official", "exact_sku", "gpu", "RTX 4060", "https://o.example", "Part Number ABCD1234"),
        _item("independent_review", "family", "cpu", "i7-13650HX", "https://r.example", tested),
        _item("independent_review", "family", "gpu", "RTX 4050", "https://r.example", tested),
    ]
    resolved, diagnostics = resolve_evidence(items)
    assert all(i["evidence_scope"] == "family" for i in resolved if i["source_role"] == "independent_review")
    assert diagnostics["promoted_same_config_observations"] == 0


def test_exact_sku_disagreement_is_a_conflict():
    items = [
        _item("official", "exact_sku", "gpu", "RTX 4060", "https://o.example", "SKU ABCD1234"),
        _item("official", "exact_sku", "gpu", "RTX 4070", "https://o2.example", "SKU ABCD1234"),
    ]
    _, diagnostics = resolve_evidence(items)
    assert diagnostics["field_resolutions"][0]["status"] == "conflict"


def test_as_tested_review_with_ram_mismatch_is_not_promoted():
    tested = "As tested configuration\nCPU i7-13650HX\nGPU RTX 4060\nRAM 32GB"
    items = [
        _item("official", "exact_sku", "cpu", "i7-13650HX", "https://o.example", "Part Number ABCD1234"),
        _item("official", "exact_sku", "gpu", "RTX 4060", "https://o.example", "Part Number ABCD1234"),
        _item("official", "exact_sku", "ram_gb", 16, "https://o.example", "Part Number ABCD1234"),
        _item("independent_review", "family", "cpu", "i7-13650HX", "https://r.example", tested),
        _item("independent_review", "family", "gpu", "RTX 4060", "https://r.example", tested),
        _item("independent_review", "family", "ram_gb", 32, "https://r.example", tested),
    ]
    resolved, diagnostics = resolve_evidence(items)
    review = [item for item in resolved if item["source_role"] == "independent_review"]
    assert all(item["evidence_scope"] == "family" for item in review)
    assert diagnostics["promoted_same_config_observations"] == 0
