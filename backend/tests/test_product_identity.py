from app.product_identity import annotate_observation_scopes, extract_product_identifiers


def test_extracts_labelled_sku():
    assert extract_product_identifiers("Lenovo LOQ 15IRX9 Part Number: 83DV00FXUS") == ["83DV00FXUS"]


def test_exact_sku_and_other_variant_are_scoped_by_evidence_block():
    official = {"url": "https://lenovo.com/specs", "source_type": "official",
                "candidate_key": "loq", "candidate_name": "Lenovo LOQ 15IRX9",
                "content": "Part Number: 83DV00FXUS\nGPU: RTX 4060"}
    review = {"url": "https://review.example/loq", "source_type": "independent_review",
              "candidate_key": "loq", "candidate_name": "Lenovo LOQ 15IRX9",
              "content": "Other configurations\nPart Number: 83DV00FYUS\nGPU: RTX 4050"}
    items = [
        {"candidate_key": "loq", "source_url": official["url"], "source_role": "official",
         "field": "gpu", "value": "RTX 4060", "span_start": 25},
        {"candidate_key": "loq", "source_url": review["url"], "source_role": "independent_review",
         "field": "gpu", "value": "RTX 4050", "span_start": 50},
    ]
    scoped, _ = annotate_observation_scopes(items, [official, review])
    assert scoped[0]["evidence_scope"] == "exact_sku"
    assert scoped[1]["evidence_scope"] == "other_variant"


def test_family_page_is_not_promoted_to_exact_sku():
    source = {"url": "https://review.example/loq", "source_type": "independent_review",
              "candidate_key": "loq", "candidate_name": "Lenovo LOQ 15IRX9",
              "content": "Lenovo LOQ 15IRX9 review\nGPU: RTX 4050"}
    item = {"candidate_key": "loq", "source_url": source["url"],
            "source_role": "independent_review", "field": "gpu", "value": "RTX 4050",
            "span_start": 28}
    scoped, _ = annotate_observation_scopes([item], [source])
    assert scoped[0]["evidence_scope"] == "family"
    assert scoped[0]["configuration_scope"] == "family"


def test_multiple_official_skus_fail_closed():
    source = {"url": "https://manufacturer.example/specs", "source_type": "official",
              "candidate_key": "x", "candidate_name": "Example Model",
              "content": "Part Number: ABCD1234\nPart Number: EFGH5678\nGPU: RTX 4060"}
    item = {"candidate_key": "x", "source_url": source["url"], "source_role": "official",
            "field": "gpu", "value": "RTX 4060", "span_start": 48}
    scoped, diagnostics = annotate_observation_scopes([item], [source])
    assert scoped[0]["evidence_scope"] != "exact_sku"
    assert diagnostics["canonical_identifiers"]["x"] is None
    assert diagnostics["ambiguous_candidates"] == ["x"]
