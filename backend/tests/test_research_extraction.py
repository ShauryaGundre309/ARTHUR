import json

from app.research_extraction import extract_source_observations


def _source(url, role="official", candidate="Lenovo LOQ 15IRX9"):
    return {
        "source_id": "SRC-1",
        "url": url,
        "source_type": role,
        "content": (
            "Lenovo LOQ 15IRX9 83DV01BHIN Intel Core i7-13650HX NVIDIA GeForce RTX 4060 "
            "Graphics Memory 8GB GDDR6 Standard Memory 16GB SSD Storage 1TB "
            "Display Resolution 1920x1080 Refresh Rate 144Hz Battery Capacity 60Wh"
        ),
        "candidate_key": "lenovo-loq-15irx9",
        "candidate_name": candidate,
    }


def test_extraction_calls_model_once_per_source_without_mixing_source_text():
    calls = []
    sources = [
        _source("https://www.lenovo.com/specs"),
        {
            **_source("https://www.notebookcheck.net/review", "independent_review"),
            "source_id": "SRC-2",
            "content": (
                "Lenovo LOQ 15IRX9 review. Intel Core i7-13650HX NVIDIA GeForce RTX 4060 "
                "Graphics Memory 8GB GDDR6 Standard Memory 16GB SSD Storage 1TB "
                "Display Resolution 1920x1080 Refresh Rate 144Hz Battery Capacity 60Wh."
            ),
        },
    ]

    def model_call(messages):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        assert len(payload["source_page_text"]) < 1000
        return {
            "laptop_name": "Lenovo LOQ 15IRX9",
            "model_identifier": "83DV01BHIN" if "lenovo.com" in payload["source_url"] else "LOQ 15IRX9",
            "source_date": None,
            "specs": {
                "cpu": "Intel Core i7-13650HX",
                "gpu": "NVIDIA GeForce RTX 4060",
                "vram_gb": "8GB GDDR6",
                "ram_gb": 16,
                "storage": "1TB SSD",
                "display": {"resolution": "1920x1080", "refresh_rate_hz": 144},
                "battery_wh": "null",
                "price_inr": None,
            },
        }

    records, diagnostics = extract_source_observations(sources, model_call)
    assert len(calls) == 2
    assert calls[0]["source_url"] != calls[1]["source_url"]
    assert diagnostics["sources_attempted"] == 2
    assert diagnostics["sources_with_observations"] == 2
    assert diagnostics["accepted_observation_count"] == 12
    assert diagnostics["rejected_observation_count"] == 0
    assert all(item["candidate_key"] == "lenovo-loq-15irx9" for item in records)
    assert all(item["field"] != "battery_wh" for item in records)
    assert records[0]["value"] == "Intel Core i7-13650HX"
    assert any(item["field"] == "display" and item["value"] == "1920x1080 144Hz" for item in records)


def test_extraction_rejects_model_identifier_not_present_in_its_own_page():
    source = _source("https://www.lenovo.com/specs")
    source["content"] = "Laptop specifications for a different product. GPU: RTX 4050."
    records, diagnostics = extract_source_observations(
        [source],
        lambda _messages: {
            "model_identifier": "83DV01BHIN",
            "specs": {"cpu": "Intel Core i7-13650HX"},
        },
    )
    assert records == []
    assert diagnostics["accepted_observation_count"] == 0
    assert diagnostics["failure_reasons"]["no source-grounded model identifier"] == 1


def test_price_source_can_only_produce_price_evidence():
    source = _source("https://www.amazon.in/product", role="price")
    source["content"] = (
        "Lenovo LOQ 15IRX9 83DV01BHIN listed price ₹1,09,990 including offers."
    )

    def model_call(_messages):
        return {
            "model_identifier": "83DV01BHIN",
            "specs": {
                "cpu": "Intel Core i7-13650HX",
                "price_inr": "₹1,09,990",
            },
        }

    records, diagnostics = extract_source_observations([source], model_call)
    assert len(records) == 1
    assert records[0]["field"] == "price_inr"
    assert records[0]["value"] == 109990
    assert diagnostics["accepted_observation_count"] == 1


def test_one_source_model_failure_does_not_discard_other_source_results():
    sources = [
        _source("https://www.lenovo.com/specs"),
        {
            **_source("https://www.notebookcheck.net/review", "independent_review"),
            "source_id": "SRC-2",
        },
    ]
    calls = 0

    def model_call(_messages):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("simulated local model failure")
        return {
            "model_identifier": "LOQ 15IRX9",
            "specs": {"cpu": "Intel Core i7-13650HX"},
        }

    records, diagnostics = extract_source_observations(sources, model_call)
    assert len(records) == 1
    assert diagnostics["sources_attempted"] == 2
    assert diagnostics["sources_with_observations"] == 1
    assert diagnostics["failure_reasons"]["model extraction failed: RuntimeError"] == 1



def test_extraction_rejects_spec_value_not_present_in_its_source():
    source = _source("https://www.lenovo.com/specs")
    records, diagnostics = extract_source_observations(
        [source],
        lambda _messages: {
            "model_identifier": "83DV01BHIN",
            "specs": {"cpu": "Intel Core i9-14900HX"},
        },
    )
    assert records == []
    assert diagnostics["rejected_observation_count"] == 1
    assert any(
        "cpu value was not explicitly supported" in reason
        for reason in diagnostics["failure_reasons"]
    )


def test_extraction_requires_resolution_and_refresh_rate_together():
    source = _source("https://www.lenovo.com/specs")
    records, diagnostics = extract_source_observations(
        [source],
        lambda _messages: {
            "model_identifier": "83DV01BHIN",
            "specs": {"display": {"resolution": "1920x1080", "refresh_rate_hz": None}},
        },
    )
    assert records == []
    assert diagnostics["accepted_observation_count"] == 0



def test_extraction_matches_cpu_gpu_ids_across_vendor_prefixes():
    source = _source("https://www.lenovo.com/specs")
    source["content"] = (
        "Lenovo LOQ 15IRX9 83DV01BHIN Ryzen 7 8845HS RTX 4060 laptop GPU"
    )
    records, diagnostics = extract_source_observations(
        [source],
        lambda _messages: {
            "model_identifier": "83DV01BHIN",
            "specs": {
                "cpu": "AMD Ryzen 7 8845HS",
                "gpu": "NVIDIA GeForce RTX 4060",
            },
        },
    )
    assert {item["field"] for item in records} == {"cpu", "gpu"}
    assert diagnostics["accepted_observation_count"] == 2


def test_extraction_accepts_inr_currency_code_after_price():
    source = _source("https://www.amazon.in/product", role="price")
    source["content"] = (
        "Lenovo LOQ 15IRX9 83DV01BHIN currently listed at 109990 INR."
    )
    records, diagnostics = extract_source_observations(
        [source],
        lambda _messages: {
            "model_identifier": "83DV01BHIN",
            "specs": {"price_inr": 109990},
        },
    )
    assert len(records) == 1
    assert records[0]["value"] == 109990
    assert diagnostics["rejected_observation_count"] == 0



def test_extraction_rejects_generic_cpu_or_gpu_without_model_identifier():
    source = _source("https://www.lenovo.com/specs")
    records, diagnostics = extract_source_observations(
        [source],
        lambda _messages: {
            "model_identifier": "83DV01BHIN",
            "specs": {
                "cpu": "Intel Core processor",
                "gpu": "Integrated graphics",
            },
        },
    )
    assert records == []
    assert diagnostics["rejected_observation_count"] == 2


def test_long_source_is_chunked_and_extracts_specs_from_a_late_page_segment():
    source = _source("https://www.lenovo.com/specs")
    early = "Lenovo LOQ 15IRX9 83DV01BHIN general product overview. "
    filler = "Chassis dimensions, ports, keyboard, and software details. " * 110
    late = "Late configuration section: Intel Core i7-13650HX processor."
    source["content"] = early + filler + late
    assert source["content"].index(late) > 1200

    calls = []

    def model_call(messages):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        if "Late configuration section" in payload["source_page_text"]:
            return {
                "model_identifier": "83DV01BHIN",
                "specs": {"cpu": "Intel Core i7-13650HX"},
            }
        return {
            "model_identifier": "83DV01BHIN",
            "specs": {},
        }

    records, diagnostics = extract_source_observations(
        [source],
        model_call,
        max_source_chars=1200,
    )

    assert len(calls) == 1
    assert all(len(item["source_page_text"]) <= 1200 for item in calls)
    assert diagnostics["sources_attempted"] == 1
    assert diagnostics["chunks_attempted"] == len(calls)
    assert diagnostics["sources_with_observations"] == 1
    assert diagnostics["accepted_observation_count"] == 1
    assert records[0]["field"] == "cpu"
    assert records[0]["value"] == "Intel Core i7-13650HX"
    assert diagnostics["source_diagnostics"][0]["content_chars"] == len(source["content"])


def test_extraction_finds_late_specs_after_120k_characters():
    source = _source("https://www.lenovo.com/specs")
    source["content"] = (
        "Lenovo LOQ 15IRX9 83DV01BHIN\n"
        + ("Chassis dimensions and keyboard details. " * 3400)
        + "\nLate configuration: Intel Core i7-13650HX processor."
    )
    calls = []

    def model_call(messages):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        return {"model_identifier": "83DV01BHIN",
                "specs": {"cpu": "Intel Core i7-13650HX"}}

    records, diagnostics = extract_source_observations(
        [source], model_call, max_source_chars=1200
    )
    assert len(source["content"]) > 120000
    assert records and records[0]["field"] == "cpu"
    assert diagnostics["chunks_total"] > 100
    assert diagnostics["chunks_attempted"] == len(calls)
    assert diagnostics["chunks_skipped_irrelevant"] > 0
    assert records[0]["span_start"] > 120000
    assert records[0]["evidence_span"]


def test_candidate_name_is_not_used_as_a_page_identifier_fallback():
    source = _source("https://www.lenovo.com/specs")
    source["content"] = "Lenovo LOQ 15IRX9 review. GPU: RTX 4060"
    records, diagnostics = extract_source_observations(
        [source],
        lambda _messages: {"model_identifier": None, "laptop_name": None,
                           "specs": {"gpu": "RTX 4060"}},
    )
    assert records == []
    assert diagnostics["failure_reasons"]["no source-grounded model identifier"] == 1
