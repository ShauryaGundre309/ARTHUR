import json
import pytest
from app.research_snapshots import load_research_snapshots, save_research_snapshot


def test_snapshot_round_trip_preserves_content_provider_diagnostics_and_hash(tmp_path):
    content = "Full page content " * 100
    url = "https://www.example.com/review"
    path = save_research_snapshot(
        tmp_path, url=url, content=content, candidate_key="a",
        source_role="independent_review",
        retrieval={"method": "tavily_extract", "truncated": False},
        provider_response={"provider": "tavily", "status": "success"},
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["content_chars"] == len(content)
    assert payload["provider_response"]["provider"] == "tavily"
    assert load_research_snapshots(tmp_path)[url]["content"] == content


def test_snapshot_loader_rejects_tampered_content(tmp_path):
    path = save_research_snapshot(tmp_path, url="https://example.com/page", content="original")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["content"] = "tampered"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_research_snapshots(tmp_path)
