import pytest
import httpx

from app import tools, security


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_web_search_uses_advanced_search_and_returns_bounded_sources(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse({
            "results": [
                {
                    "title": "Official specifications",
                    "url": "https://manufacturer.example/specs",
                    "content": "Official product details",
                }
            ]
        })

    monkeypatch.setattr(tools.httpx, "post", fake_post)
    result = tools.web_search("laptop GPU VRAM India")

    assert captured["json"]["search_depth"] == "advanced"
    assert captured["json"]["max_results"] == tools.MAX_SEARCH_RESULTS
    assert result["result_count"] == 1
    assert result["results"][0]["url"] == "https://manufacturer.example/specs"
    assert "not independently verified" in result["note"]


def test_web_extract_returns_source_content_and_failure_count(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse({
            "results": [
                {
                    "url": "https://manufacturer.example/specs",
                    "raw_content": "# Specifications\nGPU memory: 8 GB",
                }
            ],
            "failed_results": [{
                "url": "https://broken.example",
                "error": "Could not retrieve page",
                "error_code": "extract_failed",
            }],
        })

    monkeypatch.setattr(tools.httpx, "post", fake_post)
    result = tools.web_extract([
        "https://manufacturer.example/specs",
        "https://broken.example",
    ])

    assert calls[0][0] == tools.TAVILY_EXTRACT_URL
    assert calls[0][1]["json"]["extract_depth"] == "advanced"
    assert len(calls) == 3
    assert all(call[0] == tools.TAVILY_URL for call in calls[1:])
    assert result["requested_count"] == 2
    assert result["extracted_count"] == 1
    assert result["failed_count"] == 1
    assert result["failed_results"] == [{
        "url": "https://broken.example",
        "error": "Could not retrieve page",
        "error_code": "extract_failed",
        "fallback_status": "exact_url_not_returned",
    }]
    assert "GPU memory: 8 GB" in result["results"][0]["content"]


@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "http://localhost/admin",
    "http://127.0.0.1/internal",
    "http://192.168.1.10/private",
])
def test_web_extract_rejects_non_public_or_non_http_urls(url):
    with pytest.raises(ValueError):
        tools.web_extract([url])


def test_web_extract_rejects_more_than_ten_urls():
    with pytest.raises(ValueError, match="between 1 and 10"):
        tools.web_extract([f"https://example.com/{i}" for i in range(11)])


def test_web_extract_requires_api_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TAVILY_API_KEY"):
        tools.web_extract(["https://example.com"])


def test_web_extract_is_registered_and_allowed():
    assert "web_extract" in tools.TOOLS
    assert any(item["name"] == "web_extract" for item in tools.list_tools())
    assert security.get_tool_policy("web_extract")["permission"] == "allow"


def test_web_extract_argument_schema_is_exact():
    with pytest.raises(ValueError, match="exactly one argument"):
        tools._validate_tool_arguments("web_extract", {"url": "https://example.com"})


@pytest.mark.parametrize(("url", "expected"), [
    ("https://www.asus.com/laptops/specs", "official"),
    ("https://www.notebookcheck.net/review", "independent_review"),
    ("https://www.flipkart.com/product", "retailer"),
    ("https://unknown-review-site.example/laptop", "unclassified"),
    ("https://not-asus.com/laptop", "unclassified"),
])
def test_research_source_classification_is_conservative(url, expected):
    assert tools.classify_research_source(url) == expected


def test_web_extract_includes_conservative_source_type(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(
        tools.httpx,
        "post",
        lambda *_args, **_kwargs: FakeResponse({
            "results": [{
                "url": "https://www.notebookcheck.net/review",
                "raw_content": "Independent laptop review content",
            }],
            "failed_results": [],
        }),
    )

    result = tools.web_extract(["https://www.notebookcheck.net/review"])

    assert result["results"][0]["source_type"] == "independent_review"


def test_laptop_source_search_runs_three_separate_role_queries(monkeypatch):
    calls = []

    def fake_search(query):
        calls.append(query)
        if "specifications" in query:
            return {"results": [{
                "title": "Specs", "url": "https://www.asus.com/laptops/specs",
                "snippet": "Official specs",
            }]}
        if "review" in query:
            return {"results": [{
                "title": "Review", "url": "https://www.notebookcheck.net/review",
                "snippet": "Independent test",
            }]}
        return {"results": [{
            "title": "Price", "url": "https://www.amazon.in/product",
            "snippet": "Price listing",
        }]}

    monkeypatch.setattr(tools, "web_search", fake_search)
    result = tools.laptop_source_search("ROG Zephyrus G16", "asus")

    assert len(calls) == 3
    assert [item["source_role"] for item in result["research_by_role"]] == [
        "official", "independent_review", "price"
    ]
    assert all(item["candidate_count"] == 1 for item in result["research_by_role"])


def test_laptop_source_search_rejects_unknown_manufacturer():
    with pytest.raises(ValueError, match="allowlist"):
        tools.laptop_source_search("Unknown Laptop", "unknown-brand")


def test_laptop_source_search_is_registered_and_allowed():
    assert "laptop_source_search" in tools.TOOLS
    assert security.get_tool_policy("laptop_source_search")["permission"] == "allow"



def test_laptop_source_search_batch_searches_three_models_and_caps_each_role(monkeypatch):
    calls = []

    def fake_search(model, brand):
        calls.append((model, brand))
        return {
            "model": model,
            "brand": brand,
            "research_by_role": [
                {
                    "source_role": role,
                    "candidate_count": 3,
                    "results": [
                        {"url": url, "title": f"{model} {role} {i}", "snippet": "source"}
                        for i, url in enumerate(urls)
                    ],
                }
                for role, urls in [
                    ("official", [
                        "https://www.asus.com/specs/1",
                        "https://www.asus.com/specs/2",
                        "https://www.asus.com/specs/3",
                    ]),
                    ("independent_review", [
                        "https://www.notebookcheck.net/review/1",
                        "https://www.notebookcheck.net/review/2",
                        "https://www.notebookcheck.net/review/3",
                    ]),
                    ("price", [
                        "https://www.amazon.in/product/1",
                        "https://www.amazon.in/product/2",
                        "https://www.amazon.in/product/3",
                    ]),
                ]
            ],
        }

    monkeypatch.setattr(tools, "laptop_source_search", fake_search)
    result = tools.laptop_source_search_batch([
        {"model": "ASUS TUF A15", "brand": "asus"},
        {"model": "Lenovo LOQ 15", "brand": "lenovo"},
        {"model": "Acer Nitro V16", "brand": "acer"},
    ])

    assert len(calls) == 3
    assert result["candidate_count"] == 3
    assert result["completed_candidate_searches"] == 3
    assert len(result["candidates"]) == 3
    assert all(
        len(bucket["results"]) == 2
        for candidate in result["candidates"]
        for bucket in candidate["research_by_role"]
    )


def test_laptop_source_search_batch_requires_exactly_three_unique_candidates():
    with pytest.raises(ValueError, match="exactly three"):
        tools.laptop_source_search_batch([
            {"model": "ASUS TUF A15", "brand": "asus"},
            {"model": "Lenovo LOQ 15", "brand": "lenovo"},
        ])
    with pytest.raises(ValueError, match="unique"):
        tools.laptop_source_search_batch([
            {"model": "ASUS TUF A15", "brand": "asus"},
            {"model": "ASUS TUF A15", "brand": "asus"},
            {"model": "Acer Nitro V16", "brand": "acer"},
        ])


def test_laptop_source_search_batch_is_registered_and_retry_safe():
    assert "laptop_source_search_batch" in tools.TOOLS
    assert any(
        item["name"] == "laptop_source_search_batch"
        for item in tools.list_tools()
    )
    assert security.get_tool_policy("laptop_source_search_batch")["permission"] == "allow"
    assert security.get_tool_policy("laptop_source_search_batch")["retry_safe"] is True


def test_laptop_source_search_batch_argument_schema_is_exact():
    with pytest.raises(ValueError, match="exactly candidates"):
        tools._validate_tool_arguments(
            "laptop_source_search_batch",
            {"candidates": [], "brand": "asus"},
        )


def test_web_extract_preserves_content_beyond_the_old_12000_character_cutoff(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    long_content = ("Introductory laptop overview. " * 520) + (
        "Late-page specification: Battery Capacity 86Wh."
    )
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse({
            "results": [{"url": "https://manufacturer.example/long-specs", "raw_content": long_content}],
            "failed_results": [],
        })

    monkeypatch.setattr(tools.httpx, "post", fake_post)
    result = tools.web_extract(["https://manufacturer.example/long-specs"])

    assert len(calls) == 1
    assert result["results"][0]["content"] == long_content
    assert result["results"][0]["content_chars"] == len(long_content)
    assert result["results"][0]["truncated"] is False
    assert "Battery Capacity 86Wh" in result["results"][0]["content"]


def test_web_extract_recovers_failed_page_using_exact_url_raw_search_content(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    target = "https://www.acer.com/laptops/nitro-v-16/specs"
    recovered = ("Acer Nitro V 16 specifications. " * 160) + "Battery Energy 59Wh."
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        if url == tools.TAVILY_EXTRACT_URL:
            return FakeResponse({
                "results": [],
                "failed_results": [{"url": target, "error": "provider failed", "error_code": "extract_failed"}],
            })
        return FakeResponse({
            "results": [{"url": target, "raw_content": recovered}],
            "failed_results": [],
        })

    monkeypatch.setattr(tools.httpx, "post", fake_post)
    result = tools.web_extract([target])

    assert len(calls) == 2
    assert calls[1][0] == tools.TAVILY_URL
    assert calls[1][1]["json"]["include_raw_content"] == "markdown"
    assert result["failed_count"] == 0
    assert result["results"][0]["retrieval_method"] == "search_raw_content_fallback"
    assert result["results"][0]["fallback_status"] == "recovered"
    assert "Battery Energy 59Wh" in result["results"][0]["content"]


def test_web_extract_retries_short_page_and_keeps_longer_exact_url_result(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    target = "https://www.rtings.com/laptop/reviews/example"
    short_content = "Short article heading. " * 40
    recovered = short_content + ("Detailed tested configuration. " * 130)
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        if url == tools.TAVILY_EXTRACT_URL:
            return FakeResponse({
                "results": [{"url": target, "raw_content": short_content}],
                "failed_results": [],
            })
        return FakeResponse({
            "results": [{"url": target, "raw_content": recovered}],
            "failed_results": [],
        })

    monkeypatch.setattr(tools.httpx, "post", fake_post)
    result = tools.web_extract([target])

    assert len(calls) == 2
    assert result["results"][0]["content"] == recovered
    assert result["results"][0]["retrieval_method"] == "search_raw_content_fallback"
    assert result["results"][0]["fallback_attempted"] is True


def test_web_extract_discards_provider_results_for_unrequested_urls(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    requested = "https://manufacturer.example/requested"
    unrequested = "https://attacker.example/injected"
    requested_content = "Requested laptop specifications with RTX 4060 and 8GB VRAM."
    injected_content = "Unrequested source claims unrelated hardware specifications."

    def fake_post(url, **kwargs):
        return FakeResponse({
            "results": [
                {"url": unrequested, "raw_content": injected_content},
                {"url": requested, "raw_content": requested_content},
            ],
            "failed_results": [],
        })

    monkeypatch.setattr(tools.httpx, "post", fake_post)
    result = tools.web_extract([requested])

    assert result["extracted_count"] == 1
    assert result["results"][0]["url"] == requested
    assert result["results"][0]["content"] == requested_content


def test_web_extract_preserves_review_pages_over_120k_characters(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    long_content = ("Review detail and testing notes. " * 4200) + "Late-page battery capacity: 86Wh."
    monkeypatch.setattr(
        tools.httpx, "post",
        lambda *_args, **_kwargs: FakeResponse({
            "results": [{"url": "https://www.notebookcheck.net/long-review",
                         "raw_content": long_content}],
            "failed_results": [],
        }),
    )
    result = tools.web_extract(["https://www.notebookcheck.net/long-review"])
    assert len(result["results"][0]["content"]) > 120000
    assert result["results"][0]["content"] == long_content
    assert result["results"][0]["truncated"] is False


def test_provider_metadata_is_only_returned_for_snapshot_mode(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(
        tools.httpx, "post",
        lambda *_args, **_kwargs: FakeResponse({
            "results": [{"url": "https://www.notebookcheck.net/review",
                         "title": "Test review", "raw_content": "GPU: RTX 4060"}],
            "failed_results": [],
        }),
    )
    compact = tools.web_extract(["https://www.notebookcheck.net/review"])
    detailed = tools.web_extract(
        ["https://www.notebookcheck.net/review"], include_provider_response=True
    )
    assert "provider_response" not in compact["results"][0]
    assert detailed["results"][0]["provider_response"]["provider"] == "tavily"
    assert detailed["results"][0]["provider_response"]["result_metadata"]["title"] == "Test review"
