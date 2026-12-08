import json
import sqlite3
from types import SimpleNamespace

import pytest

from app import cloud_ai


def _enable(monkeypatch):
    monkeypatch.setenv("ARTHUR_CLOUD_AI_ENABLED", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ARTHUR_CLOUD_AI_MODEL", "gpt-6.2-sol")
    monkeypatch.setenv("ARTHUR_CLOUD_AI_MONTHLY_BUDGET_USD", "5.00")
    monkeypatch.setenv("ARTHUR_CLOUD_AI_MAX_CALL_USD", "0.05")


def test_cloud_ai_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("ARTHUR_CLOUD_AI_ENABLED", raising=False)
    assert cloud_ai.is_enabled() is False
    with pytest.raises(cloud_ai.CloudAIError, match="disabled"):
        cloud_ai.request_json([{"role": "user", "content": "hello"}], purpose="test")


def test_cloud_ai_request_uses_budget_and_records_actual_usage(monkeypatch, tmp_path):
    _enable(monkeypatch)
    monkeypatch.setattr(cloud_ai, "DB_PATH", tmp_path / "arthur_memory.db")
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [{"message": {"content": '{"verdict":"verified"}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        )

    monkeypatch.setattr(cloud_ai.httpx, "post", fake_post)
    result = cloud_ai.request_json(
        [{"role": "user", "content": "Check this evidence."}],
        purpose="verification",
    )

    assert result == {"verdict": "verified"}
    assert len(calls) == 1
    assert calls[0][1]["json"]["model"] == "gpt-6.2-sol"
    response_format = calls[0][1]["json"]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "arthur_research_verification"
    assert response_format["json_schema"]["schema"]["properties"]["verdict"]["enum"] == [
        "verified", "not_verified", "uncertain"
    ]

    connection = sqlite3.connect(cloud_ai.DB_PATH)
    row = connection.execute(
        "SELECT purpose, model, reserved_usd, actual_usd, input_tokens, output_tokens, status "
        "FROM cloud_ai_usage"
    ).fetchone()
    connection.close()
    assert row[0] == "verification"
    assert row[1] == "gpt-6.2-sol"
    assert row[2] == 0
    assert row[3] == pytest.approx(0.0007)
    assert row[4:6] == (100, 50)
    assert row[6] == "completed"


def test_cloud_ai_monthly_budget_blocks_request_before_network(monkeypatch, tmp_path):
    _enable(monkeypatch)
    monkeypatch.setenv("ARTHUR_CLOUD_AI_MONTHLY_BUDGET_USD", "0.00001")
    monkeypatch.setattr(cloud_ai, "DB_PATH", tmp_path / "arthur_memory.db")
    calls = []
    monkeypatch.setattr(cloud_ai.httpx, "post", lambda *args, **kwargs: calls.append(args))

    with pytest.raises(cloud_ai.CloudAIError, match="monthly cloud-AI budget"):
        cloud_ai.request_json(
            [{"role": "user", "content": "Check this evidence."}],
            purpose="verification",
        )
    assert calls == []


def test_cloud_ai_rejects_oversized_prompt_without_network(monkeypatch, tmp_path):
    _enable(monkeypatch)
    monkeypatch.setattr(cloud_ai, "DB_PATH", tmp_path / "arthur_memory.db")
    calls = []
    monkeypatch.setattr(cloud_ai.httpx, "post", lambda *args, **kwargs: calls.append(args))

    with pytest.raises(cloud_ai.CloudAIError, match="too large"):
        cloud_ai.request_json(
            [{"role": "user", "content": "x" * cloud_ai.MAX_PROMPT_CHARS}],
            purpose="synthesis",
        )
    assert calls == []


def test_mission_research_reasoning_uses_cloud_only_when_enabled(monkeypatch):
    from app import mission_executor

    calls = []
    monkeypatch.setattr(mission_executor, "cloud_ai_enabled", lambda: True)
    monkeypatch.setattr(
        mission_executor,
        "cloud_ai_json",
        lambda messages, purpose: calls.append((messages, purpose)) or {"ok": True},
    )
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda messages: pytest.fail("Ollama must not be used when cloud mode is enabled"),
    )

    result = mission_executor._research_reasoning_json(
        [{"role": "user", "content": "verify evidence"}],
        purpose="verification",
    )
    assert result == {"ok": True}
    assert calls[0][1] == "verification"


def test_mission_research_reasoning_stays_local_when_cloud_disabled(monkeypatch):
    from app import mission_executor

    monkeypatch.setattr(mission_executor, "cloud_ai_enabled", lambda: False)
    monkeypatch.setattr(
        mission_executor, "_ollama_json", lambda messages: {"provider": "ollama"}
    )
    monkeypatch.setattr(
        mission_executor,
        "cloud_ai_json",
        lambda *args, **kwargs: pytest.fail("Cloud provider must remain unused"),
    )

    assert mission_executor._research_reasoning_json(
        [{"role": "user", "content": "verify evidence"}],
        purpose="verification",
    ) == {"provider": "ollama"}


def test_cloud_failure_does_not_silently_fall_back_to_ollama(monkeypatch):
    from app import mission_executor

    monkeypatch.setattr(mission_executor, "cloud_ai_enabled", lambda: True)

    def fail_cloud(messages, purpose):
        raise cloud_ai.CloudAIError("budget blocked")

    monkeypatch.setattr(mission_executor, "cloud_ai_json", fail_cloud)
    monkeypatch.setattr(
        mission_executor,
        "_ollama_json",
        lambda messages: pytest.fail("Must not silently downgrade after cloud failure"),
    )

    with pytest.raises(cloud_ai.CloudAIError, match="budget blocked"):
        mission_executor._research_reasoning_json(
            [{"role": "user", "content": "verify evidence"}],
            purpose="verification",
        )


def test_cloud_ai_rejects_unpriced_model_override(monkeypatch):
    _enable(monkeypatch)
    monkeypatch.setenv("ARTHUR_CLOUD_AI_MODEL", "some-other-model")
    with pytest.raises(cloud_ai.CloudAIError, match="pricing guard"):
        cloud_ai._settings()
