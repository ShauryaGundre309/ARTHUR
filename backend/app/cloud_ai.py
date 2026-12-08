"""Opt-in OpenAI reasoning calls with a local monthly spend guard.

Ollama remains the default. Cloud calls occur only when explicitly enabled in
backend/.env and are limited to verification and final synthesis.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

import httpx

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "arthur_memory.db"
API_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL = "gpt-6.2-sol"
INPUT_USD_PER_MILLION = 2.00
OUTPUT_USD_PER_MILLION = 10.00
MAX_PROMPT_CHARS = 24000
MAX_OUTPUT_TOKENS = 1800

OUTPUT_SCHEMAS = {
    "verification": {
        "name": "arthur_research_verification",
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["verified", "not_verified", "uncertain"],
                },
                "reason": {"type": "string"},
            },
            "required": ["verdict", "reason"],
            "additionalProperties": False,
        },
    },
    "synthesis": {
        "name": "arthur_mission_synthesis",
        "schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "sources_used": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                            "supported_claims": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                        "required": ["url", "supported_claims"],
                        "additionalProperties": False,
                    },
                },
                "limitations": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "record_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                        "required": ["text", "record_ids"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["answer", "sources_used", "limitations", "claims"],
            "additionalProperties": False,
        },
    },
}


class CloudAIError(RuntimeError):
    """A cloud reasoning request was blocked or failed safely."""


def is_enabled() -> bool:
    return os.getenv("ARTHUR_CLOUD_AI_ENABLED", "false").strip().casefold() == "true"


def _settings() -> tuple[str, str, float, float]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("ARTHUR_CLOUD_AI_MODEL", DEFAULT_MODEL).strip()
    try:
        monthly_budget = float(os.getenv("ARTHUR_CLOUD_AI_MONTHLY_BUDGET_USD", "5.00"))
        per_call_budget = float(os.getenv("ARTHUR_CLOUD_AI_MAX_CALL_USD", "0.07"))
    except ValueError as exc:
        raise CloudAIError("Cloud AI budget values must be valid numbers.") from exc
    if model != DEFAULT_MODEL:
        raise CloudAIError(
            f"Only {DEFAULT_MODEL} is currently supported by the configured pricing guard."
        )
    if not 0 < monthly_budget <= 100 or not 0 < per_call_budget <= monthly_budget:
        raise CloudAIError("Cloud AI budget configuration is invalid.")
    return api_key, model, monthly_budget, per_call_budget


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.execute("PRAGMA busy_timeout = 10000")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS cloud_ai_usage (
            id TEXT PRIMARY KEY,
            month_utc TEXT NOT NULL,
            purpose TEXT NOT NULL,
            model TEXT NOT NULL,
            reserved_usd REAL NOT NULL DEFAULT 0,
            actual_usd REAL NOT NULL DEFAULT 0,
            input_tokens INTEGER,
            output_tokens INTEGER,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            finished_at TEXT
        )
    """)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_cloud_ai_usage_month "
        "ON cloud_ai_usage(month_utc, status)"
    )
    return connection


def _reserve(purpose: str, model: str, prompt_chars: int,
             monthly_budget: float, per_call_budget: float) -> tuple[str, float]:
    # Reserve one token per input character as a conservative upper bound.
    # Output is reserved at its full configured maximum.
    estimated_input_tokens = prompt_chars
    reserve = (
        estimated_input_tokens * INPUT_USD_PER_MILLION
        + MAX_OUTPUT_TOKENS * OUTPUT_USD_PER_MILLION
    ) / 1_000_000
    if reserve > per_call_budget:
        raise CloudAIError(
            "This reasoning request exceeds ARTHUR's per-call cloud budget. "
            "Reduce the evidence size or raise the configured cap deliberately."
        )
    now = datetime.now(timezone.utc)
    month = now.strftime("%Y-%m")
    request_id = str(uuid4())
    connection = _connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            """SELECT COALESCE(SUM(actual_usd + reserved_usd), 0)
               FROM cloud_ai_usage WHERE month_utc = ?""",
            (month,),
        ).fetchone()
        spent_or_reserved = float(row[0] or 0)
        if spent_or_reserved + reserve > monthly_budget:
            raise CloudAIError(
                "ARTHUR's configured monthly cloud-AI budget has been reached. "
                "No cloud request was sent."
            )
        connection.execute(
            """INSERT INTO cloud_ai_usage
               (id, month_utc, purpose, model, reserved_usd, status, created_at)
               VALUES (?, ?, ?, ?, ?, 'reserved', ?)""",
            (request_id, month, purpose[:40], model, reserve, now.isoformat()),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return request_id, reserve


def _settle(request_id: str, usage: dict | None) -> None:
    now = datetime.now(timezone.utc).isoformat()
    input_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    output_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if (isinstance(input_tokens, int) and input_tokens >= 0
            and isinstance(output_tokens, int) and output_tokens >= 0):
        actual = (
            input_tokens * INPUT_USD_PER_MILLION
            + output_tokens * OUTPUT_USD_PER_MILLION
        ) / 1_000_000
        status = "completed"
    else:
        # If the provider response did not include usage, retain the full
        # reservation rather than pretending the request was free.
        connection = _connect()
        try:
            connection.execute(
                """UPDATE cloud_ai_usage SET status = 'usage_unknown',
                   finished_at = ? WHERE id = ?""",
                (now, request_id),
            )
            connection.commit()
        finally:
            connection.close()
        return
    connection = _connect()
    try:
        connection.execute(
            """UPDATE cloud_ai_usage
               SET reserved_usd = 0, actual_usd = ?, input_tokens = ?,
                   output_tokens = ?, status = ?, finished_at = ?
               WHERE id = ?""",
            (actual, input_tokens, output_tokens, status, now, request_id),
        )
        connection.commit()
    finally:
        connection.close()


def _release(request_id: str) -> None:
    connection = _connect()
    try:
        connection.execute(
            "DELETE FROM cloud_ai_usage WHERE id = ? AND status = 'reserved'",
            (request_id,),
        )
        connection.commit()
    finally:
        connection.close()


def request_json(messages: list[dict[str, str]], *, purpose: str) -> dict:
    """Call the configured OpenAI model and require a JSON object response."""
    if not is_enabled():
        raise CloudAIError("Cloud AI is disabled; local Ollama remains active.")
    api_key, model, monthly_budget, per_call_budget = _settings()
    if not api_key:
        raise CloudAIError(
            "Cloud AI is enabled but OPENAI_API_KEY is missing. "
            "No cloud request was sent."
        )
    prompt = json.dumps(messages, ensure_ascii=False)
    if len(prompt) > MAX_PROMPT_CHARS:
        raise CloudAIError(
            "Cloud reasoning input is too large for the configured safe limit."
        )
    request_id, _reserve_amount = _reserve(
        purpose, model, len(prompt.encode("utf-8")), monthly_budget, per_call_budget
    )
    schema = OUTPUT_SCHEMAS.get(purpose)
    response_format = (
        {
            "type": "json_schema",
            "json_schema": {
                "name": schema["name"],
                "strict": True,
                "schema": schema["schema"],
            },
        }
        if schema else {"type": "json_object"}
    )
    usage = None
    request_attempted = False
    try:
        request_attempted = True
        response = httpx.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "response_format": response_format,
                "max_completion_tokens": MAX_OUTPUT_TOKENS,
            },
            timeout=120.0,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise CloudAIError("OpenAI returned an unexpected response structure.")
        usage = payload.get("usage")
        _settle(request_id, usage if isinstance(usage, dict) else None)
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise CloudAIError("OpenAI returned no usable completion.")
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise CloudAIError("OpenAI returned empty or non-text reasoning output.")
        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise CloudAIError("OpenAI reasoning output was not valid JSON.") from exc
        if not isinstance(result, dict):
            raise CloudAIError("OpenAI reasoning output must be a JSON object.")
        return result
    except CloudAIError:
        raise
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise CloudAIError(f"OpenAI API returned HTTP status {status}.") from exc
    except httpx.TimeoutException as exc:
        raise CloudAIError("OpenAI reasoning request timed out.") from exc
    except httpx.HTTPError as exc:
        raise CloudAIError("Could not communicate with the OpenAI API.") from exc
    except ValueError as exc:
        raise CloudAIError("OpenAI returned an unreadable API response.") from exc
    finally:
        if not request_attempted:
            _release(request_id)
        elif usage is None:
            # _settle() is called only after decoding a valid response payload.
            # Keep the reservation if usage could not be established.
            connection = _connect()
            try:
                connection.execute(
                    """UPDATE cloud_ai_usage SET status = 'usage_unknown',
                       finished_at = ? WHERE id = ? AND status = 'reserved'""",
                    (datetime.now(timezone.utc).isoformat(), request_id),
                )
                connection.commit()
            finally:
                connection.close()
