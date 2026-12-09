"""Content-addressed research snapshots for repeatable offline retrieval tests."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlsplit

SNAPSHOT_SCHEMA_VERSION = 1


def _name(url: str) -> str:
    host = re.sub(r"[^a-z0-9.-]+", "-", (urlsplit(url).hostname or "source").casefold())
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return f"{host}-{digest}.json"


def save_research_snapshot(
    snapshot_dir: str | Path, *, url: str, content: str,
    retrieval: dict[str, Any] | None = None,
    provider_response: dict[str, Any] | None = None,
    candidate_key: str | None = None, source_role: str | None = None,
) -> Path:
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ValueError("A public HTTP(S) source URL is required.")
    if not isinstance(content, str):
        raise ValueError("Snapshot content must be text.")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    payload = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "url": url, "candidate_key": candidate_key, "source_role": source_role,
        "content": content, "content_chars": len(content), "content_sha256": digest,
        "retrieval": retrieval or {}, "provider_response": provider_response or {},
    }
    directory = Path(snapshot_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / _name(url)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)
    return destination


def load_research_snapshots(snapshot_dir: str | Path) -> dict[str, dict[str, Any]]:
    directory = Path(snapshot_dir)
    result: dict[str, dict[str, Any]] = {}
    if not directory.exists():
        return result
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
            continue
        url, content = payload.get("url"), payload.get("content")
        if not isinstance(url, str) or not isinstance(content, str):
            continue
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if digest != payload.get("content_sha256"):
            raise ValueError(f"Snapshot content hash mismatch: {path.name}")
        if url in result and result[url]["content_sha256"] != digest:
            raise ValueError(f"Conflicting snapshots exist for {url}")
        result[url] = payload
    return result
