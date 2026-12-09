"""Deterministic product identity and evidence-block scope classification."""
from __future__ import annotations
import re
from typing import Any

SCOPES = ("exact_sku", "same_config", "family", "other_variant", "unknown")
LABELLED_ID = re.compile(
    r"(?i)\b(?:part\s*(?:number|no\.?)|sku|model\s*(?:number|no\.?)|order\s*code|"
    r"product\s*(?:number|code)|item\s*(?:number|no\.?))\s*[:#-]?\s*"
    r"([A-Z0-9][A-Z0-9-]{5,23})\b"
)
STANDALONE_ID = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Z0-9-]{8,24}\b)(?=[A-Z0-9-]*[A-Z])"
    r"(?=[A-Z0-9-]*\d)[A-Z0-9]+(?:-[A-Z0-9]+){0,3}(?![A-Za-z0-9])"
)
AS_TESTED = re.compile(
    r"(?i)\b(as tested|tested configuration|test unit|unit tested|our test sample|"
    r"review sample|configuration tested)\b"
)


def _compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def extract_product_identifiers(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    labelled = {m.group(1).strip("-.") for m in LABELLED_ID.finditer(text)}
    if labelled:
        return sorted(labelled, key=str.casefold)
    found = set()
    for match in STANDALONE_ID.finditer(text):
        value = match.group(0).strip("-.")
        compact = _compact(value).upper()
        if compact.startswith(("RTX", "GTX", "RYZEN", "INTEL", "CORE", "ULTRA", "RADEON", "ARC", "I3", "I5", "I7", "I9")):
            continue
        if re.fullmatch(r"\d{3,4}x\d{3,4}", value, re.I):
            continue
        if sum(char.isdigit() for char in value) >= 4:
            found.add(value)
    return sorted(found, key=str.casefold)


def _blocks(text: str, candidate_name: Any = None) -> list[dict[str, Any]]:
    """Group a SKU heading with its section facts; never use a page-wide identity."""
    blocks: list[dict[str, Any]] = []
    pending: tuple[int, str] | None = None
    table_start: int | None = None
    table: list[str] = []
    offset = 0

    def flush_pending(end: int) -> None:
        nonlocal pending
        if pending:
            blocks.append({"start": pending[0], "end": end, "text": pending[1]})
            pending = None

    def flush_table(end: int) -> None:
        nonlocal table_start, table
        if table_start is not None and table:
            blocks.append({"start": table_start, "end": end, "text": "".join(table)})
        table_start, table = None, []

    for line in text.splitlines(keepends=True):
        start = offset
        offset += len(line)
        stripped = line.strip()
        if not stripped:
            flush_table(start)
            flush_pending(start)
            continue
        is_table = stripped.startswith("|") or ("|" in stripped and len(stripped.split("|")) >= 3)
        if is_table:
            if table_start is None:
                table_start = pending[0] if pending else start
                if pending:
                    table.append(pending[1])
                    pending = None
            table.append(line)
            continue
        flush_table(start)
        heading = (
            stripped.startswith("#") or LABELLED_ID.search(stripped) is not None
            or AS_TESTED.search(stripped) is not None
            or re.search(r"(?i)\bother configurations?\b", stripped) is not None
            or (len(stripped) < 180 and stripped.endswith(":"))
            or _family_mentioned(candidate_name, stripped)
        )
        if heading:
            flush_pending(start)
            pending = (start, line)
        elif pending:
            pending = (pending[0], pending[1] + line)
        else:
            blocks.append({"start": start, "end": offset, "text": line})
    flush_table(len(text))
    flush_pending(len(text))
    return blocks or [{"start": 0, "end": len(text), "text": text}]


def _family_mentioned(name: Any, text: str) -> bool:
    if not isinstance(name, str):
        return False
    ignored = {"lenovo", "dell", "acer", "asus", "gaming", "laptop"}
    tokens = [t.casefold() for t in re.findall(r"[A-Za-z0-9]+", name)
              if len(t) >= 3 and t.casefold() not in ignored]
    present = {t.casefold() for t in re.findall(r"[A-Za-z0-9]+", text)}
    return any(token in present for token in tokens)


def annotate_observation_scopes(
    observations: list[dict[str, Any]], sources: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_by_url = {s["url"]: s for s in sources if isinstance(s, dict) and isinstance(s.get("url"), str)}
    ids_by_candidate: dict[str, set[str]] = {}
    for source in sources:
        if source.get("source_type") == "official" and isinstance(source.get("candidate_key"), str):
            ids_by_candidate.setdefault(source["candidate_key"], set()).update(
                extract_product_identifiers(source.get("content", ""))
            )
    canonical = {key: next(iter(ids)) if len(ids) == 1 else None
                 for key, ids in ids_by_candidate.items()}

    result = []
    source_scopes: dict[str, dict[str, Any]] = {}
    for original in observations:
        item = dict(original)
        url = item.get("source_url")
        source = source_by_url.get(url, {})
        content = source.get("content", "")
        candidate = item.get("candidate_key") or source.get("candidate_key")
        sku = canonical.get(candidate) if isinstance(candidate, str) else None
        span_start = item.get("span_start")
        family_label = source.get("candidate_name") or candidate
        blocks = _blocks(content, family_label) if isinstance(content, str) else []
        block = next((b for b in blocks if isinstance(span_start, int)
                      and b["start"] <= span_start < b["end"]), None)
        if block is None and item.get("evidence_span"):
            block = next((b for b in blocks if item["evidence_span"] in b["text"]), None)
        if block is None:
            block = {"start": 0, "end": len(content), "text": content}
        block_text = block["text"]
        block_ids = extract_product_identifiers(block_text)
        if sku and _compact(sku) in _compact(block_text):
            scope, reason = "exact_sku", "canonical_sku_in_evidence_block"
        elif block_ids:
            scope, reason = "other_variant", "different_sku_in_evidence_block"
        elif _family_mentioned(family_label, block_text):
            scope, reason = "family", "candidate_family_in_evidence_block"
        else:
            scope, reason = "unknown", "no_product_identity_in_evidence_block"
        item.update({
            "evidence_scope": scope,
            "configuration_scope": "exact" if scope == "exact_sku" else (
                "family" if scope == "family" else "unverified"
            ),
            "configuration_identifier": sku,
            "configuration_scope_reason": reason,
            "identity_context": block_text[:1600],
            "identity_block_start": block["start"],
        })
        result.append(item)
        if isinstance(url, str):
            source_scopes[url] = {
                "evidence_scope": scope, "configuration_scope": item["configuration_scope"],
                "configuration_identifier": sku, "reason": reason,
            }

    observation_counts = {scope: 0 for scope in SCOPES}
    for item in result:
        if item.get("evidence_scope") in observation_counts:
            observation_counts[item["evidence_scope"]] += 1
    source_counts = {"exact": 0, "family": 0, "unverified": 0}
    for info in source_scopes.values():
        source_counts[info["configuration_scope"]] += 1
    return result, {
        "canonical_identifiers": canonical,
        "canonical_sku_count": sum(value is not None for value in canonical.values()),
        "ambiguous_candidates": [key for key, ids in ids_by_candidate.items() if len(ids) > 1],
        "observation_scope_counts": observation_counts,
        "source_scope_counts": source_counts,
        "sources": [{"url": url, **info} for url, info in source_scopes.items()],
    }
