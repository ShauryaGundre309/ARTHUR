"""Per-source structured extraction for ARTHUR research.

Each source is sent to the local model independently. Trusted source metadata
(URL, role, candidate association) is injected by Python, never assigned by the
model. Missing values remain missing; null-like strings are not evidence.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Callable

from app.research_evidence import normalize_observations

SPEC_FIELDS = (
    "cpu", "gpu", "vram_gb", "ram_gb", "storage", "display", "battery_wh",
)
NUMERIC_FIELDS = {"vram_gb", "ram_gb", "battery_wh", "price_inr"}
NULL_STRINGS = {
    "", "null", "none", "n/a", "na", "unknown", "not known",
    "not available", "unavailable", "not specified", "unspecified",
    "not mentioned", "not found", "cannot determine", "nil", "[]", "{}",
}
MAX_SOURCE_CHARS = 6500
MAX_SOURCE_CHUNKS = 12


def _compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _identifier_in_source(identifier: str, source_text: str) -> bool:
    """Allow harmless punctuation/spacing differences, not loose fuzzy matches."""
    key = _compact(identifier)
    source = _compact(source_text)
    if len(key) < 4:
        return False
    if key in source:
        return True
    tokens = [token.casefold() for token in re.findall(r"[A-Za-z0-9]+", identifier)]
    tokens = [token for token in tokens if len(token) >= 3]
    if not tokens:
        return False
    source_tokens = {token.casefold() for token in re.findall(r"[A-Za-z0-9]+", source_text)}
    return len(tokens) >= 2 and all(token in source_tokens for token in tokens)


def _is_nullish(value: Any) -> bool:
    return value is None or (
        isinstance(value, str) and value.strip().casefold() in NULL_STRINGS
    )


def _numeric_value(value: Any) -> int | float | None:
    if _is_nullish(value) or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value if value >= 0 else None
    if not isinstance(value, str):
        return None
    text = value.replace(",", "")
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return None
    number = float(match.group())
    return int(number) if number.is_integer() else number


def _display_value(value: Any) -> str | None:
    if _is_nullish(value):
        return None
    if isinstance(value, dict):
        resolution = value.get("resolution")
        refresh = value.get("refresh_rate_hz")
        parts = []
        if isinstance(resolution, str) and not _is_nullish(resolution):
            parts.append(resolution.strip())
        refresh_number = _numeric_value(refresh)
        if refresh_number is not None:
            parts.append(f"{refresh_number:g}Hz")
        return " ".join(parts) or None
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return None if _is_nullish(cleaned) else cleaned[:240]




def _split_source_text(source_text: str, max_chars: int) -> list[str]:
    """Split long pages into overlapping, paragraph-aware model input chunks."""
    if max_chars <= 0:
        raise ValueError("max_source_chars must be a positive integer.")
    if len(source_text) <= max_chars:
        return [source_text]

    overlap = min(600, max(80, max_chars // 10))
    chunks: list[str] = []
    start = 0
    while start < len(source_text) and len(chunks) < MAX_SOURCE_CHUNKS:
        hard_end = min(start + max_chars, len(source_text))
        end = hard_end
        if hard_end < len(source_text):
            boundary_floor = start + int(max_chars * 0.7)
            newline = source_text.rfind("\\n", boundary_floor, hard_end)
            space = source_text.rfind(" ", boundary_floor, hard_end)
            boundary = max(newline, space)
            if boundary > start:
                end = boundary
        if end <= start:
            end = hard_end
        chunks.append(source_text[start:end])
        if end >= len(source_text):
            break
        start = max(start + 1, end - overlap)
    return chunks

def _source_supports_value(field: str, value: Any, source_text: str) -> bool:
    """Require the candidate value to be visibly supported by this exact page."""
    text = source_text.casefold()
    compact_text = _compact(source_text)

    if field in {"cpu", "gpu"}:
        candidate = _compact(str(value))
        # Vendor/marketing prefixes vary between pages; require a concrete
        # processor or graphics model identifier, not generic labels such as
        # "Intel CPU" or "integrated graphics".
        if field == "cpu":
            model_patterns = (
                r"i[3579]\d{4,5}[a-z]{0,3}|"
                r"ryzenai[3579]hx\d{3}[a-z]?|"
                r"ryzen[3579]\d{4}[a-z]{0,3}|"
                r"ultra[3579]\d{3}[a-z]{0,2}|"
                r"m[1-5](?:pro|max|ultra)?"
            )
        else:
            model_patterns = (
                r"rtx\d{4}(?:ti)?|gtx\d{4}(?:ti)?|"
                r"rx\d{3,4}[a-z]{0,2}|arc[a-z]?\d{3,4}[a-z]?|"
                r"radeon\d{3,4}m"
            )
        identifiers = re.findall(model_patterns, candidate)
        return bool(identifiers) and all(
            identifier in compact_text for identifier in identifiers
        )

    if field == "storage":
        expected = _numeric_value(value)
        if expected is None:
            return False
        expected_text = str(value).casefold()
        unit_match = re.search(r"(\d+(?:\.\d+)?)\s*(tb|gb)", expected_text)
        if not unit_match:
            return False
        amount = float(unit_match.group(1))
        unit = unit_match.group(2)
        expected_gb = amount * 1024 if unit == "tb" else amount
        for match in re.finditer(r"(\d+(?:\.\d+)?)\s*(tb|gb)", text):
            amount_seen = float(match.group(1))
            unit_seen = match.group(2)
            seen_gb = amount_seen * 1024 if unit_seen == "tb" else amount_seen
            if seen_gb == expected_gb:
                nearby = text[max(0, match.start() - 100):match.end() + 100]
                if any(term in nearby for term in ("ssd", "storage", "solid state", "nvme", "m.2", "drive")):
                    return True
        return False

    if field == "display":
        resolution, refresh = (None, None)
        if isinstance(value, str):
            resolution_match = re.search(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", value.casefold())
            if resolution_match:
                resolution = (
                    int(resolution_match.group(1)),
                    int(resolution_match.group(2)),
                )
            refresh_match = re.search(r"(\d{2,3})\s*hz", value.casefold())
            refresh = int(refresh_match.group(1)) if refresh_match else None
        if resolution is None and isinstance(value, str):
            aliases = {
                "fhd": (1920, 1080), "fullhd": (1920, 1080),
                "wuxga": (1920, 1200), "qhd": (2560, 1440),
                "wqxga": (2560, 1600), "uhd": (3840, 2160),
            }
            compact_value = _compact(value)
            resolution = next(
                (dimensions for alias, dimensions in aliases.items() if alias in compact_value),
                None,
            )
        if resolution is None or refresh is None:
            return False

        resolution_pattern = (
            rf"\b{resolution[0]}\s*[x×]\s*{resolution[1]}\b"
        )
        resolution_matches = list(re.finditer(resolution_pattern, text))
        if not resolution_matches:
            alias_text = {
                (1920, 1080): r"\bfhd\b|\bfull hd\b",
                (1920, 1200): r"\bwuxga\b",
                (2560, 1440): r"\bqhd\b",
                (2560, 1600): r"\bwqxga\b",
                (3840, 2160): r"\buhd\b",
            }.get(resolution, "")
            if alias_text:
                resolution_matches = list(re.finditer(alias_text, text))
        refresh_matches = list(
            re.finditer(rf"\b{refresh}\s*hz\b", text)
        )
        # Resolution and refresh rate must belong to the same nearby display
        # configuration, not two unrelated variants listed on one long page.
        return any(
            max(res.start(), rate.start()) - min(res.end(), rate.end()) <= 400
            for res in resolution_matches
            for rate in refresh_matches
        )

    if field in {"vram_gb", "ram_gb", "battery_wh", "price_inr"}:
        number = _numeric_value(value)
        if number is None:
            return False
        number_text = re.escape(str(int(number)) if float(number).is_integer() else str(number))
        if field == "vram_gb":
            labels = r"(?:graphics memory|video memory|gpu memory|vram)"
            unit = r"\s*gb"
        elif field == "ram_gb":
            labels = r"(?:standard\s+memory|system\s+memory|installed\s+memory|configured\s+memory|memory|\bram\b)"
            unit = r"\s*gb"
        elif field == "battery_wh":
            labels = r"(?:battery(?: information| capacity| energy)?|battery life)"
            unit = r"\s*wh"
        else:
            labels = r"(?:price|mrp|selling price|\binr\b|₹|\brs\.?\b)"
            unit = ""
        if field == "price_inr":
            currency_patterns = (
                r"(?:₹|\binr\b|\brs\.?\b)\s*([\d,]+)",
                r"([\d,]+)\s*(?:\binr\b|\brs\.?\b)",
            )
            for pattern in currency_patterns:
                for match in re.finditer(pattern, text, re.IGNORECASE):
                    digits = re.sub(r"\D", "", match.group(1))
                    if digits and float(digits) == number:
                        return True
        patterns = (
            rf"{labels}.{{0,140}}?{number_text}{unit}",
            rf"{number_text}{unit}.{{0,140}}?{labels}",
        )
        return any(re.search(pattern, text, re.IGNORECASE | re.DOTALL) for pattern in patterns)

    return False

def _normalize_field_value(field: str, value: Any) -> Any:
    if _is_nullish(value) or isinstance(value, bool):
        return None
    if field == "display":
        return _display_value(value)
    if field in NUMERIC_FIELDS:
        return _numeric_value(value)
    if not isinstance(value, str):
        return None
    cleaned = re.sub(r"\s+", " ", value).strip()
    if _is_nullish(cleaned) or len(cleaned) > 300:
        return None
    return cleaned


def extract_source_observations(
    sources: list[dict[str, Any]],
    model_call: Callable[[list[dict[str, str]]], dict[str, Any]],
    *,
    max_source_chars: int = MAX_SOURCE_CHARS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract every page in bounded overlapping chunks and validate provenance.

    A page is one trusted evidence source, but a long page may require multiple
    model calls. Each extracted value must be visible in the specific chunk that
    produced it. Model/SKU identity is validated against the complete page.
    """
    if not isinstance(max_source_chars, int) or max_source_chars <= 0:
        raise ValueError("max_source_chars must be a positive integer.")

    records: list[dict[str, Any]] = []
    failure_reasons: Counter[str] = Counter()
    raw_field_count = 0
    rejected_field_count = 0
    sources_attempted = 0
    sources_with_observations = 0
    chunks_attempted = 0
    chunks_with_observations = 0
    source_diagnostics: list[dict[str, Any]] = []

    for source in sources:
        if not isinstance(source, dict):
            failure_reasons["source entry was not an object"] += 1
            continue
        url = source.get("url")
        content = source.get("content")
        role = source.get("source_type")
        source_id = source.get("source_id") or f"SRC-{sources_attempted + 1:04d}"
        candidate_key = source.get("candidate_key")
        candidate_name = source.get("candidate_name")
        if not isinstance(url, str) or not isinstance(content, str) or not content.strip():
            failure_reasons["source URL or extracted text was missing"] += 1
            continue
        if role not in {"official", "independent_review", "price"}:
            failure_reasons["source domain did not have an approved evidence role"] += 1
            continue

        sources_attempted += 1
        price_only = role == "price"
        allowed_fields = ["price_inr"] if price_only else list(SPEC_FIELDS)
        chunks = _split_source_text(content, max_source_chars)
        verified_candidate_name = (
            candidate_name.strip()
            if isinstance(candidate_name, str)
            and candidate_name.strip()
            and _identifier_in_source(candidate_name, content)
            else None
        )
        source_map = {
            url: {
                "source_type": role,
                "source_id": str(source_id),
                "source_text": content,
                **(
                    {"candidate_key": candidate_key}
                    if isinstance(candidate_key, str) and candidate_key.strip()
                    else {}
                ),
                **(
                    {"candidate_name": verified_candidate_name}
                    if verified_candidate_name else {}
                ),
            }
        }

        cached_source_identifier: str | None = None
        source_accepted = 0
        source_model_calls = 0
        source_chunks_with_observations = 0
        accepted_keys: set[tuple[str, str]] = set()

        for chunk_index, chunk_text in enumerate(chunks, start=1):
            chunks_attempted += 1
            source_model_calls += 1
            system_prompt = (
                "You are a strict source-page fact extractor. You receive exactly ONE "
                "bounded segment from ONE source page. Do not use prior knowledge or "
                "other sources. Extract only facts literally supported by this segment. "
                "Return one JSON object with exactly these keys: laptop_name, "
                "model_identifier, source_date, specs. model_identifier must be an exact "
                "model/SKU/platform identifier printed in this segment; use JSON null "
                "when none is present. Never copy the target candidate name into "
                "model_identifier unless that name itself appears in this segment. "
                "source_date must be YYYY-MM-DD only when this segment explicitly states "
                "a publication/updated date; otherwise JSON null. specs must be an object "
                "with keys cpu, gpu, vram_gb, ram_gb, storage, display, battery_wh, "
                "price_inr. Use JSON null for every absent field, never strings such as "
                "'null', 'unknown', or 'N/A'. Numeric fields must be numbers, not strings "
                "with units. For display, return an object with resolution and "
                "refresh_rate_hz; if either component is absent, set that component to "
                "null. Do not infer a refresh rate from a resolution or vice versa. "
                "Do not invent, estimate, or fill gaps. The source role is "
                + role + ". This extraction may use only these fields: "
                + ", ".join(allowed_fields) + ". Set every other field to null."
            )
            user_payload = {
                "source_id": str(source_id),
                "source_url": url,
                "source_role": role,
                "source_chunk_index": chunk_index,
                "source_chunk_count": len(chunks),
                "target_candidate_name_for_disambiguation_only": (
                    verified_candidate_name
                    or (candidate_name if isinstance(candidate_name, str) else None)
                ),
                "source_page_text": chunk_text,
            }
            try:
                extracted = model_call([
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ])
            except Exception as exc:
                failure_reasons[f"model extraction failed: {type(exc).__name__}"] += 1
                continue
            if not isinstance(extracted, dict) or not isinstance(extracted.get("specs"), dict):
                failure_reasons["model response omitted the specs object"] += 1
                continue

            source_identifier = extracted.get("model_identifier")
            if not isinstance(source_identifier, str) or not source_identifier.strip():
                source_identifier = None
            source_identifier = source_identifier.strip() if source_identifier else None
            if source_identifier and not _identifier_in_source(source_identifier, chunk_text):
                failure_reasons["model identifier was not present in its extraction chunk"] += 1
                source_identifier = None
            if source_identifier:
                cached_source_identifier = source_identifier
            elif verified_candidate_name:
                source_identifier = verified_candidate_name
            elif cached_source_identifier:
                source_identifier = cached_source_identifier

            if not source_identifier or not _identifier_in_source(source_identifier, content):
                failure_reasons["no source-grounded model identifier"] += 1
                continue

            laptop_name = verified_candidate_name or source_identifier
            if not source_map[url].get("candidate_name"):
                source_map[url]["candidate_name"] = laptop_name

            specs = extracted["specs"]
            chunk_accepted = 0
            for field in allowed_fields:
                value = specs.get(field)
                if _is_nullish(value):
                    continue
                raw_field_count += 1
                normalized_value = _normalize_field_value(field, value)
                if normalized_value is None:
                    rejected_field_count += 1
                    failure_reasons[f"{field} value was invalid or incomplete"] += 1
                    continue
                if not _source_supports_value(field, normalized_value, chunk_text):
                    rejected_field_count += 1
                    failure_reasons[
                        f"{field} value was not explicitly supported by its extraction chunk"
                    ] += 1
                    continue

                dedupe_key = (
                    field,
                    json.dumps(normalized_value, sort_keys=True, ensure_ascii=False, default=str),
                )
                if dedupe_key in accepted_keys:
                    continue

                observation = {
                    "laptop_name": laptop_name,
                    "model_number": source_identifier,
                    "field": field,
                    "value": normalized_value,
                    "source_url": url,
                    "source_date": extracted.get("source_date"),
                }
                try:
                    normalized = normalize_observations([observation], source_map)
                except (TypeError, ValueError) as exc:
                    rejected_field_count += 1
                    failure_reasons[str(exc)] += 1
                    continue
                records.extend(normalized)
                accepted_keys.add(dedupe_key)
                source_accepted += 1
                chunk_accepted += 1

            if chunk_accepted:
                chunks_with_observations += 1
                source_chunks_with_observations += 1

        if source_accepted:
            sources_with_observations += 1
        else:
            failure_reasons["source yielded no valid supported specifications"] += 1

        source_diagnostics.append({
            "source_id": str(source_id),
            "url": url,
            "candidate_key": candidate_key,
            "content_chars": len(content),
            "chunk_count": len(chunks),
            "model_calls": source_model_calls,
            "chunks_with_observations": source_chunks_with_observations,
            "accepted_observations": source_accepted,
            "status": "extracted" if source_accepted else "no_valid_observations",
        })

    for index, record in enumerate(records, start=1):
        record["record_id"] = f"OBS-{index:04d}"

    return records, {
        "sources_attempted": sources_attempted,
        "sources_with_observations": sources_with_observations,
        "chunks_attempted": chunks_attempted,
        "chunks_with_observations": chunks_with_observations,
        "model_calls": chunks_attempted,
        "raw_observation_count": raw_field_count,
        "accepted_observation_count": len(records),
        "rejected_observation_count": rejected_field_count,
        "source_diagnostics": source_diagnostics,
        "failure_reasons": dict(failure_reasons),
    }

