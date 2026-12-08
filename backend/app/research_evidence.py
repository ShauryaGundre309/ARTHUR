"""Deterministic evidence records and quality gates for laptop research.

LLMs may propose observations, but this module validates their shape, provenance,
configuration identity, conflicts, and freshness using ordinary Python.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from typing import Any
from urllib.parse import urlsplit

SPEC_FIELDS = {
    "cpu", "gpu", "vram_gb", "ram_gb", "storage", "display", "battery_wh"
}
ALLOWED_FIELDS = SPEC_FIELDS | {"price_inr"}
SOURCE_ROLES = {"official", "independent_review", "price"}
MAX_RECORDS = 100
_NULL_VALUES = {"", "null", "none", "n/a", "na", "unknown", "not available",
                "unavailable", "not specified", "not mentioned", "nil", "[]", "{}"}


def _compact_identifier(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _source_identifier_present(identifier: str, source_text: str) -> bool:
    key = _compact_identifier(identifier)
    source = _compact_identifier(source_text)
    if len(key) >= 4 and key in source:
        return True
    tokens = [token.casefold() for token in re.findall(r"[A-Za-z0-9]+", identifier)]
    tokens = [token for token in tokens if len(token) >= 3]
    source_tokens = {token.casefold() for token in re.findall(r"[A-Za-z0-9]+", source_text)}
    return len(tokens) >= 2 and all(token in source_tokens for token in tokens)


def _field_values_match(field: str, left: Any, right: Any) -> bool:
    if field in {"vram_gb", "ram_gb", "battery_wh"}:
        def number(value: Any) -> float | None:
            if isinstance(value, bool) or value is None:
                return None
            if isinstance(value, (int, float)):
                return float(value)
            match = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
            return float(match.group()) if match else None
        a, b = number(left), number(right)
        return a is not None and b is not None and a == b
    if field == "storage":
        def storage_gb(value: Any) -> float | None:
            match = re.search(r"(\d+(?:\.\d+)?)\s*(tb|gb)", str(value).casefold().replace(",", ""))
            if not match:
                return None
            amount = float(match.group(1))
            return amount * 1024 if match.group(2) == "tb" else amount
        a, b = storage_gb(left), storage_gb(right)
        return a is not None and b is not None and a == b
    if field == "display":
        def display(value: Any) -> tuple[str | None, int | None]:
            text = str(value or "").casefold().replace(",", "")
            resolution_match = re.search(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", text)
            resolution = None
            if resolution_match:
                resolution = f"{int(resolution_match.group(1))}x{int(resolution_match.group(2))}"
            else:
                aliases = {
                    "fhd": "1920x1080", "fullhd": "1920x1080",
                    "wuxga": "1920x1200", "qhd": "2560x1440",
                    "wqxga": "2560x1600", "uhd": "3840x2160",
                }
                compact = _compact_identifier(text)
                resolution = next(
                    (dimensions for alias, dimensions in aliases.items() if alias in compact),
                    None,
                )
            refresh_match = re.search(r"(\d{2,3})\s*hz", text)
            refresh = int(refresh_match.group(1)) if refresh_match else None
            return resolution, refresh
        a, b = display(left), display(right)
        return a[0] is not None and a[1] is not None and a == b
    if field in {"cpu", "gpu"}:
        def core_id(value: Any) -> str | None:
            compact = _compact_identifier(str(value))
            patterns = (
                r"i[3579]\d{4,5}[a-z]{0,3}|"
                r"ryzen[3579]\d{4}[a-z]{0,3}|"
                r"ultra[3579]\d{3}[a-z]{0,2}|"
                r"rtx\d{4}(?:ti)?|gtx\d{4}(?:ti)?|"
                r"rx\d{3,4}[a-z]{0,2}|arc[a-z]?\d{3,4}[a-z]?"
            )
            match = re.search(patterns, compact)
            return match.group() if match else compact
        a, b = core_id(left), core_id(right)
        return bool(a and b and a == b)
    a, b = _compact_identifier(str(left)), _compact_identifier(str(right))
    if not a or not b:
        return False
    return a == b or (min(len(a), len(b)) >= 5 and (a in b or b in a))



def _valid_url(value: Any) -> bool:
    if not isinstance(value, str) or len(value) > 2000:
        return False
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.hostname)


def _looks_like_exact_sku_identifier(value: Any) -> bool:
    """Accept SKU-like identifiers, not broad product-family names or CPU/GPU models."""
    if not isinstance(value, str):
        return False
    candidate = value.strip()
    if not candidate or re.search(r"\s", candidate):
        return False
    if not re.fullmatch(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", candidate):
        return False
    compact = _compact_identifier(candidate)
    if not 8 <= len(compact) <= 24:
        return False
    if not re.search(r"[A-Za-z]", compact) or not re.search(r"\d", compact):
        return False
    if re.match(r"^(?:i[3579]|ryzen|ultra|rtx|gtx|rx|arc)", compact):
        return False
    return True


def apply_exact_sku_scope(
    observations: list[dict[str, Any]],
    sources: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mark evidence exact only when its page contains the SKU grounded by the official page.

    The canonical SKU is learned from an official-source observation and must look
    like a concrete part/model identifier. Family names such as "LOQ 15 Gen 9"
    are not accepted as SKUs. Review and retailer pages that omit the canonical SKU
    remain useful contextual evidence, but cannot prove this candidate's exact config.
    """
    source_by_url = {
        item.get("url"): item for item in sources
        if isinstance(item, dict) and isinstance(item.get("url"), str)
    }
    canonical_by_candidate: dict[str, set[str]] = {}
    for item in observations:
        if not isinstance(item, dict) or item.get("source_role") != "official":
            continue
        candidate_key = item.get("candidate_key")
        model_number = item.get("model_number")
        if (
            isinstance(candidate_key, str) and candidate_key.strip()
            and _looks_like_exact_sku_identifier(model_number)
        ):
            key = _compact_identifier(candidate_key)
            canonical_by_candidate.setdefault(key, set()).add(model_number.strip())

    scope_by_url: dict[str, dict[str, str | None]] = {}
    for url, source in source_by_url.items():
        candidate_key = source.get("candidate_key")
        candidate_id = (
            _compact_identifier(candidate_key)
            if isinstance(candidate_key, str) and candidate_key.strip() else ""
        )
        identifiers = canonical_by_candidate.get(candidate_id, set())
        content = source.get("content")
        canonical = next(iter(identifiers)) if len(identifiers) == 1 else None
        exact_match = bool(
            canonical and isinstance(content, str)
            and _source_identifier_present(canonical, content)
        )
        if exact_match:
            scope, reason = "exact", "canonical_official_sku_present"
        elif len(identifiers) > 1:
            scope, reason = "unverified", "ambiguous_official_sku_identifiers"
        elif not canonical:
            scope, reason = "unverified", "no_canonical_official_sku"
        else:
            scope, reason = "family", "canonical_official_sku_absent_from_page"
        scope_by_url[url] = {
            "configuration_scope": scope,
            "configuration_identifier": canonical,
            "configuration_scope_reason": reason,
        }

    scoped = []
    for item in observations:
        copied = dict(item)
        scope = scope_by_url.get(copied.get("source_url"), {})
        copied.update(scope or {
            "configuration_scope": "unverified",
            "configuration_identifier": None,
            "configuration_scope_reason": "source_not_in_trusted_extraction_set",
        })
        scoped.append(copied)

    summary = {"exact": 0, "family": 0, "unverified": 0}
    for metadata in scope_by_url.values():
        summary[metadata["configuration_scope"]] += 1
    return scoped, {
        "canonical_sku_count": sum(len(values) for values in canonical_by_candidate.values()),
        "source_scope_counts": summary,
        "sources": [
            {"url": url, **metadata} for url, metadata in scope_by_url.items()
        ],
    }


def normalize_observations(
    raw: Any,
    allowed_sources: dict[str, dict[str, str]],
    retrieved_at: datetime | None = None,
) -> list[dict[str, Any]]:
    """Validate model-extracted observations against extracted source provenance.

    allowed_sources maps exact URL -> {source_type, source_id, source_text}.
    The model cannot assign source roles or introduce URLs; both are derived from
    trusted tool data. The exact model identifier must also appear literally in
    that individual source's extracted text, preventing cross-source SKU copying.
    """
    if not isinstance(raw, list):
        raise ValueError("Structured evidence must be a list of observations.")
    if len(raw) > MAX_RECORDS:
        raise ValueError("Structured evidence contains too many observations.")
    timestamp = retrieved_at or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    normalized = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Observation {index + 1} must be an object.")
        field = item.get("field")
        value = item.get("value")
        url = item.get("source_url")
        model = item.get("model_number")
        laptop = item.get("laptop_name")
        if field not in ALLOWED_FIELDS:
            raise ValueError(f"Observation {index + 1} has an unsupported field.")
        if (
            not isinstance(value, (str, int, float))
            or isinstance(value, bool)
            or (isinstance(value, str) and value.strip().casefold() in _NULL_VALUES)
        ):
            raise ValueError(f"Observation {index + 1} has an invalid or null-like value.")
        if not isinstance(model, str) or not model.strip() or len(model) > 160:
            raise ValueError(f"Observation {index + 1} has no exact model number.")
        if not isinstance(laptop, str) or not laptop.strip() or len(laptop) > 200:
            raise ValueError(f"Observation {index + 1} has no laptop name.")
        if not _valid_url(url) or url not in allowed_sources:
            raise ValueError(f"Observation {index + 1} cites an unextracted source URL.")
        provenance = allowed_sources[url]
        source_text = provenance.get("source_text")
        if not isinstance(source_text, str) or not source_text.strip():
            raise ValueError(
                f"Observation {index + 1} has no trusted source text for SKU validation."
            )
        if not _source_identifier_present(model.strip(), source_text):
            raise ValueError(
                f"Observation {index + 1} model identifier is not explicitly present "
                "in its cited source."
            )
        role = provenance.get("source_type")
        if role not in SOURCE_ROLES:
            raise ValueError(f"Observation {index + 1} has an invalid source role.")
        if field == "price_inr":
            if role != "price":
                raise ValueError("Price observations must come from a price source.")
            if isinstance(value, str):
                digits = "".join(char for char in value if char.isdigit())
                if not digits:
                    raise ValueError("Price observation is not a numeric INR amount.")
                value = int(digits)
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError("Price observation must be a positive INR amount.")
        elif role == "price":
            raise ValueError("Retailer price sources cannot establish technical specs.")
        # source_date is optional descriptive metadata; retrieval time is used
        # for freshness. A malformed date must not discard otherwise valid,
        # source-grounded specifications. Treat unparseable dates as unknown.
        observed_date = item.get("source_date")
        parsed_date = None
        if isinstance(observed_date, str) and observed_date.strip():
            try:
                parsed_date = datetime.fromisoformat(
                    observed_date.strip().replace("Z", "+00:00")
                )
                if parsed_date.tzinfo is None:
                    parsed_date = parsed_date.replace(tzinfo=timezone.utc)
            except ValueError:
                parsed_date = None
        candidate_key = provenance.get("candidate_key")
        normalized.append({
            "record_id": f"OBS-{index + 1:04d}",
            "laptop_name": str(provenance.get("candidate_name") or laptop).strip(),
            "model_number": model.strip().casefold(),
            "candidate_key": (
                candidate_key.strip() if isinstance(candidate_key, str) and candidate_key.strip()
                else None
            ),
            "field": field,
            "value": value,
            "source_url": url,
            "source_id": provenance.get("source_id", url),
            "source_role": role,
            "configuration_scope": provenance.get("configuration_scope", "unverified"),
            "configuration_identifier": provenance.get("configuration_identifier"),
            "source_date": parsed_date.isoformat() if parsed_date else None,
            "retrieved_at": timestamp.isoformat(),
        })
    return normalized


def evaluate_laptop_quality_gate(
    observations: list[dict[str, Any]],
    *,
    minimum_laptops: int = 3,
    price_freshness_days: int = 7,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Require matching official/review/price evidence and no unresolved conflicts."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    groups: dict[str, list[dict[str, Any]]] = {}
    display_names: dict[str, str] = {}
    for item in observations:
        if not isinstance(item, dict):
            continue
        model = item.get("model_number")
        candidate_key = item.get("candidate_key")
        if isinstance(candidate_key, str) and candidate_key.strip():
            key = "candidate:" + _compact_identifier(candidate_key)
            display_names.setdefault(key, candidate_key.strip())
        elif isinstance(model, str) and model.strip():
            key = "model:" + _compact_identifier(model)
            display_names.setdefault(key, model.strip())
        else:
            continue
        groups.setdefault(key, []).append(item)

    laptops = []
    blockers = []
    for group_key, items in groups.items():
        exact_items = [item for item in items if item.get("configuration_scope") == "exact"]
        roles = {item.get("source_role") for item in exact_items}
        official_fields = {
            item.get("field") for item in exact_items
            if item.get("source_role") == "official" and item.get("field") in SPEC_FIELDS
        }
        review_fields = {
            item.get("field") for item in exact_items
            if item.get("source_role") == "independent_review" and item.get("field") in SPEC_FIELDS
        }

        matched_configuration_fields = []
        for field in sorted(official_fields & review_fields):
            official_values = [
                item.get("value") for item in items
                if item.get("configuration_scope") == "exact"
                and item.get("source_role") == "official" and item.get("field") == field
            ]
            review_values = [
                item.get("value") for item in items
                if item.get("configuration_scope") == "exact"
                and item.get("source_role") == "independent_review" and item.get("field") == field
            ]
            if any(
                _field_values_match(field, official_value, review_value)
                for official_value in official_values
                for review_value in review_values
            ):
                matched_configuration_fields.append(field)

        # Source-specific model identifiers may differ between an exact SKU
        # page and a family-level review. They are grouped only when a trusted
        # search result associated both URLs with the same candidate_key.
        configuration_match = bool(
            {"cpu", "gpu"}.issubset(matched_configuration_fields)
            and len(matched_configuration_fields) >= 3
        )

        conflicts = []
        for field in SPEC_FIELDS:
            values = [
                item.get("value") for item in exact_items if item.get("field") == field
            ]
            if values and any(
                not _field_values_match(field, values[0], value)
                for value in values[1:]
            ):
                conflicts.append(field)

        # Different retailer prices are a normal market spread, not a
        # hardware-configuration conflict. Freshness uses retrieval time.
        price_dates = []
        for item in items:
            if (
                item.get("configuration_scope") == "exact"
                and item.get("field") == "price_inr"
                and item.get("source_role") == "price"
            ):
                raw_date = item.get("retrieved_at")
                if raw_date:
                    try:
                        date = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                        if date.tzinfo is None:
                            date = date.replace(tzinfo=timezone.utc)
                        price_dates.append(date)
                    except ValueError:
                        pass
        recent_price = any(
            timedelta(0) <= current - date <= timedelta(days=price_freshness_days)
            for date in price_dates
        )

        missing = []
        if "official" not in roles:
            missing.append("exact-SKU official manufacturer source")
        if "independent_review" not in roles:
            missing.append("exact-SKU independent review")
        price_items = [
            item for item in items
            if item.get("configuration_scope") == "exact"
            and item.get("source_role") == "price" and item.get("field") == "price_inr"
        ]
        if not price_items:
            missing.append("exact-SKU price evidence")
        if not recent_price:
            missing.append(f"exact-SKU price retrieved within {price_freshness_days} days")
        if not configuration_match:
            missing.append("matching CPU, GPU, and at least one additional configuration field across official and review sources")
        if conflicts:
            missing.append("unresolved specification conflicts: " + ", ".join(sorted(conflicts)))

        laptop_name = next(
            (item.get("laptop_name") for item in items if item.get("laptop_name")),
            display_names[group_key],
        )
        laptops.append({
            "candidate_key": display_names[group_key],
            "model_number": sorted({
                str(item.get("model_number")) for item in items
                if item.get("model_number")
            }),
            "laptop_name": laptop_name,
            "source_roles": sorted(role for role in roles if role in SOURCE_ROLES),
            "source_scope_counts": {
                scope: sum(1 for item in items if item.get("configuration_scope") == scope)
                for scope in ("exact", "family", "unverified")
            },
            "missing_requirements": missing,
            "conflicting_fields": sorted(conflicts),
            "configuration_match": configuration_match,
            "matched_configuration_fields": matched_configuration_fields,
            "eligible": not missing,
            "observation_ids": [item.get("record_id") for item in items],
            "price_range_inr": (
                [
                    min(float(item["value"]) for item in price_items),
                    max(float(item["value"]) for item in price_items),
                ] if price_items else None
            ),
        })
        if missing:
            blockers.append(f"{display_names[group_key]}: " + "; ".join(missing))

    if len(laptops) < minimum_laptops:
        blockers.insert(
            0,
            f"Only {len(laptops)} distinct laptop configurations have evidence; "
            f"at least {minimum_laptops} are required.",
        )
    eligible_count = sum(1 for item in laptops if item["eligible"])
    passed = len(laptops) >= minimum_laptops and eligible_count >= minimum_laptops
    return {
        "passed": passed,
        "minimum_laptops": minimum_laptops,
        "laptop_count": len(laptops),
        "eligible_laptop_count": eligible_count,
        "laptops": laptops,
        "blockers": blockers,
        "policy": {
            "price_freshness_days": price_freshness_days,
            "price_freshness_uses_retrieval_time": True,
        },
    }
