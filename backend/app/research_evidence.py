"""Deterministic evidence records and quality gates for laptop research.

LLMs may propose observations, but this module validates their shape, provenance,
configuration identity, conflicts, and freshness using ordinary Python.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlsplit

SPEC_FIELDS = {
    "cpu", "gpu", "vram_gb", "ram_gb", "storage", "display", "battery_wh"
}
ALLOWED_FIELDS = SPEC_FIELDS | {"price_inr"}
SOURCE_ROLES = {"official", "independent_review", "price"}
MAX_RECORDS = 30


def _valid_url(value: Any) -> bool:
    if not isinstance(value, str) or len(value) > 2000:
        return False
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.hostname)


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
        if not isinstance(value, (str, int, float)) or isinstance(value, bool):
            raise ValueError(f"Observation {index + 1} has an invalid value.")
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
        normalized_model = " ".join(model.strip().casefold().split())
        normalized_source_text = " ".join(source_text.casefold().split())
        if normalized_model not in normalized_source_text:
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
        normalized.append({
            "record_id": f"OBS-{index + 1:04d}",
            "laptop_name": laptop.strip(),
            "model_number": model.strip().casefold(),
            "field": field,
            "value": value,
            "source_url": url,
            "source_id": provenance.get("source_id", url),
            "source_role": role,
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
    for item in observations:
        if not isinstance(item, dict):
            continue
        model = item.get("model_number")
        if isinstance(model, str) and model.strip():
            groups.setdefault(model.casefold(), []).append(item)

    laptops = []
    blockers = []
    for model, items in groups.items():
        roles = {item.get("source_role") for item in items}
        urls_by_role = {
            role: {item.get("source_url") for item in items if item.get("source_role") == role}
            for role in SOURCE_ROLES
        }
        official_models = {
            item.get("model_number") for item in items if item.get("source_role") == "official"
        }
        review_models = {
            item.get("model_number") for item in items if item.get("source_role") == "independent_review"
        }
        official_fields = {
            item.get("field") for item in items
            if item.get("source_role") == "official" and item.get("field") in SPEC_FIELDS
        }
        review_fields = {
            item.get("field") for item in items
            if item.get("source_role") == "independent_review" and item.get("field") in SPEC_FIELDS
        }
        matched_configuration_fields = sorted(official_fields & review_fields)
        # Same identifier must be explicitly present in both source texts, and
        # the sources must overlap on CPU, GPU, plus at least one other key spec.
        # A model-family name alone is not enough to claim a matching config.
        configuration_match = bool(
            official_models
            and review_models
            and official_models == review_models
            and {"cpu", "gpu"}.issubset(matched_configuration_fields)
            and len(matched_configuration_fields) >= 3
        )
        conflicts = []
        for field in ALLOWED_FIELDS:
            values = {
                str(item.get("value")).strip().casefold()
                for item in items if item.get("field") == field
            }
            if len(values) > 1:
                conflicts.append(field)
        # Freshness uses when ARTHUR retrieved the price page, not an assumed
        # publication date. source_date remains separately recorded when available.
        price_dates = []
        for item in items:
            if item.get("field") == "price_inr" and item.get("source_role") == "price":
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
            missing.append("official manufacturer source")
        if "independent_review" not in roles:
            missing.append("independent review")
        if "price" not in roles or not any(
            item.get("field") == "price_inr" for item in items
        ):
            missing.append("price evidence")
        if not recent_price:
            missing.append(f"price dated within {price_freshness_days} days")
        if not configuration_match:
            missing.append("exact configuration match between official and review sources")
        if conflicts:
            missing.append("unresolved conflicts: " + ", ".join(sorted(conflicts)))
        laptops.append({
            "model_number": model,
            "laptop_name": next((item.get("laptop_name") for item in items if item.get("laptop_name")), model),
            "source_roles": sorted(role for role in roles if role in SOURCE_ROLES),
            "missing_requirements": missing,
            "conflicting_fields": sorted(conflicts),
            "configuration_match": configuration_match,
            "matched_configuration_fields": matched_configuration_fields,
            "eligible": not missing,
            "observation_ids": [item.get("record_id") for item in items],
        })
        if missing:
            blockers.append(f"{model}: " + "; ".join(missing))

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
