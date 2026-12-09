"""Resolve exact-SKU facts, review corroboration, conflicts and variant-only evidence."""
from __future__ import annotations
import re
from collections import defaultdict
from typing import Any


def _key(field: str, value: Any) -> str:
    text = str(value or "").casefold()
    compact = re.sub(r"[^a-z0-9]", "", text)
    if field in {"cpu", "gpu"}:
        match = re.search(
            r"i[3579]\d{4,5}[a-z]{0,3}|ryzen[3579]\d{4}[a-z]{0,3}|"
            r"ultra[3579]\d{3}[a-z]{0,2}|rtx\d{4}(?:ti)?|gtx\d{4}(?:ti)?|rx\d{3,4}[a-z]{0,2}",
            compact,
        )
        return match.group(0) if match else compact
    if field in {"ram_gb", "vram_gb", "battery_wh", "price_inr"}:
        match = re.search(r"\d+(?:\.\d+)?", text.replace(",", ""))
        return match.group(0) if match else ""
    if field == "storage":
        match = re.search(r"(\d+(?:\.\d+)?)\s*(tb|gb)", text)
        if not match:
            return ""
        amount = float(match.group(1))
        return str(amount * 1024 if match.group(2) == "tb" else amount)
    return compact


def _matches(field: str, a: Any, b: Any) -> bool:
    left, right = _key(field, a), _key(field, b)
    return bool(left and right and left == right)


def resolve_evidence(observations: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = [dict(item) for item in observations]
    official: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for item in records:
        if item.get("source_role") == "official" and item.get("evidence_scope") == "exact_sku":
            official[(str(item.get("candidate_key")), str(item.get("field")))].append(item.get("value"))
    review_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in records:
        if item.get("source_role") == "independent_review":
            review_groups[(str(item.get("candidate_key")), str(item.get("source_url")),
                           str(item.get("identity_context") or ""))].append(item)

    promoted = 0
    for (candidate, _url, context), group in review_groups.items():
        if not re.search(
            r"(?i)\b(as tested|tested configuration|test unit|unit tested|our test sample|review sample|configuration tested)\b",
            context,
        ):
            continue
        values = {item.get("field"): item.get("value") for item in group
                  if item.get("field") in {"cpu", "gpu"}}
        cpu = official.get((candidate, "cpu"), [])
        gpu = official.get((candidate, "gpu"), [])
        if not {"cpu", "gpu"}.issubset(values) or not cpu or not gpu:
            continue
        if not (any(_matches("cpu", values["cpu"], v) for v in cpu)
                and any(_matches("gpu", values["gpu"], v) for v in gpu)):
            continue
        # CPU/GPU agreement is necessary but not sufficient: every additional
        # field already established by official exact-SKU evidence must agree.
        compatible = True
        for item in group:
            official_values = official.get((candidate, str(item.get("field"))), [])
            if official_values and not any(
                _matches(str(item.get("field")), item.get("value"), official_value)
                for official_value in official_values
            ):
                compatible = False
                break
        if not compatible:
            continue
        for item in group:
            item["evidence_scope"] = "same_config"
            item["configuration_scope"] = "exact"
            item["configuration_scope_reason"] = "as_tested_cpu_gpu_match_official_exact_sku"
            promoted += 1

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in records:
        grouped[(str(item.get("candidate_key")), str(item.get("field")))].append(item)
    resolutions = []
    statuses = ("verified", "corroborated", "conflict", "same_config_only", "variant_only", "unknown")
    for (candidate, field), items in grouped.items():
        exact = [i for i in items if i.get("evidence_scope") == "exact_sku"]
        tested = [i for i in items if i.get("evidence_scope") == "same_config"]
        variants = [i for i in items if i.get("evidence_scope") in {"family", "other_variant"}]
        exact_values = {_key(field, i.get("value")) for i in exact} - {""}
        if len(exact_values) > 1:
            status = "conflict"
        elif exact:
            status = "corroborated" if any(
                _matches(field, e.get("value"), r.get("value")) for e in exact for r in tested
            ) else "verified"
        elif tested:
            status = "same_config_only"
        elif variants:
            status = "variant_only"
        else:
            status = "unknown"
        resolutions.append({
            "candidate_key": candidate, "field": field, "status": status,
            "exact_values": [i.get("value") for i in exact],
            "same_config_values": [i.get("value") for i in tested],
            "variant_values": [i.get("value") for i in variants],
            "source_urls": list(dict.fromkeys(str(i.get("source_url")) for i in items)),
        })
    return records, {
        "promoted_same_config_observations": promoted,
        "field_resolutions": resolutions,
        "status_counts": {s: sum(i["status"] == s for i in resolutions) for s in statuses},
    }
