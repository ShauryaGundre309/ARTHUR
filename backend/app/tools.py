
"""A.R.T.H.U.R. - Controlled tool registry.

Only explicitly registered tools can be executed through this module.
"""

import ast
import operator
import os
import time
from ipaddress import ip_address
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv

from app.approvals import (
    create_approval_request,
    consume_approved_request,
    get_approval_request,
)
from app.emergency_stop import execution_guard, ensure_execution_allowed
from app.security import (
    check_tool_permission,
    get_tool_policy,
    record_audit_event,
)

load_dotenv()

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

MAX_EXPRESSION_LENGTH = 200
MAX_ABSOLUTE_VALUE = 10**100
MAX_EXPONENT = 100

MAX_SEARCH_QUERY_LENGTH = 400
MAX_SEARCH_RESULTS = 8
MAX_RESULT_TEXT_LENGTH = 1800
MAX_EXTRACT_URLS = 10
MAX_EXTRACT_TEXT_LENGTH = 300000
MAX_EXTRACT_FALLBACK_CONTENT_LENGTH = 2500
TAVILY_URL = "https://api.tavily.com/search"
TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"


def _evaluate_node(node: ast.AST) -> int | float:
    """Evaluate a strictly limited arithmetic expression."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float)
        ):
            raise ValueError("Only numeric values are allowed.")
        result = node.value

    elif isinstance(node, ast.BinOp):
        operation = _BINARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("This arithmetic operator is not allowed.")

        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)

        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError("Exponent is too large.")
            if abs(left) > 10**6 and right > 1:
                raise ValueError("Power operation is too large.")

        result = operation(left, right)

    elif isinstance(node, ast.UnaryOp):
        operation = _UNARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("This unary operator is not allowed.")
        result = operation(_evaluate_node(node.operand))

    else:
        raise ValueError("Expression contains unsupported syntax.")

    if not isinstance(result, (int, float)) or isinstance(result, bool):
        raise ValueError("Invalid numeric result.")

    if abs(result) > MAX_ABSOLUTE_VALUE:
        raise ValueError("Result is too large.")

    return result


def calculate(expression: str) -> dict[str, Any]:
    """Safely calculate a basic arithmetic expression."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Provide a non-empty arithmetic expression.")

    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError("Expression is too long.")

    try:
        syntax_tree = ast.parse(expression, mode="eval")
        result = _evaluate_node(syntax_tree.body)
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"Could not calculate expression: {exc}") from exc

    return {"expression": expression, "result": result}


def web_search(query: str) -> dict[str, Any]:
    """Search the web through Tavily and return bounded source information."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Provide a non-empty web search query.")

    query = query.strip()

    if len(query) > MAX_SEARCH_QUERY_LENGTH:
        raise ValueError(
            f"Search query is too long (maximum {MAX_SEARCH_QUERY_LENGTH} characters)."
        )

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Tavily is not configured. Set TAVILY_API_KEY in backend/.env "
            "and restart the backend."
        )

    try:
        response = httpx.post(
            TAVILY_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "query": query,
                "search_depth": "advanced",
                "max_results": MAX_SEARCH_RESULTS,
                "include_answer": False,
                "include_raw_content": False,
            },
            timeout=15.0,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise RuntimeError("Tavily returned an unexpected search response.")

    except httpx.TimeoutException as exc:
        raise RuntimeError("Web search timed out. Please try again.") from exc

    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            message = "Tavily rejected the API key. Check TAVILY_API_KEY."
        elif status == 429:
            message = "Tavily rate limit or usage limit reached."
        else:
            message = f"Tavily returned HTTP {status}."
        raise RuntimeError(message) from exc

    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError(
            "Web search failed due to a network or response error."
        ) from exc

    raw_results = data.get("results", [])
    if not isinstance(raw_results, list):
        raise RuntimeError("Tavily returned an unexpected results format.")

    results = []

    for item in raw_results[:MAX_SEARCH_RESULTS]:
        if not isinstance(item, dict):
            continue

        title = item.get("title")
        url = item.get("url")
        content = item.get("content")

        if not isinstance(url, str) or not url.startswith(
            ("https://", "http://")
        ):
            continue

        results.append({
            "title": str(title or "Untitled result")[:300],
            "url": url[:2000],
            "snippet": str(content or "")[:MAX_RESULT_TEXT_LENGTH],
        })

    return {
        "query": query,
        "result_count": len(results),
        "results": results,
        "note": (
            "These are search results, not independently verified facts. "
            "Use the supplied URLs as sources; do not invent citations."
        ),
    }



# Conservative source-type allowlists. Unknown domains are never promoted to
# official or independent merely because their page uses those words.
_OFFICIAL_SOURCE_DOMAINS = (
    "asus.com", "lenovo.com", "hp.com", "dell.com", "acer.com",
    "msi.com", "apple.com", "gigabyte.com", "razer.com",
    "frameworkcomputer.com", "samsung.com", "intel.com", "nvidia.com",
    "amd.com", "microsoft.com", "pytorch.org",
)
_INDEPENDENT_REVIEW_DOMAINS = (
    "notebookcheck.net", "notebookcheck.com", "gadgets360.com", "tomshardware.com",
    "pcmag.com", "rtings.com", "techradar.com", "laptopmag.com",
    "pcworld.com", "theverge.com", "wired.com", "engadget.com",
    "arstechnica.com", "digitaltrends.com", "windowscentral.com",
    "ultrabookreview.com", "laptopmedia.com", "techspot.com",
    "anandtech.com", "gamersnexus.net",
)
_RETAILER_DOMAINS = (
    "amazon.com", "amazon.in", "flipkart.com", "newegg.com",
    "bestbuy.com", "walmart.com", "ebay.com", "innova-retail.com",
    "gadgetveda.com", "thesmartshopper.in",
)


def _host_matches_domain(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == domain or host.endswith("." + domain) for domain in domains)


def classify_research_source(url: str) -> str:
    """Classify only known domains; unknown sources remain unclassified."""
    if not isinstance(url, str):
        return "unclassified"
    try:
        host = (urlsplit(url).hostname or "").casefold().rstrip(".")
    except ValueError:
        return "unclassified"
    if not host:
        return "unclassified"
    if _host_matches_domain(host, _OFFICIAL_SOURCE_DOMAINS):
        return "official"
    if _host_matches_domain(host, _INDEPENDENT_REVIEW_DOMAINS):
        return "independent_review"
    if _host_matches_domain(host, _RETAILER_DOMAINS):
        return "retailer"
    return "unclassified"


def _canonical_extraction_url(value: str) -> str | None:
    """Normalize URL spelling for exact source matching without widening the host."""
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.casefold()
        host = (parsed.hostname or "").casefold().rstrip(".")
        port = parsed.port
    except ValueError:
        return None
    if scheme not in {"http", "https"} or not host:
        return None
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    default_port = 443 if scheme == "https" else 80
    netloc = f"{host}:{port}" if port and port != default_port else host
    path = parsed.path.rstrip("/") or "/"
    return f"{scheme}://{netloc}{path}" + (f"?{parsed.query}" if parsed.query else "")


def _tavily_raw_content_fallback(url: str, api_key: str) -> tuple[str | None, str | None]:
    """Retry one weak page through Tavily Search's raw-content response.

    A fallback is accepted only when Tavily returns the exact requested URL.
    Search snippets or content from a different page are never substituted.
    """
    try:
        response = httpx.post(
            TAVILY_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "query": f'"{url}"',
                "search_depth": "advanced",
                "max_results": 3,
                "include_answer": False,
                "include_raw_content": "markdown",
                "include_images": False,
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("results", []), list):
            return None, "unexpected_search_response"
        target = _canonical_extraction_url(url)
        for item in data.get("results", [])[:3]:
            if not isinstance(item, dict):
                continue
            result_url = item.get("url")
            if (
                not isinstance(result_url, str)
                or _canonical_extraction_url(result_url) != target
            ):
                continue
            raw_content = item.get("raw_content")
            if isinstance(raw_content, str) and raw_content.strip():
                return raw_content, None
            return None, "exact_url_had_no_raw_content"
        return None, "exact_url_not_returned"
    except httpx.TimeoutException:
        return None, "search_fallback_timeout"
    except httpx.HTTPStatusError as exc:
        return None, f"search_fallback_http_{exc.response.status_code}"
    except (httpx.HTTPError, ValueError):
        return None, "search_fallback_network_or_json_error"
    except Exception as exc:
        return None, f"search_fallback_{type(exc).__name__}"


def web_extract(
    urls: list[str], *, include_provider_response: bool = False
) -> dict[str, Any]:
    """Extract public pages; optional provider diagnostics are reserved for snapshots."""

    if not isinstance(urls, list) or not 1 <= len(urls) <= MAX_EXTRACT_URLS:
        raise ValueError(f"Provide between 1 and {MAX_EXTRACT_URLS} source URLs.")

    normalized: list[str] = []
    for value in urls:
        if not isinstance(value, str) or len(value) > 2000:
            raise ValueError("Each source URL must be a valid HTTP(S) URL.")
        candidate = value.strip()
        parsed = urlsplit(candidate)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Only public HTTP(S) source URLs can be extracted.")
        host = parsed.hostname.casefold()
        if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
            raise ValueError("Local network URLs cannot be extracted.")
        try:
            address = ip_address(host)
        except ValueError:
            address = None
        if address is not None and (
            address.is_private or address.is_loopback or address.is_link_local
            or address.is_reserved or address.is_unspecified
        ):
            raise ValueError("Private or reserved network URLs cannot be extracted.")
        if candidate not in normalized:
            normalized.append(candidate)

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Tavily is not configured. Set TAVILY_API_KEY in backend/.env "
            "and restart the backend."
        )

    try:
        response = httpx.post(
            TAVILY_EXTRACT_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "urls": normalized,
                "extract_depth": "advanced",
                "format": "markdown",
                "include_images": False,
            },
            timeout=30.0,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise RuntimeError("Tavily returned an unexpected extraction response.")
    except httpx.TimeoutException as exc:
        raise RuntimeError("Source extraction timed out. Please try again.") from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            message = "Tavily rejected the API key. Check TAVILY_API_KEY."
        elif status == 429:
            message = "Tavily rate limit or usage limit reached."
        else:
            message = f"Tavily extraction returned HTTP {status}."
        raise RuntimeError(message) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError(
            "Source extraction failed due to a network or response error."
        ) from exc

    raw_results = data.get("results", [])
    if not isinstance(raw_results, list):
        raise RuntimeError("Tavily returned an unexpected extraction format.")

    requested_by_key = {
        _canonical_extraction_url(url): url for url in normalized
    }
    extracted_by_key: dict[str, dict[str, Any]] = {}
    for item in raw_results[:MAX_EXTRACT_URLS]:
        if not isinstance(item, dict):
            continue
        result_url = item.get("url")
        if not isinstance(result_url, str):
            continue
        key = _canonical_extraction_url(result_url)
        # Never allow provider-returned, unrequested URLs to enter the evidence set.
        if key not in requested_by_key:
            continue
        content = item.get("raw_content") or item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        trusted_url = requested_by_key[key]
        extracted_by_key[key] = {
            "url": trusted_url,
            "content": content,
            "retrieval_method": "extract",
            "fallback_attempted": False,
            "fallback_status": "not_needed",
            "provider_response": {
                field: value for field, value in item.items()
                if field not in {"raw_content", "content"}
            },
        }

    failed_by_key: dict[str, dict[str, Any]] = {}
    raw_failed_results = data.get("failed_results", [])
    if isinstance(raw_failed_results, list):
        for item in raw_failed_results[:MAX_EXTRACT_URLS]:
            if not isinstance(item, dict):
                continue
            failed_url = item.get("url")
            key = (
                _canonical_extraction_url(failed_url)
                if isinstance(failed_url, str) else None
            )
            if key not in requested_by_key:
                continue
            failure: dict[str, Any] = {"url": requested_by_key[key]}
            for field in ("error", "error_code"):
                value = item.get(field)
                if isinstance(value, (str, int, float)):
                    failure[field] = str(value)[:500]
            failed_by_key[key] = failure

    fallback_diagnostics = []
    for key, requested_url in requested_by_key.items():
        current = extracted_by_key.get(key)
        current_content = current.get("content", "") if current else ""
        should_fallback = (
            current is None
            or len(current_content) < MAX_EXTRACT_FALLBACK_CONTENT_LENGTH
        )
        if not should_fallback:
            failed_by_key.pop(key, None)
            continue

        fallback_content, fallback_error = _tavily_raw_content_fallback(
            requested_url, api_key
        )
        fallback_status = "recovered" if fallback_content else (
            fallback_error or "no_fallback_content"
        )
        fallback_diagnostics.append({
            "url": requested_url,
            "status": fallback_status,
            "initial_content_chars": len(current_content),
            "fallback_content_chars": len(fallback_content or ""),
        })

        if fallback_content and len(fallback_content) > len(current_content):
            extracted_by_key[key] = {
                "url": requested_url,
                "content": fallback_content,
                "retrieval_method": "search_raw_content_fallback",
                "fallback_attempted": True,
                "fallback_status": "recovered",
                "provider_response": {
                    "provider": "tavily_search_fallback",
                    "initial_extract": current.get("provider_response", {}) if current else {},
                    "fallback_status": "recovered",
                },
            }
            failed_by_key.pop(key, None)
        elif current is not None:
            current["fallback_attempted"] = True
            current["fallback_status"] = (
                "no_better_content" if fallback_content else fallback_status
            )
            failed_by_key.pop(key, None)
        else:
            failure = failed_by_key.get(key, {"url": requested_url})
            failure["fallback_status"] = fallback_status
            if "error" not in failure:
                failure["error"] = (
                    "Tavily extraction returned no content and exact-URL raw-content "
                    "fallback did not recover the page."
                )
            failed_by_key[key] = failure

    results = []
    for requested_url in normalized:
        key = _canonical_extraction_url(requested_url)
        item = extracted_by_key.get(key)
        if not item:
            continue
        full_content = item["content"]
        results.append({
            "url": requested_url,
            "source_type": classify_research_source(requested_url),
            "content": full_content[:MAX_EXTRACT_TEXT_LENGTH],
            "content_chars": len(full_content),
            "truncated": len(full_content) > MAX_EXTRACT_TEXT_LENGTH,
            "retrieval_method": item["retrieval_method"],
            "fallback_attempted": item["fallback_attempted"],
            "fallback_status": item["fallback_status"],
            **({
                "provider_response": {
                    "provider": "tavily",
                    "retrieval_method": item["retrieval_method"],
                    "requested_url": requested_url,
                    "result_metadata": item.get("provider_response", {}),
                    "content_chars": len(full_content),
                    "fallback_attempted": item["fallback_attempted"],
                    "fallback_status": item["fallback_status"],
                }
            } if include_provider_response else {}),
        })

    failed_results = [
        failed_by_key[key] for key in requested_by_key if key in failed_by_key
    ]
    return {
        "requested_count": len(normalized),
        "requested_urls": normalized,
        "extracted_count": len(results),
        "results": results,
        "failed_count": len(failed_results),
        "failed_results": failed_results,
        "fallback_diagnostics": fallback_diagnostics,
        "note": (
            "Extracted page text is source material, not proof that every claim is true. "
            "The extractor retries failed or short pages using exact-URL raw search content; "
            "it never substitutes another URL. Cross-check important specifications, "
            "prices, dates, and availability against independent or official sources."
        ),
    }

def laptop_source_search(model: str, brand: str) -> dict[str, Any]:
    """Search separately for official specs, independent reviews, and Indian prices."""
    if not isinstance(model, str) or not model.strip() or len(model) > 180:
        raise ValueError("Provide a specific laptop model name.")
    if not isinstance(brand, str) or not brand.strip():
        raise ValueError("Provide the laptop manufacturer.")
    brand_domains = {
        "asus": ["asus.com"],
        "lenovo": ["lenovo.com"],
        "hp": ["hp.com"],
        "dell": ["dell.com"],
        "acer": ["acer.com"],
        "msi": ["msi.com"],
        "apple": ["apple.com"],
        "gigabyte": ["gigabyte.com"],
        "samsung": ["samsung.com"],
    }
    brand_key = brand.strip().casefold()
    official_domains = brand_domains.get(brand_key)
    if not official_domains:
        raise ValueError("Manufacturer is not in the supported official-domain allowlist.")
    role_queries = {
        "official": f'"{model.strip()}" specifications',
        "independent_review": f'"{model.strip()}" laptop review',
        "price": f'"{model.strip()}" price India',
    }
    role_domains = {
        "official": official_domains,
        "independent_review": [
            "notebookcheck.net", "notebookcheck.com", "rtings.com",
            "tomshardware.com", "techradar.com", "laptopmag.com",
            "gadgets360.com", "pcmag.com", "pcworld.com",
        ],
        "price": ["amazon.in", "flipkart.com"],
    }
    output = []
    for role, query in role_queries.items():
        domain_filter = " OR ".join(f"site:{domain}" for domain in role_domains[role])
        result = web_search(f"{query} ({domain_filter})")
        accepted = []
        for item in result["results"]:
            host_type = classify_research_source(item["url"])
            allowed = (
                host_type == "official" and role == "official"
                or host_type == "independent_review" and role == "independent_review"
                or host_type == "retailer" and role == "price"
            )
            if allowed:
                accepted.append({**item, "source_role": role})
        output.append({
            "source_role": role,
            "query": query,
            "candidate_count": len(accepted),
            "results": accepted,
        })
    return {
        "model": model.strip(),
        "brand": brand_key,
        "research_by_role": output,
        "note": "Candidates are role-filtered by domain; page content and exact configuration still require extraction and validation.",
    }


def laptop_source_search_batch(candidates: list[dict[str, str]]) -> dict[str, Any]:
    """Run role-separated searches for exactly three discovered laptop candidates."""
    if not isinstance(candidates, list) or len(candidates) != 3:
        raise ValueError("Provide exactly three shortlisted laptop candidates.")
    cleaned = []
    seen = set()
    for index, candidate in enumerate(candidates, start=1):
        if not isinstance(candidate, dict) or set(candidate) != {"model", "brand"}:
            raise ValueError("Each candidate must contain exactly model and brand.")
        model = candidate.get("model")
        brand = candidate.get("brand")
        if not isinstance(model, str) or not model.strip() or len(model) > 180:
            raise ValueError(f"Candidate {index} has an invalid model name.")
        if not isinstance(brand, str) or not brand.strip():
            raise ValueError(f"Candidate {index} has an invalid manufacturer.")
        key = "".join(ch for ch in model.casefold() if ch.isalnum())
        if key in seen:
            raise ValueError("Candidate models must be unique.")
        seen.add(key)
        cleaned.append({"model": model.strip(), "brand": brand.strip().casefold()})

    results = []
    errors = []
    for index, candidate in enumerate(cleaned, start=1):
        try:
            result = laptop_source_search(candidate["model"], candidate["brand"])
            role_results = []
            for bucket in result["research_by_role"]:
                # Keep at most two candidate URLs per role; the extraction step
                # selects one URL per role and candidate, fitting web_extract's
                # bounded ten-URL request.
                role_results.append({
                    **bucket,
                    "results": bucket.get("results", [])[:2],
                })
            results.append({
                "candidate_id": f"CAND-{index:02d}",
                "model": candidate["model"],
                "brand": candidate["brand"],
                "research_by_role": role_results,
            })
        except Exception as exc:
            errors.append({
                "candidate_id": f"CAND-{index:02d}",
                "model": candidate["model"],
                "error_type": type(exc).__name__,
                "message": str(exc)[:300],
            })
    return {
        "candidate_count": len(cleaned),
        "completed_candidate_searches": len(results),
        "candidates": results,
        "errors": errors,
        "note": (
            "Each candidate has separate official-specification, independent-review, "
            "and retailer-price buckets. Search results are leads, not verified facts. "
            "Extract one source from each role bucket for every candidate."
        ),
    }


# Only explicitly registered tools are available.
ToolFunction = Callable[..., dict[str, Any]]

TOOLS: dict[str, ToolFunction] = {
    "calculator": calculate,
    "web_search": web_search,
    "web_extract": web_extract,
    "laptop_source_search": laptop_source_search,
    "laptop_source_search_batch": laptop_source_search_batch,
}


def list_tools() -> list[dict[str, str]]:
    """Return descriptions of the currently available tools."""
    return [
        {
            "name": "calculator",
            "description": (
                "Calculate arithmetic expressions using numbers, "
                "+, -, *, /, //, %, **, and parentheses."
            ),
        },
        {
            "name": "web_search",
            "description": (
                "Search the current web using advanced search. Requires one argument: "
                "query. Returns up to eight result titles, URLs, and snippets. Search "
                "results are leads, not independently verified facts."
            ),
        },
        {
            "name": "web_extract",
            "description": (
                "Extract readable page text from 1 to 10 public HTTP(S) source URLs. "
                "Requires exactly one argument: urls (a list of URLs). Returns bounded "
                "page content and extraction failures. Use after web_search to inspect "
                "primary sources and verify claims."
            ),
        },
        {
            "name": "laptop_source_search",
            "description": (
                "Search one laptop model separately for official manufacturer specifications, "
                "independent reviews, and Indian retailer prices. Requires model and brand. "
                "Brand must be in the supported manufacturer allowlist."
            ),
        },
        {
            "name": "laptop_source_search_batch",
            "description": (
                "Search exactly three shortlisted laptop models, with separate official, "
                "independent-review, and Indian-price buckets for each. Requires candidates: "
                "a list of exactly three objects, each with model and brand."
            ),
        },
    ]


def _validate_tool_arguments(name: str, arguments: dict[str, Any]) -> None:
    """Validate the exact public argument schema for a registered tool."""
    if name == "calculator" and set(arguments) != {"expression"}:
        raise ValueError(
            "Calculator requires exactly one argument: expression."
        )
    if name == "web_search" and set(arguments) != {"query"}:
        raise ValueError(
            "Web search requires exactly one argument: query."
        )
    if name == "web_extract" and set(arguments) != {"urls"}:
        raise ValueError(
            "Web extraction requires exactly one argument: urls."
        )
    if name == "laptop_source_search" and set(arguments) != {"model", "brand"}:
        raise ValueError("Laptop source search requires exactly model and brand.")
    if name == "laptop_source_search_batch" and set(arguments) != {"candidates"}:
        raise ValueError("Laptop source search batch requires exactly candidates.")


def _run_registered_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    approved: bool = False,
    mission_id: str | None = None,
    step_id: int | None = None,
) -> dict[str, Any]:
    """Run a registered tool and persist its execution attempt."""
    policy = get_tool_policy(name)
    permission = policy["permission"]

    if permission == "deny":
        raise PermissionError(f"Tool '{name}' is blocked by policy.")
    if permission == "approval_required" and not approved:
        raise PermissionError(f"Tool '{name}' requires explicit approval.")
    if permission not in {"allow", "approval_required"}:
        raise PermissionError(f"Tool '{name}' has an invalid permission policy.")

    with execution_guard():
        from app.execution_journal import start_execution_attempt, finish_execution_attempt

        attempt = start_execution_attempt(
            tool_name=name,
            arguments=arguments,
            mission_id=mission_id,
            step_id=step_id,
        )
        try:
            result = TOOLS[name](**arguments)
        except TypeError as exc:
            finish_execution_attempt(
                attempt["id"], "failed", error_type=type(exc).__name__
            )
            raise ValueError("Invalid tool arguments.") from exc
        except Exception as exc:
            finish_execution_attempt(
                attempt["id"], "failed", error_type=type(exc).__name__
            )
            raise
        finish_execution_attempt(attempt["id"], "succeeded")
        return result


def _execute_approved_tool_under_guard(
    request_id: str,
    *,
    mission_id: str | None = None,
    step_id: int | None = None,
) -> dict[str, Any]:
    """Consume and execute the exact immutable call stored in an approved request."""
    # Do not consume an approval while the global stop is active.
    ensure_execution_allowed()
    # Check current policy before consuming the one-time approval. A policy
    # downgrade must block execution without destroying the user's approval.
    pending_request = get_approval_request(request_id)
    if pending_request is None:
        raise LookupError("Approval request not found.")
    current_policy = get_tool_policy(pending_request["tool_name"])
    if current_policy["permission"] == "deny":
        raise PermissionError(
            f"Tool '{pending_request['tool_name']}' is blocked by current policy."
        )
    if current_policy["permission"] not in {"allow", "approval_required"}:
        raise PermissionError("Tool has an invalid current permission policy.")

    request = consume_approved_request(request_id)
    name = request["tool_name"]
    arguments = request["arguments"]

    if name not in TOOLS:
        raise ValueError("The approved tool is no longer registered.")
    if not isinstance(arguments, dict):
        raise ValueError("Stored approval arguments are invalid.")

    _validate_tool_arguments(name, arguments)

    started = time.monotonic()
    try:
        result = _run_registered_tool(
            name, arguments, approved=True,
            mission_id=mission_id, step_id=step_id,
        )
        record_audit_event(
            tool_name=name,
            outcome="success",
            duration_ms=round((time.monotonic() - started) * 1000, 2),
            argument_keys=sorted(arguments),
        )
        return {
            "status": "executed",
            "tool_used": name,
            "tool_result": result,
        }
    except Exception as exc:
        try:
            record_audit_event(
                tool_name=name,
                outcome="error",
                duration_ms=round((time.monotonic() - started) * 1000, 2),
                argument_keys=sorted(arguments),
                error_type=type(exc).__name__,
            )
        except Exception:
            pass
        raise

def execute_approved_tool(
    request_id: str,
    *,
    mission_id: str | None = None,
    step_id: int | None = None,
) -> dict[str, Any]:
    """Serialize approval consumption and execution against emergency stop."""
    with execution_guard():
        return _execute_approved_tool_under_guard(
            request_id, mission_id=mission_id, step_id=step_id
        )



def execute_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    execution_mode: str = "direct",
    mission_id: str | None = None,
    step_id: int | None = None,
) -> dict[str, Any]:
    """Execute an allowed tool or create a persistent approval request.

    Approval-required tools are never executed during request creation.
    """
    started = time.monotonic()
    argument_keys: list[str] = []

    try:
        ensure_execution_allowed()
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object.")
        argument_keys = sorted(
            key for key in arguments if isinstance(key, str)
        )
        if name not in TOOLS:
            raise ValueError(f"Unknown or unavailable tool: {name}")

        _validate_tool_arguments(name, arguments)
        policy = get_tool_policy(name)
        permission = policy["permission"]

        if permission == "deny":
            check_tool_permission(name)
        if permission == "approval_required":
            request = create_approval_request(
                name, arguments, execution_mode=execution_mode
            )
            return {
                "status": "approval_pending",
                "approval_request": request,
                "message": (
                    f"Tool '{name}' is waiting for your explicit approval. "
                    "It has not been executed."
                ),
            }
        if permission != "allow":
            check_tool_permission(name)

        result = _run_registered_tool(
            name, arguments, mission_id=mission_id, step_id=step_id
        )
        try:
            record_audit_event(
                tool_name=name,
                outcome="success",
                duration_ms=round((time.monotonic() - started) * 1000, 2),
                argument_keys=argument_keys,
            )
        except Exception:
            pass
        return result

    except Exception as exc:
        try:
            record_audit_event(
                tool_name=name if isinstance(name, str) else "<invalid>",
                outcome=("blocked" if isinstance(exc, PermissionError) else "error"),
                duration_ms=round((time.monotonic() - started) * 1000, 2),
                argument_keys=argument_keys,
                error_type=type(exc).__name__,
            )
        except Exception:
            pass
        raise
