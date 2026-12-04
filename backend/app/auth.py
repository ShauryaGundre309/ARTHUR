"""Local API-key authentication for private A.R.T.H.U.R. endpoints."""

from __future__ import annotations

import hmac
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

# Load the backend's local .env file without overriding variables already
# supplied by the process environment.
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# These endpoints expose no private user data or controls.
PUBLIC_PATHS = {"/", "/health", "/docs", "/openapi.json", "/redoc"}


async def require_api_key(
    request: Request,
    api_key: str | None = Security(API_KEY_HEADER),
) -> bool:
    """Fail closed unless a configured local API key matches."""
    if request.url.path in PUBLIC_PATHS:
        return True

    expected_key = os.getenv("ARTHUR_API_KEY", "").strip()

    if len(expected_key) < 32:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured. Set ARTHUR_API_KEY in backend/.env.",
        )

    if not api_key or not hmac.compare_digest(api_key, expected_key):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key.",
        )

    return True
