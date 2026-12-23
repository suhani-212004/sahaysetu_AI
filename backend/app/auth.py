"""Fail-closed admin authentication using stdlib HMAC-SHA256 bearer tokens.

Configuration via environment variables:
  ADMIN_USERNAME  (default: "admin")
  ADMIN_PASSWORD  (required — login fails closed with 503 if unset)
  AUTH_SECRET     (optional in dev/test, generated per-process if unset;
                   set a strong random value in production)
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
import time
from datetime import datetime, timezone

from fastapi import HTTPException, Request

from app.config import settings

# Ephemeral secret fallback for single-process local dev/test when AUTH_SECRET is unset.
_EPHEMERAL_SECRET = secrets.token_urlsafe(48)
_MAX_TOKEN_LENGTH = 1024
_MAX_IAT_FUTURE_SKEW_SECONDS = 60
_B64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _signing_key() -> bytes:
    secret = settings.AUTH_SECRET or ""
    if not secret:
        if settings.APP_ENV == "production":
            raise HTTPException(503, "AUTH_SECRET must be configured in production")
        secret = _EPHEMERAL_SECRET
    return secret.encode("utf-8")


def _safe_equal(left: str, right: str) -> bool:
    """Constant-time equality check via SHA-256 digests so input lengths are not leaked."""
    return hmac.compare_digest(
        hashlib.sha256(left.encode("utf-8")).digest(),
        hashlib.sha256(right.encode("utf-8")).digest(),
    )


def _password_fingerprint() -> str:
    """Keyed digest of ADMIN_PASSWORD; rotating the password invalidates old tokens."""
    return hmac.new(
        _signing_key(),
        settings.ADMIN_PASSWORD.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(encoded: str) -> bytes:
    pad = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + pad)


def authenticate_admin(username: str, password: str) -> tuple[str, int]:
    """Verify credentials using constant-time comparison and issue a bearer token."""
    if not settings.ADMIN_PASSWORD:
        raise HTTPException(
            503,
            "Admin login is not configured. Set ADMIN_PASSWORD in backend/.env.",
        )
    user_ok = _safe_equal(username, settings.ADMIN_USERNAME)
    pass_ok = _safe_equal(password, settings.ADMIN_PASSWORD)
    if not (user_ok and pass_ok):
        raise HTTPException(401, "Invalid username or password")

    now = int(time.time())
    exp = now + settings.AUTH_TOKEN_TTL_SECONDS
    payload = {
        "sub": settings.ADMIN_USERNAME,
        "role": "admin",
        "iat": now,
        "exp": exp,
        "ver": _password_fingerprint(),
    }
    payload_b64 = _b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(_signing_key(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    token = f"{payload_b64}.{_b64encode(sig)}"
    return token, exp


def verify_access_token(token: str) -> dict:
    if not token or len(token) > _MAX_TOKEN_LENGTH:
        raise HTTPException(401, "Malformed authentication token")
    try:
        payload_b64, sig_b64 = token.split(".", 1)
    except ValueError as exc:
        raise HTTPException(401, "Malformed authentication token") from exc

    if not _B64URL_RE.fullmatch(payload_b64) or not _B64URL_RE.fullmatch(sig_b64):
        raise HTTPException(401, "Malformed authentication token")

    expected_sig = hmac.new(_signing_key(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    if not _safe_equal(_b64encode(expected_sig), sig_b64):
        raise HTTPException(401, "Invalid authentication token")

    try:
        payload = json.loads(_b64decode(payload_b64).decode("utf-8"))
    except (ValueError, binascii.Error, UnicodeDecodeError) as exc:
        raise HTTPException(401, "Invalid authentication token payload") from exc

    if not isinstance(payload, dict):
        raise HTTPException(401, "Invalid authentication token payload")

    now = int(time.time())
    try:
        exp = int(payload["exp"])
        iat = int(payload.get("iat", 0))
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(401, "Invalid authentication token timestamps") from exc

    if exp < now:
        raise HTTPException(401, "Authentication token expired")
    if iat > now + _MAX_IAT_FUTURE_SKEW_SECONDS:
        raise HTTPException(401, "Invalid authentication token timestamp")

    ver = payload.get("ver")
    if not isinstance(ver, str) or not _safe_equal(ver, _password_fingerprint()):
        raise HTTPException(401, "Authentication token revoked")

    if payload.get("role") != "admin" or not _safe_equal(
        str(payload.get("sub", "")), settings.ADMIN_USERNAME
    ):
        raise HTTPException(403, "Insufficient permissions")
    return payload


def require_admin(request: Request) -> str:
    """FastAPI dependency returning the authenticated admin username."""
    if not settings.ADMIN_PASSWORD:
        raise HTTPException(
            503,
            "Admin authentication is not configured. Set ADMIN_PASSWORD in backend/.env.",
        )
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(401, "Authentication required")
    token = auth_header[7:].strip()
    if not token:
        raise HTTPException(401, "Authentication required")
    payload = verify_access_token(token)
    return str(payload["sub"])


def format_expiry(exp: int) -> str:
    return datetime.fromtimestamp(exp, tz=timezone.utc).isoformat()
