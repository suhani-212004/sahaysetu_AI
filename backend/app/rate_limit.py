"""Thread-safe in-memory sliding-window rate limiter."""

from __future__ import annotations

import ipaddress
import logging
import math
import threading
import time
from collections import deque

logger = logging.getLogger("collegeflow.ratelimit")
_proxy_header_logged = False
_proxy_log_lock = threading.Lock()


def get_client_ip(request, trust_proxy_headers: bool = False) -> str:
    """Extract client IP safely.

    When behind a single trusted reverse proxy (e.g., Render), set
    TRUST_PROXY_HEADERS=1. We read the rightmost valid IP from X-Forwarded-For
    (appended by the proxy) so clients cannot spoof the leftmost entry.
    Logs proxy header shape once per process so hop order can be confirmed
    after deployment without spamming logs.
    """
    global _proxy_header_logged
    if trust_proxy_headers:
        xff = (request.headers.get("X-Forwarded-For") or "").strip()
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                candidate = parts[-1]
                try:
                    chosen = str(ipaddress.ip_address(candidate))
                    if not _proxy_header_logged:
                        with _proxy_log_lock:
                            if not _proxy_header_logged:
                                logger.info(
                                    "Proxy header check (logged once): hops=%d client_host=%s xff=%s chosen=%s",
                                    len(parts),
                                    request.client.host if getattr(request, "client", None) else "unknown",
                                    xff,
                                    chosen,
                                )
                                _proxy_header_logged = True
                    return chosen
                except ValueError:
                    pass
    return request.client.host if getattr(request, "client", None) else "unknown"


class SlidingWindowRateLimiter:
    """Limits requests per key within a rolling time window with bounded memory."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float = 60.0,
        max_keys: int = 10_000,
    ) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = window_seconds
        self.max_keys = max(1, max_keys)
        self._hits: dict[str, deque[float]] = {}
        self._last_prune: float = time.monotonic()
        self._lock = threading.Lock()

    def _prune_expired(self, cutoff: float) -> None:
        expired_keys: list[str] = []
        for k, bucket in self._hits.items():
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if not bucket:
                expired_keys.append(k)
        for k in expired_keys:
            del self._hits[k]

    def allow(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if now - self._last_prune >= self.window_seconds:
                self._prune_expired(cutoff)
                self._last_prune = now

            bucket = self._hits.get(key)
            if bucket is not None:
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                if not bucket:
                    del self._hits[key]
                    bucket = None

            if bucket is None:
                if len(self._hits) >= self.max_keys:
                    # Prune expired keys before failing closed to avoid memory DoS
                    # without evicting active rate-limited buckets.
                    self._prune_expired(cutoff)
                    self._last_prune = now
                if len(self._hits) >= self.max_keys:
                    earliest = min((b[0] for b in self._hits.values() if b), default=now)
                    retry_after = max(1, math.ceil(self.window_seconds - (now - earliest)))
                    return False, retry_after
                bucket = deque()
                self._hits[key] = bucket

            if len(bucket) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
            self._last_prune = time.monotonic()
