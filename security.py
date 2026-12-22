"""API guards: Google sign-in (current_user) and rate limiting.

ponytail: in-memory limiter, fine for one process. Multiple processes or
machines each get their own counters; move to a shared store (Redis) then.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from typing import NamedTuple

from fastapi import Depends, Header, HTTPException, Request

from config import (
    GOOGLE_CLIENT_ID,
    RATE_LIMIT_KEY_REQUESTS,
    RATE_LIMIT_KEY_WINDOW_SECONDS,
    RATE_LIMIT_REQUESTS,
    RATE_LIMIT_WINDOW_SECONDS,
)

# Identity is the Google account ID, not the Gemini key: a key can change or be
# missing, and it's a payment credential. See DECISIONS.md #1.

class User(NamedTuple):
    id: str      # Google's "sub": permanent. Not the email, which can change.
    email: str   # display and contact only, never an ID


_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"


def _fetch_tokeninfo(token: str) -> dict | None:
    """Ask Google what an access token means (it's opaque, not a JWT). None = invalid/expired."""
    # In the body, not the URL: URLs end up in logs, and the token is a credential.
    body = urllib.parse.urlencode({"access_token": token}).encode()
    try:
        with urllib.request.urlopen(_TOKENINFO_URL, data=body, timeout=5) as resp:
            return json.load(resp)
    except urllib.error.HTTPError:
        # Google says 400 for a bad token. Network errors are left to the caller
        # on purpose: "Google is down" (503) isn't "your token is fake" (401).
        return None


def verify_google_token(token: str) -> User:
    """Google token -> User, or the right HTTP error."""
    if not GOOGLE_CLIENT_ID:
        # Our misconfiguration: fail closed with 503.
        raise HTTPException(status_code=503, detail="Server sign-in is not configured.")
    if not token:
        raise HTTPException(status_code=401, detail="Sign in with Google to use Writing Buddy.")
    try:
        info = _fetch_tokeninfo(token)
    except (urllib.error.URLError, TimeoutError, ValueError):
        # The token may be fine; we just couldn't ask. 503, not 401.
        raise HTTPException(status_code=503, detail="Couldn't check your sign-in with Google. Try again.") from None
    # aud check stops a real Google token issued to ANOTHER app from working here.
    if not info or info.get("aud") != GOOGLE_CLIENT_ID or not info.get("sub"):
        raise HTTPException(status_code=401, detail="Your sign-in expired or isn't valid. Sign in again.")
    return User(id=info["sub"], email=info.get("email", ""))


# ponytail: one call to Google per request (~100ms). If that latency matters,
# cache verified tokens in memory until their "exp" time.
def current_user(authorization: str = Header(default="")) -> User:
    """Dependency: "Authorization: Bearer <token>" -> User. FastAPI caches it per request."""
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer":
        token = ""
    return verify_google_token(token.strip())


# Two layers, one sliding-window function (see config.py and DECISIONS.md #8).
_hits: dict[str, deque] = defaultdict(deque)       # per IP
_key_hits: dict[str, deque] = defaultdict(deque)   # per Google account

# Past this many buckets, prune stale ones so a flood can't exhaust memory.
_MAX_TRACKED_IPS = 10_000


def _check_window(table: dict[str, deque], bucket: str, limit: int, window: float) -> None:
    """429 if `bucket` has `limit` hits in the last `window` seconds; else record this one."""
    now = time.monotonic()
    hits = table[bucket]

    while hits and now - hits[0] > window:
        hits.popleft()

    if len(hits) >= limit:
        retry_after = int(window - (now - hits[0])) + 1
        raise HTTPException(
            status_code=429,
            detail="Too many requests — slow down and try again shortly.",
            headers={"Retry-After": str(retry_after)},
        )

    hits.append(now)

    if len(table) > _MAX_TRACKED_IPS:
        for tracked in [k for k, v in table.items() if not v or now - v[-1] > window]:
            del table[tracked]


def _client_ip(request: Request) -> str:
    """Real client IP behind Render's proxy."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        # LAST entry: added by the proxy in front of us. Earlier entries can be
        # faked by the client to hop rate-limit buckets.
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(request: Request):
    """Layer 1: per IP, on every route including /health."""
    _check_window(_hits, _client_ip(request), RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW_SECONDS)


def rate_limit_user(user: User = Depends(current_user)):
    """Layer 2: per account. New IPs are free (VPN); new Google accounts take effort."""
    _check_window(_key_hits, user.id, RATE_LIMIT_KEY_REQUESTS, RATE_LIMIT_KEY_WINDOW_SECONDS)
