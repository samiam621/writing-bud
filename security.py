"""
security.py
===========
Everything that guards the API lives here: sign-in checks and rate limiting.
api.py attaches these as FastAPI dependencies.

Two guards:
    current_user - proves WHO is calling. The extension sends a Google access
                   token; we ask Google whether it's real and whether it was
                   issued to our extension. The answer gives us the user's
                   Google account ID, which is their identity everywhere.
    rate_limit   - per-client-IP sliding window (plus rate_limit_user, a
                   stricter per-account window on the endpoints that cost money).

The limiter is in-memory, which is exactly right for a single uvicorn process
(what Render's free tier runs). If you ever scale to multiple processes or
machines, each one gets its own counter — swap this for a shared store
(e.g. Redis) at that point.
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

# ---------------------------------------------------------------------------
# Google sign-in
# ---------------------------------------------------------------------------
#
# WHY IDENTITY COMES FROM GOOGLE AND NOT FROM THE GEMINI KEY (interview Q!)
# Before this, a user WAS their Gemini key: we hashed the key and used the
# hash as their ID. That breaks in three ways:
#   1. Change your key -> you become a different person and lose your data.
#   2. No key -> no identity, so a user couldn't even sign in before adding
#      one, and paid tiers later would have nothing to attach to.
#   3. The key is a payment credential. Making it double as a login means it
#      has to travel on every request just to say who you are.
# A Google account ID ("sub") never changes, every user has one, and it says
# nothing about billing. Identity and payment are now separate concerns.

class User(NamedTuple):
    id: str      # Google's "sub": a permanent, unique account number. Use this
                 # as the primary key — NOT the email, which a user can change.
    email: str   # for display and for contacting users; never used as an ID


_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"


def _fetch_tokeninfo(token: str) -> dict | None:
    """
    Ask Google to describe an access token. Returns its claims (sub, email,
    aud, ...) or None if Google says the token is invalid or expired.

    Why ask Google at all? An ACCESS token (what chrome.identity hands out) is
    an opaque string — unlike an ID token it isn't a signed JWT we can verify
    ourselves. Only Google knows what it means, so we ask.

    We POST the token in the body instead of putting it in the URL: URLs end
    up in logs and proxies, and the token is a credential for ~1 hour.

    Network failures (URLError) are deliberately NOT caught here: "Google is
    unreachable" and "your token is fake" need different answers (503 vs 401),
    so the caller decides.
    """
    body = urllib.parse.urlencode({"access_token": token}).encode()
    try:
        with urllib.request.urlopen(_TOKENINFO_URL, data=body, timeout=5) as resp:
            return json.load(resp)
    except urllib.error.HTTPError:
        # Google answers 400 for a bad/expired token. HTTPError is a subclass
        # of URLError, so it must be caught here, before the caller's handler.
        return None


def verify_google_token(token: str) -> User:
    """
    Turn a Google access token into a User, or raise the right HTTP error.

    The three checks, and what each one stops:
      - Google recognises the token -> stops made-up or expired tokens.
      - aud == our client ID         -> stops tokens issued to OTHER apps
                                        (see GOOGLE_CLIENT_ID in config.py).
      - sub is present               -> no account ID means no identity, so
                                        don't let it through with a blank one.
    """
    if not GOOGLE_CLIENT_ID:
        # Our misconfiguration, not the caller's fault -> 503, and stay closed.
        raise HTTPException(status_code=503, detail="Server sign-in is not configured.")
    if not token:
        raise HTTPException(status_code=401, detail="Sign in with Google to use Writing Buddy.")
    try:
        info = _fetch_tokeninfo(token)
    except (urllib.error.URLError, TimeoutError, ValueError):
        # Couldn't reach Google, or it sent back non-JSON. The token might be
        # fine, so a 401 ("you're not signed in") would be a lie. 503 instead.
        raise HTTPException(status_code=503, detail="Couldn't check your sign-in with Google. Try again.") from None
    if not info or info.get("aud") != GOOGLE_CLIENT_ID or not info.get("sub"):
        raise HTTPException(status_code=401, detail="Your sign-in expired or isn't valid. Sign in again.")
    return User(id=info["sub"], email=info.get("email", ""))


# ponytail: one call to Google per request (~100ms). If that latency matters,
# cache verified tokens in memory until their "exp" time.
def current_user(authorization: str = Header(default="")) -> User:
    """
    FastAPI dependency: read "Authorization: Bearer <token>" and return the
    caller as a User. Attach with Depends(current_user).

    "Bearer" is the standard way to send a token over HTTP. partition(" ")
    splits "Bearer abc" into ("Bearer", " ", "abc"); anything not starting
    with Bearer is treated as no token at all.

    FastAPI caches a dependency's result within one request, so when several
    dependencies on a route all ask for current_user, Google is asked once.
    """
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer":
        token = ""
    return verify_google_token(token.strip())


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------

# Rate limiting is HYBRID (see config.py): a generous per-IP window on every
# endpoint (the volumetric layer) plus a strict per-account window on the
# endpoints that spend Gemini quota (the authentication layer). Both layers
# share one sliding-window implementation, _check_window; they differ only in
# which TABLE they count in and what a "bucket" means.

# Layer 1 table: ip -> deque of request timestamps (monotonic seconds).
_hits: dict[str, deque] = defaultdict(deque)

# Layer 2 table: Google account ID -> deque of request timestamps. Kept
# separate from _hits so the two windows can't interfere with each other.
_key_hits: dict[str, deque] = defaultdict(deque)

# If a table ever collects this many distinct buckets (a scan/flood), prune
# the stale ones so the limiter itself can't be used to exhaust memory.
_MAX_TRACKED_IPS = 10_000


def _check_window(table: dict[str, deque], bucket: str, limit: int, window: float) -> None:
    """
    One sliding-window check: 429 if `bucket` already has `limit` timestamps
    inside the last `window` seconds in `table`; otherwise record this hit.

    Shared by both layers so the algorithm (and its prune guard) lives once.
    """
    now = time.monotonic()
    hits = table[bucket]

    # Drop timestamps that have aged out of the window.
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
    """
    Best-effort client IP. Behind Render's proxy the direct peer address is
    the proxy itself; the real client comes from X-Forwarded-For.

    We take the LAST entry, not the first. Proxies append the address they
    actually saw to the end of the header, so the last entry is the one
    written by the proxy directly in front of us — trustworthy. Earlier
    entries arrive from the outside world: an attacker can send a made-up
    X-Forwarded-For of their own, and trusting the first entry would let
    them hop rate-limit buckets with a fresh fake IP per request.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(request: Request):
    """
    Layer 1 (volumetric) dependency: 429 if this IP has already made
    RATE_LIMIT_REQUESTS requests within the last RATE_LIMIT_WINDOW_SECONDS.
    Attached to every endpoint, including /health.
    """
    _check_window(_hits, _client_ip(request), RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW_SECONDS)


def rate_limit_user(user: User = Depends(current_user)):
    """
    Layer 2 dependency: a strict budget per ACCOUNT on the endpoints that
    spend Gemini quota. 429 after RATE_LIMIT_KEY_REQUESTS requests in
    RATE_LIMIT_KEY_WINDOW_SECONDS from the same Google account.

    Why per account and not per IP: an abuser can switch IPs for free (VPN,
    phone hotspot), but making a new Google account is real effort. The
    budget follows the person, wherever they connect from.

    Depends(current_user) means a request with no valid sign-in is rejected
    before it's even counted.
    """
    _check_window(_key_hits, user.id, RATE_LIMIT_KEY_REQUESTS, RATE_LIMIT_KEY_WINDOW_SECONDS)
