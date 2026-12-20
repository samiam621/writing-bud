"""
gemini_client.py
================
The ONE place Gemini API clients are constructed.
"""

from functools import lru_cache

from google import genai
from google.genai import errors


@lru_cache(maxsize=64)
def _client_for(key: str) -> genai.Client:
    """Build (once) and cache the client for a given key. Internal: callers
    go through get_client(), which refuses an empty key first."""
    return genai.Client(api_key=key)


def get_client(api_key: str) -> genai.Client:
    """
    Return a Gemini client for the USER's key. There is no server key.

    This used to fall back to the developer's own GEMINI_API_KEY when no key
    was given. That fallback is gone on purpose: Writing Buddy is bring-your-
    own-key only, so there must be no code path that can spend the
    developer's quota. An empty key is a bug upstream, so we stop loudly
    instead of quietly sending a keyless request.
    """
    if not api_key:
        raise ValueError("get_client needs the user's Gemini key; there is no server key")
    return _client_for(api_key)


def is_auth_error(exc: BaseException) -> bool:

    if not isinstance(exc, errors.APIError):
        return False
    if exc.code in (401, 403):
        return True
    return exc.code == 400 and "api key" in str(exc).lower()
