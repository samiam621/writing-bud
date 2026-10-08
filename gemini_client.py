"""
gemini_client.py
================
The ONE place Gemini API clients are constructed.
"""

from functools import lru_cache

from google import genai
from google.genai import errors

import config


@lru_cache(maxsize=64)
def _client_for(key: str) -> genai.Client:
    """Build (once) and cache the client for a given key. Internal — callers
    go through get_client() so the server-key fallback lives in one place."""
    return genai.Client(api_key=key)


def get_client(api_key: str | None = None) -> genai.Client:
    """
    Return a Gemini client for `api_key`, falling back to the server key
    when none is given.

    This fallback is the whole backward-compatibility story: every caller
    that existed before BYOK passes nothing and gets exactly the client the
    old module-level singletons would have been.
    """
    return _client_for(api_key or config.GEMINI_API_KEY)


def is_auth_error(exc: BaseException) -> bool:
   
    if not isinstance(exc, errors.APIError):
        return False
    if exc.code in (401, 403):
        return True
    return exc.code == 400 and "api key" in str(exc).lower()
