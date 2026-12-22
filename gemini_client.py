"""The one place Gemini clients are built."""

from functools import lru_cache

from google import genai
from google.genai import errors


@lru_cache(maxsize=64)
def _client_for(key: str) -> genai.Client:
    return genai.Client(api_key=key)


def get_client(api_key: str) -> genai.Client:
    """Client for the USER's key. No server-key fallback, so our quota can never be spent."""
    if not api_key:
        raise ValueError("get_client needs the user's Gemini key; there is no server key")
    return _client_for(api_key)


def is_auth_error(exc: BaseException) -> bool:

    if not isinstance(exc, errors.APIError):
        return False
    if exc.code in (401, 403):
        return True
    return exc.code == 400 and "api key" in str(exc).lower()
