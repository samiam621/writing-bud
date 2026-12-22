"""Encrypts users' Gemini keys for the database (Fernet).

Encrypt, not hash: we must send the real key to Google. The secret lives only
in the FERNET_KEY env var, so a stolen database alone reveals nothing.
See DECISIONS.md #3. Make a secret:
    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
"""
import os

from cryptography.fernet import Fernet, InvalidToken, MultiFernet


class KeyCryptoError(Exception):
    """Messages never include the key or token: error text ends up in logs."""


def _fernet() -> MultiFernet:
    # Read per call, not at import: a missing secret then breaks only the
    # crypto routes, not the whole server (and tests can swap secrets).
    current = os.environ.get("FERNET_KEY", "").strip()
    old = os.environ.get("FERNET_KEY_OLD", "").strip()

    # Fail closed: never fall back to storing the key as plain text.
    if not current:
        raise KeyCryptoError("FERNET_KEY is not set; refusing to handle API keys")

    try:
        # Encrypts with the first key, decrypts with either: lets us rotate
        # secrets via FERNET_KEY_OLD without breaking existing rows.
        return MultiFernet([Fernet(k) for k in (current, old) if k])
    except ValueError:
        # `from None`: the original error could echo part of the secret.
        raise KeyCryptoError("FERNET_KEY or FERNET_KEY_OLD is not a valid Fernet key") from None


def encrypt_key(plain: str) -> str:
    return _fernet().encrypt(plain.encode()).decode()


def decrypt_key(token: str) -> str:
    """Call only right before a Gemini request."""
    try:
        return _fernet().decrypt(token.encode()).decode()
    except InvalidToken:
        # Tampered value or wrong secret. Don't guess; stop.
        raise KeyCryptoError("stored API key could not be decrypted") from None
