"""
crypto.py
=========
Encrypts users' Gemini API keys before they go into the database, and
decrypts them right before we call Gemini.

INTERVIEW QUESTION: why ENCRYPT the key instead of HASHING it?
  Hashing is one-way. That's perfect for passwords: we only ever need to
  check "does what you typed match?", never read the password back.
  A Gemini key is different. The server has to send the REAL key to Google
  on the user's behalf. A hash can't be turned back into the key, so it
  would be useless here. Encryption is reversible (with the secret), which
  is exactly what we need.

INTERVIEW QUESTION: why does the secret live in an env var, not the database?
  If the secret sat next to the encrypted keys, anyone who stole the
  database would steal both and decrypt everything. Keeping them apart means
  a database leak on its own reveals nothing. An attacker needs the database
  AND the server's environment.

Decrypting happens only on the server, only right before a Gemini call.
The plain key is never sent back to the browser, logged, or stored.

Why Fernet: it's a ready-made recipe from the `cryptography` package
(AES encryption plus a signature). Rolling our own crypto is how people get
it wrong. The signature also means a tampered value fails loudly instead of
decrypting to garbage.

Make a secret (run once, paste the output into the FERNET_KEY env var):
    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

Env vars:
    FERNET_KEY      the current secret. Required to encrypt or decrypt.
    FERNET_KEY_OLD  optional. The previous secret, during a key rotation.
"""
import os

from cryptography.fernet import Fernet, InvalidToken, MultiFernet


class KeyCryptoError(Exception):
    """Raised when a key can't be encrypted or decrypted.

    Messages never include the key or the token. Error text ends up in logs,
    and a log is the last place a secret should leak.
    """


def _fernet() -> MultiFernet:
    # Read the env var on each call, not at import time. If we read it at
    # import and it was missing, the whole server would crash on boot, and
    # /health would go down too. This way only the routes that need crypto fail.
    # (This is the one setting not in config.py: reading it per call lets
    # test_crypto.py swap secrets mid-test.)
    current = os.environ.get("FERNET_KEY", "").strip()
    old = os.environ.get("FERNET_KEY_OLD", "").strip()

    # Fail closed: with no secret we refuse. We never fall back to storing
    # the key as plain text, because that's the exact leak this file prevents.
    if not current:
        raise KeyCryptoError("FERNET_KEY is not set; refusing to handle API keys")

    try:
        # MultiFernet encrypts with the FIRST key but can decrypt with any of
        # them. That's key rotation: set a new FERNET_KEY, move the old one to
        # FERNET_KEY_OLD, and existing rows still decrypt. Once every row has
        # been re-encrypted with the new key, delete FERNET_KEY_OLD.
        return MultiFernet([Fernet(k) for k in (current, old) if k])
    except ValueError:
        # Fernet raises ValueError when a secret isn't a valid 32-byte
        # base64 key. `from None` hides the original error, which could echo
        # part of the secret into a traceback.
        raise KeyCryptoError("FERNET_KEY or FERNET_KEY_OLD is not a valid Fernet key") from None


def encrypt_key(plain: str) -> str:
    """Encrypt a Gemini key. Returns a str so it fits a TEXT column."""
    return _fernet().encrypt(plain.encode()).decode()


def decrypt_key(token: str) -> str:
    """Decrypt a stored key. Call this only right before a Gemini request."""
    try:
        return _fernet().decrypt(token.encode()).decode()
    except InvalidToken:
        # Two ways to get here: someone changed the stored value, or the
        # server is using the wrong secret. Either way we must not guess, so
        # we stop with our own error type the caller can catch.
        raise KeyCryptoError("stored API key could not be decrypted") from None
