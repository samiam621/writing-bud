"""Run: python test_crypto.py  — checks key encryption without a database or Gemini."""
import os

from cryptography.fernet import Fernet

from crypto import KeyCryptoError, decrypt_key, encrypt_key

# A fresh throwaway secret, so the test never depends on (or leaks) a real one.
os.environ["FERNET_KEY"] = Fernet.generate_key().decode()
os.environ.pop("FERNET_KEY_OLD", None)
fake_key = "AIzaFAKE-not-a-real-gemini-key"

# Round trip: what goes in comes back out.
token = encrypt_key(fake_key)
assert token != fake_key
assert decrypt_key(token) == fake_key

# Same key twice gives two different tokens. Fernet mixes in a random IV each
# time. Without that, equal tokens in the database would reveal which users
# share a key, even though nobody can read the key itself.
assert encrypt_key(fake_key) != token


def raises(fn, *args):
    try:
        fn(*args)
    except KeyCryptoError:
        return True
    return False


# Tampered token: flip one character. Fernet's signature must catch it.
tampered = token[:-5] + ("A" if token[-5] != "A" else "B") + token[-4:]
assert raises(decrypt_key, tampered)

# Wrong secret: a token made under one secret must not open under another.
os.environ["FERNET_KEY"] = Fernet.generate_key().decode()
assert raises(decrypt_key, token)

# Rotation: the old secret in FERNET_KEY_OLD still opens old tokens.
old_secret = os.environ["FERNET_KEY"]
old_token = encrypt_key(fake_key)
os.environ["FERNET_KEY"] = Fernet.generate_key().decode()
os.environ["FERNET_KEY_OLD"] = old_secret
assert decrypt_key(old_token) == fake_key
os.environ.pop("FERNET_KEY_OLD")

# Missing or invalid secret: fail closed, never return plain text.
os.environ.pop("FERNET_KEY")
assert raises(encrypt_key, fake_key)
assert raises(decrypt_key, token)
os.environ["FERNET_KEY"] = "not-a-valid-key"
assert raises(encrypt_key, fake_key)

print("OK")
