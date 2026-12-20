"""Postgres access for the users table (see schema.sql).

This file only stores and reads rows. It never encrypts or decrypts the Gemini
key: crypto.py does that, so a bug here can't leak a raw key.

Every query uses %s parameters, never f-strings. Interview question: psycopg
sends the values separately from the SQL text, so a value like
"x'; DROP TABLE users; --" is treated as plain data, not as SQL. Building the
string yourself is how SQL injection happens.
"""
import psycopg

import config

# The value lives in config.py with every other setting. It's copied onto this
# module so test_db.py can point it at a throwaway database.
DATABASE_URL = config.DATABASE_URL


def _connect():
    # Fail closed, but only when a query is actually made. Checking at import
    # time would crash the whole server (and every test that imports this file)
    # just because the DB isn't configured yet.
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set; refusing to run without a database")
    # ponytail: a new connection per call costs a network round trip and login
    # (~tens of ms on a hosted DB) on every request. Upgrade to psycopg_pool
    # (ConnectionPool) when that latency shows up or connections run out.
    # Used as `with _connect() as conn:`, psycopg commits when the block ends
    # cleanly and rolls back if it raises, so a failed call never half-writes.
    return psycopg.connect(DATABASE_URL)


def upsert_user(google_id: str, email: str) -> str | None:
    """
    Create the user on first sign-in; refresh their email on later ones.
    Returns their encrypted Gemini key (or None), because every caller needs
    it next. Getting it in the same statement (RETURNING) saves a second
    round trip to the database on every request.
    """
    with _connect() as conn:
        # ON CONFLICT does insert-or-update in one statement. Doing "SELECT,
        # then INSERT if missing" would let two sign-ins at once both see
        # "missing" and the second INSERT would fail on the primary key.
        row = conn.execute(
            """
            INSERT INTO users (google_id, email) VALUES (%s, %s)
            ON CONFLICT (google_id) DO UPDATE SET email = EXCLUDED.email
            RETURNING gemini_key_encrypted
            """,
            (google_id, email),
        ).fetchone()
    return row[0]


def set_gemini_key(google_id: str, encrypted: str | None) -> None:
    """Store the user's Fernet-encrypted key. None means they removed it."""
    with _connect() as conn:
        conn.execute(
            "UPDATE users SET gemini_key_encrypted = %s WHERE google_id = %s",
            (encrypted, google_id),
        )


def get_gemini_key(google_id: str) -> str | None:
    """Return the encrypted key (still ciphertext), or None if there isn't one."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT gemini_key_encrypted FROM users WHERE google_id = %s", (google_id,)
        ).fetchone()
    return row[0] if row else None


def count_request(google_id: str) -> int:
    """Add one to today's request count and return the new total."""
    with _connect() as conn:
        # Interview question: why one statement? The obvious version is
        # "SELECT the count, check it in Python, then UPDATE count + 1". If two
        # requests arrive together, both SELECT 49, both pass a cap of 50, and
        # both run, so the user gets 51. That's a race condition.
        # A single UPDATE fixes it: Postgres locks the row while it updates, so
        # the second request waits and then sees the first one's result. Each
        # caller gets back its own number (50, then 51), and the cap check uses that.
        # The CASE handles the daily reset in the same step: if the stored date
        # isn't today, today's count starts over at 1.
        row = conn.execute(
            """
            UPDATE users SET
                usage_count = CASE WHEN usage_date = CURRENT_DATE THEN usage_count + 1 ELSE 1 END,
                usage_date = CURRENT_DATE
            WHERE google_id = %s
            RETURNING usage_count
            """,
            (google_id,),
        ).fetchone()
    # No row means the user was never upserted. Fail closed: don't treat an
    # unknown user as "0 requests used".
    if row is None:
        raise LookupError("unknown user; call upsert_user at sign-in first")
    return row[0]


def delete_user(google_id: str) -> None:
    """'Forget me': remove the user's row, including their encrypted key."""
    with _connect() as conn:
        conn.execute("DELETE FROM users WHERE google_id = %s", (google_id,))
