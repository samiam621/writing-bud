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


# ---------------------------------------------------------------------------
# Writing-sample chunks (the chunks table, using pgvector)
# ---------------------------------------------------------------------------

def _vector(values: list[float]) -> str:
    """
    Format a vector the way pgvector reads it: "[0.1,0.2,...]". Passed as a
    normal %s parameter and cast with ::vector in the SQL, so this needs no
    extra Python package.
    """
    return "[" + ",".join(map(str, values)) + "]"


def count_chunks(google_id: str) -> int:
    with _connect() as conn:
        return conn.execute("SELECT count(*) FROM chunks WHERE google_id = %s", (google_id,)).fetchone()[0]


def add_chunks(google_id: str, source: str, texts: list[str], vectors: list[list[float]], cap: int) -> bool:
    """
    Store chunks for one user, unless that would push them past `cap`.
    Returns False (and writes nothing) if it would.

    Race condition (same idea as before): two uploads at once could both
    count 450, both add 100, and end at 650 with a cap of 500. Locking the
    user's row first (FOR UPDATE) makes the second upload wait until the
    first has committed, so it counts the real total. All of it happens in
    one transaction: either every chunk is stored or none are.
    """
    with _connect() as conn:
        conn.execute("SELECT 1 FROM users WHERE google_id = %s FOR UPDATE", (google_id,))
        have = conn.execute("SELECT count(*) FROM chunks WHERE google_id = %s", (google_id,)).fetchone()[0]
        if have + len(texts) > cap:
            return False
        with conn.cursor() as cur:
            # executemany sends all rows in one go instead of one round trip each.
            cur.executemany(
                "INSERT INTO chunks (google_id, source, text, embedding) VALUES (%s, %s, %s, %s::vector)",
                [(google_id, source, t, _vector(v)) for t, v in zip(texts, vectors, strict=True)],
            )
    return True


def search_chunks(google_id: str, query_vector: list[float], k: int) -> list[str]:
    """
    The user's k chunks most similar to the query.

    `<=>` is pgvector's cosine distance: 0 = same direction (same meaning),
    larger = less alike. ORDER BY it ascending gives the closest first.
    Cosine ignores vector length, so the embeddings don't need normalizing
    (FAISS needed that step; Postgres doesn't).

    WHERE google_id = %s is the privacy guarantee: one user's writing can
    never show up in another user's results.
    """
    with _connect() as conn:
        rows = conn.execute(
            "SELECT text FROM chunks WHERE google_id = %s ORDER BY embedding <=> %s::vector LIMIT %s",
            (google_id, _vector(query_vector), k),
        ).fetchall()
    return [r[0] for r in rows]


def delete_chunks(google_id: str) -> int:
    """'Delete my writing samples'. Returns how many rows were removed."""
    with _connect() as conn:
        return conn.execute("DELETE FROM chunks WHERE google_id = %s", (google_id,)).rowcount


def delete_user(google_id: str) -> None:
    """'Forget me': remove the user's row, including their encrypted key.
    Their chunks go too, via ON DELETE CASCADE in schema.sql."""
    with _connect() as conn:
        conn.execute("DELETE FROM users WHERE google_id = %s", (google_id,))
