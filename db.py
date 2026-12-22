"""Postgres access for users and chunks (see schema.sql).

Never encrypts or decrypts keys (crypto.py does). Every query uses %s
parameters, never f-strings: values are sent apart from the SQL, which stops SQL injection.
"""
import psycopg

import config

# Copied here so test_db.py can point it at a throwaway database.
DATABASE_URL = config.DATABASE_URL


def _connect():
    # Fail closed, but at query time: checking at import would crash the whole server.
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set; refusing to run without a database")
    # ponytail: a new connection per call costs a network round trip and login
    # (~tens of ms on a hosted DB) on every request. Upgrade to psycopg_pool
    # (ConnectionPool) when that latency shows up or connections run out.
    # `with _connect()` commits on success and rolls back on error: no half-writes.
    return psycopg.connect(DATABASE_URL)


def upsert_user(google_id: str, email: str) -> str | None:
    """Create or refresh the user; returns their encrypted key (or None) in the same round trip."""
    with _connect() as conn:
        # ON CONFLICT: one statement, so two sign-ins at once can't both INSERT and collide.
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
    """None means the user removed their key."""
    with _connect() as conn:
        conn.execute(
            "UPDATE users SET gemini_key_encrypted = %s WHERE google_id = %s",
            (encrypted, google_id),
        )


def get_gemini_key(google_id: str) -> str | None:
    """Returns ciphertext, not the raw key."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT gemini_key_encrypted FROM users WHERE google_id = %s", (google_id,)
        ).fetchone()
    return row[0] if row else None


def _vector(values: list[float]) -> str:
    """pgvector's text format "[0.1,0.2,...]", cast with ::vector in SQL. No extra package needed."""
    return "[" + ",".join(map(str, values)) + "]"


def count_chunks(google_id: str) -> int:
    with _connect() as conn:
        return conn.execute("SELECT count(*) FROM chunks WHERE google_id = %s", (google_id,)).fetchone()[0]


def add_chunks(google_id: str, source: str, texts: list[str], vectors: list[list[float]], cap: int) -> bool:
    """Store chunks unless that passes `cap`; returns False and writes nothing if so."""
    with _connect() as conn:
        # FOR UPDATE locks the user's row, so two uploads at once can't both
        # count 450, both add 100, and blow past the cap.
        conn.execute("SELECT 1 FROM users WHERE google_id = %s FOR UPDATE", (google_id,))
        have = conn.execute("SELECT count(*) FROM chunks WHERE google_id = %s", (google_id,)).fetchone()[0]
        if have + len(texts) > cap:
            return False
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (google_id, source, text, embedding) VALUES (%s, %s, %s, %s::vector)",
                [(google_id, source, t, _vector(v)) for t, v in zip(texts, vectors, strict=True)],
            )
    return True


def search_chunks(google_id: str, query_vector: list[float], k: int) -> list[str]:
    """The user's k closest chunks. `<=>` is cosine distance (smaller = more alike)."""
    with _connect() as conn:
        # WHERE google_id is the privacy guarantee: never another user's writing.
        rows = conn.execute(
            "SELECT text FROM chunks WHERE google_id = %s ORDER BY embedding <=> %s::vector LIMIT %s",
            (google_id, _vector(query_vector), k),
        ).fetchall()
    return [r[0] for r in rows]


def delete_chunks(google_id: str) -> int:
    """Returns how many rows were removed."""
    with _connect() as conn:
        return conn.execute("DELETE FROM chunks WHERE google_id = %s", (google_id,)).rowcount


def delete_user(google_id: str) -> None:
    """Chunks go too, via ON DELETE CASCADE."""
    with _connect() as conn:
        conn.execute("DELETE FROM users WHERE google_id = %s", (google_id,))
