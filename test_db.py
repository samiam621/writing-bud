"""Run: ../.venv/bin/python test_db.py  — checks db.py against a real Postgres.

Uses TEST_DATABASE_URL if set (throwaway DB only), else a temp Homebrew postgresql@18
with pgvector. Real Postgres, because ON CONFLICT, locking and CASCADE only happen there.
"""
import os
import subprocess
import tempfile
from pathlib import Path

import psycopg

import db
import embeddings

PG_BIN = Path("/opt/homebrew/opt/postgresql@18/bin")
SCRATCH = Path("/private/tmp/claude-503/s/450768347320/scratchpad")
PORT = "54329"


def run(*args):
    # LC_ALL: on macOS Postgres won't start without a valid locale.
    env = {**os.environ, "LC_ALL": "C"}
    subprocess.run([str(PG_BIN / args[0]), *args[1:]], check=True, capture_output=True, env=env)  # noqa: S603


def checks():
    # Fail closed: no URL means an error, never a silent "allow".
    saved, db.DATABASE_URL = db.DATABASE_URL, ""
    try:
        db.get_gemini_key("x")
        raise SystemExit("FAIL: ran without DATABASE_URL")
    except RuntimeError:
        pass
    db.DATABASE_URL = saved

    with psycopg.connect(db.DATABASE_URL) as conn:
        conn.execute(Path(__file__).with_name("schema.sql").read_text())

    gid = "test-sub-123"
    db.delete_user(gid)  # clean slate if a previous run crashed midway

    assert db.upsert_user(gid, "old@example.com") is None  # new user: no key yet
    db.upsert_user(gid, "new@example.com")  # second sign-in updates, doesn't fail
    with psycopg.connect(db.DATABASE_URL) as conn:
        assert conn.execute("SELECT email FROM users WHERE google_id = %s", (gid,)).fetchone() == (
            "new@example.com",
        )

    assert db.get_gemini_key(gid) is None
    db.set_gemini_key(gid, "gAAAA-fake-ciphertext")
    assert db.get_gemini_key(gid) == "gAAAA-fake-ciphertext"
    db.set_gemini_key(gid, None)
    assert db.get_gemini_key(gid) is None

    # --- chunks (pgvector) ---
    def axis(i):
        v = [0.0] * 768
        v[i] = 1.0
        return v

    other = "test-sub-other"
    db.delete_user(other)
    db.upsert_user(other, "other@example.com")
    assert db.add_chunks(gid, "a.txt", ["north", "east"], [axis(0), axis(1)], cap=10)
    assert db.add_chunks(other, "b.txt", ["secret"], [axis(0)], cap=10)

    # Closest first, and only this user's rows (privacy).
    assert db.search_chunks(gid, axis(0), k=5) == ["north", "east"]
    assert db.search_chunks(gid, axis(1), k=1) == ["east"]
    assert "secret" not in db.search_chunks(gid, axis(0), k=5)

    # The cap is enforced in the database and writes nothing when exceeded.
    assert db.add_chunks(gid, "c.txt", ["x"] * 9, [axis(2)] * 9, cap=10) is False
    assert db.count_chunks(gid) == 2

    # embeddings.add_chunks refuses BEFORE embedding (no Gemini call spent).
    calls = []
    embeddings._embed = lambda texts, client: calls.append(texts) or [axis(3)] * len(texts)
    embeddings.MAX_CHUNKS_PER_OWNER = 3
    try:
        embeddings.add_chunks(["a", "b"], owner=gid, source="d.txt", client=None)
        raise SystemExit("FAIL: went over the per-user cap")
    except embeddings.MemoryFullError:
        pass
    assert calls == []
    assert embeddings.add_chunks(["a"], owner=gid, source="d.txt", client=None) == 1

    assert db.delete_chunks(gid) == 3
    assert db.count_chunks(other) == 1  # other user's data untouched

    # Deleting a user removes their chunks too (ON DELETE CASCADE).
    db.delete_user(other)
    assert db.count_chunks(other) == 0

    db.delete_user(gid)
    assert db.get_gemini_key(gid) is None
    with psycopg.connect(db.DATABASE_URL) as conn:
        assert conn.execute("SELECT 1 FROM users WHERE google_id = %s", (gid,)).fetchone() is None


# Never the app's DATABASE_URL (it's loaded from .env and may be production):
# this test writes and deletes rows.
db.DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "")
if db.DATABASE_URL:
    checks()
else:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    data = tempfile.mkdtemp(prefix="pg-", dir=SCRATCH)
    # UTF8 like production; otherwise psycopg returns text as bytes.
    run("initdb", "-D", data, "-U", "postgres", "--auth=trust", "-E", "UTF8")
    run("pg_ctl", "-D", data, "-o", f"-p {PORT} -k {data}", "-l", f"{data}/log", "-w", "start")
    try:
        run("createdb", "-h", "localhost", "-p", PORT, "-U", "postgres", "wb_test")
        db.DATABASE_URL = f"postgresql://postgres@localhost:{PORT}/wb_test"
        checks()
    finally:
        run("pg_ctl", "-D", data, "-m", "fast", "-w", "stop")
print("OK")
