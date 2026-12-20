"""Run: ../.venv/bin/python test_db.py  — checks db.py against a real Postgres.

If DATABASE_URL is set, it uses that database (point it at a throwaway one:
the test creates and deletes rows). Otherwise it starts a temporary Postgres
from Homebrew's postgresql@18, runs the checks, and stops it again.
A real database, not a fake, because the things worth testing (ON CONFLICT,
the CASE reset, CURRENT_DATE) only behave correctly inside Postgres.
"""
import os
import subprocess
import tempfile
from pathlib import Path

import psycopg

import db

PG_BIN = Path("/opt/homebrew/opt/postgresql@18/bin")
SCRATCH = Path("/private/tmp/claude-503/s/450768347320/scratchpad")
PORT = "54329"


def run(*args):
    # Full paths to Homebrew binaries, no shell, so nothing here is built from input.
    # LC_ALL: on macOS, Postgres refuses to start ("postmaster became
    # multithreaded") when the shell has no valid locale set.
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

    assert db.count_request(gid) == 1
    assert db.count_request(gid) == 2

    # Pretend the count is from yesterday: the next request must start over at 1.
    with psycopg.connect(db.DATABASE_URL) as conn:
        conn.execute(
            "UPDATE users SET usage_count = 40, usage_date = CURRENT_DATE - 1 WHERE google_id = %s", (gid,)
        )
    assert db.count_request(gid) == 1

    try:
        db.count_request("nobody")
        raise SystemExit("FAIL: counted a request for an unknown user")
    except LookupError:
        pass

    db.delete_user(gid)
    assert db.get_gemini_key(gid) is None
    with psycopg.connect(db.DATABASE_URL) as conn:
        assert conn.execute("SELECT 1 FROM users WHERE google_id = %s", (gid,)).fetchone() is None


if db.DATABASE_URL:
    checks()
else:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    data = tempfile.mkdtemp(prefix="pg-", dir=SCRATCH)
    # UTF8 like Supabase/Render. With LC_ALL=C alone, initdb picks SQL_ASCII and
    # psycopg hands text back as bytes, which no real deployment would do.
    run("initdb", "-D", data, "-U", "postgres", "--auth=trust", "-E", "UTF8")
    run("pg_ctl", "-D", data, "-o", f"-p {PORT} -k {data}", "-l", f"{data}/log", "-w", "start")
    try:
        run("createdb", "-h", "localhost", "-p", PORT, "-U", "postgres", "wb_test")
        db.DATABASE_URL = f"postgresql://postgres@localhost:{PORT}/wb_test"
        checks()
    finally:
        # Always stop the server, even if a check failed, so no Postgres is left running.
        run("pg_ctl", "-D", data, "-m", "fast", "-w", "stop")
print("OK")
