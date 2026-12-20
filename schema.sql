-- Users table for Writing Buddy. Plain Postgres only, so it runs the same on
-- Supabase, Render Postgres, or a local test database.
-- Apply with: psql "$DATABASE_URL" -f schema.sql
-- IF NOT EXISTS makes it safe to rerun: a second run does nothing instead of erroring.

CREATE TABLE IF NOT EXISTS users (
    -- Google's "sub" claim, not the email. Interview question: a user can change
    -- their Google email, but sub never changes and is never reused. Keying on
    -- email would split one person into two accounts, or hand an old account
    -- to whoever gets that email next.
    google_id TEXT PRIMARY KEY,

    -- Kept for contact and the privacy policy. Never used as identity.
    email TEXT NOT NULL,

    -- Fernet ciphertext made by crypto.py. NULL = user hasn't added their key
    -- yet, so Buddy refuses Gemini requests until they do. Never a raw key: if this table leaks,
    -- the keys are useless without the secret that lives only in an env var.
    gemini_key_encrypted TEXT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- pgvector: a Postgres add-on that adds a `vector` column type and
-- similarity search. Supabase and Render Postgres both include it.
CREATE EXTENSION IF NOT EXISTS vector;

-- Writing samples, split into chunks, one row each.
-- Interview question: why here and not FAISS files on the server's disk?
--   1. Render wipes the disk on every deploy, so FAISS files vanished.
--   2. One database to back up, secure, and delete from. "Forget me" is a
--      DELETE, not rebuilding an index file.
--   3. Any number of server instances can share it (FAISS lived in one
--      process's memory).
CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    -- ON DELETE CASCADE: deleting a user deletes their chunks too, so no
    -- orphaned writing is left behind.
    google_id TEXT NOT NULL REFERENCES users(google_id) ON DELETE CASCADE,
    source TEXT NOT NULL DEFAULT '',   -- which uploaded file it came from
    text TEXT NOT NULL,
    embedding vector(768) NOT NULL,    -- must match config.EMBED_DIM
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Every query filters by user first, so index that column.
-- Deliberately NO vector index (HNSW/IVFFlat). Each search only looks at one
-- user's rows (at most MAX_CHUNKS_PER_OWNER, ~500), and an exact scan of 500
-- vectors takes about a millisecond. A vector index is built for millions of
-- rows, and combined with a WHERE filter it can return FEWER than k results
-- (it finds the nearest rows overall, then drops other users' rows).
-- Revisit only if one user ever has tens of thousands of chunks.
CREATE INDEX IF NOT EXISTS chunks_google_id_idx ON chunks (google_id);
