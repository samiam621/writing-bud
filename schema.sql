-- Users table for Writing Buddy. Plain Postgres only
CREATE TABLE IF NOT EXISTS users (

    google_id TEXT PRIMARY KEY,

    -- For contact only. Never used as identity.
    email TEXT NOT NULL,

    -- Fernet ciphertext, never a raw key: useless without the env-var secret.
    -- NULL = no key yet, so Gemini requests are refused.
    gemini_key_encrypted TEXT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Adds the `vector` type. Supabase and Render Postgres both include it.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    -- Deleting a user deletes their chunks: no orphaned writing.
    google_id TEXT NOT NULL REFERENCES users(google_id) ON DELETE CASCADE,
    source TEXT NOT NULL DEFAULT '',   -- uploaded file name
    text TEXT NOT NULL,
    embedding vector(768) NOT NULL,    -- must match config.EMBED_DIM
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- No vector index on purpose: each search scans one user's ~500 rows (~1ms),
-- and a vector index plus a WHERE filter can return fewer than k rows. See DECISIONS.md #6.
CREATE INDEX IF NOT EXISTS chunks_google_id_idx ON chunks (google_id);
