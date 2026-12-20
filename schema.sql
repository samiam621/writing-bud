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

    -- Fernet ciphertext made by crypto.py. NULL = user hasn't added their own
    -- key, so they run on the free tier. Never a raw key: if this table leaks,
    -- the keys are useless without the secret that lives only in an env var.
    gemini_key_encrypted TEXT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- Free-tier daily counter. usage_date says which day usage_count belongs
    -- to, so a new day resets the count without needing a nightly cron job.
    usage_count INTEGER NOT NULL DEFAULT 0,
    usage_date DATE NOT NULL DEFAULT CURRENT_DATE
);
