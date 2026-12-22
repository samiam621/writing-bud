"""Every setting in one place. Nothing here does work."""
import os

from dotenv import load_dotenv

load_dotenv()


# OAuth client ID of our extension. We check tokens' "aud" against it so a real
# Google token issued to another app can't be replayed here. Not a secret.
# Unset = fail closed: every request gets 503.
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")

if not GOOGLE_CLIENT_ID:
    print("WARNING: GOOGLE_CLIENT_ID is not set. Every signed-in request will be rejected.")


# Contains the DB password: env var only, never committed.
DATABASE_URL = os.environ.get("DATABASE_URL", "")


# Request limits: protect the server and the user's Gemini bill.
# Stops a huge upload from filling RAM (512MB on Render free).
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

# Prompt cost grows with input size; this bounds one request's cost.
MAX_MESSAGE_CHARS = 4000

# Layer 1, per IP, every route: stops one machine hammering the API.
RATE_LIMIT_REQUESTS = 20
RATE_LIMIT_WINDOW_SECONDS = 60

# Layer 2, per Google account, Gemini routes only: switching IPs doesn't
# reset it. See DECISIONS.md #8.
RATE_LIMIT_KEY_REQUESTS = 10
RATE_LIMIT_KEY_WINDOW_SECONDS = 60

# Checked before the upload touches disk. Keep in sync with ingestion.read_file().
ALLOWED_UPLOAD_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

# Per-user cap so one user can't fill the database. ~500 chunks is ~250KB of writing.
MAX_CHUNKS_PER_OWNER = int(os.environ.get("MAX_CHUNKS_PER_OWNER", "500"))
if MAX_CHUNKS_PER_OWNER < 1:
    raise ValueError("MAX_CHUNKS_PER_OWNER must be at least 1")

# Models. Google retires old names often (404 NOT_FOUND); check with client.models.list().
EMBED_MODEL = "gemini-embedding-001"

# Must match vector(768) in schema.sql, or Postgres rejects the insert.
EMBED_DIM = 768

GENERATION_MODEL = "gemini-3.5-flash"


# Overlap keeps a sentence from being cut cleanly in half at a chunk boundary.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# How many style chunks go into each prompt: more = richer style, longer prompt.
TOP_K = 4
