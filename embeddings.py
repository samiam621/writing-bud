"""
embeddings.py
=============
The "memory" of the writing agent: turns writing samples into vectors
(lists of numbers that capture meaning and style), stores them, and finds
the stored chunks most similar to a new request.

How it connects to the other files:

    ingestion.py  ── list[str] of chunks ──►  add_chunks()
    agent.py      ── "find style like this" ──►  search()  ── list[str]
    db.py         ── does the actual storing and searching in Postgres

This file talks to Gemini (to make vectors). db.py talks to Postgres (to
store and search them). Neither knows how the other works, so either can
change without touching the other.

History: this used to be a FAISS index saved as files on the server's disk.
Render wipes that disk on every deploy, so the vectors now live in Postgres
with pgvector. See schema.sql for the table and why there's no vector index.
"""

from google.genai import types

import config
import db

EMBED_MODEL = config.EMBED_MODEL          # e.g. "gemini-embedding-001"
EMBED_DIM = config.EMBED_DIM              # must match vector(768) in schema.sql
TOP_K = config.TOP_K                      # how many chunks search() returns
MAX_CHUNKS_PER_OWNER = config.MAX_CHUNKS_PER_OWNER


class MemoryFullError(Exception):
    """
    Raised when an upload would put a user over MAX_CHUNKS_PER_OWNER.
    Its own type (not a generic ValueError) so api.py can turn exactly this
    into a clear 507 without swallowing real bugs. The message is ours and
    safe to show the user.
    """


def _full_message(needed: int, have: int) -> str:
    left = max(0, MAX_CHUNKS_PER_OWNER - have)
    return (
        f"Your memory is full: this file needs {needed} chunks but you have "
        f"{left} of {MAX_CHUNKS_PER_OWNER} slots left. Delete some samples and try again."
    )


def _embed(texts: list[str], client) -> list[list[float]]:
    """
    Turn strings into vectors with Gemini, using the USER's client (their key
    pays). One call embeds the whole list, which is faster and cheaper than
    one call per chunk.

    task_type="SEMANTIC_SIMILARITY" tunes the vectors for "how alike are
    these texts", which is exactly what search does. output_dimensionality
    must match the database column, or Postgres rejects the insert.
    """
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="SEMANTIC_SIMILARITY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    return [e.values for e in response.embeddings]


def add_chunks(chunks: list[str], *, owner: str, source: str, client) -> int:
    """
    Store a user's new writing samples. Returns how many chunks were added.

    The cap is checked TWICE on purpose:
      1. Before embedding, with a cheap count. A file that obviously won't
         fit is rejected without spending the user's Gemini quota.
      2. Again inside db.add_chunks, with the user's row locked. That one is
         the real guarantee: it stops two uploads at once from both passing.
    """
    if not chunks:
        return 0

    have = db.count_chunks(owner)
    if have + len(chunks) > MAX_CHUNKS_PER_OWNER:
        raise MemoryFullError(_full_message(len(chunks), have))

    vectors = _embed(chunks, client)
    if not db.add_chunks(owner, source, chunks, vectors, MAX_CHUNKS_PER_OWNER):
        # Lost the race: another upload landed between the two checks.
        raise MemoryFullError(_full_message(len(chunks), db.count_chunks(owner)))
    return len(chunks)


def search(query: str, *, owner: str, client, k: int = TOP_K) -> list[str]:
    """
    The `owner`'s k stored chunks most similar in style to `query`.

    The query is embedded the SAME way as the chunks so the vectors are
    comparable. `owner` is required: there's no "search everyone" mode, so
    one user's writing can never shape another user's replies.
    """
    return db.search_chunks(owner, _embed([query], client)[0], k)
