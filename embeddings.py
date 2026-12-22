"""Turns writing into vectors with Gemini; db.py stores and searches them in Postgres.

Vectors moved from FAISS files to pgvector because Render wipes the disk on deploy.
See DECISIONS.md #6.
"""

from google.genai import types

import config
import db

EMBED_MODEL = config.EMBED_MODEL
EMBED_DIM = config.EMBED_DIM
TOP_K = config.TOP_K
MAX_CHUNKS_PER_OWNER = config.MAX_CHUNKS_PER_OWNER


class MemoryFullError(Exception):
    """Own type so api.py can map exactly this to a 507. Message is safe to show."""


def _full_message(needed: int, have: int) -> str:
    left = max(0, MAX_CHUNKS_PER_OWNER - have)
    return (
        f"Your memory is full: this file needs {needed} chunks but you have "
        f"{left} of {MAX_CHUNKS_PER_OWNER} slots left. Delete some samples and try again."
    )


def _embed(texts: list[str], client) -> list[list[float]]:
    """One batched call with the user's client (their key pays)."""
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
    """Store a user's chunks; returns how many were added."""
    if not chunks:
        return 0

    # Cheap check first, so an obviously-too-big file doesn't spend Gemini quota.
    # db.add_chunks checks again under a row lock: that's the real guarantee.
    have = db.count_chunks(owner)
    if have + len(chunks) > MAX_CHUNKS_PER_OWNER:
        raise MemoryFullError(_full_message(len(chunks), have))

    vectors = _embed(chunks, client)
    if not db.add_chunks(owner, source, chunks, vectors, MAX_CHUNKS_PER_OWNER):
        # Lost the race: another upload landed between the two checks.
        raise MemoryFullError(_full_message(len(chunks), db.count_chunks(owner)))
    return len(chunks)


def search(query: str, *, owner: str, client, k: int = TOP_K) -> list[str]:
    """owner is required: no "search everyone" mode, so users never see each other's writing."""
    return db.search_chunks(owner, _embed([query], client)[0], k)
