"""HTTP layer: the routes the extension calls.

Kept dumb on purpose: unpack the request, call another module, return JSON.
Every route except /health needs a Google sign-in (see security.py).
"""

import logging
import os
import tempfile
from typing import NamedTuple

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import db
import embeddings
from agent import generate
from config import ALLOWED_UPLOAD_EXTENSIONS, MAX_MESSAGE_CHARS, MAX_UPLOAD_BYTES
from crypto import KeyCryptoError, decrypt_key, encrypt_key
from embeddings import MemoryFullError
from gemini_client import get_client, is_auth_error
from ingestion import ingest
from security import User, current_user, rate_limit, rate_limit_user

# Full errors go to this log only. Clients get a generic message, because raw
# exception text can leak paths, SQL, or library versions to an attacker.
logger = logging.getLogger("writing_buddy")

app = FastAPI(title="Writing Buddy API")

# Only our extension may call this from a browser. "*" would let any website
# use a visitor's browser to hit the API. The ID is pinned by manifest.json's "key".
app.add_middleware(
    CORSMiddleware,
    allow_origins=["chrome-extension://jemkgjenlakelegokekmoiinelehgdhj"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],

)


class ChatRequest(BaseModel):
    # max_length caps what one request can cost on the user's Gemini bill.
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class GeminiContext(NamedTuple):
    """What a Gemini-spending route needs, resolved once per request."""
    client: object   # built from the user's own key
    owner: str       # the caller's Google account ID: whose chunks to touch


def _db(fn, *args):
    """Run one db.py call; on failure, log it and return a generic 503."""
    try:
        return fn(*args)
    except Exception:
        logger.exception("Database call %s failed", fn.__name__)
        raise HTTPException(
            status_code=503, detail="Your account is unavailable right now. Try again in a moment."
        ) from None


def _decrypt_or_503(stored: str) -> str:
    """Decrypt failure means OUR secret is wrong, which the user can't fix: 503."""
    try:
        return decrypt_key(stored)
    except KeyCryptoError:
        logger.exception("Couldn't decrypt a stored Gemini key")
        raise HTTPException(
            status_code=503, detail="Your saved key can't be used right now. Try again in a moment."
        ) from None


def gemini_context(user: User = Depends(current_user)) -> GeminiContext:
    """Dependency for /chat and /ingest: the user's own key pays, never ours."""
    stored = _db(db.upsert_user, user.id, user.email)
    if not stored:
        # 403, not 401: the extension answers 401 by refreshing sign-in and
        # retrying. Sign-in is fine here; the user just has no key yet.
        raise HTTPException(
            status_code=403,
            detail="Add your Gemini API key in the Writing Buddy side panel to use Buddy.",
        )
    return GeminiContext(client=get_client(_decrypt_or_503(stored)), owner=user.id)


def _rejected_key_response(exc: Exception) -> HTTPException | None:
    """A 403 if Gemini rejected the user's key (fixable by them), else None."""
    if is_auth_error(exc):
        return HTTPException(
            status_code=403,
            detail="Your saved Gemini key was rejected (it may have been revoked). Update it in the side panel.",
        )
    return None


@app.get("/health", dependencies=[Depends(rate_limit)])
def health():
    return {"status": "ok"}


@app.post("/ingest", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
async def ingest_file(
    request: Request,
    file: UploadFile = File(...),
    ctx: GeminiContext = Depends(gemini_context),
):
    """Store an uploaded writing sample as chunks; returns how many."""
    # Cheap early reject. Clients that lie about size hit the streaming cap below.
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large — the limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    # Check the type before anything touches disk.

    suffix = os.path.splitext(file.filename or "")[1].lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}",
        )

    # The readers need a real file with the right extension, so copy to a temp file.
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            # 1MB at a time, so a huge upload can't fill RAM (512MB on Render free).
            received = 0
            while chunk := await file.read(1024 * 1024):
                received += len(chunk)
                if received > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large — the limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                    )
                tmp.write(chunk)

        chunks = ingest(tmp_path)
        added = embeddings.add_chunks(
            chunks,
            owner=ctx.owner,
            source=file.filename or "upload",
            client=ctx.client,
        )

    except HTTPException:
        # Our own rejections (the 413) pass through unchanged.
        raise
    except MemoryFullError as e:
        # 507: user is at their chunk cap. The message is ours, safe to show.
        # `from None` drops the chained error; `from exc` keeps it (ruff B904).
        raise HTTPException(status_code=507, detail=str(e)) from None
    except ValueError:

        logger.exception("Failed to parse upload %r", file.filename)
        raise HTTPException(status_code=400, detail="Could not read that file — is it a valid document?") from None
    except Exception as exc:
        if rejected := _rejected_key_response(exc):
            raise rejected from exc
        logger.exception("Ingest failed for upload %r", file.filename)
        raise HTTPException(status_code=500, detail="Something went wrong storing that file. Try again.") from None
    finally:
        if "tmp_path" in locals() and os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {"filename": file.filename, "chunks_added": added}


@app.post("/chat", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
def chat_endpoint(request: ChatRequest, ctx: GeminiContext = Depends(gemini_context)):
    """Reply in the user's voice. ctx.owner means only their own writing is searched."""
    try:
        reply = generate(request.message, owner=ctx.owner, client=ctx.client)
    except Exception as exc:
        if rejected := _rejected_key_response(exc):
            raise rejected from exc
        # 502: the upstream service (Gemini) failed us.
        logger.exception("Generation failed")
        raise HTTPException(status_code=502, detail="Generation failed. Try again in a moment.") from None
    return {"reply": reply}


@app.delete("/memory", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
def forget_me(user: User = Depends(current_user)):
    """Delete the caller's chunks. No owner parameter, so you can only delete your own."""
    try:
        removed = db.delete_chunks(user.id)
    except Exception:
        logger.exception("Memory deletion failed")
        raise HTTPException(status_code=500, detail="Couldn't clear your data. Try again in a moment.") from None
    return {"deleted_chunks": removed}


@app.get("/me", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
def me(user: User = Depends(current_user)):
    """Create the user on first sign-in. Returns has_key, never the key itself."""
    stored = _db(db.upsert_user, user.id, user.email)
    return {"email": user.email, "has_key": bool(stored)}


class KeyRequest(BaseModel):
    # In the body, not a header or URL: those often end up in access logs.
    key: str = Field(min_length=10, max_length=200)


@app.put("/key", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
def save_key(body: KeyRequest, user: User = Depends(current_user)):
    """Check the key with Gemini (catches typos now), then store it encrypted."""
    key = body.key.strip()
    try:
        # Listing models costs no tokens but still needs a valid key.
        next(iter(get_client(key).models.list()), None)
    except Exception as exc:
        if is_auth_error(exc):
            raise HTTPException(status_code=400, detail="Gemini rejected that key. Check it and paste again.") from None
        logger.exception("Key check failed for a non-auth reason")
        raise HTTPException(status_code=502, detail="Couldn't check the key with Gemini right now. Try again.") from None

    try:
        encrypted = encrypt_key(key)
    except KeyCryptoError:
        logger.exception("Couldn't encrypt a Gemini key")
        raise HTTPException(status_code=503, detail="Couldn't save your key right now. Try again in a moment.") from None

    _db(db.upsert_user, user.id, user.email)   # make sure the row exists first
    _db(db.set_gemini_key, user.id, encrypted)
    return {"has_key": True}


@app.delete("/key", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
def remove_key(user: User = Depends(current_user)):
    """Remove the key. Writing samples stay: they belong to the account."""
    _db(db.set_gemini_key, user.id, None)
    return {"has_key": False}
