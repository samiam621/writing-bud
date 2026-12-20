"""
api.py
======
The HTTP layer. This is how the outside world (your future browser/Docs
extension, or a curl command) talks to the agent.

Design rule: keep this file DUMB. Each endpoint should just
    1. unpack the incoming request,
    2. call the right function from the other files,
    3. return JSON.
No business logic lives here — that's in ingestion.py / embeddings.py / agent.py.
If you ever swap FastAPI for something else, only this file changes.

Endpoints:
    POST /ingest        - upload a writing sample; store it in memory   (sign-in required)
    POST /chat          - get back text in the user's voice             (sign-in required)
    DELETE /memory      - delete the caller's stored writing            (sign-in required)
    GET  /me            - who am I, and do I have a key saved?          (sign-in required)
    PUT  /key           - check + save the user's Gemini key, encrypted (sign-in required)
    DELETE /key         - remove the saved key (back to the free tier)  (sign-in required)
    GET  /health        - is the server up? (open, but rate-limited)

Every endpoint is rate-limited per client IP. Everything except /health needs
"Authorization: Bearer <Google token>"; that proves who the caller is, and
their Google account ID decides whose data they can touch. The guards live in
security.py; the limits live in config.py.

The `app` object defined here is what main.py launches.
"""

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from typing import NamedTuple

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import db
from agent import generate
from config import ALLOWED_UPLOAD_EXTENSIONS, FREE_DAILY_REQUESTS, MAX_MESSAGE_CHARS, MAX_UPLOAD_BYTES
from crypto import KeyCryptoError, decrypt_key, encrypt_key
from embeddings import MemoryFullError, memory

# BYOK: the cached client factory and the "was it the key's fault?" test.
from gemini_client import get_client, is_auth_error

# The three building blocks. Note we import the SHARED `memory` instance so
# every request reads/writes the same FAISS index.
from ingestion import ingest

# The guards (see security.py) and the limits they enforce (see config.py).
from security import User, current_user, rate_limit, rate_limit_user

# Errors get logged HERE, in full, with tracebacks — and only here. What goes
# back over HTTP is a generic message. str(some_exception) from pypdf/faiss/
# genai can contain absolute paths, library versions, and stack context: free
# reconnaissance for an attacker probing the API with malformed input. The
# rule: the log gets the truth, the client gets a category.
logger = logging.getLogger("writing_buddy")

# Startup/shutdown hook. Code before `yield` runs once, when the server
# starts accepting requests; code after would run at shutdown. Loading the
# saved memory HERE (not in main.py) matters for deployment: Render starts
# the app with `uvicorn api:app ...`, which never executes main.py — if the
# load lived there, production would boot with an empty index every time.
@asynccontextmanager
async def lifespan(app: FastAPI):
    memory.load()
    print(f"Loaded memory: {memory.index.ntotal} chunks ready.")
    yield

# Create the application object. The title shows up in the auto-generated
# docs at http://127.0.0.1:8000/docs — a free UI for testing your endpoints.
app = FastAPI(title="Writing Buddy API", lifespan=lifespan)

# ---------------------------------------------------------------------------
# CORS — let the browser extension / other origins call this API
# ---------------------------------------------------------------------------
# The Chrome extension and any browser-based frontend run on a different origin
# than this server, so the browser blocks their requests unless we explicitly
# allow them. allow_origins=["*"] is the permissive dev setting; tighten it to
# your extension's origin (e.g. "chrome-extension://<id>") for production.

app.add_middleware(
    CORSMiddleware,
    allow_origins=["chrome-extension://bnfciedoefenhafalekgnahaijcodmkp"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],

)


# ---------------------------------------------------------------------------
# Request body shapes (Pydantic models)
# ---------------------------------------------------------------------------
# FastAPI uses these to automatically parse + validate incoming JSON. If a
# request is missing "message" or sends the wrong type, FastAPI rejects it
# with a clear error before your code even runs.
class ChatRequest(BaseModel):
    # min_length stops empty spam; max_length caps what one request can cost —
    # without it, a 2MB message becomes a 2MB Gemini prompt on your bill.
    # Pydantic enforces both and returns a 422 before our code ever runs.
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


# ---------------------------------------------------------------------------
# Who pays for a request: the user's saved key, or ours (the free tier)
# ---------------------------------------------------------------------------
class GeminiContext(NamedTuple):
    """Everything downstream code needs to know about the caller's key,
    resolved ONCE per request by gemini_context() below."""
    client: object   # the genai client to bill this request's Gemini calls to
    owner: str       # whose chunks to read/write: the caller's Google account ID
    user_supplied: bool  # True when the user's own key pays


def _db(fn, *args):
    """
    Run one db.py call. If the database is down or misconfigured, log the
    real error and give the client a generic 503.

    Why a helper: four routes talk to the database, and they should all fail
    the same way. A raw psycopg error can contain the database host name or
    SQL, which is free information for an attacker, so it never leaves the log.
    """
    try:
        return fn(*args)
    except Exception:
        logger.exception("Database call %s failed", fn.__name__)
        raise HTTPException(
            status_code=503, detail="Your account is unavailable right now. Try again in a moment."
        ) from None


def _decrypt_or_503(stored: str) -> str:
    """Decrypt a stored key. A failure means OUR secret is wrong or missing
    (see crypto.py), which the user can't fix, so it's a 503, not a 401."""
    try:
        return decrypt_key(stored)
    except KeyCryptoError:
        logger.exception("Couldn't decrypt a stored Gemini key")
        raise HTTPException(
            status_code=503, detail="Your saved key can't be used right now. Try again in a moment."
        ) from None


def gemini_context(user: User = Depends(current_user)) -> GeminiContext:
    """
    FastAPI dependency for routes that spend Gemini quota (/chat, /ingest).
    Decides who PAYS. Whose DATA is used is always the signed-in account.

      - User saved a key  -> decrypt it here, right before the Gemini call,
                             and the user's own quota pays. No daily cap.
      - No saved key      -> free tier: OUR key pays, so count the request
                             and refuse once today's cap is used up.

    The decrypted key goes straight into the client and is never logged,
    stored, or sent back to the browser.

    Note the count happens BEFORE the work, so a request that later fails
    still counts. That's deliberate: counting after would let a script fire
    many requests at once and have them all pass the check.
    """
    stored = _db(db.upsert_user, user.id, user.email)
    if stored:
        return GeminiContext(client=get_client(_decrypt_or_503(stored)), owner=user.id, user_supplied=True)

    used_today = _db(db.count_request, user.id)
    if used_today > FREE_DAILY_REQUESTS:
        # 429 = "too many requests". The message is the prompt to bring a key.
        raise HTTPException(
            status_code=429,
            detail=(
                f"You've used today's {FREE_DAILY_REQUESTS} free requests. "
                "Add your own Gemini key in the Writing Buddy side panel to keep going."
            ),
        )
    return GeminiContext(client=get_client(None), owner=user.id, user_supplied=False)


def _rejected_key_response(exc: Exception, ctx: GeminiContext) -> HTTPException | None:
    """
    If `exc` is Gemini rejecting a USER-supplied key, return the 401 the
    caller should raise; otherwise None (meaning: not the key's fault, let
    the endpoint's normal error handling run).

    Only fires for user-supplied keys on purpose: if the SERVER key is bad,
    that's our misconfiguration — the client can't fix it, so they should
    see the generic 5xx, and the truth goes to the log as always.
    """
    if ctx.user_supplied and is_auth_error(exc):
        return HTTPException(
            status_code=401,
            detail="Your saved Gemini key was rejected (it may have been revoked). Update it in the side panel.",
        )
    return None


# ---------------------------------------------------------------------------
# GET /health  — a heartbeat
# ---------------------------------------------------------------------------
# Open to everyone, so it reveals nothing beyond "up". (It used to show the
# total chunk count to holders of the shared key; that key is gone.)
@app.get("/health", dependencies=[Depends(rate_limit)])
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# POST /ingest  — upload a writing sample
# ---------------------------------------------------------------------------
@app.post("/ingest", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
async def ingest_file(
    request: Request,
    file: UploadFile = File(...),
    ctx: GeminiContext = Depends(gemini_context),
):
    """
    Receives an uploaded file, turns it into chunks, and stores them.
    Returns how many chunks were stored.
    """
    # Fast reject when the client declares its size up front. Honest clients
    # always send Content-Length; liars are caught by the streaming cap below.
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large — the limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    # Validate the file type BEFORE writing anything to disk.

    suffix = os.path.splitext(file.filename or "")[1].lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}",
        )

    # UploadFile is a stream, not a path. ingestion.read_file() wants a real
    # file on disk (and needs the right extension to pick its reader), so we
    # write the upload to a temp file first, preserving the original extension.
    try:
        # delete=False so the file stays on disk after this block; we remove it
        # ourselves in `finally` once ingestion has read it.
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            # Copy the upload to disk 1MB at a time, counting as we go, and
            # abort the moment the running total crosses the cap. At no point
            # is more than 1MB of the upload in RAM — a deliberately huge POST
            # can no longer OOM the process (Render free tier: 512MB total).
            received = 0
            while chunk := await file.read(1024 * 1024):
                received += len(chunk)
                if received > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large — the limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                    )
                tmp.write(chunk)

        chunks = ingest(tmp_path)          # read + clean + chunk
        added = memory.add_chunks(
            chunks,
            owner=ctx.owner,
            source=file.filename or "upload",
            client=ctx.client,
        )
        memory.save()                      # persist so it survives a restart

    except HTTPException:
        # Our own deliberate rejections (e.g. the 413 size cap above) — let
        # them pass through untouched instead of being re-wrapped below.
        raise
    except MemoryFullError as e:
        # The index is at MAX_TOTAL_CHUNKS. 507 "Insufficient Storage" — and
        # this message is ours (written in embeddings.py), safe to show.
        #
        # "from None" (here and below): raising inside an except makes Python
        # attach the original error to the new one. We say which we mean:
        # `from None` = "already handled or logged, drop it";
        # `from exc`  = "keep it, it's the real cause". Ruff rule B904 makes us choose.
        raise HTTPException(status_code=507, detail=str(e)) from None
    except ValueError:

        logger.exception("Failed to parse upload %r", file.filename)
        raise HTTPException(status_code=400, detail="Could not read that file — is it a valid document?") from None
    except Exception as exc:
        # A rejected USER key is the one failure the caller can actually fix,
        # so it gets its own clear 401 instead of the generic 500 below.
        if rejected := _rejected_key_response(exc, ctx):
            raise rejected from exc
        # Anything else (faiss, the embedding API, disk) — same rule: full
        # traceback to the log, a generic 500 to the client.
        logger.exception("Ingest failed for upload %r", file.filename)
        raise HTTPException(status_code=500, detail="Something went wrong storing that file. Try again.") from None
    finally:
        # Always clean up the temp file, even if something above failed.
        if "tmp_path" in locals() and os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {"filename": file.filename, "chunks_added": added}


# ---------------------------------------------------------------------------
# POST /chat  — get a reply in the user's voice
# ---------------------------------------------------------------------------
@app.post("/chat", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
def chat_endpoint(request: ChatRequest, ctx: GeminiContext = Depends(gemini_context)):
    """
    Takes {"message": "..."} and returns {"reply": "..."}.

    All the real work — retrieving style chunks and calling Gemini — happens
    inside agent.generate(). This endpoint just hands the message over and
    wraps the result in JSON.

    `ctx` decides which key pays and whose chunks are searched. Passing
    ctx.owner (the caller's Google account ID) is the isolation guarantee:
    a user's request can only ever search their own writing.
    """
    try:
        reply = generate(request.message, owner=ctx.owner, client=ctx.client)
    except Exception as exc:
        # A rejected USER key gets a clear, fixable 401 (see the helper).
        if rejected := _rejected_key_response(exc, ctx):
            raise rejected from exc
        # Same policy as /ingest: the full error (often a genai exception
        # that names models, quotas, or internals) goes to the log; the
        # client gets a category. 502 = "the upstream service failed us."
        logger.exception("Generation failed")
        raise HTTPException(status_code=502, detail="Generation failed. Try again in a moment.") from None
    return {"reply": reply}


# ---------------------------------------------------------------------------
# DELETE /memory  — "forget me": clear the caller's stored writing
# ---------------------------------------------------------------------------
@app.delete("/memory", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
def forget_me(user: User = Depends(current_user)):
    """
    Deletes every chunk stored under the caller's Google account and reports
    the count.

    Why this is safe: the account ID comes from a token Google verified, not
    from anything the caller typed. There's no "owner" parameter, so a
    request can only ever delete the caller's own data.

    It doesn't need a Gemini key: the vectors are rebuilt from the local FAISS
    index, so no Gemini call is made. That's why it asks for current_user and
    not gemini_context (which would wrongly demand a key).

    Returns {"deleted_chunks": N}. N=0 (a clean 200) when the user had nothing
    stored: deleting twice is not an error.
    """
    try:
        removed = memory.delete_owner(user.id)
    except Exception:
        # delete_owner rebuilds the index and writes to disk; a failure there
        # (faiss, or the filesystem) is ours, not the caller's. Full traceback
        # to the log, a generic category to the client — same policy as above.
        logger.exception("Memory deletion failed")
        raise HTTPException(status_code=500, detail="Couldn't clear your data. Try again in a moment.") from None
    return {"deleted_chunks": removed}


# ---------------------------------------------------------------------------
# GET /me  — what the side panel needs to draw itself
# ---------------------------------------------------------------------------
@app.get("/me", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
def me(user: User = Depends(current_user)):
    """
    Creates the user's row on first sign-in and tells the panel whether a key
    is saved. Returns has_key (true/false), never the key itself: once saved,
    the key never travels back to the browser.
    """
    stored = _db(db.upsert_user, user.id, user.email)
    return {"email": user.email, "has_key": bool(stored), "free_requests_per_day": FREE_DAILY_REQUESTS}


# ---------------------------------------------------------------------------
# PUT /key  — save (or replace) the user's own Gemini key
# ---------------------------------------------------------------------------
class KeyRequest(BaseModel):
    # In the JSON body, not a header or URL: bodies aren't written to access
    # logs, headers and URLs often are. Length limits keep junk out cheaply.
    key: str = Field(min_length=10, max_length=200)


@app.put("/key", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
def save_key(body: KeyRequest, user: User = Depends(current_user)):
    """
    Check the key with Gemini, then store it ENCRYPTED.

    Checked first so a typo is caught now, at paste time, not later in the
    middle of a request. The check lists the models the key can see: no
    tokens are generated, but Gemini still has to accept the key to answer.
    """
    key = body.key.strip()
    try:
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


# ---------------------------------------------------------------------------
# DELETE /key  — remove the saved key (back to the free tier)
# ---------------------------------------------------------------------------
@app.delete("/key", dependencies=[Depends(rate_limit), Depends(rate_limit_user)])
def remove_key(user: User = Depends(current_user)):
    """Writing samples are untouched: they belong to the account, not the key."""
    _db(db.set_gemini_key, user.id, None)
    return {"has_key": False}
