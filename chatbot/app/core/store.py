"""
Per-user conversation storage - conversations survive a restart or a reconnect.

Off by default: with STORE_DB unset nothing is read, written or routed and the
chatbot behaves exactly as before (conversations live in memory per socket).

Set STORE_DB to a SQLite file to save each signed-in user's conversation after
every completed exchange, restore their most recent one when they connect, and
serve list / fetch / export / delete endpoints under /conversations.

Who is "the user": app.core.identity (a name asserted by a trusted reverse
proxy). Anonymous callers are never persisted and can read nothing - there is
no shared "anonymous" bucket for strangers to leak into each other through.

Design notes:
  * One short-lived connection per call. Every call runs in a worker thread
    (asyncio.to_thread) and sqlite3 connections are bound to the thread that
    made them, so a shared connection would need a lock around every use and
    would have to be rebuilt after any error. Opening is cheap next to an LLM
    round trip, WAL lets readers run beside the single writer, and a broken or
    locked database cannot poison later calls.
  * Append-only. A save only ever adds messages to a conversation whose stored
    messages are a prefix of the live context; anything else (/reset, a context
    trimmed for length, a second browser tab) starts a new conversation rather
    than rewriting an old one.
  * Images are not stored: only the text of a turn is kept (base64 images would
    dominate the file), so a restored conversation has no pictures in it.
  * Every statement is parameterised and every read or delete names the owner
    in SQL; a conversation id that belongs to someone else does not exist.
  * Storage never breaks a chat: a missing, locked or corrupt database is
    logged and the conversation carries on in memory.

Environment:
    STORE_DB              Path of the SQLite file. Empty = feature off.
    STORE_RETENTION_DAYS  Conversations not updated for this many days are no
                          longer served and are deleted on the next write
                          (default 0 = keep forever).
"""
import asyncio
import logging
import os
import secrets
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, HTTPException, Request, Response

from app.core import identity

STORE_DB = os.environ.get("STORE_DB", "").strip()
STORE_RETENTION_DAYS = float(os.environ.get("STORE_RETENTION_DAYS", "") or 0)

SCHEMA_VERSION = 1
BUSY_SECONDS = 2.0          # how long a call waits for another writer before giving up
TITLE_LENGTH = 80

SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, title TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS conversations_owner ON conversations (owner, updated);
CREATE INDEX IF NOT EXISTS conversations_updated ON conversations (updated);
CREATE TABLE IF NOT EXISTS messages (
    conversation_id TEXT NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    seq INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, created REAL NOT NULL,
    PRIMARY KEY (conversation_id, seq)) WITHOUT ROWID;
INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', '1');
COMMIT;
"""

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/conversations")
_INIT_LOCK = threading.Lock()


def enabled() -> bool:
    """True when a database file is configured."""
    return bool(STORE_DB)


#
# Blocking SQLite layer - call these through asyncio.to_thread
#

def _connect():
    """Open the database, creating the file (owner-only) and the schema on first use."""
    if not os.path.exists(STORE_DB):
        os.close(os.open(STORE_DB, os.O_CREAT | os.O_WRONLY, 0o600))
    db = sqlite3.connect(STORE_DB, timeout=BUSY_SECONDS, isolation_level=None)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA secure_delete=ON")           # erased text is overwritten, not just unlinked
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'meta'").fetchone():
            with _INIT_LOCK:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(SCHEMA)
        version = db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if not version or version[0] != str(SCHEMA_VERSION):
            raise sqlite3.DatabaseError("unsupported schema version")
    except BaseException:
        db.close()
        raise
    return db


@contextmanager
def _txn(write=False):
    """One connection, one transaction: committed on success, rolled back on error, always closed."""
    with closing(_connect()) as db:
        with db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db


def _cutoff(now):
    """Conversations last updated before this time are past retention."""
    return now - STORE_RETENTION_DAYS * 86400 if STORE_RETENTION_DAYS > 0 else 0.0


def _text(value) -> str:
    """Anything as text SQLite will accept (lone surrogates from hostile JSON are replaced)."""
    return str("" if value is None else value).encode("utf-8", "replace").decode("utf-8")


def _row(message) -> tuple:
    """(role, content) of a context entry. An image turn keeps its text and drops the base64."""
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(x.get("text", "") for x in content if isinstance(x, dict))
    return (_text(message.get("role"))[:32], _text(content))


def _select(db, owner, now, cid=None):
    """The owner's unexpired conversations, newest first. Every read goes through this owner filter."""
    sql = "SELECT id, title, created, updated FROM conversations WHERE owner = ? AND updated >= ?"
    args = [owner, _cutoff(now)]
    if cid is not None:
        sql += " AND id = ?"
        args.append(cid)
    rows = db.execute(sql + " ORDER BY updated DESC, rowid DESC", args).fetchall()
    return [{"id": r[0], "title": r[1], "created": r[2], "updated": r[3]} for r in rows]


def _messages(db, owner, cid):
    rows = db.execute("SELECT m.seq, m.role, m.content, m.created FROM messages m "
                      "JOIN conversations c ON c.id = m.conversation_id "
                      "WHERE c.owner = ? AND c.id = ? ORDER BY m.seq", (owner, cid)).fetchall()
    return [{"seq": r[0], "role": r[1], "content": r[2], "created": r[3]} for r in rows]


def save_messages(owner, cid, messages, title="", now=None):
    """Store a snapshot of a conversation and return (conversation id, leading messages left out).

    Appends when the stored messages are a prefix of the snapshot, otherwise starts a new
    conversation. If `cid` was deleted meanwhile (the user erased it from another tab) only the
    latest exchange is kept, so erased text is never written back."""
    now = now or time.time()
    rows = [_row(m) for m in messages]
    skipped = 0
    if not rows:
        return cid, skipped
    with _txn(write=True) as db:
        db.execute("DELETE FROM conversations WHERE updated < ?", (_cutoff(now),))      # retention
        known = cid and _select(db, owner, now, cid)
        stored = [(m["role"], m["content"]) for m in _messages(db, owner, cid)] if known else []
        if cid and not known:
            skipped = max(len(rows) - 2, 0)
            rows = rows[skipped:]
        if not known or rows[:len(stored)] != stored:
            cid, stored = secrets.token_hex(16), []
            db.execute("INSERT INTO conversations (id, owner, title, created, updated) VALUES (?, ?, '', ?, ?)",
                       (cid, owner, now, now))
        db.executemany("INSERT INTO messages (conversation_id, seq, role, content, created) VALUES (?, ?, ?, ?, ?)",
                       [(cid, seq, role, content, now) for seq, (role, content) in enumerate(rows) if seq >= len(stored)])
        db.execute("UPDATE conversations SET updated = ?, title = CASE WHEN title = '' THEN ? ELSE title END "
                   "WHERE owner = ? AND id = ?", (now, " ".join(_text(title).split())[:TITLE_LENGTH], owner, cid))
    return cid, skipped


def list_conversations(owner, now=None):
    with _txn() as db:
        return _select(db, owner, now or time.time())


def get_conversation(owner, cid, now=None):
    """One conversation with its messages, or None when it is not this owner's (or does not exist)."""
    with _txn() as db:
        found = _select(db, owner, now or time.time(), cid)
        return dict(found[0], messages=_messages(db, owner, cid)) if found else None


def latest(owner, now=None):
    """The owner's most recently updated conversation with its messages, or None."""
    with _txn() as db:
        found = _select(db, owner, now or time.time())
        return dict(found[0], messages=_messages(db, owner, found[0]["id"])) if found else None


def export_all(owner, now=None):
    """Everything stored for the owner, oldest conversation first."""
    with _txn() as db:
        found = _select(db, owner, now or time.time())
        return {"owner": owner, "conversations": [dict(c, messages=_messages(db, owner, c["id"])) for c in reversed(found)]}


def delete_conversations(owner, cid=None):
    """Delete one conversation, or all of the owner's when cid is None. Returns how many were deleted."""
    with _txn(write=True) as db:
        if cid is None:
            return db.execute("DELETE FROM conversations WHERE owner = ?", (owner,)).rowcount
        return db.execute("DELETE FROM conversations WHERE owner = ? AND id = ?", (owner, cid)).rowcount


#
# Socket session hooks (called from app.api.routes) - these never raise
#

def _same_site(environ) -> bool:
    """False for a socket opened by another web site. The socket.io server accepts any Origin, and
    a hostile page riding the user's proxy login must not be handed their saved conversation."""
    if environ.get("HTTP_SEC_FETCH_SITE", "same-origin") not in ("same-origin", "none"):
        return False
    if "j" in parse_qs(environ.get("QUERY_STRING", "")):
        return False                                    # JSONP polling: a <script> tag sends no Origin to check
    origin = environ.get("HTTP_ORIGIN")
    if not origin:
        return True
    host = environ.get("HTTP_HOST", "").lower()
    return bool(host) and urlsplit(origin).netloc.lower() == host


async def restore(session, environ):
    """On connect: remember who owns this session and load their most recent conversation into it."""
    if not enabled():
        return
    try:
        who = identity.from_environ(environ)
        if not who.authenticated:
            return                                      # anonymous: nothing is stored, nothing is restored
        if not _same_site(environ):
            logger.warning("store: socket Origin does not match Host - not storing this session")
            return
        session["store_owner"] = who.user
        session["store_start"] = len(session["context"])            # entries before this are the base prompt
        recent = await asyncio.to_thread(latest, who.user)
        if recent:
            session["store_id"] = recent["id"]
            session["context"].extend({"role": m["role"], "content": m["content"]} for m in recent["messages"])
            session["store_note"] = (f"[Restored your last conversation ({len(recent['messages'])} messages)"
                                     " - /reset starts a new one]")
    except Exception as err:
        logger.warning("store: restore failed, starting a fresh conversation: %s: %s", type(err).__name__, err)


async def save(session):
    """After a completed exchange: persist the session's conversation. Returns a one-time notice
    for the user (set by restore) or None."""
    owner = session.get("store_owner")
    if not owner:
        return None
    try:
        context = session["context"]
        if session.get("store_list") is not context:                # first save, or the context was replaced
            session["store_list"], session["store_skip"] = context, session["store_start"]
            if session.get("store_erased"):                         # a trimmed copy may still hold erased turns
                session["store_skip"] = max(session["store_start"], len(context) - 2)
        messages = context[session["store_skip"]:]                  # a copy: the worker never sees a live list
        typed = messages[-2].get("content") if session.get("visible") and len(messages) > 1 else ""
        session["store_id"], skipped = await asyncio.to_thread(
            save_messages, owner, session.get("store_id"), messages, typed if isinstance(typed, str) else "")
        session["store_skip"] += skipped
        session["store_erased"] = session.get("store_erased") or skipped > 0
    except Exception as err:
        logger.warning("store: save failed, conversation continues in memory: %s: %s", type(err).__name__, err)
    return session.pop("store_note", None)


#
# HTTP endpoints - each one is scoped to the caller's own conversations
#

async def _mine(request, call, *args):
    """Run a blocking store call for the signed-in caller, off the event loop."""
    who = identity.from_request(request)
    if not enabled() or not who.authenticated:
        raise HTTPException(status_code=403, detail="Conversation storage requires a signed-in user")
    try:
        return await asyncio.to_thread(call, who.user, *args)
    except Exception as err:
        logger.warning("store: %s failed: %s: %s", call.__name__, type(err).__name__, err)
        raise HTTPException(status_code=503, detail="Conversation storage is unavailable") from err


@router.get("")
async def conversations_list(request: Request):
    return await _mine(request, list_conversations)


@router.get("/export")
async def conversations_export(request: Request, response: Response):
    response.headers["Content-Disposition"] = 'attachment; filename="conversations.json"'
    return dict(await _mine(request, export_all), exported=time.time())


@router.delete("")
async def conversations_delete_all(request: Request):
    return {"deleted": await _mine(request, delete_conversations)}


@router.get("/{cid}")
async def conversations_get(request: Request, cid: str):
    found = await _mine(request, get_conversation, cid)
    if not found:
        raise HTTPException(status_code=404, detail="Not Found")
    return found


@router.delete("/{cid}")
async def conversations_delete(request: Request, cid: str):
    if not await _mine(request, delete_conversations, cid):
        raise HTTPException(status_code=404, detail="Not Found")
    return {"deleted": 1}
