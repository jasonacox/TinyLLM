"""
Audit log - an opt-in record of who did what, for operators of shared deployments.

Off by default: with AUDIT_LOG unset, event() returns on its first line, no file
is created, no thread is started and no middleware is installed.

One JSON object per line (JSON Lines):
    {"ts": "...", "event": "prompt", "user": "alice", "session": "...", "addr": "...",
     "model": "...", "chars": 12, "sha256": "..."}

Privacy: prompt and response TEXT is not written unless AUDIT_LOG_CONTENT=true;
by default only its length and SHA-256 are. URLs are reduced to their host, and
exceptions to their class name. Every string is bounded and scrubbed of things
that look like credentials before it is written.

Availability: writes happen on a background thread, never on the event loop. If
the file cannot be written the failure is logged once to the normal log and the
chat carries on (fail-open); events are lost while the disk is failing.

Environment:
    AUDIT_LOG             Path of the audit file. Empty = feature off.
    AUDIT_LOG_CONTENT     true = include prompt/response text (default false).
    AUDIT_MAX_CHARS       Max characters of text kept per event (default 2000).
    AUDIT_RETENTION_DAYS  Rotated daily (UTC); files older than this many days
                          are deleted at rotation (default 90, 0 = keep forever).
"""
# pylint: disable=global-statement

import atexit
import collections
import contextvars
import hashlib
import json
import logging
import logging.handlers
import os
import queue
import re
import sys
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit

from app.core import identity

AUDIT_LOG = os.environ.get("AUDIT_LOG", "").strip()
CONTENT = os.environ.get("AUDIT_LOG_CONTENT", "false").lower() == "true"
MAX_CHARS = max(0, int(os.environ.get("AUDIT_MAX_CHARS", "2000")))
RETENTION_DAYS = max(0, int(os.environ.get("AUDIT_RETENTION_DAYS", "90")))

MAX_FIELD = 256                  # bound for every string that is not prompt/response text
QUEUE_MAX = 20000                # events waiting for the writer; beyond this they are dropped
GONE_MAX = 1024                  # disconnected sessions remembered, so an event that finishes late keeps its user
SECRET_ENV = ("OPENAI_API_KEY", "LITELLM_KEY", "TOKEN", "ALPHA_KEY", "WEAVIATE_AUTH_KEY", "OPENAI_IMAGE_API_KEY")

# Things that must never reach the file even if they show up inside logged text:
# this deployment's own secrets, credential-shaped strings, and URL userinfo/query/fragment.
_OWN_SECRETS = [v for v in (os.environ.get(k, "") for k in SECRET_ENV) if len(v) >= 8]
_CREDENTIAL = re.compile(
    # a name containing one of these words (client_secret, OPENAI_API_KEY, X-Api-Key), then : or =, then its value
    r"(?i)(?<![\w-])(?=[\w-]*(?:authorization|api[_-]?key|token|password|passwd|secret))[\w-]+[\"']?\s*[:=]\s*"
    r"(?:(?:bearer|basic|token)\s+)?(?:\"[^\"]*\"|'[^']*'|\S+)"
    r"|\bbearer\s+[\w.~+/=-]{8,}"
    r"|\bsk-[\w-]{16,}")
_URL = re.compile(r"(?i)\b(https?://)(?:[^\s/?#@]*@)?([^\s?#]*)(?:[?#]\S*)?")

_log = logging.getLogger(__name__)
_queue = queue.Queue(QUEUE_MAX)
_lock = threading.Lock()
_listener = None
_failed = False
_clients = {}                    # the chatbot's session table (for the model); set by install()
_sessions = {}                   # socket.io session id -> caller, captured at connect (used by socket events)
_gone = collections.OrderedDict()   # the same for the last GONE_MAX disconnected sessions
_caller = contextvars.ContextVar("audit_caller", default=None)   # caller of the current HTTP request (used by routes)


class _FileHandler(logging.handlers.TimedRotatingFileHandler):
    """Daily rotating file, created 0600, pruned by age, whose errors never escape."""

    def _open(self):
        return open(self.baseFilename, self.mode, encoding=self.encoding,
                    opener=lambda path, flags: os.open(path, flags, 0o600))

    def getFilesToDelete(self):
        """Rotated files older than the retention period (the stdlib counts files, not days)."""
        folder, base = os.path.split(self.baseFilename)
        cutoff = time.time() - self.backupCount * 86400
        old = []
        for name in os.listdir(folder):
            path = os.path.join(folder, name)
            if name.startswith(base + ".") and self.extMatch.fullmatch(name[len(base) + 1:]) and os.path.getmtime(path) < cutoff:
                old.append(path)
        return old

    def handleError(self, record):
        _fail(sys.exc_info()[1])


def _fail(err):
    """Report an audit failure once in the normal log; never raise."""
    global _failed
    if not _failed:
        _failed = True
        _log.error("Audit log failure - chat continues, audit events are being lost: %r", err)


def _start():
    """Start the writer thread on first use. The file is opened by that thread, not the caller."""
    global _listener
    with _lock:
        if _listener is None:
            handler = _FileHandler(AUDIT_LOG, when="midnight", utc=True, backupCount=RETENTION_DAYS,
                                   encoding="utf-8", delay=True)
            _listener = logging.handlers.QueueListener(_queue, handler)
            _listener.start()


def close():
    """Write out everything queued and close the file. Safe to call at any time; the next event reopens."""
    global _listener
    with _lock:
        listener, _listener = _listener, None
    if listener:
        try:
            listener.stop()
        except queue.Full as err:
            _fail(err)
        for handler in listener.handlers:
            handler.close()


atexit.register(close)


def scrub(text):
    """Remove credentials from a string: own secrets, key=value / Bearer forms, URL userinfo and query."""
    for secret in _OWN_SECRETS:
        text = text.replace(secret, "[redacted]")
    return _CREDENTIAL.sub("[redacted]", _URL.sub(r"\1\2", text))


def _value(value, limit=MAX_FIELD):
    """A field value safe to log: numbers as they are, anything else a bounded, scrubbed string."""
    if isinstance(value, (bool, int, float)) and abs(value) < 2 ** 53:    # not NaN/Infinity (invalid JSON) or a 4000-digit int
        return value
    return scrub(str(value)[:limit + 512])[:limit]     # the slack keeps a secret cut by the bound recognisable


def _host(url):
    """Host (and port) of a URL: the path and query can carry tokens, the host says where the server went."""
    try:
        parts = urlsplit(str(url)[:2048].strip())
        return (parts.hostname or "") + (f":{parts.port}" if parts.port else "")
    except ValueError:
        return ""


def _who(user, peer, forwarded):
    """Caller record for a user name (as app.core.identity sees it), a peer address and an X-Forwarded-For value."""
    who = {"user": user, "addr": peer or ""}
    if identity.trusted_peer(peer) and forwarded:
        who["forwarded_for"] = forwarded.split(",")[-1].strip()    # the hop our proxy saw
    return who


def _from_scope(scope):
    headers, forwarded, peer = {}, [], (scope.get("client") or ("",))[0]
    for key, value in scope.get("headers") or ():
        key, value = key.decode("latin-1").lower(), value.decode("latin-1")
        headers.setdefault(key, value)          # a repeated header: the first one, as identity.from_request reads it
        if key == "x-forwarded-for":
            forwarded.append(value)
    return _who(identity.identify(headers, peer).user, peer, ",".join(forwarded))


class _Middleware:
    """Remember who is making the current HTTP request, so route hooks need no request argument."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            _caller.set(_from_scope(scope))
        await self.app(scope, receive, send)


def install(app, clients):
    """Wire the audit log into the FastAPI app. Does nothing when AUDIT_LOG is unset."""
    global _clients
    if AUDIT_LOG:
        _clients = clients
        app.add_middleware(_Middleware)


def event(name, session_id=None, **fields):
    """Record one event. A no-op when AUDIT_LOG is unset; never raises and never blocks.

    Pass session_id from socket.io handlers: the user is the one who opened that session. Leave it
    out in HTTP routes: the user is the caller of the request, whatever session the request names.
    Special fields: text= (prompt/response: logged as chars + sha256, the text itself only with
    AUDIT_LOG_CONTENT), url= (logged as host only), error= (an exception: logged as its class name)."""
    if not AUDIT_LOG:
        return
    try:
        who = _caller.get() if session_id is None else _sessions.get(session_id) or _gone.get(session_id)
        who = who or {"user": identity.ANONYMOUS, "addr": ""}
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": name, **who,
                  "session": session_id, "model": (_clients.get(session_id) or {}).get("model")}
        text, url, error = fields.pop("text", None), fields.pop("url", None), fields.pop("error", None)
        content = {}
        if text is not None:
            text = str(text)
            fields.update(chars=len(text), sha256=hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest())
            if CONTENT:
                content["text"] = _value(text, MAX_CHARS)
        if url is not None:
            fields["host"] = _host(url)
        if error is not None:
            fields.update(outcome="error", error=type(error).__name__)
            if CONTENT:
                content["detail"] = _value(str(error), MAX_CHARS)
        record.update((k, v) for k, v in fields.items() if record.get(k) is None)     # never over a field set above
        line = json.dumps({**{k: _value(v) for k, v in record.items() if v is not None}, **content})
        if _listener is None:
            _start()
        _queue.put_nowait(logging.makeLogRecord({"msg": line.replace("\x7f", "\\u007f")}))
    except Exception as err:
        _fail(err)


def connect(session_id, environ):
    """A socket.io client connected: remember who it is for the rest of the session."""
    if not AUDIT_LOG:
        return
    try:
        # The peer is asgi.scope's only: engineio's REMOTE_ADDR is a constant 127.0.0.1, which would be a trusted proxy.
        peer = ((environ.get("asgi.scope") or {}).get("client") or (None,))[0]
        _sessions[session_id] = _who(identity.from_environ(environ).user, peer, environ.get("HTTP_X_FORWARDED_FOR"))
    except Exception as err:
        _fail(err)
    event("connect", session_id)


def disconnect(session_id):
    """A socket.io client went away."""
    if AUDIT_LOG:
        event("disconnect", session_id)
        try:
            _gone[session_id] = _sessions.pop(session_id)      # a tool call still running reports after this
            while len(_gone) > GONE_MAX:
                _gone.popitem(last=False)
        except (KeyError, TypeError):
            pass
