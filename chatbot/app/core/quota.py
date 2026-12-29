"""
Per-user quotas and model policy - keep one user of a shared chatbot from
using up the GPU or an API budget for everyone.

Off by default: with none of the variables below set, every hook in this file
returns straight away and the chatbot behaves exactly as it did before.

Environment (unset, empty or 0 = no limit):
    QUOTA_REQUESTS_PER_MINUTE  Chat messages per user per minute (token bucket).
    QUOTA_TOKENS_PER_DAY       LLM tokens per user per UTC day.
    QUOTA_IMAGES_PER_DAY       /image generations per user per UTC day.
    QUOTA_EXEMPT_GROUPS        Comma separated identity groups with no quotas.
    MODEL_ALLOW                Comma separated model names or globs (*, ?, [..])
                               users may see and switch to. Unset = all models.

Who is "a user": the name asserted by the identity proxy (see identity.py).
Without one (identity off, or an anonymous caller) the client address is used,
which is weak: everyone behind one NAT or proxy shares a budget, and somebody
who can change address gets a fresh one. X-Forwarded-For is believed only when
the connection comes from an address in TRUSTED_PROXIES.

Why a token bucket for the per-minute limit: it needs two numbers per user (a
sliding window keeps one timestamp per request), it has no burst at a window
boundary, and it can say exactly how long to wait. A user may send up to the
limit at once, then one more every 60/limit seconds.

Daily budgets reset at 00:00 UTC. The token budget is checked before a request
and charged after the reply, so the reply that crosses the line is delivered.
Tokens are the API "usage" figure when the stream carries one, otherwise an
estimate of one token per 4 characters of the text sent and received.

NOTE: counters live in the memory of this process. They are lost on restart,
and several replicas each count on their own (N replicas = N times the limit).
A multi-replica deployment needs shared state; the upgrade path is to keep the
Limits counters in Redis (INCR + EXPIRE per user key). Not built here.
"""
import fnmatch
import ipaddress
import math
import os
import threading
import time
from collections import OrderedDict

from app.core import identity

MINUTE = 60
DAY = 86400
MAX_USERS = 10000               # callers tracked at once; beyond it the least recently seen is forgotten
MAX_HOPS = 16                   # X-Forwarded-For entries examined
CHARS_PER_TOKEN = 4             # estimate used when the API reports no usage


def _limit(name) -> int:
    """A non-negative integer setting. A bad value stops startup rather than silently meaning 'no limit'."""
    raw = os.environ.get(name, "").strip() or "0"
    if not raw.isdecimal():
        raise ValueError(f"{name} must be a whole number, 0 or more (got {raw!r})")
    return int(raw)


def _names(name) -> tuple:
    """A comma separated setting as a tuple of non-empty entries."""
    return tuple(x.strip() for x in os.environ.get(name, "").split(",") if x.strip())


class _User:
    """Counters for one caller."""
    __slots__ = ("bucket", "stamp", "day", "tokens", "images")

    def __init__(self, bucket, stamp, day):
        self.bucket, self.stamp, self.day, self.tokens, self.images = bucket, stamp, day, 0, 0


class Limits:
    """In-process quota counters. One lock guards them and is never held across an await or any I/O,
    so they are safe from the event loop and from worker threads alike. `clock` returns epoch seconds."""

    def __init__(self, per_minute=0, tokens_per_day=0, images_per_day=0, clock=time.time, max_users=MAX_USERS):
        self.per_minute = per_minute
        self.tokens_per_day = tokens_per_day
        self.images_per_day = images_per_day
        self.clock = clock
        self.max_users = max_users
        self._users = OrderedDict()             # key -> _User, least recently seen first
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return bool(self.per_minute or self.tokens_per_day or self.images_per_day)

    def __len__(self):
        return len(self._users)

    def _user(self, key, now) -> _User:
        """Counters for `key` (lock held). Memory stays bounded: idle callers are dropped as new ones
        arrive, and at max_users the least recently seen caller is forgotten (its counters start over)."""
        users, day = self._users, int(now // DAY)
        user = users.get(key)
        if user is None:
            while users:
                oldest = next(iter(users.values()))
                if oldest.day == day or now - oldest.stamp < MINUTE:
                    break                       # still has a daily count or a part-filled bucket to remember
                users.popitem(last=False)
            while len(users) >= self.max_users:
                users.popitem(last=False)
            user = users[key] = _User(float(self.per_minute), now, day)
        else:
            users.move_to_end(key)
        if user.day != day:                     # first sight since 00:00 UTC
            user.day, user.tokens, user.images = day, 0, 0
        return user

    @staticmethod
    def _midnight(now) -> str:
        left = DAY - int(now % DAY)
        return f"It resets at 00:00 UTC, in {left // 3600}h {left % 3600 // 60:02d}m."

    def check(self, key, kind="request") -> str:
        """Count one "request" or "image" for `key`. Returns "" when allowed, otherwise the reason,
        in words for the user, and nothing is counted."""
        now = self.clock()
        with self._lock:
            user = self._user(key, now)
            if kind == "image":
                if self.images_per_day and user.images >= self.images_per_day:
                    return f"Daily image limit reached ({self.images_per_day} per day). {self._midnight(now)}"
                user.images += 1
                return ""
            if self.tokens_per_day and user.tokens >= self.tokens_per_day:
                return (f"Daily token budget used up ({user.tokens} of {self.tokens_per_day} tokens). "
                        f"{self._midnight(now)} Your conversation is kept.")
            if self.per_minute:
                rate = self.per_minute / MINUTE
                user.bucket = min(self.per_minute, user.bucket + max(0.0, now - user.stamp) * rate)
                user.stamp = now
                if user.bucket < 1 - 1e-9:
                    wait = max(1, math.ceil((1 - user.bucket) / rate - 1e-9))
                    return (f"Slow down: the limit is {self.per_minute} messages per minute. "
                            f"Try again in {wait} seconds. Your conversation is kept.")
                user.bucket -= 1
            return ""

    def add_tokens(self, key, count):
        """Charge `count` tokens to today's budget for `key`."""
        now = self.clock()
        with self._lock:
            self._user(key, now).tokens += count


LIMITS = Limits(_limit("QUOTA_REQUESTS_PER_MINUTE"), _limit("QUOTA_TOKENS_PER_DAY"), _limit("QUOTA_IMAGES_PER_DAY"))
EXEMPT_GROUPS = frozenset(_names("QUOTA_EXEMPT_GROUPS"))
MODEL_ALLOW = _names("MODEL_ALLOW")


#
# Who is calling
#

def _bucket_address(text):
    """An address in the form quotas are keyed on, or None if it is not one. IPv6 is cut to its /64,
    since one host normally has a whole /64 to pick addresses from."""
    try:
        addr = ipaddress.ip_address(str(text).strip())
    except ValueError:
        return None
    if addr.version == 6:
        addr = addr.ipv4_mapped or ipaddress.IPv6Address(int(addr) >> 64 << 64)
    return str(addr)


def _headers(environ) -> dict:
    """Request headers by their exact lower-case name, from the ASGI scope. Never the environ's HTTP_* keys:
    engineio makes those by turning '-' into '_', which merges a client's own X_Forwarded_For, X_Forwarded_User
    or X_Forwarded_Groups into the value a proxy set (a proxy replaces only the name spelled with hyphens)."""
    headers = {}
    for pair in (environ.get("asgi.scope") or {}).get("headers") or ():
        try:
            name, value = pair[0].decode("latin-1").lower(), pair[1].decode("latin-1")
        except (AttributeError, IndexError, KeyError, TypeError):
            continue
        headers[name] = f"{headers[name]},{value}" if name in headers else value
    return headers


def _peer(environ) -> str:
    """The connecting address. Never REMOTE_ADDR: engineio sets it to a constant 127.0.0.1."""
    client = (environ.get("asgi.scope") or {}).get("client") or ()
    return str((client[0] if client else "") or "")


def client_address(environ) -> str:
    """The client address for a socket.io environ. X-Forwarded-For is read only when the peer is a
    trusted proxy, from the right, stopping at the first hop that is not itself a trusted proxy."""
    peer = _peer(environ)
    if identity.trusted_peer(peer):
        for hop in reversed(_headers(environ).get("x-forwarded-for", "").split(",")[-MAX_HOPS:]):
            if not identity.trusted_peer(hop):
                peer = hop if _bucket_address(hop) else peer    # junk in the header: fall back to the proxy
                break
    return _bucket_address(peer) or "unknown"


def caller(environ):
    """The key quotas are counted under for a socket.io environ, or None for a member of an exempt group."""
    environ = environ if isinstance(environ, dict) else {}
    who = identity.identify(_headers(environ), _peer(environ))
    if who.authenticated:
        return None if EXEMPT_GROUPS.intersection(who.groups) else f"user:{who.user}"
    return f"addr:{client_address(environ)}"


#
# Hooks called from app/api/routes.py
#

async def blocked(sio, session_id, kind="request") -> bool:
    """True when this caller is over a limit; the reason has then been sent to their chat window and
    the handler should return without doing the work. Always False when no quota is set."""
    if not LIMITS.active:
        return False
    key = caller(sio.get_environ(session_id))
    reason = LIMITS.check(key, kind) if key else ""
    if reason:
        await sio.emit('update', {'update': f"[{reason}]", 'voice': 'user'}, room=session_id)
    return bool(reason)


def count_tokens(messages, completion, usage=None) -> int:
    """Tokens for one exchange: the API usage total when there is a sane one, else the estimate
    (text only - attached images are not counted)."""
    total = getattr(usage, "total_tokens", None)
    if isinstance(total, int) and not isinstance(total, bool) and total > 0:
        return total
    chars = len(completion) if isinstance(completion, str) else 0
    for message in messages if isinstance(messages, list) else ():
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            chars += sum(len(str(part.get("text", ""))) for part in content if isinstance(part, dict))
    return math.ceil(chars / CHARS_PER_TOKEN)


def metered(sio, session_id, stream, messages):
    """Wrap a reply stream so it is charged to the caller's daily token budget when the loop reading it ends,
    however it ends: read to the end, cut short, or abandoned because the client disconnected mid-reply (the
    caller is looked up here, while the socket still exists). Returns `stream` itself without QUOTA_TOKENS_PER_DAY."""
    key = caller(sio.get_environ(session_id)) if LIMITS.tokens_per_day and stream else None
    return _metered(key, stream, messages) if key else stream


def _metered(key, stream, messages):
    usage, text = None, []
    try:
        for event in stream:
            usage = getattr(event, "usage", None) or usage
            try:
                text.append(event.choices[0].delta.content)
            except (AttributeError, IndexError, TypeError):
                pass
            yield event
    finally:                                    # also runs when the reader drops the stream part-way
        LIMITS.add_tokens(key, count_tokens(messages, "".join(t for t in text if isinstance(t, str)), usage))


def model_allowed(name) -> bool:
    """True when MODEL_ALLOW is unset or `name` matches one of its entries (case sensitive)."""
    if not MODEL_ALLOW:
        return True
    return isinstance(name, str) and any(fnmatch.fnmatchcase(name, pattern) for pattern in MODEL_ALLOW)


def allowed_models(models):
    """Filter a model list - names, or the {"id": ...} dicts of /models/detail - down to MODEL_ALLOW.
    Returns the list untouched when MODEL_ALLOW is unset."""
    if not MODEL_ALLOW:
        return models
    return [m for m in models if model_allowed(m.get("id") if isinstance(m, dict) else m)]
