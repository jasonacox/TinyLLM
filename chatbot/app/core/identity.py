"""
Request identity - who is on the other end of an HTTP request or socket.

Off by default: with IDENTITY_HEADER unset every caller is "anonymous" and
nothing about the chatbot changes.

Set IDENTITY_HEADER (e.g. X-Forwarded-User) when an authenticating reverse
proxy (oauth2-proxy, Authelia, Pomerium, an OIDC/SAML ingress ...) sits in
front of the chatbot and passes the signed-in user along. The header is only
believed when the connection comes from an address in TRUSTED_PROXIES; from
anywhere else it is ignored, so a client cannot simply send the header itself.

Environment:
    IDENTITY_HEADER         Header carrying the user name. Empty = feature off.
    IDENTITY_GROUPS_HEADER  Header carrying comma separated groups
                            (default X-Forwarded-Groups).
    TRUSTED_PROXIES         Comma separated IPs / CIDRs allowed to assert an
                            identity (default 127.0.0.1,::1).

Note for uvicorn: when the proxy runs on the same host and sends
X-Forwarded-For, uvicorn's own proxy-header handling (on by default for
127.0.0.1) replaces the connecting address with the end user's address before
the chatbot sees it. The header then looks like it came from an untrusted
address and everyone stays "anonymous". Start uvicorn with --no-proxy-headers
(or leave the proxy out of FORWARDED_ALLOW_IPS) so the proxy's own address is
what gets checked. Never set FORWARDED_ALLOW_IPS=* here: it would let any
client choose the address it appears to come from.

This file is intentionally self-contained (stdlib only, reads its own
environment) so that features which need to know the user can share it.
"""
import ipaddress
import os
from dataclasses import dataclass

ANONYMOUS = "anonymous"
MAX_NAME = 256

IDENTITY_HEADER = os.environ.get("IDENTITY_HEADER", "").strip()
IDENTITY_GROUPS_HEADER = os.environ.get("IDENTITY_GROUPS_HEADER", "X-Forwarded-Groups").strip()
TRUSTED_PROXIES = os.environ.get("TRUSTED_PROXIES", "127.0.0.1,::1")


@dataclass(frozen=True)
class Identity:
    """The caller: a user name, their groups, and whether a proxy vouched for them."""
    user: str = ANONYMOUS
    groups: tuple = ()
    authenticated: bool = False


def enabled() -> bool:
    """True when an identity header is configured."""
    return bool(IDENTITY_HEADER)


def _clean(value) -> str:
    """A header value safe to use as a name: printable, trimmed, bounded. '' if unusable."""
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if not value or len(value) > MAX_NAME or any(ord(c) < 32 or ord(c) == 127 for c in value):
        return ""
    return value


def trusted_peer(peer) -> bool:
    """True when the connecting address is one of TRUSTED_PROXIES. Unparseable input is never trusted."""
    if not isinstance(peer, str):
        return False
    try:
        addr = ipaddress.ip_address(peer.strip())
    except ValueError:
        return False
    if addr.version == 6 and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    for entry in TRUSTED_PROXIES.split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            if addr in ipaddress.ip_network(entry, strict=False):
                return True
        except ValueError:
            continue                      # a bad entry trusts nobody
    return False


def identify(headers, peer) -> Identity:
    """Identity for a request given its headers (a mapping, or (name, value) pairs) and peer address."""
    if not enabled() or not trusted_peer(peer):
        return Identity()
    asserted = (IDENTITY_HEADER.lower(), IDENTITY_GROUPS_HEADER.lower())
    lowered = {}
    for key, value in (headers.items() if hasattr(headers, "items") else headers):
        key = str(key).lower()
        if key in lowered and key in asserted:
            return Identity()             # sent twice: one copy is not the proxy's. Believe neither.
        lowered[key] = value
    user = _clean(lowered.get(IDENTITY_HEADER.lower()))
    if not user or "," in user:           # a comma is how two copies of a header look once joined
        return Identity()
    raw = lowered.get(IDENTITY_GROUPS_HEADER.lower(), "") if IDENTITY_GROUPS_HEADER else ""
    groups = tuple(dict.fromkeys(g for g in (_clean(x) for x in str(raw).split(",")) if g))
    return Identity(user=user, groups=groups, authenticated=True)


def from_scope(scope) -> Identity:
    """Identity for an ASGI http / websocket scope. The one place header bytes are decoded, so the
    same bytes always name the same user: UTF-8. An identity or groups header that is not valid UTF-8
    makes the caller anonymous: skipping it would leave a second copy looking like the only one."""
    asserted = (IDENTITY_HEADER.lower(), IDENTITY_GROUPS_HEADER.lower())
    pairs = []
    for key, value in (scope or {}).get("headers") or ():
        try:
            name = key.decode("latin-1")
            pairs.append((name, value.decode("utf-8")))
        except AttributeError:
            return Identity()             # not bytes: not a header a server would hand over
        except UnicodeDecodeError:
            if name.lower() in asserted:
                return Identity()
    client = (scope or {}).get("client") or ()
    return identify(pairs, client[0] if client else None)


def from_request(request) -> Identity:
    """Identity for a FastAPI / Starlette request."""
    return from_scope(request.scope)


def from_environ(environ) -> Identity:
    """Identity for a python-socketio connect environ. Both the peer and the headers come from
    asgi.scope: engineio fills REMOTE_ADDR with a constant 127.0.0.1, which would make every caller
    look like a trusted proxy, and its HTTP_* copies join repeated headers into one value."""
    return from_scope(environ.get("asgi.scope"))
