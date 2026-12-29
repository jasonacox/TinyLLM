"""
ChatBot - Sign-in and Roles (opt-in access control)

Off by default: with AUTH_REQUIRED unset every request and socket is passed
straight through and the chatbot behaves exactly as before.

The chatbot does not sign anyone in itself. Single sign-on (OIDC / SAML) is the
job of an authenticating reverse proxy (oauth2-proxy, Authelia, Pomerium ...)
placed in front of it; the proxy passes the signed-in user along in a header
and app/core/identity.py decides whether that header can be believed. This
module only answers "is this caller allowed to do that?".

Environment:
    AUTH_REQUIRED         true = refuse callers the proxy has not signed in
                          (default false). Only unset, empty or false is off:
                          any other value, a typo included, turns it on.
    AUTH_ADMIN_USERS      Comma separated user names allowed to run the admin
                          operations in ADMIN_PATHS.
    AUTH_ADMIN_GROUPS     Comma separated groups whose members are admins.
    AUTH_ALLOWED_GROUPS   Optional. When set, only members of one of these
                          groups may use the chatbot at all.

Fails closed: AUTH_REQUIRED=true without IDENTITY_HEADER answers every request
with 503 instead of letting everyone in.

The proxy's login is a cookie, which the browser also attaches to a socket
opened by a page on any other site. A socket.io request whose Origin is not
the chatbot's own Host is therefore never signed in (see same_site).

Author: Jordan Koch
github.com/jasonacox/TinyLLM
"""
# Standard library imports
import os
from urllib.parse import parse_qs, urlsplit

# Third-party imports
from fastapi.responses import JSONResponse

# Local imports
from app.core import identity
from app.core.config import TOKEN, log, logger


def _names(variable) -> frozenset:
    """The comma separated names in an environment variable."""
    return frozenset(n.strip() for n in os.environ.get(variable, "").split(",") if n.strip())


AUTH_REQUIRED = os.environ.get("AUTH_REQUIRED", "").strip().lower() not in ("", "false")
AUTH_ADMIN_USERS = _names("AUTH_ADMIN_USERS")
AUTH_ADMIN_GROUPS = _names("AUTH_ADMIN_GROUPS")
AUTH_ALLOWED_GROUPS = _names("AUTH_ALLOWED_GROUPS")

# Served without sign-in. Everything else sits behind the proxy's login anyway.
# /healthz and /readyz are liveness / readiness probes (added by a separate change): an orchestrator
# calls them directly, not through the sign-in proxy, and they return no user data.
PUBLIC_PATHS = frozenset({"/favicon.ico", "/healthz", "/readyz"})
# Operations that change the chatbot for every user: saving / resetting the
# shared prompts (and LLM temperature / max tokens) and broadcasting an alert.
ADMIN_PATHS = frozenset({"/saveprompts", "/resetprompts", "/alert"})
# Where socket.io listens (see routes.py), and the port a browser leaves out of Origin and Host.
SOCKET_PATH = "/socket.io/"
DEFAULT_PORTS = {"http": 80, "https": 443}

MISCONFIGURED = ("AUTH_REQUIRED is on (any value but false) but IDENTITY_HEADER is not set, so nobody "
                 "can be identified. Set IDENTITY_HEADER to the header your authenticating proxy "
                 "sends (e.g. X-Forwarded-User) or unset AUTH_REQUIRED.")

# Say once at startup what is (not) protecting the chatbot
if AUTH_REQUIRED and not identity.enabled():
    logger.error("Refusing all requests: %s", MISCONFIGURED)
elif AUTH_REQUIRED:
    log(f"Sign-in required: identity from {identity.IDENTITY_HEADER} sent by {identity.TRUSTED_PROXIES}.")
    if not AUTH_ADMIN_USERS and not AUTH_ADMIN_GROUPS:
        logger.warning("AUTH_ADMIN_USERS and AUTH_ADMIN_GROUPS are empty: nobody can save prompts or send alerts.")
elif TOKEN == "secret":
    logger.warning("TOKEN is still the default, so anyone who can reach this port can broadcast "
                   "with /alert. Set TOKEN, or put a proxy in front and set AUTH_REQUIRED=true.")


def is_admin(who) -> bool:
    """True when the identity is a signed-in user named in AUTH_ADMIN_USERS or in an AUTH_ADMIN_GROUPS group."""
    return bool(who.authenticated and (who.user in AUTH_ADMIN_USERS or not AUTH_ADMIN_GROUPS.isdisjoint(who.groups)))


def check(who, path="") -> tuple:
    """(status, reason) for this identity asking for this path. 200 means go ahead."""
    if not AUTH_REQUIRED:
        return 200, ""
    if not identity.enabled():
        return 503, MISCONFIGURED
    if path in PUBLIC_PATHS:
        return 200, ""
    if not who.authenticated:
        return 401, "Sign-in required"
    if AUTH_ALLOWED_GROUPS and AUTH_ALLOWED_GROUPS.isdisjoint(who.groups):
        return 403, "Your account is not allowed to use this chatbot"
    if path in ADMIN_PATHS and not is_admin(who):
        return 403, "Administrator role required"
    return 200, ""


def from_scope(scope) -> identity.Identity:
    """Identity for an ASGI http / websocket scope."""
    return identity.from_scope(scope)


def _route_path(scope) -> str:
    """The path the router will match: the request path without a mount prefix (root_path)."""
    path = scope.get("path", "")
    root = scope.get("root_path", "")
    if root and path.startswith(root + "/"):
        return path[len(root):]
    return path


def _host_port(url):
    """(host, port) of a bare scheme://host[:port] URL with the scheme's default port filled in, else None."""
    try:
        parts = urlsplit(url)
        if (parts.scheme not in DEFAULT_PORTS or not parts.hostname or "@" in parts.netloc
                or parts.path or parts.query or parts.fragment):
            return None
        return parts.hostname, DEFAULT_PORTS[parts.scheme] if parts.port is None else parts.port
    except ValueError:
        return None


def same_site(scope) -> bool:
    """False for a socket.io request made by a page on another web site (or another port of this
    one). The browser says where the page came from in Origin, and leaves Origin out of a plain
    same-origin GET, so a missing Origin passes but one that is present must name the Host the
    request was sent to. The scheme is not compared: TLS usually ends at the proxy. Anything
    ambiguous (a header sent twice, a malformed value) is another site."""
    seen = {}
    try:
        for key, value in (scope or {}).get("headers") or ():
            key = key.decode("latin-1").lower()
            if key in ("origin", "host", "sec-fetch-site"):
                if key in seen:
                    return False
                seen[key] = value.decode("latin-1").strip()
        query = parse_qs((scope or {}).get("query_string", b"").decode("latin-1"), keep_blank_values=True)
    except AttributeError:
        return False                      # not bytes: not a request a server would hand over
    if seen.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        return False
    if "j" in query:
        return False                      # JSONP polling: a <script> tag sends no Origin to check
    origin = seen.get("origin")
    if origin is None:
        return True
    there = _host_port(origin)
    return there is not None and there == _host_port(f"{urlsplit(origin).scheme}://{seen.get('host', '')}")


def _socket(scope) -> bool:
    """True for a path the socket.io server answers (it matches the raw path, with or without the last slash)."""
    return any((path if path.endswith("/") else path + "/").startswith(SOCKET_PATH)
               for path in (scope.get("path", ""), _route_path(scope)))


def connect_identity(environ):
    """Identity for a socket.io connect, or None when the connection must be refused.
    With AUTH_REQUIRED off nobody is refused and the result is simply who is calling.
    A socket opened by another web site is never signed in, whoever's login it carries."""
    who = identity.from_environ(environ)
    if who.authenticated and not same_site(environ.get("asgi.scope")):
        log("Socket Origin does not match Host: treated as not signed in")
        who = identity.Identity()
    status, reason = check(who)
    if status != 200:
        log(f"Socket connection refused ({status}): {reason}")
        return None
    return who


class AuthMiddleware:
    """One gate in front of every HTTP route and websocket handshake. A no-op unless AUTH_REQUIRED."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if AUTH_REQUIRED and scope["type"] in ("http", "websocket"):
            who = from_scope(scope)
            path = _route_path(scope)
            if _socket(scope) and not same_site(scope):
                who = identity.Identity()         # another site's page riding the user's login
            status, reason = check(who, path)
            if status == 403:
                log(f"Denied {who.user!r} {path[:200]!r}: {reason}")
            if status != 200 and scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            if status != 200:
                await JSONResponse({"detail": reason}, status_code=status)(scope, receive, send)
                return
        await self.app(scope, receive, send)
