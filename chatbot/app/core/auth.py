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
                          (default false).
    AUTH_ADMIN_USERS      Comma separated user names allowed to run the admin
                          operations in ADMIN_PATHS.
    AUTH_ADMIN_GROUPS     Comma separated groups whose members are admins.
    AUTH_ALLOWED_GROUPS   Optional. When set, only members of one of these
                          groups may use the chatbot at all.

Fails closed: AUTH_REQUIRED=true without IDENTITY_HEADER answers every request
with 503 instead of letting everyone in.

Author: Jordan Koch
github.com/jasonacox/TinyLLM
"""
# Standard library imports
import os

# Third-party imports
from fastapi.responses import JSONResponse

# Local imports
from app.core import identity
from app.core.config import TOKEN, log, logger


def _names(variable) -> frozenset:
    """The comma separated names in an environment variable."""
    return frozenset(n.strip() for n in os.environ.get(variable, "").split(",") if n.strip())


AUTH_REQUIRED = os.environ.get("AUTH_REQUIRED", "false").strip().lower() == "true"
AUTH_ADMIN_USERS = _names("AUTH_ADMIN_USERS")
AUTH_ADMIN_GROUPS = _names("AUTH_ADMIN_GROUPS")
AUTH_ALLOWED_GROUPS = _names("AUTH_ALLOWED_GROUPS")

# Served without sign-in. Everything else sits behind the proxy's login anyway.
PUBLIC_PATHS = frozenset({"/favicon.ico"})
# Operations that change the chatbot for every user: saving / resetting the
# shared prompts (and LLM temperature / max tokens) and broadcasting an alert.
ADMIN_PATHS = frozenset({"/saveprompts", "/resetprompts", "/alert"})

MISCONFIGURED = ("AUTH_REQUIRED is true but IDENTITY_HEADER is not set, so nobody can be "
                 "identified. Set IDENTITY_HEADER to the header your authenticating proxy "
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
    asserted = (identity.IDENTITY_HEADER.lower(), identity.IDENTITY_GROUPS_HEADER.lower())
    headers = {}
    for key, value in scope.get("headers") or ():
        key = key.decode("latin-1").lower()
        if key in headers and key in asserted:
            return identity.Identity()    # the header twice: one of them is not the proxy's. Believe neither.
        headers[key] = value.decode("latin-1")
    peer = scope.get("client") or ()
    return identity.identify(headers, peer[0] if peer else None)


def _route_path(scope) -> str:
    """The path the router will match: the request path without a mount prefix (root_path)."""
    path = scope.get("path", "")
    root = scope.get("root_path", "")
    if root and path.startswith(root + "/"):
        return path[len(root):]
    return path


def connect_identity(environ):
    """Identity for a socket.io connect, or None when the connection must be refused.
    With AUTH_REQUIRED off nobody is refused and the result is simply who is calling."""
    scope = environ.get("asgi.scope")
    who = from_scope(scope) if scope else identity.from_environ(environ)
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
