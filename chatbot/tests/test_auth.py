"""Sign-in and roles - categories: unit, security, performance, retry, integration, functional, frame.
Run: pytest chatbot/tests/test_auth.py -q   (offline; drives the real routes module through TestClient)."""
import asyncio, atexit, importlib.util, os, shutil, subprocess, sys, tempfile, time, types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
# importing the app loads, and may rewrite, PROMPT_FILE: always a throwaway file, never the one in the environment
_TMP = tempfile.mkdtemp(prefix="tinyllm-test-")
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)
os.environ["PROMPT_FILE"] = str(Path(_TMP) / "prompts.json")


def _stub_slowapi():
    """routes.py imports slowapi (rate limiting, unrelated to this feature). Where it is not
    installed, stand in a pass-through so the real routes module can still be imported."""
    class Limiter:
        def __init__(self, **_kw): pass
        def limit(self, *_a, **_kw): return lambda f: f

    class SlowAPIMiddleware:
        def __init__(self, app): self.app = app
        async def __call__(self, scope, receive, send): await self.app(scope, receive, send)

    mods = {n: types.ModuleType(n) for n in ("slowapi", "slowapi.errors", "slowapi.middleware", "slowapi.util")}
    mods["slowapi"].Limiter = Limiter
    mods["slowapi"]._rate_limit_exceeded_handler = lambda request, exc: None
    mods["slowapi.errors"].RateLimitExceeded = type("RateLimitExceeded", (Exception,), {})
    mods["slowapi.middleware"].SlowAPIMiddleware = SlowAPIMiddleware
    mods["slowapi.util"].get_remote_address = lambda request: "test"
    return mods


try:
    import slowapi   # noqa: F401
    _STUBS = {}
except ImportError:
    _STUBS = _stub_slowapi()
    sys.modules.update(_STUBS)

from app.core import auth, identity   # noqa: E402

# app.api.routes hard-imports the RAG/document/image stack: on a minimal chatbot install the tests that
# drive it skip (not fail), as in test_resident_models.py, and the tests of auth alone still run.
ROUTES_NEEDS = ("pandas", "pypandoc", "pypdf", "weaviate", "bs4", "aiohttp", "PIL", "pillow_heif", "socketio", "multipart")
FULL_INSTALL = all(importlib.util.find_spec(dep) for dep in ROUTES_NEEDS)
if FULL_INSTALL:
    from app.api import routes        # noqa: E402
else:
    class routes:                     # any use of the routes module skips the test using it
        def __getattr__(self, name):
            if name.startswith(("_", "pytest")):          # pytest itself probing this object during collection
                raise AttributeError(name)
            pytest.skip("app.api.routes needs the full chatbot install")
    routes = routes()

for _name in _STUBS:                  # leave no stub behind for other test files
    del sys.modules[_name]

PROXY, STRANGER = "127.0.0.1", "203.0.113.9"
ALICE = {"X-Forwarded-User": "alice", "X-Forwarded-Groups": "staff"}
ROOT = {"X-Forwarded-User": "root"}
OPS = {"X-Forwarded-User": "bob", "X-Forwarded-Groups": "staff,admins"}
Who = identity.Identity


@pytest.fixture(autouse=True)
def sandbox(monkeypatch):
    """Run from chatbot/ (templates and static are relative), never write the prompt file, undo global edits."""
    monkeypatch.chdir(CHATBOT)
    if not FULL_INSTALL:
        yield
        return
    monkeypatch.setattr(routes, "save_prompts", lambda: None)
    saved = dict(routes.prompts)
    yield
    routes.prompts.clear(); routes.prompts.update(saved)
    routes.client.clear()


@pytest.fixture
def off(monkeypatch):
    """The shipped defaults: nothing configured."""
    monkeypatch.setattr(auth, "AUTH_REQUIRED", False)
    monkeypatch.setattr(identity, "IDENTITY_HEADER", "")


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(identity, "IDENTITY_HEADER", "X-Forwarded-User")
    monkeypatch.setattr(identity, "IDENTITY_GROUPS_HEADER", "X-Forwarded-Groups")
    monkeypatch.setattr(identity, "TRUSTED_PROXIES", "127.0.0.1")
    monkeypatch.setattr(auth, "AUTH_REQUIRED", True)
    monkeypatch.setattr(auth, "AUTH_ADMIN_USERS", frozenset({"root"}))
    monkeypatch.setattr(auth, "AUTH_ADMIN_GROUPS", frozenset({"admins"}))
    monkeypatch.setattr(auth, "AUTH_ALLOWED_GROUPS", frozenset())


def web(peer=PROXY):
    """A browser as the chatbot sees it: connecting from `peer`."""
    return TestClient(routes.app, client=(peer, 50000), follow_redirects=False)


def scope(headers=None, peer=PROXY, path="/", kind="http", query=""):
    pairs = headers.items() if hasattr(headers, "items") else headers or ()
    raw = [(k.lower().encode(), v if isinstance(v, bytes) else v.encode()) for k, v in pairs]
    return {"type": kind, "path": path, "query_string": query.encode(), "headers": raw, "client": (peer, 50000) if peer else None}


def ws(headers, peer=PROXY):
    """Open the socket.io websocket as a browser does. Returns the first frame; WebSocketDisconnect when refused."""
    with web(peer).websocket_connect("/socket.io/?EIO=4&transport=websocket", headers={**headers, "Upgrade": "websocket"}) as sock:
        return sock.receive_text()


def connect(sid, headers=None, peer=PROXY, query=""):
    """Call the real socket.io connect handler, then hang up. Returns (handler result, user in the session)."""
    async def go():
        result = await routes.handle_connect(sid, {"asgi.scope": scope(headers, peer, "/socket.io/", query=query)})
        user = getattr(routes.client.get(sid, {}).get("identity"), "user", None)
        await routes.handle_disconnect(sid)
        await asyncio.sleep(0)
        return result, user
    return asyncio.run(go())


# ── unit ────────────────────────────────────────────────────────────────────
def test_names_parses_comma_lists(monkeypatch):
    monkeypatch.setenv("X_NAMES", " alice, bob ,,alice ,")
    assert auth._names("X_NAMES") == frozenset({"alice", "bob"})
    monkeypatch.delenv("X_NAMES")
    assert auth._names("X_NAMES") == frozenset()


def test_is_admin_by_user_or_group(on):
    assert auth.is_admin(Who("root", (), True))
    assert auth.is_admin(Who("bob", ("staff", "admins"), True))
    assert not auth.is_admin(Who("alice", ("staff",), True))
    assert not auth.is_admin(Who("Root", (), True))                  # names are compared exactly
    assert not auth.is_admin(Who("root", ("admins",), False))        # a name nobody vouched for is nobody
    assert not auth.is_admin(Who())


def test_no_admins_configured_means_no_admins(on, monkeypatch):
    monkeypatch.setattr(auth, "AUTH_ADMIN_USERS", frozenset()); monkeypatch.setattr(auth, "AUTH_ADMIN_GROUPS", frozenset())
    assert not auth.is_admin(Who("root", ("admins",), True)) and not auth.is_admin(Who("", (), True))


def test_check_decision_table(on, monkeypatch):
    alice, root = Who("alice", ("staff",), True), Who("root", (), True)
    assert auth.check(Who(), "/")[0] == 401
    assert auth.check(Who(), "/favicon.ico")[0] == 200
    for probe in ("/healthz", "/readyz"):                            # orchestrator probes bypass the proxy
        assert auth.check(Who(), probe)[0] == 200
    for near in ("/healthz/", "/healthz/x", "/metrics", "/readyz?x=1", "/HEALTHZ"):
        assert auth.check(Who(), near)[0] == 401                     # nothing near them is opened by accident
    assert auth.check(alice, "/")[0] == 200
    assert [auth.check(alice, p)[0] for p in sorted(auth.ADMIN_PATHS)] == [403, 403, 403]
    assert [auth.check(root, p)[0] for p in sorted(auth.ADMIN_PATHS)] == [200, 200, 200]
    monkeypatch.setattr(auth, "AUTH_ALLOWED_GROUPS", frozenset({"staff"}))
    assert auth.check(alice, "/")[0] == 200
    assert auth.check(root, "/")[0] == 403                           # admins must be members too
    assert auth.check(Who(), "/")[0] == 401


def test_route_path_strips_mount_prefix():
    assert auth._route_path({"path": "/chat/alert", "root_path": "/chat"}) == "/alert"
    assert auth._route_path({"path": "/chatty/alert", "root_path": "/chat"}) == "/chatty/alert"
    assert auth._route_path({"path": "/alert"}) == "/alert" and auth._route_path({}) == ""


def test_from_scope_reads_user_and_groups(on):
    assert auth.from_scope(scope(OPS)) == Who("bob", ("staff", "admins"), True)
    assert auth.from_scope(scope()) == Who() and auth.from_scope({}) == Who()


# ── security ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("path", ["/", "/version", "/prompts", "/models", "/stats", "/resetprompts", "/static/socket.io.js",
                                  "/download/x.pdf", "/socket.io/?EIO=4&transport=polling", "/nope"])
def test_spoofed_header_from_untrusted_peer_gets_401(on, path):
    r = web(STRANGER).get(path, headers=ROOT)
    assert r.status_code == 401 and r.json() == {"detail": "Sign-in required"}


def test_spoofed_admin_cannot_change_prompts_or_broadcast(on):
    before = dict(routes.prompts)
    assert web(STRANGER).post("/saveprompts", json={"greeting": "pwned"}, headers=ROOT).status_code == 401
    assert web(STRANGER).post("/alert", json={"token": "secret", "message": "x"}, headers=ROOT).status_code == 401
    assert web(STRANGER).post("/upload", data={"session_id": "s"}, files={"file": ("a.png", b"x")}, headers=ROOT).status_code == 401
    assert routes.prompts == before


def test_no_header_through_proxy_gets_401(on):
    assert web().get("/version").status_code == 401


@pytest.mark.parametrize("name", ["a\x01b", "x" * 300, "   "])
def test_hostile_user_header_is_not_a_sign_in(on, name):
    assert auth.check(auth.from_scope(scope({"X-Forwarded-User": name})), "/")[0] == 401


def test_repeated_identity_header_is_believed_by_nobody(on):
    twice = [("X-Forwarded-User", "alice"), ("X-Forwarded-User", "root")]
    assert web().post("/saveprompts", json={}, headers=twice).status_code == 401
    groups = [("X-Forwarded-User", "alice"), ("X-Forwarded-Groups", "staff"), ("X-Forwarded-Groups", "admins")]
    assert web().post("/saveprompts", json={}, headers=groups).status_code == 401


def gate(raw):
    """Status the sign-in middleware answers a raw ASGI scope with (200 = handed on to the app)."""
    sent = []

    async def app(_scope, _receive, send): await send({"type": "http.response.start", "status": 200})

    async def send(message): sent.append(message)
    asyncio.run(auth.AuthMiddleware(app)(raw, None, send))
    return sent[0]["status"]


def test_undecodable_identity_header_cannot_hide_the_proxys_copy(on):
    """A client sends X-Forwarded-User: root, the proxy appends a name that is not UTF-8: nobody is signed in."""
    spoof = [("X-Forwarded-User", "root"), ("X-Forwarded-User", b"Jos\xe9")]
    groups = [("X-Forwarded-User", "alice"), ("X-Forwarded-Groups", "admins"), ("X-Forwarded-Groups", b"caf\xe9")]
    assert gate(scope(ROOT, path="/saveprompts")) == 200
    for headers in (spoof, spoof[::-1], groups, groups[::-1]):
        assert gate(scope(headers, path="/saveprompts")) == 401
        assert gate(scope(headers, path="/socket.io/")) == 401
        assert connect("s-bytes", headers) == (False, None)
    assert routes.client == {}


SOCKET = "/socket.io/?EIO=4&transport=polling"
EVIL = {**ALICE, "Origin": "https://evil.example"}


def test_another_site_cannot_open_a_signed_in_socket(on):
    """The browser attaches the proxy's login cookie to a socket opened by any page; Origin says which page."""
    assert web().get(SOCKET, headers=EVIL).status_code == 401
    assert web().post(SOCKET + "&sid=x", content="40", headers=EVIL).status_code == 401
    with pytest.raises(WebSocketDisconnect):
        ws(EVIL)
    assert connect("s-evil", EVIL) == (False, None)
    assert connect("s-jsonp", ALICE, query="EIO=4&transport=polling&j=0") == (False, None)
    assert routes.client == {}
    for same in ({}, {"Origin": "http://testserver"}, {"Origin": "https://testserver", "Sec-Fetch-Site": "same-origin"}):
        assert web().get(SOCKET, headers={**ALICE, **same}).text.startswith('0{"sid"'), same
    assert ws({**ALICE, "Origin": "https://testserver"}).startswith('0{"sid"')


def test_other_requests_are_not_origin_checked(on):
    # a link from another site, or the redirect back from the identity provider, must still open the page
    assert web().get("/", headers={**EVIL, "Sec-Fetch-Site": "cross-site"}).status_code == 200


@pytest.mark.parametrize("headers,query,same", [
    ([], "", True),                                                             # same-origin GET, or not a browser
    ([("Origin", "https://chat.test")], "", True),
    ([("Origin", "http://CHAT.test")], "", True),                               # TLS ends at the proxy: scheme is not compared
    ([("Origin", "https://chat.test:443")], "", True),
    ([("Origin", "https://chat.test"), ("Sec-Fetch-Site", "same-origin")], "EIO=4&transport=polling&t=jj", True),
    ([("Sec-Fetch-Site", "none")], "", True),
    ([("Origin", "https://evil.example")], "", False),
    ([("Origin", "null")], "", False),
    ([("Origin", "")], "", False),
    ([("Origin", "https://chat.test.evil.example")], "", False),
    ([("Origin", "https://evil.example/chat.test")], "", False),
    ([("Origin", "https://chat.test@evil.example")], "", False),
    ([("Origin", "https://evil.example@chat.test")], "", False),
    ([("Origin", "https://chat.test:8443")], "", False),
    ([("Origin", "https://chat.test:99999")], "", False),
    ([("Origin", "https://chat.test/")], "", False),
    ([("Origin", "chat.test")], "", False),
    ([("Origin", "file://chat.test")], "", False),
    ([("Origin", "https://chat.test, https://evil.example")], "", False),
    ([("Origin", "https://chat.test"), ("Origin", "https://evil.example")], "", False),
    ([("Origin", "https://chat.test"), ("Origin", "https://chat.test")], "", False),
    ([("Origin", b"https://chat.test\xff")], "", False),
    ([("Origin", "https://chat.test"), ("Sec-Fetch-Site", "same-site")], "", False),
    ([("Sec-Fetch-Site", "cross-site")], "", False),
    ([("Sec-Fetch-Site", "same-origin"), ("Sec-Fetch-Site", "cross-site")], "", False),
    ([("Sec-Fetch-Site", "")], "", False),
    ([], "EIO=4&transport=polling&j=0", False),                                 # JSONP: a <script> tag sends no Origin
    ([], "j=", False),
    ([("Origin", "https://chat.test")], "j=7", False)])
def test_same_site_decision_table(headers, query, same):
    assert auth.same_site(scope([("Host", "chat.test")] + headers, query=query)) is same


@pytest.mark.parametrize("host,origin,same", [
    ("chat.test:443", "https://chat.test", True), ("chat.test:80", "http://chat.test", True),
    ("chat.test:5000", "http://chat.test:5000", True), ("[::1]:5000", "http://[::1]:5000", True),
    ("chat.test:80", "https://chat.test", False), ("chat.test:5000", "http://chat.test", False),
    ("chat.test", "http://chat.test:5000", False), ("chat.test:5000", "http://chat.test:5001", False),
    ("", "https://chat.test", False), (None, "https://chat.test", False), ("chat.test.", "https://chat.test", False),
    ("chat.test, chat.test", "https://chat.test", False), ("evil.example@chat.test", "https://chat.test", False),
    ("chat.test/x", "https://chat.test", False), ("chat.test:x", "https://chat.test", False)])
def test_same_site_compares_host_and_port(host, origin, same):
    assert auth.same_site(scope(([("Host", host)] if host is not None else []) + [("Origin", origin)])) is same
    twice = scope([("Host", host or "chat.test"), ("Host", "evil.example"), ("Origin", "https://evil.example")])
    assert auth.same_site(twice) is False and auth.same_site(None) is True
    for not_bytes in ({"headers": [("origin", "https://evil.example")]}, {"headers": [(b"origin", "https://evil.example")]},
                      {"headers": [], "query_string": "j=0"}):
        assert auth.same_site(not_bytes) is False                    # never raises, never passes what it cannot read


def test_another_site_is_anonymous_when_sign_in_is_optional(on, monkeypatch):
    monkeypatch.setattr(auth, "AUTH_REQUIRED", False)                # IDENTITY_HEADER set, AUTH_REQUIRED off
    assert connect("s-mine", ALICE) == (None, "alice")
    assert connect("s-theirs", EVIL) == (None, "anonymous")


def test_non_admin_gets_403_on_admin_operations(on):
    before = dict(routes.prompts)
    c = web()
    assert c.post("/saveprompts", json={"greeting": "mine"}, headers=ALICE).status_code == 403
    assert c.get("/resetprompts", headers=ALICE).status_code == 403
    r = c.post("/alert", json={"token": "secret", "message": "x"}, headers=ALICE)   # knowing TOKEN is not enough
    assert r.status_code == 403 and r.json() == {"detail": "Administrator role required"}
    assert routes.prompts == before


@pytest.mark.parametrize("path", ["/saveprompts/", "//saveprompts", "/SAVEPROMPTS", "/saveprompts%2F", "/./saveprompts", "/x/../saveprompts"])
def test_admin_path_lookalikes_never_reach_the_handler(on, path):
    before = dict(routes.prompts)
    r = web().post(path, json={"greeting": "mine"}, headers=ALICE)
    assert r.status_code in (307, 403, 404, 405) and routes.prompts == before


def test_allowed_groups_shut_out_everyone_else(on, monkeypatch):
    monkeypatch.setattr(auth, "AUTH_ALLOWED_GROUPS", frozenset({"staff"}))
    assert web().get("/version", headers=ALICE).status_code == 200
    r = web().get("/version", headers={"X-Forwarded-User": "mallory", "X-Forwarded-Groups": "guests"})
    assert r.status_code == 403 and "not allowed" in r.json()["detail"]
    assert connect("s-guest", {"X-Forwarded-User": "mallory", "X-Forwarded-Groups": "guests"}) == (False, None)


def test_misconfiguration_fails_closed(on, monkeypatch):
    monkeypatch.setattr(identity, "IDENTITY_HEADER", "")             # AUTH_REQUIRED=true, nothing to identify with
    for path in ("/", "/version", "/favicon.ico", "/socket.io/?EIO=4&transport=polling"):
        r = web().get(path, headers=ROOT)
        assert r.status_code == 503 and "IDENTITY_HEADER" in r.json()["detail"]
    assert web().post("/saveprompts", json={"greeting": "x"}, headers=ROOT).status_code == 503
    assert connect("s-misconf", ROOT) == (False, None)


def test_socket_connect_refuses_unauthenticated(on):
    assert connect("s-none") == (False, None)                        # through the proxy, not signed in
    assert connect("s-spoof", ROOT, peer=STRANGER) == (False, None)  # header sent around the proxy
    assert connect("s-nopeer", ROOT, peer=None) == (False, None)
    assert routes.client == {}


def test_websocket_handshake_refused_before_socketio_sees_it(on):
    with pytest.raises(WebSocketDisconnect):
        ws(ROOT, peer=STRANGER)
    assert ws(ROOT).startswith('0{"sid"')


def test_denial_log_cannot_be_forged_with_newlines(on, monkeypatch):
    lines = []
    monkeypatch.setattr(auth, "log", lines.append)
    monkeypatch.setattr(auth, "AUTH_ALLOWED_GROUPS", frozenset({"staff"}))
    web().get("/x%0aDenied 'root'", headers={"X-Forwarded-User": "mallory"})
    assert len(lines) == 1 and "\n" not in lines[0] and "mallory" in lines[0]


# ── performance ─────────────────────────────────────────────────────────────
def test_ten_thousand_decisions_under_a_second(on):
    s = scope(OPS, path="/alert")
    t = time.perf_counter()
    for _ in range(10_000):
        assert auth.check(auth.from_scope(s), auth._route_path(s))[0] == 200
    assert time.perf_counter() - t < 1.0


def test_middleware_costs_nothing_measurable_when_off(off):
    async def app(_scope, _receive, _send): return None
    gate, s = auth.AuthMiddleware(app), scope(ROOT)

    async def spin():
        for _ in range(10_000):
            await gate(s, None, None)
    t = time.perf_counter(); asyncio.run(spin())
    assert time.perf_counter() - t < 0.5


# ── retry ───────────────────────────────────────────────────────────────────
# The gate makes no external calls, so there is nothing to retry; what matters is that
# it holds no state between attempts and that malformed input denies instead of raising.
def test_refusals_do_not_lock_anyone_out_and_are_repeatable(on):
    c = web()
    assert [c.get("/version").status_code for _ in range(3)] == [401, 401, 401]
    assert [c.get("/version", headers=ALICE).status_code for _ in range(3)] == [200, 200, 200]
    assert c.get("/version").status_code == 401


@pytest.mark.parametrize("bad", [{}, {"headers": None, "client": None}, {"headers": [(b"x-forwarded-user", b"\xff\x00")], "client": ("127.0.0.1", 1)},
                                 {"headers": [(b"x-forwarded-user", b"root")], "client": ()},
                                 {"headers": [(b"x-forwarded-user", b"root")], "client": ("not-an-ip", 1)},
                                 {"headers": [(b"x-forwarded-user", b"root")], "client": (None, 1)}])
def test_malformed_scopes_fail_safe_without_raising(on, bad):
    assert auth.from_scope(bad) == Who()
    assert auth.check(auth.from_scope(bad), "/alert")[0] == 401
    assert auth.connect_identity({"asgi.scope": bad}) is None


def test_connect_without_asgi_scope_is_refused(on):
    assert auth.connect_identity({}) is None
    assert auth.connect_identity({"HTTP_X_FORWARDED_USER": "root", "REMOTE_ADDR": STRANGER}) is None


# ── integration ─────────────────────────────────────────────────────────────
def test_signed_in_user_reaches_the_real_routes(on):
    c = web()
    assert "<html" in c.get("/", headers=ALICE).text.lower()
    assert c.get("/version", headers=ALICE).json()["version"] == routes.VERSION
    assert "greeting" in c.get("/prompts", headers=ALICE).json()
    assert c.get("/static/socket.io.js", headers=ALICE).status_code == 200
    assert c.get("/favicon.ico").status_code == 200                  # the one public path


def test_socketio_session_over_the_wire_records_the_user(on):
    """Engine.IO long-polling through the whole stack: middleware, socket.io, connect handler."""
    url = "/socket.io/?EIO=4&transport=polling"
    with web() as c:
        assert c.get(url).status_code == 401
        sid = c.get(url, headers=ALICE).text.split('"sid":"')[1].split('"')[0]
        assert c.post(f"{url}&sid={sid}", content="40", headers=ALICE).status_code == 200
        assert c.get(f"{url}&sid={sid}", headers=ALICE).text.startswith("40")       # connect accepted
        assert [s["identity"] for s in routes.client.values()] == [Who("alice", ("staff",), True)]
        assert c.get(f"{url}&sid={sid}").status_code == 401          # every later poll is checked again


def test_connect_handler_records_user_on_the_session(on):
    assert connect("s-alice", ALICE) == (None, "alice")
    assert connect("s-root", ROOT) == (None, "root")


def test_session_keeps_the_identity_resolved_at_connect(on):
    """Features that need the caller read client[sid]["identity"]; nothing parses the headers a second time."""
    async def go():
        await routes.handle_connect("s-ops", {"asgi.scope": scope(OPS, path="/socket.io/")})
        who = routes.client["s-ops"]["identity"]
        await routes.handle_disconnect("s-ops")
        await asyncio.sleep(0)
        return who
    who = asyncio.run(go())
    assert who == Who("bob", ("staff", "admins"), True) and auth.is_admin(who)


# ── functional ──────────────────────────────────────────────────────────────
def test_admin_saves_prompts_and_broadcasts(on, monkeypatch):
    sent = []

    async def emit(event, data, **_kw): sent.append(data["update"])
    monkeypatch.setattr(routes.sio, "emit", emit)
    c = web()
    assert c.post("/saveprompts", json={"greeting": "Howdy"}, headers=ROOT).json() == {"Result": "Prompts updated"}
    assert routes.prompts["greeting"] == "Howdy"
    assert c.get("/resetprompts", headers=OPS).json()["greeting"] == "Hi"
    assert c.post("/alert", json={"token": routes.TOKEN, "message": "maintenance at 5"}, headers=OPS).json() == {"status": "Alert sent"}
    assert sent == ["[Prompts Updated - Refresh to reload]", "maintenance at 5"]


def test_admin_with_wrong_token_still_gets_the_legacy_alert_refusal(on):
    r = web().post("/alert", json={"token": "wrong", "message": "x"}, headers=ROOT)
    assert r.status_code == 200 and r.json() == {"status": "Invalid Token or missing message"}


# ── inert when off ──────────────────────────────────────────────────────────
def test_off_routes_and_token_behave_as_before(off, monkeypatch):
    sent = []

    async def emit(event, data, **_kw): sent.append(data["update"])
    monkeypatch.setattr(routes.sio, "emit", emit)
    c = web(STRANGER)                                                # anyone, no proxy, no headers
    assert c.get("/version").json() == {"version": routes.VERSION, "model": routes.MYMODEL}
    assert c.get("/resetprompts").json() == routes.default_prompts
    assert c.post("/saveprompts", json={"greeting": "Yo"}).json() == {"Result": "Prompts updated"}
    assert c.post("/alert", json={"token": routes.TOKEN, "message": "hi"}).json() == {"status": "Alert sent"}
    assert c.post("/alert", json={"token": "nope", "message": "hi"}).json() == {"status": "Invalid Token or missing message"}
    assert c.post("/alert", json={"message": "hi"}).json() == {"status": "Invalid Token or missing message"}
    assert c.get("/socket.io/?EIO=4&transport=polling").text.startswith('0{"sid"')
    assert sent == ["[Prompts Updated - Refresh to reload]", "hi"]
    assert c.get("/version", headers=ROOT).json() == c.get("/version").json()      # identity headers change nothing


def test_off_middleware_hands_the_request_through_untouched(off):
    seen = []

    async def app(*args): seen.append(args)
    s, receive, send = scope(ROOT, peer=STRANGER), object(), object()
    asyncio.run(auth.AuthMiddleware(app)(s, receive, send))
    assert len(seen) == 1 and seen[0][0] is s and seen[0][1] is receive and seen[0][2] is send


def test_off_socket_connects_as_anonymous(off):
    assert connect("s-anon", ROOT, peer=STRANGER) == (None, "anonymous")
    assert connect("s-bare") == (None, "anonymous")


def test_off_sockets_from_any_origin_connect_as_before(off):
    c = web(STRANGER)
    for extra in ({"Origin": "https://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}):
        assert c.get(SOCKET, headers=extra).text.startswith('0{"sid"'), extra
        assert connect("s-any", {**ROOT, **extra}, peer=STRANGER) == (None, "anonymous")
    assert ws({"Origin": "https://evil.example"}, peer=STRANGER).startswith('0{"sid"')


# ── frame ───────────────────────────────────────────────────────────────────
def _import(extra_env, code="from app.core import auth; print(auth.AUTH_REQUIRED, sorted(auth.AUTH_ADMIN_USERS), sorted(auth.AUTH_ALLOWED_GROUPS))"):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AUTH_", "IDENTITY_", "TRUSTED_")) and k != "TOKEN"}
    env.update(extra_env)
    return subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=30)


def test_import_smoke_defaults_are_off_and_start_no_server():
    r = _import({})
    assert r.returncode == 0 and r.stdout.strip() == "False [] []"
    assert "TOKEN is still the default" in r.stderr                  # the one new log line


def test_default_token_warning_only_when_it_applies():
    assert "TOKEN is still the default" not in _import({"TOKEN": "s3"}).stderr
    r = _import({"AUTH_REQUIRED": "TRUE", "IDENTITY_HEADER": "X-Forwarded-User", "AUTH_ADMIN_USERS": "root, ops", "AUTH_ALLOWED_GROUPS": "staff"})
    assert r.stdout.strip() == "True ['ops', 'root'] ['staff']"
    assert "TOKEN is still the default" not in r.stderr and "Sign-in required" in r.stderr


@pytest.mark.parametrize("value,required", [(None, False), ("", False), ("  ", False), ("false", False), (" False ", False), ("FALSE", False),
                                            ("true", True), ("TRUE", True), ("1", True), ("yes", True), ("on", True), ("treu", True),
                                            ("0", True), ("no", True), ("off", True), ("fals", True), ('"false"', True)])
def test_only_unset_empty_or_false_turns_sign_in_off(value, required):
    """A typo in the master switch must not leave the chatbot open: anything but empty / false is on."""
    r = _import({} if value is None else {"AUTH_REQUIRED": value}, "from app.core import auth; print(auth.AUTH_REQUIRED, auth.check(auth.identity.Identity())[0])")
    assert r.stdout.split() == ([str(required), "503"] if required else ["False", "200"]), r.stderr


def test_misconfiguration_is_logged_at_startup():
    r = _import({"AUTH_REQUIRED": "true"})
    assert r.returncode == 0 and "Refusing all requests" in r.stderr and "IDENTITY_HEADER" in r.stderr
