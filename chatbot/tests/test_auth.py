"""Sign-in and roles - categories: unit, security, performance, retry, integration, functional, frame.
Run: pytest chatbot/tests/test_auth.py -q   (offline; drives the real routes module through TestClient)."""
import asyncio, os, subprocess, sys, time, types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))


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
from app.api import routes            # noqa: E402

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


def scope(headers=None, peer=PROXY, path="/", kind="http"):
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return {"type": kind, "path": path, "headers": raw, "client": (peer, 50000) if peer else None}


def connect(sid, headers=None, peer=PROXY):
    """Call the real socket.io connect handler, then hang up. Returns (handler result, recorded user)."""
    async def go():
        result = await routes.handle_connect(sid, {"asgi.scope": scope(headers, peer)})
        user = routes.client.get(sid, {}).get("user")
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
        with web(STRANGER).websocket_connect("/socket.io/?EIO=4&transport=websocket", headers=ROOT):
            pass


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
        assert [s["user"] for s in routes.client.values()] == ["alice"]
        assert c.get(f"{url}&sid={sid}").status_code == 401          # every later poll is checked again


def test_connect_handler_records_user_on_the_session(on):
    assert connect("s-alice", ALICE) == (None, "alice")
    assert connect("s-root", ROOT) == (None, "root")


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


def test_misconfiguration_is_logged_at_startup():
    r = _import({"AUTH_REQUIRED": "true"})
    assert r.returncode == 0 and "Refusing all requests" in r.stderr and "IDENTITY_HEADER" in r.stderr
