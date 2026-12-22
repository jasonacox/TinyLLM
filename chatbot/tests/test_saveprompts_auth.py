"""POST /saveprompts access check and input validation — categories: unit, security, performance, retry,
integration, functional, frame.  Run: pytest chatbot/tests -q   (offline; prompts are saved to a temp file)."""
import json, os, subprocess, sys, time
from pathlib import Path

import pytest

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))

ADMIN = "correct-horse-battery"      # a non-default TOKEN used by these tests


# app.api.routes hard-imports the RAG/document/image stack; skip (not fail) on a minimal chatbot install.
def _routes():
    for dep in ("pandas", "pypandoc", "pypdf", "weaviate", "bs4", "aiohttp", "PIL", "pillow_heif", "slowapi", "socketio"):
        pytest.importorskip(dep)
    from app.api import routes
    return routes


class App:
    """The real app with prompts saved to a temp file, broadcasts and log lines captured, state restored after."""
    def __init__(self, monkeypatch, tmp_path, token="secret", read_only=False):
        from fastapi.testclient import TestClient
        from app.core import prompts as pmod
        self.routes = routes = _routes()
        self.file = tmp_path / "prompts.json"
        self.emitted, self.logged = [], []
        async def emit(*a, **k): self.emitted.append((a, k))
        monkeypatch.setattr(pmod, "PROMPT_FILE", str(self.file))
        monkeypatch.setattr(routes.sio, "emit", emit)
        monkeypatch.setattr(routes, "log", lambda m: self.logged.append(str(m)))
        monkeypatch.setattr(routes, "debug", lambda m: self.logged.append(str(m)))
        monkeypatch.setattr(routes, "TOKEN", token)
        monkeypatch.setattr(routes, "PROMPT_RO", read_only)
        for name in ("TEMPERATURE", "MAXTOKENS", "AGENTNAME", "baseprompt"):
            monkeypatch.setattr(routes, name, getattr(routes, name))            # restored after the test
        self.saved = dict(routes.prompts)
        self.client = TestClient(routes.app, raise_server_exceptions=False)

    def post(self, body):
        return self.client.post("/saveprompts", json=body)

    def untouched(self):
        return self.routes.prompts == self.saved and not self.emitted and not self.file.exists()

    def restore(self):
        self.routes.prompts.clear(); self.routes.prompts.update(self.saved)


@pytest.fixture
def make_app(monkeypatch, tmp_path):
    made = []
    def make(**kw):
        made.append(App(monkeypatch, tmp_path, **kw)); return made[-1]
    yield make
    for a in made:
        a.restore()


# ── unit ────────────────────────────────────────────────────────────────────
def test_token_required_only_when_changed_from_default(monkeypatch):
    routes = _routes()
    for token, required in (("secret", False), ("", False), (ADMIN, True), ("Secret", True)):
        monkeypatch.setattr(routes, "TOKEN", token)
        assert routes.prompts_token_required() is required


def test_token_valid_edge_cases(monkeypatch):
    routes = _routes()
    monkeypatch.setattr(routes, "TOKEN", ADMIN)
    assert routes.prompts_token_valid(ADMIN)
    for bad in (None, "", ADMIN[:-1], ADMIN + " ", ADMIN.upper(), 5, 1.5, True, [ADMIN], {"token": ADMIN}, "tökén-ü"):
        assert not routes.prompts_token_valid(bad)
    monkeypatch.setattr(routes, "TOKEN", "tökén-ü")                            # non-ASCII tokens compare, not raise
    assert routes.prompts_token_valid("tökén-ü") and not routes.prompts_token_valid("token-u")


def test_validate_prompts_accepts_what_the_ui_sends():
    routes = _routes()
    assert routes.validate_prompts({}) is None
    ui = {k: str(v) for k, v in routes.prompts.items() if k != "READONLY"}     # the dialog posts every value as text
    assert routes.validate_prompts(ui) is None
    assert routes.validate_prompts({"LLM_temperature": 0.7, "LLM_max_tokens": 4096}) is None       # numbers from curl
    assert routes.validate_prompts({"LLM_temperature": "2", "LLM_max_tokens": "0", "greeting": ""}) is None
    assert routes.validate_prompts({"baseprompt": "x" * routes.MAX_PROMPT_LENGTH}) is None


@pytest.mark.parametrize("bad", [
    {"newkey": "x"}, {"READONLY": True}, {"READONLY": "true"}, {"": "x"},
    {"baseprompt": 5}, {"baseprompt": None}, {"baseprompt": ["a"]}, {"baseprompt": {"a": 1}}, {"greeting": True},
    {"baseprompt": "x" * 65537}, {"LLM_temperature": " " * 65537 + "1"},
    {"LLM_temperature": "abc"}, {"LLM_temperature": "nan"}, {"LLM_temperature": "inf"}, {"LLM_temperature": "-0.1"},
    {"LLM_temperature": 2.01}, {"LLM_temperature": True}, {"LLM_temperature": None}, {"LLM_temperature": float("nan")},
    {"LLM_temperature": 10 ** 400},
    {"LLM_max_tokens": "-5"}, {"LLM_max_tokens": "7.5"}, {"LLM_max_tokens": "abc"}, {"LLM_max_tokens": 10000001},
    {"LLM_max_tokens": float("inf")}, {"LLM_max_tokens": "9" * 5000}, {"LLM_max_tokens": []},
])
def test_validate_prompts_rejects(bad):
    routes = _routes()
    error = routes.validate_prompts(bad)
    assert isinstance(error, str) and error


# ── security ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("body", [
    {"baseprompt": "PWNED"}, {"baseprompt": "PWNED", "token": "secret"}, {"baseprompt": "PWNED", "token": "guess"},
    {"baseprompt": "PWNED", "token": ""}, {"baseprompt": "PWNED", "token": None}, {"baseprompt": "PWNED", "token": 0},
    {"baseprompt": "PWNED", "token": [ADMIN]}, {"baseprompt": "PWNED", "token": {"$ne": ""}}, {"token": True},
    {"baseprompt": 5, "LLM_temperature": "nan"},                               # invalid AND unauthenticated: still 401
])
def test_changed_token_is_required_and_nothing_changes_without_it(make_app, body):
    a = make_app(token=ADMIN)
    before = (a.routes.TEMPERATURE, a.routes.MAXTOKENS, a.routes.AGENTNAME, a.routes.baseprompt)
    r = a.post(body)
    assert r.status_code == 401 and r.json() == {"detail": "Admin token required"}
    assert a.untouched()
    assert before == (a.routes.TEMPERATURE, a.routes.MAXTOKENS, a.routes.AGENTNAME, a.routes.baseprompt)


def test_token_is_never_logged_saved_or_echoed(make_app):
    a = make_app(token=ADMIN)
    bad = a.post({"greeting": "x", "token": "wrong-guess-123"})
    good = a.post({"greeting": "Hello", "token": ADMIN})
    assert bad.status_code == 401 and good.status_code == 200
    everything = "\n".join(a.logged) + bad.text + good.text + a.file.read_text() + json.dumps(a.routes.prompts) + repr(a.emitted)
    assert ADMIN not in everything and "wrong-guess-123" not in everything
    assert "token" not in a.routes.prompts and "token" not in json.loads(a.file.read_text())
    assert any("Missing or invalid token" in m for m in a.logged)              # the rejection itself is logged


def test_token_compare_is_constant_time(make_app, monkeypatch):
    a = make_app(token=ADMIN)
    calls = []
    real = a.routes.secrets.compare_digest
    monkeypatch.setattr(a.routes.secrets, "compare_digest", lambda x, y: calls.append((x, y)) or real(x, y))
    assert a.post({"greeting": "x", "token": "nope"}).status_code == 401
    assert calls == [(b"nope", ADMIN.encode())]


@pytest.mark.parametrize("bad", [
    {"baseprompt": 5}, {"LLM_temperature": "nan"}, {"LLM_max_tokens": "-5"}, {"READONLY": True},
    {"big": "A" * 100}, {"baseprompt": "A" * 70000}, {"greeting": "half", "LLM_temperature": "abc"},
])
def test_invalid_input_is_rejected_whole_with_400(make_app, bad):
    for token in ("secret", ADMIN):                                            # validated with or without a token set
        a = make_app(token=token)
        r = a.post(dict(bad, token=ADMIN))
        assert r.status_code == 400 and isinstance(r.json()["detail"], str)
        assert a.untouched()                                                   # no partial save (was: saved, then 500)
        assert a.client.get("/prompts").status_code == 200                     # was 500 after a NaN temperature
        assert a.routes.base_prompt()                                          # was AttributeError after baseprompt=5


def test_error_text_does_not_reflect_attacker_keys(make_app):
    a = make_app()
    r = a.post({"<img src=x onerror=alert(1)>": "x"})
    assert r.status_code == 400 and "<img" not in r.text


def test_non_object_body_still_rejected(make_app):
    a = make_app(token=ADMIN)
    assert a.post([1, 2]).status_code == 422 and a.post("x").status_code == 422 and a.untouched()


# ── performance ─────────────────────────────────────────────────────────────
def test_ten_thousand_checks_under_one_second(monkeypatch):
    routes = _routes()
    monkeypatch.setattr(routes, "TOKEN", ADMIN)
    payload = {k: str(v) for k, v in routes.prompts.items() if k != "READONLY"}
    t0 = time.perf_counter()
    for _ in range(10000):
        assert routes.prompts_token_required() and routes.prompts_token_valid(ADMIN)
        assert routes.validate_prompts(payload) is None
    assert time.perf_counter() - t0 < 1.0


def test_oversize_value_is_refused_quickly(make_app):
    a = make_app()
    t0 = time.perf_counter()
    r = a.post({"baseprompt": "A" * 5_000_000})
    assert r.status_code == 400 and time.perf_counter() - t0 < 2.0 and a.untouched()


# ── retry / resilience ──────────────────────────────────────────────────────
def test_wrong_token_then_retry_with_right_token_succeeds(make_app):
    a = make_app(token=ADMIN)
    for guess in ("a", "b", "c", "secret", ""):                                # what the dialog does: 401, ask, retry
        assert a.post({"greeting": "Yo", "token": guess}).status_code == 401
    assert a.untouched()
    for _ in range(2):                                                         # and the retry is idempotent
        r = a.post({"greeting": "Yo", "token": ADMIN})
        assert r.status_code == 200 and r.json() == {"Result": "Prompts updated"}
    assert a.routes.prompts["greeting"] == "Yo" and json.loads(a.file.read_text())["greeting"] == "Yo"


def test_unwritable_prompt_file_fails_safe(make_app, monkeypatch, tmp_path):
    from app.core import prompts as pmod
    a = make_app(token=ADMIN)
    monkeypatch.setattr(pmod, "PROMPT_FILE", str(tmp_path))                    # a directory: open() for write fails
    r = a.post({"greeting": "Yo", "token": ADMIN})
    assert r.status_code == 200 and a.routes.prompts["greeting"] == "Yo"       # in memory, no exception to the client


# ── integration (real app, real routes) ─────────────────────────────────────
def test_default_install_behaves_as_before(make_app):
    """Inert when off: TOKEN left at its default, the bundled dialog's credential-free request still works."""
    a = make_app()                                                             # TOKEN == "secret"
    ui = {k: str(v) for k, v in a.client.get("/prompts").json().items() if k != "READONLY"}
    ui["baseprompt"] = "You are {agentname}."; ui["agentname"] = "Hal"; ui["LLM_temperature"] = "0.5"; ui["LLM_max_tokens"] = "100"
    r = a.post(ui)
    assert r.status_code == 200 and r.json() == {"Result": "Prompts updated"}
    assert a.emitted == [(("update", {"update": "[Prompts Updated - Refresh to reload]", "voice": "user"}), {})]
    assert json.loads(a.file.read_text())["baseprompt"] == "You are {agentname}."
    assert a.routes.TEMPERATURE == 0.5 and a.routes.MAXTOKENS == 100 and a.routes.AGENTNAME == "Hal"
    assert a.routes.baseprompt == "You are Hal."
    assert a.client.get("/resetprompts").json() == a.routes.default_prompts


def test_read_only_mode_unchanged_and_wins_over_token(make_app):
    a = make_app(token=ADMIN, read_only=True)
    for body in ({"greeting": "x"}, {"greeting": "x", "token": ADMIN}):
        r = a.post(body)
        assert r.status_code == 200 and r.json() == {"Result": "Prompts are read-only"}
    assert a.untouched()


def test_startup_warning_only_when_route_is_open(make_app):
    for token, read_only, warned in (("secret", False, True), ("", False, True), (ADMIN, False, False), ("secret", True, False)):
        a = make_app(token=token, read_only=read_only)
        a.logged.clear()
        with a.client:                                                         # runs the app lifespan
            pass
        assert any("/saveprompts is open" in m for m in a.logged) is warned
        assert ADMIN not in "\n".join(a.logged)


def test_alert_route_unaffected(make_app):
    a = make_app(token=ADMIN)
    assert a.client.post("/alert", json={"token": ADMIN, "message": "hi"}).json() == {"status": "Alert sent"}
    assert a.client.post("/alert", json={"token": "x", "message": "hi"}).json() == {"status": "Invalid Token or missing message"}


def test_ui_asks_for_token_on_401_and_keeps_it_in_memory_only():
    html = (CHATBOT / "app/templates/index.html").read_text()
    assert "response.status === 401" in html and "payload.token = adminToken" in html
    assert "localStorage.setItem('adminToken" not in html and "adminToken" not in html.split("<body>")[1]
    readme = (CHATBOT / "README.md").read_text()
    assert "/saveprompts" in readme and "PROMPT_RO" in readme


# ── functional ──────────────────────────────────────────────────────────────
def test_golden_path_with_token_then_error_path(make_app):
    a = make_app(token=ADMIN)
    ui = {k: str(v) for k, v in a.client.get("/prompts").json().items() if k != "READONLY"}
    ui["greeting"] = "Good day"
    assert a.post(ui).status_code == 401                                       # dialog's first try, no token yet
    r = a.post(dict(ui, token=ADMIN))                                          # after the dialog asked for it
    assert r.status_code == 200 and r.json() == {"Result": "Prompts updated"}
    assert a.client.get("/prompts").json()["greeting"] == "Good day" and len(a.emitted) == 1
    r = a.post(dict(ui, token=ADMIN, LLM_temperature="hot"))                   # error path
    assert r.status_code == 400 and r.json() == {"detail": "Invalid number for LLM_temperature"}
    assert a.client.get("/prompts").json()["greeting"] == "Good day" and len(a.emitted) == 1


# ── frame ───────────────────────────────────────────────────────────────────
def test_routes_import_in_subprocess_starts_no_server(tmp_path):
    _routes()
    env = dict(os.environ, PROMPT_FILE=str(tmp_path / "p.json"), OPENAI_API_BASE="http://127.0.0.1:1/v1", TOKEN=ADMIN)
    code = ("import app.api.routes as r; assert r.prompts_token_required(); "
            "assert callable(r.validate_prompts) and r.MAX_PROMPT_LENGTH == 65536; print('imported')")
    p = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and p.stdout.strip().endswith("imported"), p.stderr[-500:]
    assert ADMIN not in p.stdout + p.stderr and "Uvicorn running" not in p.stderr
