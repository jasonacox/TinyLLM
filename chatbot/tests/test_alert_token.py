"""POST /alert never logs the submitted token and compares it in constant time — categories: unit, security,
performance, retry, integration, functional, frame.
Run: pytest chatbot/tests -q   (offline: the socket.io emit, the LLM and outbound HTTP are replaced in-process)."""
import asyncio, json, logging, os, subprocess, sys, time
from pathlib import Path

import pytest

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
os.environ.setdefault("SEARXNG", "")                                   # no search-server probe during import
os.chdir(CHATBOT)                                                      # routes.py loads app/templates relatively
from fastapi.testclient import TestClient    # noqa: E402
from app.api import routes                   # noqa: E402
from app.rag import rag                      # noqa: E402
from app.image.openai_generator import OpenAIImageGenerator   # noqa: E402

TOKEN = "admin-token-Zq7-canary"
OK = b'{"status":"Alert sent"}'
BAD = b'{"status":"Invalid Token or missing message"}'


@pytest.fixture
def emitted(monkeypatch):
    sent = []

    async def emit(*args, **kwargs):
        sent.append((args, kwargs))
    monkeypatch.setattr(routes, "TOKEN", TOKEN)
    monkeypatch.setattr(routes.sio, "emit", emit)
    return sent


@pytest.fixture
def web(emitted):
    return TestClient(routes.app)


@pytest.fixture
def logs(caplog):
    caplog.set_level(logging.DEBUG, logger="app.core.config")
    return caplog


def text(caplog):
    return "\n".join(r.getMessage() for r in caplog.records)


# ── unit ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("body", [
    {}, {"message": "hi"}, {"token": TOKEN}, {"token": "", "message": "hi"},
    {"token": TOKEN[:-1], "message": "hi"}, {"token": TOKEN + "x", "message": "hi"},
    {"token": TOKEN.upper(), "message": "hi"}, {"token": " " + TOKEN, "message": "hi"},
])
def test_missing_or_wrong_token_is_refused(web, emitted, body):
    r = web.post("/alert", json=body)
    assert (r.status_code, r.content) == (200, BAD) and emitted == []


@pytest.mark.parametrize("token", [None, 0, 1, 1.5, True, [TOKEN], {"token": TOKEN}, [], {}])
def test_non_string_token_is_refused_without_raising(web, emitted, token):
    r = web.post("/alert", json={"token": token, "message": "hi"})
    assert (r.status_code, r.content) == (200, BAD) and emitted == []


def test_non_ascii_token_compares_as_bytes(web, emitted, monkeypatch):
    monkeypatch.setattr(routes, "TOKEN", "tökén-✓")          # hmac.compare_digest on str would raise TypeError here
    assert web.post("/alert", json={"token": "tökén-✓", "message": "hi"}).content == OK
    assert web.post("/alert", json={"token": "tökén-x", "message": "hi"}).content == BAD
    assert web.post("/alert", json={"token": "token-✓", "message": "hi"}).content == BAD


def test_lone_surrogate_token_does_not_raise(web, emitted):
    r = web.post("/alert", content=b'{"token": "\\ud800", "message": "hi"}', headers={"Content-Type": "application/json"})
    assert (r.status_code, r.content) == (200, BAD) and emitted == []


# ── security ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("body", [
    {"token": TOKEN[:-1] + "x", "message": "hi"},            # near miss: one character off
    {"tokne": TOKEN, "message": "hi"},                       # real token, typo'd field name
    {"Token": TOKEN, "message": "hi"},                       # real token, wrong case field name
    {"token": TOKEN},                                        # real token, message forgotten
    {"token": [TOKEN], "message": "hi"},                     # real token, wrong type
    {"token": {"value": TOKEN}, "message": "hi"},
    {"auth": {"token": TOKEN}, "message": "hi"},
])
def test_failed_attempt_never_logs_a_submitted_token(web, logs, body):
    assert web.post("/alert", json=body).content == BAD
    out = text(logs)
    assert "Alert: Invalid token or missing message" in out            # the failure itself is still logged
    assert TOKEN not in out and TOKEN[:-1] not in out


def test_failed_attempt_logs_field_names_and_message(web, logs):
    web.post("/alert", json={"tokne": "whatever", "message": "disk full"})
    out = text(logs)
    assert "'tokne'" in out and "'message'" in out and "'disk full'" in out and "whatever" not in out


def test_successful_alert_does_not_log_the_token_at_debug(web, logs):
    assert web.post("/alert", json={"token": TOKEN, "message": "hi"}).content == OK
    assert "Received alert: 'hi'" in text(logs) and TOKEN not in text(logs)


def test_log_line_cannot_be_forged_with_control_characters(web, logs):
    evil = "x\n2026-01-01 00:00:00 INFO Alert sent\r\x1b[2J \x00"
    web.post("/alert", json={"token": "nope", "message": evil, evil: 1})
    recs = [r.getMessage() for r in logs.records if r.getMessage().startswith("Alert:")]
    assert len(recs) == 1
    assert all(c.isprintable() for c in recs[0])                       # no newline, CR, ESC, NUL or U+2028 survives


def test_log_line_is_bounded(web, logs):
    body = {"token": "nope", "message": "A" * 1_000_000}
    body.update({f"field{i}" + "k" * 500: i for i in range(500)})
    web.post("/alert", json=body)
    recs = [r.getMessage() for r in logs.records if r.getMessage().startswith("Alert:")]
    assert len(recs) == 1 and len(recs[0]) < 800


def test_token_is_compared_with_compare_digest_on_bytes(web, monkeypatch):
    seen = []
    real = routes.hmac.compare_digest

    def spy(a, b):
        seen.append((a, b))
        return real(a, b)
    monkeypatch.setattr(routes.hmac, "compare_digest", spy)
    web.post("/alert", json={"token": "guess", "message": "hi"})
    assert seen == [(b"guess", TOKEN.encode())]


def test_stock_lookup_does_not_log_the_api_key(logs, monkeypatch):
    urls = []

    class Reply:
        status_code = 200

        def json(self):
            return {"Global Quote": {"05. price": "1.23"}}

    async def symbol(*args, **kwargs):
        return "ACME"
    monkeypatch.setattr(rag, "ALPHA_KEY", "alpha-key-canary-77")
    monkeypatch.setattr(rag, "ask_llm", symbol)
    monkeypatch.setattr(rag.requests, "get", lambda url, **kw: urls.append(url) or Reply())
    assert asyncio.run(rag.get_stock("Acme")) == "The price of Acme (symbol ACME) is $1.23."
    assert urls and "apikey=alpha-key-canary-77" in urls[0]            # the request itself is unchanged
    assert "Fetching stock price for Acme" in text(logs) and "alpha-key-canary-77" not in text(logs)


def test_image_generator_does_not_log_the_api_key(logs, monkeypatch):
    seen = []

    class Reply:
        status_code = 200
    gen = OpenAIImageGenerator(api_key="sk-image-canary-55")
    monkeypatch.setattr("app.image.openai_generator.requests.get", lambda url, **kw: seen.append(kw["headers"]) or Reply())
    assert gen.test_connection() is True
    assert seen[0]["Authorization"] == "Bearer sk-image-canary-55"     # the request itself is unchanged
    assert "OpenAI ImageGenerator params" in text(logs) and "sk-image-canary-55" not in text(logs)


def test_stats_shows_no_secret_value(web, monkeypatch):
    """Regression guard, not a fix: /stats already masks these. It does show internal URLs (see PR text)."""
    secrets = {"TOKEN": TOKEN, "API_KEY": "sk-llm-canary-11", "LITELLM_KEY": "sk-lite-canary-22",
               "ALPHA_KEY": "alpha-canary-33", "OPENAI_IMAGE_API_KEY": "sk-img-canary-44"}
    for name, value in secrets.items():
        monkeypatch.setattr(routes, name, value)
    monkeypatch.setattr(routes, "get_image_generator", lambda: None)   # no SwarmUI probe
    for url in ("/stats", "/stats?format=json"):
        r = web.get(url)
        assert r.status_code == 200 and not [s for s in secrets.values() if s in r.text]


# ── performance ─────────────────────────────────────────────────────────────
def test_ten_thousand_failed_attempts_under_two_seconds(emitted):
    logging.getLogger("app.core.config").disabled = True              # time the handler, not the log sink
    body = {"token": TOKEN[:-1] + "x", "message": "m" * 4096, "extra": 1}

    async def run():
        for _ in range(10_000):
            await routes.alert(body)
    try:
        start = time.perf_counter()
        asyncio.run(run())
        elapsed = time.perf_counter() - start
    finally:
        logging.getLogger("app.core.config").disabled = False
    assert elapsed < 2.0 and emitted == []


def test_megabyte_message_refusal_is_fast(emitted):
    body = {"token": "nope", "message": "A" * 1_000_000}
    start = time.perf_counter()
    for _ in range(20):
        asyncio.run(routes.alert(body))
    assert time.perf_counter() - start < 2.0


# ── retry ───────────────────────────────────────────────────────────────────
def test_repeated_failures_keep_failing_safe_and_do_not_lock_out(web, emitted):
    for i in range(50):
        assert web.post("/alert", json={"token": f"guess{i}", "message": "hi"}).content == BAD
    assert emitted == []
    assert web.post("/alert", json={"token": TOKEN, "message": "hi"}).content == OK and len(emitted) == 1


def test_handler_never_raises_on_hostile_bodies(emitted):
    for body in ({}, {"token": None}, {"token": b"bytes", "message": 1}, {"token": "\udcff", "message": None},
                 {"token": object(), "message": object()}, {1: 2, None: 3, "message": "x"}):
        assert asyncio.run(routes.alert(body)) == {"status": "Invalid Token or missing message"}
    assert emitted == []


# ── integration ─────────────────────────────────────────────────────────────
def test_valid_token_broadcasts_exactly_as_before(web, emitted):
    assert web.post("/alert", json={"token": TOKEN, "message": "Server restart at 5"}).content == OK
    assert emitted == [(("update", {"update": "Server restart at 5", "voice": "user"}), {})]


def test_non_string_message_is_passed_through_unchanged(web, emitted):
    assert web.post("/alert", json={"token": TOKEN, "message": {"a": [1, None]}}).content == OK
    assert emitted[0][0][1] == {"update": {"a": [1, None]}, "voice": "user"}


def test_non_object_body_is_still_a_422(web, emitted):
    for body in (["x"], "x", 5, None):
        assert web.post("/alert", json=body).status_code == 422
    assert web.post("/alert", content=b"{not json", headers={"Content-Type": "application/json"}).status_code == 422
    assert emitted == []


def test_default_token_is_unchanged_and_still_works(web, emitted, monkeypatch):
    env = dict(os.environ, PYTHONPATH=str(CHATBOT)); env.pop("TOKEN", None)
    out = subprocess.run([sys.executable, "-c", "from app.core import config; print(config.TOKEN)"],
                         cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "secret", out.stderr
    monkeypatch.setattr(routes, "TOKEN", "secret")
    assert web.post("/alert", json={"token": "secret", "message": "hi"}).content == OK


# ── functional ──────────────────────────────────────────────────────────────
def test_golden_path_then_error_path(web, emitted, logs):
    good = web.post("/alert", json={"token": TOKEN, "message": "Lunch is ready"})
    assert (good.status_code, good.headers["content-type"], good.content) == (200, "application/json", OK)
    bad = web.post("/alert", json={"token": "wrong-" + TOKEN, "message": "Lunch is ready"})
    assert (bad.status_code, bad.headers["content-type"], bad.content) == (200, "application/json", BAD)
    assert len(emitted) == 1 and TOKEN not in text(logs)
    assert json.loads(bad.content) == {"status": "Invalid Token or missing message"}


# ── frame ───────────────────────────────────────────────────────────────────
def test_import_starts_no_server_and_debug_dump_masks_secrets():
    canaries = {"TOKEN": "tok-canary-aa", "OPENAI_API_KEY": "sk-canary-bb", "LITELLM_KEY": "sk-canary-cc",
                "WEAVIATE_AUTH_KEY": "weav-canary-dd", "ALPHA_KEY": "alpha-canary-ee",
                "OPENAI_IMAGE_API_KEY": "sk-canary-ff"}
    env = dict(os.environ, PYTHONPATH=str(CHATBOT), DEBUG="true", SEARXNG="", **canaries)
    code = ("import threading, hmac\n"
            "from app.api import routes\n"
            "assert routes.hmac is hmac and routes.TOKEN == 'tok-canary-aa'\n"
            "print('threads', threading.active_count())\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "Uvicorn running" not in out.stdout + out.stderr
    assert "Configuration Settings:" in out.stderr                     # the debug dump did run
    assert not [c for c in canaries.values() if c in out.stdout + out.stderr]
