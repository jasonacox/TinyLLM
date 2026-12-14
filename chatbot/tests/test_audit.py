"""Audit log - categories: unit, security, performance, retry, integration, functional, frame.
Run: pytest chatbot/tests/test_audit.py -q   (offline; the LLM is a fake, the log goes to tmp_path)."""
import asyncio, hashlib, json, logging, os, queue, stat, subprocess, sys, threading, time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
from app.core import audit, identity   # noqa: E402

SECRET = "sk-test-0123456789abcdefghij"


@pytest.fixture
def on(tmp_path, monkeypatch):
    """Audit switched on, writing to a fresh file. Yields the path."""
    path = tmp_path / "audit.log"
    monkeypatch.setattr(audit, "AUDIT_LOG", str(path)); monkeypatch.setattr(audit, "CONTENT", False)
    monkeypatch.setattr(audit, "_failed", False); monkeypatch.setattr(audit, "_queue", queue.Queue(audit.QUEUE_MAX))
    yield path
    audit.close(); audit._sessions.clear(); audit._gone.clear(); audit._caller.set(None)


@pytest.fixture
def off(monkeypatch):
    monkeypatch.setattr(audit, "AUDIT_LOG", "")


@pytest.fixture
def proxy(monkeypatch):
    monkeypatch.setattr(identity, "IDENTITY_HEADER", "X-Forwarded-User")
    monkeypatch.setattr(identity, "TRUSTED_PROXIES", "127.0.0.1,::1")


def read(path):
    """Flush the writer and return (events, raw text)."""
    audit.close()
    raw = Path(path).read_text(encoding="utf-8") if Path(path).exists() else ""
    return [json.loads(line) for line in raw.splitlines()], raw


def env(user=None, peer="127.0.0.1", fwd=None):
    """A python-socketio connect environ as engineio builds it."""
    headers = [(b"x-forwarded-user", user.encode())] if user else []
    e = {"REMOTE_ADDR": "127.0.0.1", "asgi.scope": {"client": (peer, 40000), "headers": headers}}
    if user: e["HTTP_X_FORWARDED_USER"] = user
    if fwd: e["HTTP_X_FORWARDED_FOR"] = fwd
    return e


# ── unit ────────────────────────────────────────────────────────────────────
def test_event_has_timestamp_name_user_session_and_omits_empty_fields(on):
    audit.event("tool", "sid1", tool="news", nothing=None)
    (e,), raw = read(on)
    assert raw.endswith("\n") and list(e)[:2] == ["ts", "event"]
    ts = datetime.fromisoformat(e.pop("ts"))
    assert ts.utcoffset().total_seconds() == 0 and abs((datetime.now(timezone.utc) - ts).total_seconds()) < 60
    assert e == {"event": "tool", "user": "anonymous", "addr": "", "session": "sid1", "tool": "news"}


def test_model_comes_from_the_session_table(on, monkeypatch):
    monkeypatch.setattr(audit, "_clients", {"sid1": {"model": "llama3:8b"}})
    audit.event("prompt", "sid1", text="hi"); audit.event("prompt", "gone", text="hi")
    (a, b), _ = read(on)
    assert a["model"] == "llama3:8b" and "model" not in b


def test_text_is_logged_as_length_and_hash_only_by_default(on):
    audit.event("prompt", "s", text="my salary is 123")
    (e,), raw = read(on)
    assert e["chars"] == 16 and e["sha256"] == hashlib.sha256(b"my salary is 123").hexdigest()
    assert "text" not in e and "salary" not in raw


def test_content_on_includes_text_truncated_to_max_chars(on, monkeypatch):
    monkeypatch.setattr(audit, "CONTENT", True); monkeypatch.setattr(audit, "MAX_CHARS", 10)
    audit.event("prompt", "s", text="0123456789ABCDEF"); audit.event("response", "s", text="")
    (e, empty), _ = read(on)
    assert e["text"] == "0123456789" and e["chars"] == 16
    assert empty["text"] == "" and empty["chars"] == 0


@pytest.mark.parametrize("url,host", [
    ("https://user:pw@example.com:8443/reset/tok123?key=abc#frag", "example.com:8443"),
    ("http://EXAMPLE.org/a b", "example.org"), ("http://[::1]:99999/", ""), ("httpgarbage", ""), ("", ""), (None, None)])
def test_url_is_reduced_to_host(on, url, host):
    audit.event("tool", "s", tool="url", url=url)
    (e,), raw = read(on)
    assert e.get("host") == host and "tok123" not in raw and "abc" not in raw and "pw" not in raw


def test_error_is_class_name_only_unless_content_on(on, monkeypatch):
    err = RuntimeError(f"GET https://api.example.com/q?apikey={SECRET} failed for prompt 'private words'")
    audit.event("error", "s", error=err)
    monkeypatch.setattr(audit, "CONTENT", True)
    audit.event("error", "s", error=err)
    (a, b), raw = read(on)
    assert a["error"] == "RuntimeError" and a["outcome"] == "error" and "detail" not in a
    assert b["detail"] == "GET https://api.example.com/q failed for prompt 'private words'" and SECRET not in raw


@pytest.mark.parametrize("value", [{"a": [1, 2]}, b"\xff\x00", object(), "x" * 100_000, 3.5, True, -1, "\ud800 lone surrogate"])
def test_any_value_is_accepted_and_strings_are_bounded(on, value):
    audit.event("upload", value if isinstance(value, str) else "s", file=value, text=value, session=value)
    (e,), raw = read(on)
    assert len(raw) < 1000 and len(str(e["file"])) <= audit.MAX_FIELD


def test_connect_remembers_the_user_and_a_late_event_after_disconnect_keeps_it(on, proxy, monkeypatch):
    monkeypatch.setattr(audit, "GONE_MAX", 3); monkeypatch.setattr(audit, "_gone", type(audit._gone)())
    audit.connect("sid1", env(user="alice", fwd="6.6.6.6, 198.51.100.7")); audit.event("prompt", "sid1", text="x")
    audit.disconnect("sid1"); audit.event("tool", "sid1", tool="url")           # a fetch that finished after the tab closed
    events, _ = read(on)
    assert [e["event"] for e in events] == ["connect", "prompt", "disconnect", "tool"]
    assert [e["user"] for e in events] == ["alice"] * 4 and {e["addr"] for e in events} == {"127.0.0.1"}
    assert events[0]["forwarded_for"] == "198.51.100.7"                         # only the hop our proxy added
    assert "sid1" not in audit._sessions
    for i in range(10):                                                         # the memory of closed sessions is bounded
        audit.connect(f"later{i}", env(user="bob")); audit.disconnect(f"later{i}")
    audit.disconnect("never-connected"); audit.disconnect(["unhashable"])
    audit.event("tool", "sid1", tool="url")
    assert list(audit._gone) == ["later7", "later8", "later9"] and not audit._sessions
    assert read(on)[0][-1]["user"] == "anonymous"                               # forgotten, never somebody else


def test_numbers_cannot_grow_the_line_or_break_the_json(on):
    audit.event("tool", "s", tool="rag", results=10 ** 4000, nan=float("nan"), inf=float("-inf"), tokens=212, tps=3.5, edit=True)
    (e,), raw = read(on)
    json.loads(raw, parse_constant=lambda name: pytest.fail(f"{name} is not JSON"))
    assert len(raw) < 1000 and len(e["results"]) == audit.MAX_FIELD and (e["nan"], e["inf"]) == ("nan", "-inf")
    assert (e["tokens"], e["tps"], e["edit"]) == (212, 3.5, True)


def test_socket_events_use_the_session_owner_and_http_events_the_http_caller(on):
    audit._sessions["sid1"] = {"user": "alice", "addr": "10.0.0.1"}
    audit._caller.set({"user": "bob", "addr": "10.0.0.2"})                      # some HTTP request's context
    audit.event("prompt", "sid1", text="x")                                     # socket event: bob's context must not leak in
    audit.event("upload", session="sid1", file="a.png")                         # HTTP event naming alice's session: still bob
    audit.event("prompt", "unknown-sid", text="x")
    events, _ = read(on)
    assert [(e["user"], e["addr"], e["session"]) for e in events] == [
        ("alice", "10.0.0.1", "sid1"), ("bob", "10.0.0.2", "sid1"), ("anonymous", "", "unknown-sid")]


def test_reserved_fields_cannot_be_overridden_by_event_fields(on):
    audit.event("tool", "s", user="root", ts="1970", session="other", event="x")
    (e,), _ = read(on)
    assert e["user"] == "anonymous" and e["session"] == "s" and e["ts"] != "1970"


# ── security ────────────────────────────────────────────────────────────────
HOSTILE = 'x\n{"ts": "2020-01-01T00:00:00+00:00", "event": "forged", "user": "admin"}\r\n\x1b[2J\x00\x7f\x85  "}\n'


def test_log_injection_cannot_forge_or_split_lines(on, monkeypatch):
    monkeypatch.setattr(audit, "CONTENT", True)
    audit._sessions[HOSTILE] = {"user": HOSTILE, "addr": HOSTILE}          # even if a hostile name got this far
    audit.event("prompt", HOSTILE, text=HOSTILE, file=HOSTILE)
    audit.event(HOSTILE, "s", error=ValueError(HOSTILE))
    events, raw = read(on)
    assert raw.count("\n") == 2 and len(events) == 2                       # two events, two lines, nothing extra
    assert [e["event"] for e in events] == ["prompt", HOSTILE] and all(e["user"] != "admin" for e in events)
    assert events[0]["text"] == HOSTILE and events[0]["user"] == HOSTILE   # round-trips as data, not as structure
    assert not [c for c in raw if c != "\n" and (ord(c) < 32 or ord(c) >= 127)]   # no raw control or non-ASCII bytes


def test_control_characters_in_the_identity_header_never_become_a_user(on, proxy):
    audit.connect("s", env(user="alice\r\nadmin"))
    (e,), _ = read(on)
    assert e["user"] == "anonymous"


def test_socket_without_a_peer_address_is_anonymous_not_engineios_constant_remote_addr(on, proxy):
    e = {"REMOTE_ADDR": "127.0.0.1", "asgi.scope": {"client": None}, "HTTP_X_FORWARDED_USER": "admin", "HTTP_X_FORWARDED_FOR": "10.0.0.1"}
    audit.connect("uds", e); audit.connect("bare", {"REMOTE_ADDR": "127.0.0.1", "HTTP_X_FORWARDED_USER": "admin"})   # e.g. uvicorn --uds
    events, _ = read(on)
    assert [(x["user"], x["addr"], "forwarded_for" in x) for x in events] == [("anonymous", "", False)] * 2
    assert identity.from_environ(e).user == "anonymous"                         # the same answer as the shared helper


def test_repeated_identity_header_gives_the_user_the_identity_helper_gives(on, proxy):
    from starlette.requests import Request
    scope = {"type": "http", "client": ("127.0.0.1", 1), "headers": [
        (b"x-forwarded-user", b"alice"), (b"X-Forwarded-User", b"mallory"), (b"x-forwarded-for", b"6.6.6.6"), (b"x-forwarded-for", b"1.1.1.1, 198.51.100.7")]}
    who = audit._from_scope(scope)
    assert who == {"user": identity.from_request(Request(scope)).user, "addr": "127.0.0.1", "forwarded_for": "198.51.100.7"}
    assert who["user"] == "anonymous"        # the header twice: identity believes neither copy, so neither does the log


def test_spoofed_identity_from_untrusted_peer_is_logged_as_anonymous(on, proxy):
    audit.connect("s", env(user="admin", peer="203.0.113.9", fwd="10.0.0.1"))
    (e,), _ = read(on)
    assert e["user"] == "anonymous" and e["addr"] == "203.0.113.9" and "forwarded_for" not in e


@pytest.mark.parametrize("text,gone", [
    (f"Authorization: Bearer {SECRET}", SECRET), ("authorization=Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA"),
    (f"curl -H 'X-Api-Key: {SECRET}' http://h/", SECRET), ("api_key=abc123def456", "abc123def456"),
    ('{"token": "tok-99887766"}', "tok-99887766"), ("password = hunter2!", "hunter2"),
    (f"my key is {SECRET} ok", SECRET), ("bearer abcdefgh12345678", "abcdefgh12345678"),
    ("see https://u:hunter2@h.example/p/a?sig=deadbeef&x=1#t", "hunter2"), ("see https://h.example/p/a?sig=deadbeef&x=1", "deadbeef"),
    ("the deployment key is Asimov-3-Laws-custom", "Asimov-3-Laws-custom"),
    ("Authorization: token ghp_abcdefghijklmnop1234", "ghp_"), ("client_secret=Zq8hunter2value", "Zq8hunter2value"),
    ("OPENAI_API_KEY=abcd1234efgh", "abcd1234efgh"), ("AWS_SECRET_ACCESS_KEY: wJalrXUtnFEMIK7MDENG", "wJalrXUtnFEMIK7MDENG"),
    ("refresh_token=r3fr3shvalue99&x=1", "r3fr3shvalue99"), ('{"db_password": "two words"}', "words")])
def test_secrets_are_redacted_from_logged_text(on, monkeypatch, text, gone):
    monkeypatch.setattr(audit, "CONTENT", True); monkeypatch.setattr(audit, "_OWN_SECRETS", ["Asimov-3-Laws-custom"])
    assert gone not in audit.scrub(text)
    audit.event("prompt", "s", text=text, file=text); audit.event("error", "s", error=OSError(text))
    events, raw = read(on)
    assert gone not in raw and events[0]["chars"] == len(text)


def test_redaction_keeps_ordinary_text_and_url_paths():
    text = "The secret garden: a token gesture. Read https://example.com/docs/page then reply."
    assert audit.scrub(text) == text


def test_redaction_time_is_linear_in_hostile_text():
    start = time.perf_counter()
    for text in ("token" * 20_000, "a_" * 50_000, "a-" * 50_000, "secret " * 15_000, "=:" * 50_000):
        audit.scrub(text)
    assert time.perf_counter() - start < 1.0                                    # 100,000 characters each; quadratic would take minutes


def test_a_secret_cut_by_the_length_bound_is_still_redacted(on, monkeypatch):
    monkeypatch.setattr(audit, "CONTENT", True); monkeypatch.setattr(audit, "MAX_CHARS", 20)
    audit.event("prompt", "s", text="0123456789 " + SECRET)
    (e,), raw = read(on)
    assert "sk-test" not in raw and len(e["text"]) <= 20


def test_file_is_created_private(on):
    audit.event("connect", "s")
    read(on)
    assert stat.S_IMODE(on.stat().st_mode) == 0o600


def test_own_secrets_are_read_from_the_environment():
    code = "from app.core import audit as a; print(a.scrub('k=Zx9-deployment-key-1 t=hunter22 short'))"
    out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, capture_output=True, text=True, timeout=30,
                         env={"PATH": "/usr/bin:/bin", "OPENAI_API_KEY": "Zx9-deployment-key-1", "TOKEN": "hunter22", "ALPHA_KEY": "short"})
    assert out.stdout.strip() == "k=[redacted] t=[redacted] short", out.stderr


# ── performance ─────────────────────────────────────────────────────────────
def test_ten_thousand_events_under_two_seconds_and_none_lost(on, monkeypatch):
    monkeypatch.setattr(audit, "_clients", {"s": {"model": "llama3:8b"}})
    start = time.perf_counter()
    for i in range(10_000):
        audit.event("prompt", "s", text="what is the weather in Paris today?", n=i)
    calls = time.perf_counter() - start
    events, _ = read(on)
    assert calls < 2.0, f"10k event() calls took {calls:.2f}s"                 # bound on the caller (event loop) side
    assert time.perf_counter() - start < 5.0 and [e["n"] for e in events] == list(range(10_000))   # written, in order


def test_event_does_not_wait_for_a_slow_disk(on, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(audit._FileHandler, "emit", lambda self, record: release.wait(10))   # a disk that hangs
    start = time.perf_counter()
    for _ in range(20):
        audit.event("prompt", "s", text="x")
    took, waiting = time.perf_counter() - start, audit._queue.qsize()
    release.set()
    assert took < 0.2 and waiting >= 19                                         # returned at once; the writer was stuck


def test_off_is_a_cheap_noop(off, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    threads = threading.active_count()
    start = time.perf_counter()
    for _ in range(100_000):
        audit.event("prompt", "s", text="x")
    assert time.perf_counter() - start < 0.25                                   # ~0.1 microseconds each, 2.5 allowed
    audit.connect("s", env()); audit.disconnect("s")
    assert audit._listener is None and audit._queue.empty() and not audit._sessions
    assert threading.active_count() == threads and not list(tmp_path.iterdir())


# ── retry / fail-safe (no external calls: a broken disk must never raise) ────
def test_unwritable_path_never_raises_logs_once_and_recovers(on, monkeypatch, caplog):
    target = on.parent / "missing" / "audit.log"
    monkeypatch.setattr(audit, "AUDIT_LOG", str(target))
    with caplog.at_level(logging.ERROR, logger="app.core.audit"):
        for _ in range(50):
            audit.event("prompt", "s", text="x")
        audit.close()
    assert len([r for r in caplog.records if "Audit log failure" in r.getMessage()]) == 1 and not target.exists()
    target.parent.mkdir()                                                       # the disk comes back
    audit.event("prompt", "s", text="x")
    assert len(read(target)[0]) == 1


def test_path_that_is_a_directory_never_raises(on, monkeypatch):
    monkeypatch.setattr(audit, "AUDIT_LOG", str(on.parent))
    audit.event("prompt", "s", text="x"); audit.close()
    assert audit._failed is True


def test_full_queue_drops_events_without_raising(on, monkeypatch, caplog):
    monkeypatch.setattr(audit, "_queue", queue.Queue(2)); monkeypatch.setattr(audit, "_start", lambda: None)   # writer stuck
    with caplog.at_level(logging.ERROR, logger="app.core.audit"):
        for _ in range(10):
            audit.event("prompt", "s", text="x")
    assert audit._queue.qsize() == 2 and len(caplog.records) == 1


def test_internal_error_never_reaches_the_caller(on, monkeypatch):
    monkeypatch.setattr(audit.json, "dumps", lambda *a, **k: 1 / 0)
    audit.event("prompt", "s", text="x"); audit.connect("s", None); audit.disconnect("s")
    assert audit._failed is True


def test_daily_rotation_and_retention_by_age(on, monkeypatch):
    monkeypatch.setattr(audit, "RETENTION_DAYS", 90)
    day = 86400
    audit.event("connect", "day-one"); read(on)
    two_days_ago = time.time() - 2 * day
    os.utime(on, (two_days_ago, two_days_ago))                                  # fake clock: the file was last written two days ago
    planted = {"audit.log.2020-01-01": 100, "audit.log.2021-06-30": 10, "audit.log.bak": 100, "other.log.2020-01-01": 100}
    for name, age in planted.items():
        (on.parent / name).write_text("old\n"); os.utime(on.parent / name, (time.time() - age * day,) * 2)
    audit.event("connect", "today")                                             # first write after midnight rotates
    events, _ = read(on)
    rotated = on.parent / ("audit.log." + time.strftime("%Y-%m-%d", time.gmtime(two_days_ago)))
    assert [e["session"] for e in events] == ["today"] and "day-one" in rotated.read_text()
    assert stat.S_IMODE(on.stat().st_mode) == 0o600 and stat.S_IMODE(rotated.stat().st_mode) == 0o600
    left = {p.name for p in on.parent.iterdir()}
    assert "audit.log.2020-01-01" not in left                                   # older than 90 days: deleted
    assert {"audit.log.2021-06-30", "audit.log.bak", "other.log.2020-01-01"} <= left   # recent, or not ours: kept


def test_retention_zero_keeps_everything(on, monkeypatch):
    monkeypatch.setattr(audit, "RETENTION_DAYS", 0)
    audit.event("connect", "s"); read(on)
    os.utime(on, (time.time() - 2 * 86400,) * 2)
    old = on.parent / "audit.log.2020-01-01"; old.write_text("old\n"); os.utime(old, (0, 0))
    audit.event("connect", "s"); read(on)
    assert old.exists()


# ── integration (the real routes module; skipped, not failed, on a minimal install) ──
def _routes():
    for dep in ("pandas", "pypandoc", "pypdf", "weaviate", "bs4", "aiohttp", "PIL", "pillow_heif", "slowapi", "socketio"):
        pytest.importorskip(dep)
    from app.api import routes
    return routes


def _chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


async def _chat(routes, sid, prompts, user=None):
    """connect -> each prompt answered by the streaming loop -> disconnect, through the real socket.io handlers."""
    await routes.handle_connect(sid, env(user=user))
    for p in prompts:
        result = await routes.handle_message(sid, {"prompt": p, "show": True})
        assert result == {"status": "Message received"}
        for _ in range(100):
            if routes.client[sid]["prompt"] == "":
                break
            await asyncio.sleep(0.05)
    await routes.handle_disconnect(sid)
    await asyncio.sleep(0.15)                                                   # let the session's loop notice and end


@pytest.fixture
def chatbot(monkeypatch):
    """The real routes module with a fake LLM and a recording socket."""
    routes = _routes()
    emitted = []
    async def emit(event, data=None, **kw): emitted.append((event, json.dumps(data, sort_keys=True), kw.get("room")))
    async def ask(prompt, session_id, sio):
        if "explode" in prompt:
            raise ConnectionError(f"POST http://llm.internal/v1?api_key={SECRET} refused")
        return [_chunk("Hello "), _chunk("there")]
    async def fetch(url): return "page text" if "good" in url else ""
    monkeypatch.setattr(routes.sio, "emit", emit); monkeypatch.setattr(routes, "ask", ask)
    monkeypatch.setattr(routes, "extract_text_from_url", fetch)
    monkeypatch.setattr(routes, "get_models", lambda: ["llama3:8b", "llama3.2:3b"])
    monkeypatch.setattr(routes, "warm_model_background", lambda m: None)
    monkeypatch.setattr(routes, "VERSION", "test"); monkeypatch.setattr(routes, "MYMODEL", "llama3:8b")
    monkeypatch.setattr(audit, "_clients", routes.client)
    routes.emitted = emitted
    yield routes
    routes.client.pop("sid-a", None)


def test_socket_session_is_recorded_end_to_end(on, proxy, chatbot):
    async def go():
        await chatbot.handle_connect("sid-a", env(user="alice"))
        await chatbot.change_model("sid-a", "llama3.2:3b"); await chatbot.change_model("sid-a", "no-such-model")
        await _chat(chatbot, "sid-a", ["tell me a secret plan", "https://good.example/private/doc?token=abc123"], user="alice")
    asyncio.run(go())
    events, raw = read(on)
    assert [(e["event"], e.get("tool") or e.get("outcome")) for e in events] == [
        ("connect", None), ("model.change", "ok"), ("model.change", "rejected"), ("connect", None),
        ("prompt", None), ("response", None), ("prompt", None), ("tool", "url"), ("response", None), ("disconnect", None)]
    assert {e["user"] for e in events} == {"alice"} and {e["session"] for e in events} == {"sid-a"}
    assert {e["addr"] for e in events} == {"127.0.0.1"}
    assert events[1]["previous"] == "llama3:8b" and events[1]["model"] == "llama3.2:3b" and events[2]["requested"] == "no-such-model"
    prompt, response, tool = events[4], events[5], events[7]
    assert prompt["chars"] == 21 and prompt["sha256"] == hashlib.sha256(b"tell me a secret plan").hexdigest()
    assert response["tokens"] == 2 and response["chars"] == len("Hello there") and response["duration_ms"] >= 0
    assert response["model"] == "llama3.2:3b" and tool["host"] == "good.example" and tool["outcome"] == "ok"
    assert "secret plan" not in raw and "Hello there" not in raw and "abc123" not in raw and "/private/doc" not in raw


def test_llm_error_is_recorded_and_the_client_is_told(on, chatbot):
    asyncio.run(_chat(chatbot, "sid-a", ["hello first", "please explode"]))
    events, raw = read(on)
    assert [e["event"] for e in events] == ["connect", "prompt", "response", "prompt", "error", "disconnect"]
    assert events[4]["error"] == "ConnectionError" and events[4]["outcome"] == "error" and events[4]["user"] == "anonymous"
    assert SECRET not in raw and "llm.internal" not in raw                       # the exception text is not logged
    assert any("An error occurred" in data for _, data, _ in chatbot.emitted)


def test_broken_audit_disk_does_not_break_a_chat(on, chatbot, monkeypatch):
    monkeypatch.setattr(audit, "AUDIT_LOG", str(on.parent / "missing" / "audit.log"))
    asyncio.run(_chat(chatbot, "sid-a", ["hello"]))                             # _chat asserts the handler's normal reply
    audit.close()
    assert audit._failed is True
    assert ("update", json.dumps({"update": "Hello ", "voice": "ai"}, sort_keys=True), "sid-a") in chatbot.emitted


def test_off_the_chatbot_behaves_exactly_as_with_audit_on(on, chatbot, monkeypatch):
    prompts = ["hello", "please explode", "https://bad.example/x", "/model llama3.2:3b", "/nope"]
    asyncio.run(_chat(chatbot, "sid-a", prompts))
    with_audit = [e for e in chatbot.emitted if "TPS" not in e[1]]; chatbot.emitted.clear()   # the footer carries a timing
    assert len(read(on)[0]) >= 8
    on.unlink(); monkeypatch.setattr(audit, "AUDIT_LOG", "")
    asyncio.run(_chat(chatbot, "sid-a", prompts))
    assert [e for e in chatbot.emitted if "TPS" not in e[1]] == with_audit and len(with_audit) > 10   # same messages to the client
    assert not on.exists() and audit._listener is None


def test_http_routes_are_recorded_with_the_http_caller(on, proxy, chatbot, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(chatbot, "TOKEN", "admin-token-42"); monkeypatch.setattr(chatbot, "PROMPT_RO", True)
    audit._sessions["victim"] = {"user": "victim-user", "addr": "10.9.9.9"}
    app = audit._Middleware(chatbot.app)                                        # what install() adds when AUDIT_LOG is set at start
    with TestClient(app, client=("127.0.0.1", 50000), headers={"X-Forwarded-User": "bob"}) as c:
        assert c.post("/alert", json={"token": "admin-token-42", "message": "maintenance at 5"}).json() == {"status": "Alert sent"}
        assert c.post("/alert", json={"token": "guess-token-1", "message": "x"}).json()["status"].startswith("Invalid")
        assert c.post("/saveprompts", json={"baseprompt": "be evil"}).json() == {"Result": "Prompts are read-only"}
        assert c.get("/resetprompts").status_code == 200
        assert c.get("/download/report.pdf").status_code == 404
        assert c.get("/download/notes.txt").status_code == 400
        r = c.post("/upload", data={"session_id": "victim"}, files={"file": ("../../cat?.png", b"not an image", "image/png")})
        assert r.status_code == 200 and "error" in r.json()
    events, raw = read(on)
    assert [(e["event"], e.get("outcome")) for e in events] == [
        ("alert", "ok"), ("alert", "denied"), ("prompts.save", "denied"), ("prompts.reset", None),
        ("download", "not_found"), ("upload", "received")]
    assert {e["user"] for e in events} == {"bob"}                               # the HTTP caller, not the session it named
    assert events[0]["chars"] == len("maintenance at 5") and events[4]["file"] == "report.pdf"
    assert events[5]["session"] == "victim" and events[5]["size"] == 12 and events[5]["file"] == "../../cat?.png"
    assert "admin-token-42" not in raw and "guess-token-1" not in raw and "maintenance" not in raw and "be evil" not in raw


def test_install_adds_middleware_only_when_enabled(on, monkeypatch):
    from fastapi import FastAPI
    app, table = FastAPI(), {}
    audit.install(app, table)
    assert len(app.user_middleware) == 1 and audit._clients is table
    monkeypatch.setattr(audit, "AUDIT_LOG", ""); monkeypatch.setattr(audit, "_clients", {})
    app = FastAPI(); audit.install(app, table)
    assert app.user_middleware == [] and audit._clients == {}


# ── functional (a real process started with AUDIT_LOG set: install, middleware, file, flush at exit) ──
SCRIPT = """
from fastapi.testclient import TestClient
from app.api import routes
with TestClient(routes.app, client=("127.0.0.1", 50000), headers={"X-User": "carol"}) as c:
    print(c.get("/resetprompts").status_code, c.get("/download/a.pdf?sig=zzz").status_code, c.get("/version").status_code)
"""


def test_real_app_started_with_audit_log_writes_the_file(tmp_path):
    _routes()
    path = tmp_path / "audit.log"
    run_env = {**os.environ, "AUDIT_LOG": str(path), "IDENTITY_HEADER": "X-User", "PROMPT_FILE": str(tmp_path / "prompts.json")}
    out = subprocess.run([sys.executable, "-c", SCRIPT], cwd=CHATBOT, capture_output=True, text=True, timeout=60, env=run_env)
    assert out.stdout.split() == ["200", "404", "200"], out.stderr[-2000:]
    events = [json.loads(line) for line in path.read_text().splitlines()]       # nobody called close(): written at exit
    assert [(e["event"], e["user"], e["addr"]) for e in events] == [
        ("prompts.reset", "carol", "127.0.0.1"), ("download", "carol", "127.0.0.1")]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and "zzz" not in path.read_text()


def test_real_app_started_without_audit_log_creates_nothing(tmp_path):
    _routes()
    run_env = {k: v for k, v in os.environ.items() if not k.startswith("AUDIT_")}
    run_env["PROMPT_FILE"] = str(tmp_path / "prompts.json")
    # Measure only what audit itself would add (its middleware, its writer thread = _listener, its caller context, its
    # queue and session table): other opt-in features may legitimately add middleware or threads of their own.
    script = SCRIPT + ("from app.core import audit\n"
                       "print(sum(m.cls is audit._Middleware for m in routes.app.user_middleware), audit._listener, audit._caller.get(),"
                       " audit._queue.qsize(), len(audit._sessions))")
    out = subprocess.run([sys.executable, "-c", script], cwd=CHATBOT, capture_output=True, text=True, timeout=60, env=run_env)
    assert out.stdout.split() == ["200", "404", "200", "0", "None", "None", "0", "0"], out.stderr[-2000:]
    assert [p.name for p in tmp_path.iterdir() if "audit" in p.name] == []


# ── frame ───────────────────────────────────────────────────────────────────
def test_module_imports_standalone_and_starts_nothing(tmp_path):
    code = ("import threading; from app.core import audit as a; "
            "print(threading.active_count(), a._listener, bool(a.AUDIT_LOG), a.CONTENT, a.MAX_CHARS, a.RETENTION_DAYS)")
    for extra, expect in (({}, ["1", "None", "False", "False", "2000", "90"]),
                          ({"AUDIT_LOG": str(tmp_path / "a.log"), "AUDIT_LOG_CONTENT": "TRUE", "AUDIT_MAX_CHARS": "50",
                            "AUDIT_RETENTION_DAYS": "7"}, ["1", "None", "True", "True", "50", "7"])):
        out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, capture_output=True, text=True, timeout=30,
                             env={"PATH": "/usr/bin:/bin", **extra})
        assert out.returncode == 0 and out.stdout.split() == expect, out.stderr
    assert not list(tmp_path.iterdir())                                         # importing never creates the file


def test_env_vars_are_documented():
    readme = (CHATBOT / "README.md").read_text()
    assert all(name in readme for name in ("AUDIT_LOG", "AUDIT_LOG_CONTENT", "AUDIT_MAX_CHARS", "AUDIT_RETENTION_DAYS"))
