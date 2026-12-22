"""Chatbot operations (health checks, Prometheus metrics, Helm chart) — categories: unit, security,
performance, retry, integration, functional, frame, plus "inert when off".
Run: pytest chatbot/tests -q   (the fake LLM backend is FakeOllama in chatbot/tests/conftest.py)."""
import asyncio, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
from conftest import FakeOllama   # noqa: E402
from app.core import ops           # noqa: E402

SECRET_KEY = "sk-test-do-not-leak-0123456789"
DEAD = "http://127.0.0.1:1/v1"                                           # nothing listens on port 1
CHART = CHATBOT / "helm" / "tinyllm-chatbot"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """Every test starts with empty metrics, no cached readiness and a recognisable API key."""
    monkeypatch.setattr(ops, "API_KEY", SECRET_KEY); monkeypatch.setattr(ops, "API_BASE", DEAD)
    monkeypatch.setattr(ops, "_MODELS", {}); monkeypatch.setattr(ops, "_COUNTS", {"messages": 0})
    monkeypatch.setattr(ops, "_READY", {"ts": float("-inf"), "ok": False, "reason": "not_checked", "busy": False})


@pytest.fixture
def backend(monkeypatch):
    s = FakeOllama(models=["llama3:8b"])
    monkeypatch.setattr(ops, "API_BASE", s.url + "/v1")
    yield s
    stop(s)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(ops, "METRICS_ENABLED", True); monkeypatch.setattr(ops, "METRICS_TOKEN", "")


def http():
    """A bare FastAPI app with only the ops routes - what routes.py gets from ops.install(app)."""
    app = FastAPI(); ops.install(app)
    return TestClient(app)


def stop(server):
    threading.Thread(target=server.close, daemon=True).start()            # shutdown() polls for 0.5 s; do not wait


def expire():
    ops._READY["ts"] = float("-inf")


def models_calls(s):
    return sum(1 for c in s.calls if c[1] == "/v1/models")


# ── a strict parser for the Prometheus text exposition format (0.0.4) ───────
NAME = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")
LABEL = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
VALUE = re.compile(r"[+-]?(\d+(\.\d+)?([eE][+-]?\d+)?|Inf)|NaN")
UNESCAPE = {"\\": "\\", '"': '"', "n": "\n"}


def _sample(line):
    m = NAME.match(line); assert m, f"bad metric name: {line!r}"
    name, i, labels = m.group(), m.end(), {}
    if line[i:i + 1] == "{":
        i += 1
        while True:
            m = LABEL.match(line, i); assert m, f"bad label name: {line!r}"
            key, i = m.group(), m.end()
            assert key not in labels, f"duplicate label {key}: {line!r}"
            assert line[i:i + 2] == '="', f"expected =\" in {line!r}"
            i += 2; val = []
            while line[i] != '"':                                        # IndexError = unterminated value
                if line[i] == "\\":
                    assert line[i + 1] in UNESCAPE, f"illegal escape in {line!r}"
                    val.append(UNESCAPE[line[i + 1]]); i += 2
                else:
                    val.append(line[i]); i += 1
            labels[key] = "".join(val); i += 1
            if line[i] == ",":
                i += 1; continue
            assert line[i] == "}", f"expected , or }} in {line!r}"
            i += 1; break
    assert line[i:i + 1] == " " and VALUE.fullmatch(line[i + 1:]), f"bad value: {line!r}"
    return name, labels, float(line[i + 1:])


def parse_exposition(text):
    """{(sample name, sorted label items): value}. Asserts on anything a strict scraper would reject."""
    assert text.endswith("\n") and "\r" not in text and "\n\n" not in text
    kinds, helped, samples, current = {}, set(), {}, None
    for line in text[:-1].split("\n"):
        if line.startswith("# HELP "):
            name, _, _ = line[7:].partition(" ")
            assert NAME.fullmatch(name) and name not in helped and name not in kinds, line
            helped.add(name)
        elif line.startswith("# TYPE "):
            name, _, kind = line[7:].partition(" ")
            assert NAME.fullmatch(name) and name not in kinds, f"TYPE repeated: {line}"
            assert kind in ("counter", "gauge", "histogram"), line
            kinds[name] = kind; current = name
        else:
            assert not line.startswith("#"), f"unknown comment: {line!r}"
            name, labels, value = _sample(line)
            allowed = [current + s for s in ("_bucket", "_sum", "_count")] if kinds.get(current) == "histogram" else [current]
            assert name in allowed, f"sample {name} outside its family {current}"
            assert ("le" in labels) == name.endswith("_bucket") if kinds[current] == "histogram" else "le" not in labels
            if kinds[current] == "counter":
                assert name.endswith("_total") and value >= 0
            key = (name, tuple(sorted(labels.items())))
            assert key not in samples, f"duplicate series: {line}"
            samples[key] = value
    assert helped == set(kinds), "every family needs HELP and TYPE"
    for fam in (n for n, k in kinds.items() if k == "histogram"):          # buckets cumulative, +Inf == _count
        series = {tuple(kv for kv in lab if kv[0] != "le") for (n, lab) in samples if n == fam + "_bucket"}
        for lab in series:
            buckets = sorted((float(dict(l)["le"]), v) for (n, l), v in samples.items()
                             if n == fam + "_bucket" and tuple(kv for kv in l if kv[0] != "le") == lab)
            counts = [v for _, v in buckets]
            assert counts == sorted(counts) and buckets[-1][0] == float("inf")
            assert samples[(fam + "_count", lab)] == counts[-1] and (fam + "_sum", lab) in samples
    return samples


def value(samples, name, **labels):
    return samples[(ops.PREFIX + name, tuple(sorted(labels.items())))]


def label_values(samples, label):
    return {dict(lab)[label] for (_, lab) in samples if label in dict(lab)}


def test_strict_parser_rejects_malformed_exposition():
    good = "# HELP a_total x\n# TYPE a_total counter\na_total{m=\"q\\\"\\\\\\n\"} 1\n"
    assert parse_exposition(good) == {("a_total", (("m", "q\"\\\n"),)): 1.0}
    for bad in ("a_total 1\n",                                              # sample without TYPE
                "# HELP a_total x\n# TYPE a_total counter\na_total{m=\"q\"x\"} 1\n",       # unescaped quote
                "# HELP a_total x\n# TYPE a_total counter\na_total{m=\"\\q\"} 1\n",        # illegal escape
                "# HELP a_total x\n# TYPE a_total counter\na_total 1\nb_total 2\n",        # injected family
                "# HELP a_total x\n# TYPE a_total counter\na_total 1\na_total 2\n",        # duplicate series
                "# HELP a_total x\n# TYPE a_total counter\na_total one\n",                 # not a number
                "# HELP a_total x\n# TYPE a_total counter\na_total 1"):                    # no final newline
        with pytest.raises((AssertionError, IndexError, TypeError)):
            parse_exposition(bad)


# ── unit ────────────────────────────────────────────────────────────────────
def test_escape_label_values():
    assert ops.escape_label('a"b') == 'a\\"b'
    assert ops.escape_label("a\\b") == "a\\\\b"
    assert ops.escape_label("a\nb") == "a\\nb"
    assert ops.escape_label("\\n") == "\\\\n"                             # a literal backslash-n is not a newline
    assert ops.escape_label("") == "" and ops.escape_label(None) == "None" and ops.escape_label(7) == "7"


def test_model_label_is_printable_and_cut_to_length():
    assert ops.model_label("llama3:8b") == "llama3:8b"
    assert ops.model_label("a\nb\x00c\x7f") == "a?b?c?"
    assert len(ops.model_label("x" * 5000)) == ops.MAX_LABEL_LENGTH
    assert ops.model_label(None) == "None" and ops.model_label(["a"]) == "['a']" and ops.model_label("") == ""


def test_render_with_no_observations_is_valid(on):
    s = parse_exposition(ops.render_metrics())
    assert value(s, "build_info", version=ops.VERSION) == 1
    assert value(s, "messages_total") == 0 and value(s, "uptime_seconds") >= 0
    assert {dict(lab)["kind"] for (n, lab) in s if n.endswith("llm_requests_total")} == {"chat", "helper", "context"}


def test_histogram_bucket_edges(on):
    for seconds in (0.0, 0.5, 0.50001, 120.0, 99999.0):
        ops.observe_llm("m", seconds, 3)
    s = parse_exposition(ops.render_metrics())
    b = lambda le: value(s, "llm_stream_duration_seconds_bucket", model="m", le=le)
    assert (b("0.5"), b("1.0"), b("120.0"), b("+Inf")) == (2, 3, 4, 5)       # le is inclusive
    assert value(s, "llm_stream_duration_seconds_count", model="m") == 5
    assert value(s, "llm_stream_chunks_total", model="m") == 15


def test_counters_come_from_the_existing_stats_dict(on, monkeypatch):
    monkeypatch.setitem(ops.stats, "ask", 7); monkeypatch.setitem(ops.stats, "ask_llm", 5)
    monkeypatch.setitem(ops.stats, "ask_context", 3); monkeypatch.setitem(ops.stats, "errors", 2)
    monkeypatch.setitem(ops.client, "sid-a", {}); monkeypatch.setitem(ops.client, "sid-b", {})
    ops.count_message(); ops.count_message()
    s = parse_exposition(ops.render_metrics())
    assert value(s, "llm_requests_total", kind="chat") == 7 and value(s, "llm_requests_total", kind="helper") == 5
    assert value(s, "llm_requests_total", kind="context") == 3 and value(s, "errors_total") == 2
    assert value(s, "sessions_active") == len(ops.client) >= 2 and value(s, "messages_total") == 2


def test_readiness_reasons(backend, monkeypatch):
    assert asyncio.run(ops.readiness()) == (True, "")
    expire(); monkeypatch.setattr(ops, "API_BASE", backend.url + "/missing")     # backend answers 404
    assert asyncio.run(ops.readiness()) == (False, "llm_http_error")
    for base in (DEAD, "", "not a url", "http://[::1", "file:///etc/passwd", "http://127.0.0.1:99999/v1"):
        expire(); monkeypatch.setattr(ops, "API_BASE", base)
        assert asyncio.run(ops.readiness()) == (False, "llm_unreachable"), base


# ── security ────────────────────────────────────────────────────────────────
HOSTILE = ['evil"} 1\nfake_metric{x="y', 'a\\', '\\"', '"', "\n# TYPE x counter\nx 1", 'm",le="0.5', "{}", "é漢字", "a\rb", " "]


def test_hostile_model_names_cannot_break_out_of_the_label(on):
    for name in HOSTILE:
        ops.observe_llm(name, 1.0, 1)
    text = ops.render_metrics()
    s = parse_exposition(text)                                             # still strictly valid
    assert {n for (n, _) in s if not n.startswith(ops.PREFIX)} == set()    # nothing injected
    assert "fake_metric{" not in text.replace('\\"', "") or all(n.startswith(ops.PREFIX) for (n, _) in s)
    assert label_values(s, "model") == {ops.model_label(n) for n in HOSTILE}     # values survive the round trip
    assert value(s, "llm_stream_duration_seconds_count", model='m",le="0.5') == 1


def test_model_label_cardinality_is_capped(on):
    for i in range(1000):
        ops.observe_llm(f"client-chosen-{i}", 0.1, 1)
    s = parse_exposition(ops.render_metrics())
    assert len(label_values(s, "model")) == ops.MAX_MODEL_LABELS + 1       # the cap plus "other"
    assert value(s, "llm_stream_duration_seconds_count", model="other") == 1000 - ops.MAX_MODEL_LABELS
    assert len(s) < 300                                                    # total series stay bounded


def test_metrics_token_required_wrong_and_missing(on, monkeypatch):
    monkeypatch.setattr(ops, "METRICS_TOKEN", "s3cret-tökén")
    c = http()
    assert c.get("/metrics").status_code == 401
    r = c.get("/metrics", headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401 and r.content == b"" and r.headers["www-authenticate"] == "Bearer"
    for bad in ("s3cret-tökén", "Basic s3cret-tökén", "bearer s3cret-tökén", "Bearer ", "Bearer s3cret-tökén ", "Bearer s3cret"):
        assert c.get("/metrics", headers={"Authorization": bad.encode()}).status_code == 401, bad
    assert c.get("/metrics?token=s3cret-tökén").status_code == 401         # header only, never the query string
    ok = c.get("/metrics", headers={"Authorization": "Bearer s3cret-tökén".encode()})
    assert ok.status_code == 200 and ok.headers["content-type"].startswith("text/plain; version=0.0.4")
    parse_exposition(ok.text)
    import inspect
    assert "hmac.compare_digest" in inspect.getsource(ops.metrics)         # constant-time compare


def test_endpoints_never_leak_key_base_url_or_tracebacks(on, backend, monkeypatch, caplog):
    caplog.set_level("DEBUG")
    c, seen = http(), []
    def grab(r):
        seen.append(r.text + repr(dict(r.headers))); return r
    grab(c.get("/healthz")); grab(c.get("/readyz")); grab(c.get("/metrics"))
    up = backend.url
    expire(); monkeypatch.setattr(ops, "API_BASE", up + "/missing"); assert grab(c.get("/readyz")).status_code == 503
    expire(); monkeypatch.setattr(ops, "API_BASE", DEAD); assert grab(c.get("/readyz")).status_code == 503
    expire(); monkeypatch.setattr(ops, "API_BASE", "http://user:hunter2@127.0.0.1:1/v1"); grab(c.get("/readyz"))
    blob = "\n".join(seen) + "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("app."))
    assert "readyz: LLM backend" in blob                                   # the state change is logged, without detail
    for secret in (SECRET_KEY, up, DEAD, "127.0.0.1", "hunter2", "Traceback", "requests.exceptions", "Connection"):
        assert secret not in blob, secret
    assert c.get("/readyz").json() == {"status": "not ready", "reason": "llm_unreachable"}


def test_probe_goes_only_to_the_configured_backend_models_path(backend):
    assert asyncio.run(ops.readiness())[0] is True
    assert backend.calls == [("GET", "/v1/models")]


# ── performance ─────────────────────────────────────────────────────────────
def test_10k_increments_under_half_a_second_and_10k_renders_under_five(on):
    names = [f"model-{i}" for i in range(ops.MAX_MODEL_LABELS + 5)]
    t0 = time.perf_counter()
    for i in range(10_000):
        ops.observe_llm(names[i % len(names)], i % 90, 40); ops.count_message()
    took = time.perf_counter() - t0
    assert took < 0.5, f"10k observe+count took {took:.3f}s"
    t0 = time.perf_counter()
    for _ in range(10_000):
        text = ops.render_metrics()                                        # worst case: every model slot in use
    took = time.perf_counter() - t0
    assert took < 5.0, f"10k renders took {took:.2f}s"
    assert value(parse_exposition(text), "messages_total") == 10_000


def test_readyz_is_cached_and_healthz_never_calls_the_backend(backend):
    c = http()
    t0 = time.perf_counter()
    assert all(c.get("/healthz").status_code == 200 for _ in range(200))
    assert backend.calls == []
    assert all(c.get("/readyz").status_code == 200 for _ in range(200))
    assert models_calls(backend) == 1 and time.perf_counter() - t0 < 3.0   # 400 probes, one backend request


def test_slow_probe_does_not_block_the_event_loop_and_is_single_flight(monkeypatch):
    s = FakeOllama(slow_get=0.6); monkeypatch.setattr(ops, "API_BASE", s.url + "/v1")
    async def go():
        ticks = 0
        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02); ticks += 1
        t = asyncio.create_task(ticker())
        results = await asyncio.gather(*[ops.readiness() for _ in range(25)])
        t.cancel()
        return results, ticks
    try:
        results, ticks = asyncio.run(go())
    finally:
        stop(s)
    assert ticks >= 15, f"event loop starved during the probe: {ticks} ticks"
    assert models_calls(s) == 1                                            # 25 concurrent probes, one backend request
    assert results[0] == (True, "") and set(results[1:]) == {(False, "not_checked")}   # the rest got the last known state


# ── retry / resilience ──────────────────────────────────────────────────────
def test_backend_down_fails_safe_without_raising():
    c = http()
    for _ in range(3):
        r = c.get("/readyz")
        assert r.status_code == 503 and r.json() == {"status": "not ready", "reason": "llm_unreachable"}
    assert c.get("/healthz").json() == {"status": "ok"}                    # liveness is independent of the backend


def test_slow_backend_is_bounded_by_the_timeout(monkeypatch):
    s = FakeOllama(slow_get=1.5); monkeypatch.setattr(ops, "API_BASE", s.url + "/v1")
    monkeypatch.setattr(ops, "READY_TIMEOUT", 0.3)
    try:
        t0 = time.perf_counter(); r = http().get("/readyz"); took = time.perf_counter() - t0
    finally:
        stop(s)
    assert r.status_code == 503 and r.json()["reason"] == "llm_timeout"
    assert took < 1.0, f"readyz waited {took:.2f}s on a slow backend"


def test_hung_probe_thread_is_abandoned_at_the_outer_bound(monkeypatch):
    def hung():                                                            # e.g. a backend that drips bytes forever
        time.sleep(1.5); ops._READY["busy"] = False
    monkeypatch.setattr(ops, "_probe", hung); monkeypatch.setattr(ops, "READY_TIMEOUT", 0.1)
    async def go():
        t0 = time.perf_counter(); first = await ops.readiness(); took = time.perf_counter() - t0
        expire(); second = await ops.readiness()                           # thread still out: no second thread
        return first, took, second, ops._READY["busy"]
    first, took, second, busy = asyncio.run(go())
    assert first == (False, "llm_timeout") and 1.15 < took < 1.45          # READY_TIMEOUT * 2 + 1
    assert second == (False, "llm_timeout") and busy is True
    assert ops._READY["busy"] is False                                     # cleared once the thread returned


def test_flapping_backend_is_smoothed_by_the_cache(monkeypatch):
    s = FakeOllama(); up = s.url + "/v1"; c = http()
    try:
        assert c.get("/readyz").status_code == 503                         # down (fixture points at a dead port)
        monkeypatch.setattr(ops, "API_BASE", up)
        assert c.get("/readyz").status_code == 503 and models_calls(s) == 0     # up, but the bad result is cached
        expire(); assert c.get("/readyz").status_code == 200               # cache expired -> re-probed
        monkeypatch.setattr(ops, "API_BASE", DEAD)
        assert c.get("/readyz").status_code == 200                         # down again, good result cached
        expire(); assert c.get("/readyz").status_code == 503
        monkeypatch.setattr(ops, "API_BASE", up); expire()
        assert c.get("/readyz").status_code == 200 and models_calls(s) == 2
    finally:
        stop(s)


def test_cache_expires_on_its_own_after_ready_ttl(backend, monkeypatch):
    monkeypatch.setattr(ops, "READY_TTL", 0.2); c = http()
    assert c.get("/readyz").status_code == 200 and c.get("/readyz").status_code == 200 and models_calls(backend) == 1
    time.sleep(0.25)
    assert c.get("/readyz").status_code == 200 and models_calls(backend) == 2


# ── integration (the real routes module) ────────────────────────────────────
# app.api.routes hard-imports the RAG/document/image stack; skip (not fail) on a minimal chatbot install.
def _routes():
    for dep in ("pandas", "pypandoc", "pypdf", "weaviate", "bs4", "aiohttp", "PIL", "pillow_heif", "slowapi", "socketio"):
        pytest.importorskip(dep)
    from app.api import routes
    return routes


def test_no_other_route_uses_the_new_paths():
    src = (CHATBOT / "app/api/routes.py").read_text()
    for path in ("/healthz", "/readyz", "/metrics"):
        assert not re.search(r"""@app\.\w+\(\s*['"]%s['"]""" % path, src), path
    assert src.index("ops.install(app)") < src.index('app.mount("/", socket_app)')     # the catch-all mount stays last


def test_real_app_serves_health_routes_and_metrics_is_absent_by_default(monkeypatch):
    routes = _routes()
    paths = [getattr(r, "path", "") for r in routes.app.routes]
    assert paths.count("/healthz") == 1 and paths.count("/readyz") == 1 and "/metrics" not in paths
    with TestClient(routes.app) as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        assert c.get("/readyz").status_code == 503
        off, unknown = c.get("/metrics"), c.get("/no-such-page")
        assert off.status_code == 404
        assert (off.status_code, off.content, off.headers.get("content-type")) == \
               (unknown.status_code, unknown.content, unknown.headers.get("content-type"))   # same answer as before this PR
        assert c.get("/version").json()["version"].startswith(routes.VERSION)


def test_real_handlers_feed_the_metrics(on, monkeypatch):
    routes = _routes()
    emitted = []
    async def emit(event, data, **kw): emitted.append(data)
    async def fake_ask(prompt, sid, sio):                                  # a three chunk "stream"
        return iter(SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=t))]) for t in ("Hel", "lo", "!"))
    async def to_llm(sid, p): routes.client[sid]["prompt"] = p
    monkeypatch.setattr(routes.sio, "emit", emit); monkeypatch.setattr(routes, "ask", fake_ask)
    monkeypatch.setattr(routes, "handle_normal_prompt", to_llm)
    async def go():
        await routes.handle_connect("sid-ops", {})
        routes.client["sid-ops"]["model"] = 'my"model'
        await routes.handle_message("sid-ops", {"prompt": "hello", "show": True})
        await routes.handle_message("nobody", {"prompt": "hello", "show": True})     # unknown session: not counted
        for _ in range(300):
            if any(d.get("voice") == "done" for d in emitted):
                break
            await asyncio.sleep(0.01)
        await routes.handle_disconnect("sid-ops"); await asyncio.sleep(0.15)
    asyncio.run(go())
    assert "".join(d["update"] for d in emitted if d.get("voice") == "ai") == "Hello!"
    s = parse_exposition(ops.render_metrics())
    assert value(s, "messages_total") == 1
    assert value(s, "llm_stream_duration_seconds_count", model='my"model') == 1
    assert value(s, "llm_stream_chunks_total", model='my"model') == 3


def test_real_app_with_metrics_enabled_in_a_fresh_process():
    _routes()
    code = ("from fastapi.testclient import TestClient\nfrom app.api import routes\nc = TestClient(routes.app)\n"
            "print(c.get('/metrics').status_code, c.get('/metrics', headers={'Authorization': 'Bearer t0k'}).status_code)\n"
            "print(c.get('/metrics', headers={'Authorization': 'Bearer t0k'}).text)")
    env = dict(os.environ, METRICS_ENABLED="TRUE", METRICS_TOKEN="t0k", OPENAI_API_KEY=SECRET_KEY)
    r = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    status, _, body = r.stdout.partition("\n")
    assert status == "401 200"
    assert value(parse_exposition(body.rstrip("\n") + "\n"), "sessions_active") == 0 and SECRET_KEY not in r.stdout


# ── functional ──────────────────────────────────────────────────────────────
def test_golden_path_scrape(on, backend, monkeypatch):
    monkeypatch.setattr(ops, "METRICS_TOKEN", "scrape-me")
    c = http()
    assert c.get("/healthz").status_code == 200 and c.get("/readyz").json() == {"status": "ready"}
    ops.count_message(); ops.observe_llm("llama3:8b", 0.7, 12); ops.observe_llm("llama3:8b", 4.0, 300)
    r = c.get("/metrics", headers={"Authorization": "Bearer scrape-me"})
    s = parse_exposition(r.text)
    assert value(s, "llm_stream_duration_seconds_bucket", model="llama3:8b", le="1.0") == 1
    assert value(s, "llm_stream_duration_seconds_sum", model="llama3:8b") == pytest.approx(4.7)
    assert value(s, "llm_stream_chunks_total", model="llama3:8b") == 312 and value(s, "messages_total") == 1


def test_error_path_backend_down_and_wrong_token(on, monkeypatch):
    monkeypatch.setattr(ops, "METRICS_TOKEN", "scrape-me")
    c = http()
    r = c.get("/readyz")
    assert r.status_code == 503 and r.headers["content-type"] == "application/json" and set(r.json()) == {"status", "reason"}
    assert c.get("/metrics", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.post("/metrics").status_code == 405 and c.post("/healthz").status_code == 405


# ── frame ───────────────────────────────────────────────────────────────────
def test_import_smoke_in_a_subprocess_starts_nothing():
    code = ("import threading, socket\n"
            "def no_net(*a, **k): raise SystemExit('network used at import')\n"
            "socket.socket.connect = no_net; socket.socket.listen = no_net\n"
            "from app.core import ops\n"
            "print(ops.METRICS_ENABLED, repr(ops.METRICS_TOKEN), threading.active_count())")
    env = {k: v for k, v in os.environ.items() if not k.startswith("METRICS_")}
    r = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "False '' 1"               # off by default, no threads, no sockets


def test_stdlib_only_and_documented():
    src = (CHATBOT / "app/core/ops.py").read_text()
    assert "prometheus_client" not in src and "opentelemetry" not in src
    readme = (CHATBOT / "README.md").read_text()
    for word in ("METRICS_ENABLED", "METRICS_TOKEN", "/healthz", "/readyz", "/metrics"):
        assert word in readme, word
    assert "prometheus" not in (CHATBOT / "requirements.txt").read_text().lower()


def test_chart_ships_one_replica_and_probes_the_new_endpoints():
    values = (CHART / "values.yaml").read_text()
    deployment = (CHART / "templates/deployment.yaml").read_text()
    assert re.search(r"^replicaCount: 1$", values, re.M)
    assert "/healthz" in values and "/readyz" in values and "livenessProbe" in deployment and "readinessProbe" in deployment
    assert "sticky" in (CHART / "README.md").read_text().lower()


def test_helm_lint_and_template():
    helm = shutil.which("helm")
    if not helm:
        pytest.skip("helm is not installed")
    lint = subprocess.run([helm, "lint", "--strict", str(CHART)], capture_output=True, text=True, timeout=60)
    assert lint.returncode == 0, lint.stdout + lint.stderr
    for extra in ([], ["--set", "ingress.enabled=true,ingress.host=chat.example.com,existingSecret=chatbot-secrets,persistence.existingClaim=prompts"]):
        out = subprocess.run([helm, "template", "t", str(CHART)] + extra, capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr
        assert "replicas: 1" in out.stdout and "path: /healthz" in out.stdout and "path: /readyz" in out.stdout
        assert "runAsNonRoot: true" in out.stdout and ("kind: Ingress" in out.stdout) == bool(extra)


# ── inert when off ──────────────────────────────────────────────────────────
def test_inert_when_off(monkeypatch):
    assert ops.METRICS_ENABLED is False and ops.METRICS_TOKEN == ""        # the defaults, with the env vars unset
    before = (dict(ops._MODELS), dict(ops._COUNTS))
    ops.count_message(); ops.observe_llm("llama3:8b", 1.0, 10)             # the hooks in routes.py do nothing
    assert (ops._MODELS, ops._COUNTS) == before
    app = FastAPI(); ops.install(app)
    assert "/metrics" not in [r.path for r in app.routes]                  # not even registered
    c = TestClient(app)
    assert c.get("/metrics").status_code == 404
    assert c.get("/metrics", headers={"Authorization": "Bearer anything"}).status_code == 404
    monkeypatch.setattr(ops, "METRICS_TOKEN", "set-but-metrics-off"); app = FastAPI(); ops.install(app)
    assert TestClient(app).get("/metrics", headers={"Authorization": "Bearer set-but-metrics-off"}).status_code == 404
