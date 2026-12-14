"""Chatbot main chat path must not block the event loop — categories: unit, security, performance, retry,
integration, functional, frame.   Run: pytest chatbot/tests -q

ask() and the token loop in send_update used the synchronous OpenAI client directly inside async handlers,
so one slow model froze every socket and HTTP route. These tests drive the real handlers against an
in-process fake OpenAI-compatible server (FakeLLM below, loopback only) while a ticker coroutine measures
how long the event loop goes without running. The EXPECTED_* event sequences were captured from the
code before the fix (upstream dd57fd7) with the same fake, and must stay identical."""
import asyncio, json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
os.environ.setdefault("SEARXNG", "")                                    # no search-engine probe on import
from app.core import llm           # noqa: E402

STALL_BOUND = 0.4       # seconds the loop may go without running; every slow backend wait below is >= 0.6 s


class FakeLLM:
    """Fake OpenAI-compatible server: /v1/chat/completions (SSE stream, or JSON when stream is false) and
    /v1/models. A reply is the tokens "<last user message>-<i> " unless `tokens` is given.
    ttfb: delay before the response headers; first: delay after headers, before the first token;
    gap: delay between tokens; die_after: drop the connection after N tokens; status: fail with this code."""
    def __init__(self, n=5, ttfb=0.0, first=0.0, gap=0.0, die_after=None, status=200, tokens=None, slow_get=0.0):
        self.n, self.ttfb, self.first, self.gap, self.slow_get = n, ttfb, first, gap, slow_get
        self.die_after, self.status, self.tokens = die_after, status, tokens
        self.calls, self.finished, self.aborted, self.active, self.peak = [], 0, 0, 0, 0
        self.lock = threading.Lock()
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _json(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _sse(self, payload):
                data = b"data: " + payload + b"\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

            def do_GET(self):
                time.sleep(srv.slow_get)
                if self.path == "/v1/models":
                    return self._json(200, {"object": "list", "data": [{"id": "fake", "object": "model"}]})
                return self._json(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                with srv.lock:
                    srv.calls.append(body); srv.active += 1; srv.peak = max(srv.peak, srv.active)
                try:
                    self._reply(body)
                except (BrokenPipeError, ConnectionResetError):        # the chatbot hung up mid-stream
                    with srv.lock:
                        srv.aborted += 1
                    self.close_connection = True
                finally:
                    with srv.lock:
                        srv.active -= 1

            def _reply(self, body):
                time.sleep(srv.ttfb)
                if srv.status != 200:
                    return self._json(srv.status, {"error": {"message": "fake backend failure", "type": "server_error"}})
                if not body.get("stream"):
                    return self._json(200, {"id": "c", "object": "chat.completion", "created": 0, "model": "fake", "choices": [
                        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})
                last = body["messages"][-1]["content"]
                tokens = srv.tokens if srv.tokens is not None else [f"{last}-{i} " for i in range(srv.n)]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.flush()
                time.sleep(srv.first)
                for i, token in enumerate(tokens):
                    if srv.die_after is not None and i >= srv.die_after:
                        self.close_connection = True                   # no terminating chunk: a broken stream
                        return None
                    if i:
                        time.sleep(srv.gap)
                    self._sse(json.dumps({"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "fake", "choices": [
                        {"index": 0, "delta": {"content": token}, "finish_reason": None}]}).encode())
                self._sse(b"[DONE]")
                self.wfile.write(b"0\r\n\r\n")
                with srv.lock:
                    srv.finished += 1
                return None

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):           # keep-alive sockets reset at teardown
                pass

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Ticker:
    """`async with Ticker() as t:` — a coroutine that wakes every `period` s while the body runs.
    t.stall is the longest the event loop went without running it; a blocked loop shows up as one long stall."""
    def __init__(self, period=0.02):
        self.period, self.gaps, self.done = period, [], False

    async def _run(self):
        while not self.done:
            t0 = time.perf_counter(); await asyncio.sleep(self.period); self.gaps.append(time.perf_counter() - t0)

    async def __aenter__(self):
        self.task = asyncio.create_task(self._run()); self.t0 = time.perf_counter()
        await asyncio.sleep(self.period * 3)                           # ticking before the work starts
        return self

    async def __aexit__(self, *exc):
        self.secs = time.perf_counter() - self.t0; self.done = True; await self.task
        self.stall, self.ticks = max(self.gaps), len(self.gaps)


def _routes():
    # app.api.routes hard-imports the RAG/document/image stack; skip (not fail) on a minimal chatbot install.
    for dep in ("pandas", "pypandoc", "pypdf", "weaviate", "bs4", "aiohttp", "PIL", "pillow_heif", "slowapi", "socketio"):
        pytest.importorskip(dep)
    from app.api import routes
    return routes


class Chat:
    """The real socket.io handlers wired to a FakeLLM; sio.emit is recorded instead of sent."""
    def __init__(self, routes, monkeypatch, url):
        self.routes, self.events = routes, []                          # events: (room, voice, update)
        monkeypatch.setattr(llm, "API_BASE", url + "/v1"); monkeypatch.setattr(llm, "llm_stream", None)

        async def emit(event, data=None, room=None, **kwargs):         # pylint: disable=unused-argument
            self.events.append((room, data.get("voice"), data.get("update")))
        monkeypatch.setattr(routes.sio, "emit", emit)
        self.footer = f"TinyLLM Chatbot {routes.VERSION} - {routes.MYMODEL} - Tokens: %s - TPS: "

    async def connect(self, *sids):
        for sid in sids:
            await self.routes.handle_connect(sid, {})

    async def say(self, sid, prompt):
        return await self.routes.handle_message(sid, {"prompt": prompt, "show": True})

    def seen(self, sid, voice=None):
        """Updates emitted to `sid`; the footer's measured tokens-per-second is cut off."""
        out = [(v, u.split("TPS: ")[0] + "TPS: " if v == "footer" else u) for r, v, u in self.events if r == sid]
        return [u for v, u in out if v == voice] if voice else out

    async def until(self, cond, timeout=20):
        end = time.time() + timeout
        while not cond():
            assert time.time() < end, f"timed out; events so far: {self.events[-8:]}"
            await asyncio.sleep(0.01)

    async def done(self, sid, count=1):
        await self.until(lambda: self.seen(sid, "done") == [""] * count)

    def context(self, sid):
        return self.routes.client[sid]["context"][2:]                  # after the two base-prompt turns

    async def hangup(self, *sids):
        for sid in sids:
            await self.routes.handle_disconnect(sid)
        await asyncio.sleep(0.15)                                      # send_update notices on its next 0.1 s poll


@pytest.fixture
def chat(monkeypatch):
    routes, fakes = _routes(), []

    def make(**kwargs):
        fakes.append(FakeLLM(**kwargs))
        return Chat(routes, monkeypatch, fakes[-1].url), fakes[-1]
    saved = dict(routes.client); routes.client.clear()
    yield make
    routes.client.clear(); routes.client.update(saved)
    for fake in fakes:
        fake.close()


def _chunk(text):
    from types import SimpleNamespace
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


class _Stream(list):
    closed = 0

    def close(self):
        self.closed += 1


# ── unit ────────────────────────────────────────────────────────────────────
def test_stream_events_yields_everything_in_order_then_closes():
    routes = _routes()

    async def go(source):
        return [e async for e in routes.stream_events(source)]
    src = _Stream(range(50))
    assert asyncio.run(go(src)) == list(range(50)) and src.closed == 1
    empty = _Stream()
    assert asyncio.run(go(empty)) == [] and empty.closed == 1
    assert asyncio.run(go(iter("abc"))) == ["a", "b", "c"]             # a bare iterator (no close()) works too
    assert asyncio.run(go(_Stream([None, 0, ""]))) == [None, 0, ""]    # falsy events are not mistaken for the end


def test_stream_events_on_a_failed_ask_raises_what_the_for_loop_raised():
    routes = _routes()

    async def go():
        return [e async for e in routes.stream_events(False)]           # ask() returns False after an LLM error
    with pytest.raises(TypeError, match="'bool' object is not iterable"):
        asyncio.run(go())


def test_stream_events_passes_on_a_stream_error_and_still_closes():
    routes = _routes()

    class Broken(_Stream):
        def __iter__(self):
            yield "a"; yield "b"
            raise ConnectionError("backend died")
    src, got = Broken(), []

    async def go():
        async for e in routes.stream_events(src):
            got.append(e)
    with pytest.raises(ConnectionError, match="backend died"):
        asyncio.run(go())
    assert got == ["a", "b"] and src.closed == 1


def test_stream_events_closes_the_stream_when_the_reader_stops_early():
    routes = _routes()
    src = _Stream(range(100))

    async def go():
        async for e in routes.stream_events(src):
            if e == 3:
                break
        for _ in range(100):                                           # closed by the loop, not by a GC pass
            if src.closed:
                break
            await asyncio.sleep(0.01)
    asyncio.run(go())
    assert src.closed == 1


# ── performance ─────────────────────────────────────────────────────────────
def test_event_loop_keeps_running_during_slow_first_token_and_slow_gaps(chat):
    c, fake = chat(n=2, ttfb=0.6, first=0.6, gap=0.6)                  # 0.6 s to headers, 0.6 s to token 1, 0.6 s to token 2

    async def go():
        await c.connect("a")
        async with Ticker() as t:
            await c.say("a", "a"); await c.done("a")
        await c.hangup("a")
        return t
    t = asyncio.run(go())
    assert c.seen("a", "ai") == ["a-0 ", "a-1 "] and fake.finished == 1
    assert t.secs >= 1.7                                               # the backend really was that slow
    # Before the fix the loop stalled for the whole reply (measured 2.0-3.0 s on 2-3 s replies). Now: 11-70 ms.
    assert t.stall < STALL_BOUND, f"event loop stalled {t.stall:.2f}s during a {t.secs:.1f}s reply"
    assert t.ticks >= 0.3 * t.secs / t.period, f"only {t.ticks} ticks in {t.secs:.1f}s"


def test_ten_thousand_chunks_cost_well_under_a_millisecond_each():
    routes = _routes()
    src = _Stream([_chunk("x")] * 10_000)

    async def go():
        t0 = time.perf_counter(); n = 0
        async for _ in routes.stream_events(src):
            n += 1
        return n, time.perf_counter() - t0
    n, secs = asyncio.run(go())
    assert n == 10_000 and secs < 5.0, f"{secs:.2f}s for 10k chunks"   # measured ~0.35 s (35 us per thread hop)


def test_more_streams_than_worker_threads_all_complete(chat):
    c, fake = chat(n=4, gap=0.05)
    sids = [f"s{i}" for i in range(6)]

    async def go():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=2))   # 6 streams, 2 threads
        await c.connect(*sids)
        async with Ticker() as t:
            for sid in sids:
                await c.say(sid, sid)
            for sid in sids:
                await c.done(sid)
        await c.hangup(*sids)
        return t
    t = asyncio.run(go())
    for sid in sids:
        assert c.seen(sid, "ai") == [f"{sid}-{i} " for i in range(4)]  # queued for a thread, never starved or mixed up
    assert fake.finished == 6 and t.stall < STALL_BOUND


# ── functional ──────────────────────────────────────────────────────────────
def test_normal_reply_emits_exactly_the_events_it_did_before_the_fix(chat):
    c, fake = chat(n=5)
    asks = llm.stats["ask"]; errors = llm.stats["errors"]

    async def go():
        await c.connect("a"); await c.say("a", "a"); await c.done("a")
        ctx = c.context("a"); await c.hangup("a")
        return ctx
    ctx = asyncio.run(go())
    EXPECTED_NORMAL = [("user", "a"), ("ai", "a-0 "), ("ai", "a-1 "), ("ai", "a-2 "), ("ai", "a-3 "), ("ai", "a-4 "),
                       ("footer", c.footer % 5), ("done", "")]
    assert c.seen("a") == EXPECTED_NORMAL
    assert ctx == [{"role": "user", "content": "a"}, {"role": "assistant", "content": "a-0 a-1 a-2 a-3 a-4 "}]
    assert llm.stats["ask"] == asks + 1 and llm.stats["errors"] == errors
    assert len(fake.calls) == 1 and fake.calls[0]["stream"] is True and fake.calls[0]["messages"][-1] == {"role": "user", "content": "a"}


def test_think_filter_and_leading_blank_tokens_unchanged(chat):
    c, _ = chat(tokens=["\n", "<think>", "hmm ", "</think>", "Hello", " world", "", "!"])

    async def go():
        await c.connect("a"); c.routes.client["a"]["think"] = True
        await c.say("a", "a"); await c.done("a")
        ctx = c.context("a"); await c.hangup("a")
        return ctx
    ctx = asyncio.run(go())
    EXPECTED_THINK = [("user", "a"), ("ai", ""), ("ai", "Hello"), ("ai", " world"), ("ai", "!"), ("footer", c.footer % 6), ("done", "")]
    assert c.seen("a") == EXPECTED_THINK
    assert ctx[-1] == {"role": "assistant", "content": "<think>hmm </think>Hello world!"}


def test_unclosed_think_tag_fallback_unchanged(chat):
    c, _ = chat(tokens=["<think>", "Hello", " world"])

    async def go():
        await c.connect("a"); c.routes.client["a"]["think"] = True
        await c.say("a", "a"); await c.done("a")
        think = c.routes.client["a"]["think"]; await c.hangup("a")
        return think
    assert asyncio.run(go()) is False
    EXPECTED_NO_THINK = [("user", "a"), ("ai", ""), ("ai", ""), ("user", "[No thinking tags found - disabling filter]"),
                         ("ai", "<think>Hello world"), ("footer", c.footer % 4.5), ("done", "")]
    assert c.seen("a") == EXPECTED_NO_THINK


def test_repeat_detector_still_ends_the_reply_and_now_hangs_up_on_the_backend(chat):
    c, fake = chat(tokens=["abcdefghij"] * 2000, gap=0.002)             # 4 s of repeats if nobody stops it

    async def go():
        await c.connect("a"); await c.say("a", "a"); await c.done("a")
        await c.until(lambda: fake.aborted == 1, timeout=10)           # the stream was closed, not left to run on
        await c.hangup("a")
    asyncio.run(go())
    seen = c.seen("a")                                                 # same cut-off point as before the fix: 119 tokens shown
    assert seen[:120] == [("user", "a")] + [("ai", "abcdefghij")] * 119
    assert seen[120:] == [("user", "[Repeating Text Detected - Ending]"), ("footer", c.footer % 120), ("done", "")]
    assert fake.finished == 0


def test_two_sessions_stream_at_once_and_interleave(chat):
    c, fake = chat(n=5, gap=0.1)

    async def go():
        await c.connect("a", "b")
        await c.say("a", "a"); await c.say("b", "b")
        await c.done("a"); await c.done("b")
        await c.hangup("a", "b")
    asyncio.run(go())
    assert c.seen("a", "ai") == [f"a-{i} " for i in range(5)]          # each complete, in order, nothing crossed over
    assert c.seen("b", "ai") == [f"b-{i} " for i in range(5)]
    order = [room for room, voice, _ in c.events if voice == "ai"]
    first_b, last_a = order.index("b"), len(order) - 1 - order[::-1].index("a")
    assert first_b < last_a and order.index("a") < len(order) - 1 - order[::-1].index("b"), f"not interleaved: {order}"
    assert fake.peak == 2                                              # before the fix: 1 (b waited for all of a)


def test_backend_refusing_the_connection_reports_the_same_errors(chat):
    c, fake = chat()
    fake.close(); errors = llm.stats["errors"]                         # nothing listens on that port any more

    async def go():
        await c.connect("a")
        async with Ticker() as t:
            await c.say("a", "a"); await c.done("a")
        ctx = c.context("a"); await c.hangup("a")
        return t, ctx
    t, ctx = asyncio.run(go())
    seen = c.seen("a")                                                 # seen[1] is the openai client's own text
    assert seen[1] == ("user", "Connection error.") or (seen[1][0] == "user" and "onnect" in seen[1][1])
    assert [seen[0]] + seen[2:] == [("user", "a"), ("ai", "An error occurred - unable to complete."), ("done", "")]
    assert ctx == [] and llm.stats["errors"] == errors + 1             # context reset to the base prompt, as before
    assert t.stall < STALL_BOUND                                       # before the fix: one ~1.2 s stall (client back-off)


def test_backend_dying_mid_stream_reports_the_same_error(chat):
    c, _ = chat(n=6, die_after=3, gap=0.05)

    async def go():
        await c.connect("a"); await c.say("a", "a"); await c.done("a")
        ctx = c.context("a")
        await c.say("a", "again"); await c.done("a", count=2)          # the session is still usable afterwards
        await c.hangup("a")
        return ctx
    ctx = asyncio.run(go())
    EXPECTED_DIED = [("user", "a"), ("ai", "a-0 "), ("ai", "a-1 "), ("ai", "a-2 "),
                     ("ai", "An error occurred - unable to complete."), ("done", "")]
    assert c.seen("a")[:6] == EXPECTED_DIED and ctx == []
    assert c.seen("a")[6:10] == [("user", "again"), ("ai", "again-0 "), ("ai", "again-1 "), ("ai", "again-2 ")]


# ── retry / resilience ──────────────────────────────────────────────────────
def test_client_retries_of_a_failing_backend_happen_off_the_loop_and_fail_safe(chat):
    c, fake = chat(status=500)
    errors = llm.stats["errors"]

    async def go():
        await c.connect("a")
        async with Ticker() as t:
            await c.say("a", "a"); await c.done("a")
        await c.hangup("a")
        return t
    t = asyncio.run(go())
    assert len(fake.calls) == 3                                        # the openai client's own 2 retries, as before
    seen = c.seen("a")
    assert seen[1][0] == "user" and seen[1][1].startswith("Error code: 500")
    assert [seen[0]] + seen[2:] == [("user", "a"), ("ai", "An error occurred - unable to complete."), ("done", "")]
    assert llm.stats["errors"] == errors + 1
    assert t.stall < STALL_BOUND                                       # before the fix: one ~1.3 s stall while it backed off


def test_a_stream_that_goes_silent_frees_its_thread_at_the_client_timeout():
    import openai
    routes = _routes()
    fake = FakeLLM(n=3, gap=30)                                        # one token, then nothing
    client = openai.OpenAI(api_key="k", base_url=fake.url + "/v1", timeout=0.5, max_retries=0)   # ask() uses timeout=30

    async def go():
        stream = await asyncio.to_thread(client.chat.completions.create, model="fake", stream=True,
                                         messages=[{"role": "user", "content": "a"}])
        got = []
        async with Ticker() as t:
            try:
                async for event in routes.stream_events(stream):
                    got.append(event.choices[0].delta.content)
            except Exception as erro:                                  # pylint: disable=broad-except
                return got, type(erro).__name__, t
        return got, None, t
    try:
        got, error, t = asyncio.run(go())                              # asyncio.run also joins the worker threads
    finally:
        client.close(); fake.close()
    assert got == ["a-0 "] and error is not None and "Timeout" in error
    assert t.secs < 5 and t.stall < STALL_BOUND                        # gave up after ~0.5 s, loop free meanwhile


# ── integration ─────────────────────────────────────────────────────────────
def test_disconnect_mid_stream_ends_the_session_task_and_hangs_up_on_the_backend(chat):
    c, fake = chat(n=40, gap=0.1)                                      # a 4 s reply if nobody stops it

    async def go():
        before = len(asyncio.all_tasks())
        await c.connect("a"); await c.say("a", "a")
        await c.until(lambda: len(c.seen("a", "ai")) >= 2)
        t0 = time.time()
        await c.routes.handle_disconnect("a")
        await c.until(lambda: fake.aborted == 1 and fake.active == 0, timeout=10)
        took = time.time() - t0
        await c.until(lambda: len(asyncio.all_tasks()) == before, timeout=5)   # send_update is gone
        return took
    took = asyncio.run(go())
    assert "a" not in c.routes.client and fake.finished == 0
    assert took < 3.0, f"backend still streaming {took:.1f}s after the disconnect"
    tokens = [u for u in c.seen("a", "ai") if u.startswith("a-")]
    assert tokens == [f"a-{i} " for i in range(len(tokens))] and len(tokens) < 15   # stopped early; before: all 40
    assert not c.seen("a", "done")


def test_http_routes_answer_while_a_reply_waits_for_its_first_token(chat):
    import httpx
    c, fake = chat(n=2, first=0.7)

    async def go():
        await c.connect("a"); await c.say("a", "a")
        await c.until(lambda: fake.active == 1)                        # the reply is now waiting on the model
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=c.routes.app), base_url="http://t") as http:
            t0 = time.perf_counter(); r = await http.get("/version"); took = time.perf_counter() - t0
        waiting = c.seen("a", "ai") == []
        await c.done("a"); await c.hangup("a")
        return r, took, waiting
    r, took, waiting = asyncio.run(go())
    assert r.status_code == 200 and r.json()["version"] == c.routes.VERSION
    assert waiting and took < STALL_BOUND, f"/version took {took:.2f}s behind a slow reply"   # before: the full wait


def test_models_route_and_model_recheck_do_not_block_the_loop(chat):
    import httpx
    c, fake = chat(ttfb=0.6, slow_get=0.6)

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=c.routes.app), base_url="http://t") as http:
            async with Ticker() as t1:
                r = await http.get("/models")
        async with Ticker() as t2:                                     # ask() calls this when the model has vanished
            ok = await llm.test_model()
        return r, t1, ok, t2
    model = llm.MYMODEL
    try:
        r, t1, ok, t2 = asyncio.run(go())
        switched = llm.MYMODEL
    finally:
        llm.MYMODEL = model
    assert r.json() == ["fake"] and t1.secs >= 0.55 and t1.stall < STALL_BOUND      # before: one 1.0 s stall per second of delay
    assert ok is True and switched == "fake" and t2.secs >= 1.1 and t2.stall < STALL_BOUND
    assert [call["stream"] for call in fake.calls] == [False]


# ── security ────────────────────────────────────────────────────────────────
def test_message_flood_during_a_reply_cannot_stall_the_loop_or_corrupt_the_reply(chat):
    c, fake = chat(n=4, gap=0.2)

    async def go():
        before = len(asyncio.all_tasks())
        await c.connect("a"); await c.say("a", "one")
        await c.until(lambda: len(c.seen("a", "ai")) >= 1)
        async with Ticker() as t:                                      # a hostile client fires 300 prompts mid-reply
            acks = await asyncio.gather(*[c.say("a", f"flood{i}") for i in range(300)])
            await c.done("a")
        await c.hangup("a")                                            # ...then drops the socket
        await c.until(lambda: len(asyncio.all_tasks()) == before, timeout=5)
        return t, acks
    t, acks = asyncio.run(go())
    assert acks == [{"status": "Message received"}] * 300 and t.stall < STALL_BOUND
    assert c.seen("a", "ai") == [f"one-{i} " for i in range(4)]         # the reply in progress is complete and in order
    assert c.seen("a", "done") == [""] and len(fake.calls) <= 2         # and the flood did not become 300 LLM calls
    assert "a" not in c.routes.client and fake.active == 0


def test_errors_shown_to_the_user_carry_no_internals(chat):
    c, _ = chat(n=4, die_after=1)

    async def go():
        await c.connect("a"); await c.say("a", "a"); await c.done("a"); await c.hangup("a")
    asyncio.run(go())
    shown = " ".join(str(u) for _, u in c.seen("a"))
    assert "An error occurred - unable to complete." in shown
    for leak in ("Traceback", "httpx", "httpcore", "Thread", ".py", "127.0.0.1", llm.API_KEY):
        assert leak not in shown


# ── frame ───────────────────────────────────────────────────────────────────
def test_modules_import_in_a_fresh_process_without_starting_anything():
    _routes()
    code = ("import inspect\n"
            "from app.core import llm\n"
            "from app.api import routes\n"
            "assert inspect.isasyncgenfunction(routes.stream_events)\n"
            "assert inspect.iscoroutinefunction(llm.ask) and inspect.iscoroutinefunction(routes.handle_message)\n"
            "assert llm.llm_stream is None and not routes.client\n"
            "print('import-ok')\n")
    env = dict(os.environ, OPENAI_API_BASE="http://127.0.0.1:1/v1", SEARXNG="", PYTHONPATH=str(CHATBOT))
    out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "import-ok" in out.stdout, out.stderr[-2000:]
