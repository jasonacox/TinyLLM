"""The main chat path must not block the event loop.   Run: pytest chatbot/tests -q

ask() and the token loop in send_update used the synchronous OpenAI client inside async handlers, so one
slow model froze every socket and HTTP route. They now use openai.AsyncOpenAI.

Nothing here measures time. A test holds a reply at a known point (before the response headers, or before
the next token), does something else meanwhile, and checks what happened and in which order. Two fakes:
  FakeOpenAI  stands in for the AsyncOpenAI client; the test sends each token itself (FakeStream, conftest.py)
  FakeLLM     an OpenAI-compatible server on loopback, for the tests that need the real client
BOUND only limits how long a broken build can hang before its test fails.
The EXPECTED_* event sequences were captured from the code before the fix (upstream dd57fd7) and must stay
identical."""
import asyncio, copy, json, os, select, socket, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
OFFLINE = {"OPENAI_API_BASE": "http://127.0.0.1:1/v1",                  # never a real server during import
           "SEARXNG": "", "WEAVIATE_HOST": ""}                          # no search-engine or Weaviate probe on import
os.environ.update(OFFLINE)
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
from app.core import llm           # noqa: E402
from conftest import FakeStream    # noqa: E402

BOUND = 20              # seconds before a wait gives up and the test fails; a passing run never waits this long


class FakeOpenAI:
    """Stands in for openai.AsyncOpenAI. Every request gets a FakeStream (in `streams`, with the request in
    .request and a copy of its messages as they were at that moment in .sent). With hold=True the request
    waits, as if for the response headers, until the test calls stream.headers.set()."""
    def __init__(self, hold=False):
        self.hold, self.error, self.streams, self.cancelled = hold, None, [], []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        stream = FakeStream()
        stream.request, stream.sent, stream.headers = kwargs, copy.deepcopy(kwargs["messages"]), asyncio.Event()
        if not self.hold:
            stream.headers.set()
        self.streams.append(stream)
        try:
            await stream.headers.wait()
        except asyncio.CancelledError:
            self.cancelled.append(stream)
            raise
        if self.error:
            raise self.error
        return stream


class FakeLLM:
    """Fake OpenAI-compatible server: /v1/chat/completions (SSE stream, or JSON when stream is false) and
    /v1/models. A reply is the tokens "<last user message>-<i> " unless `tokens` is given.
    hold: the points where a request stops until the test sets gate[point]: "headers" (before the response
    headers), "first" (after the headers, before the first token), "get" (before answering a GET).
    at[point] is set when a request gets there. gave_up is set if nobody opened a gate within BOUND, and
    hung_up if the chatbot closed the connection while a request was waiting at one.
    die_after: drop the connection after N tokens; status: fail with this code."""
    def __init__(self, n=5, hold=(), die_after=None, status=200, tokens=None):
        self.n, self.die_after, self.status, self.tokens = n, die_after, status, tokens
        self.gate = {point: threading.Event() for point in ("headers", "first", "get")}
        self.at = {point: threading.Event() for point in self.gate}
        self.gave_up, self.hung_up = threading.Event(), threading.Event()
        for point in set(self.gate) - set(hold):
            self.gate[point].set()
        self.calls, self.finished = [], 0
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

            def _wait(self, point):
                srv.at[point].set()
                end = time.time() + BOUND
                while not srv.gate[point].wait(0.01):
                    if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                        srv.hung_up.set()                              # the chatbot closed the connection
                        raise BrokenPipeError
                    if time.time() > end:
                        srv.gave_up.set()
                        return

            def do_GET(self):
                self._wait("get")
                if self.path == "/v1/models":
                    return self._json(200, {"object": "list", "data": [{"id": "fake", "object": "model"}]})
                return self._json(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                with srv.lock:
                    srv.calls.append(body)
                try:
                    self._reply(body)
                except (BrokenPipeError, ConnectionResetError):        # the chatbot hung up mid-stream
                    self.close_connection = True

            def _reply(self, body):
                self._wait("headers")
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
                self._wait("first")
                for i, token in enumerate(tokens):
                    if srv.die_after is not None and i >= srv.die_after:
                        self.close_connection = True                   # no terminating chunk: a broken stream
                        return None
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
        for gate in self.gate.values():
            gate.set()
        self.httpd.shutdown()
        self.httpd.server_close()


async def reached(event):
    """Wait, without blocking the event loop, for a threading.Event that a FakeLLM request sets."""
    assert await asyncio.to_thread(event.wait, BOUND), "the fake server never got there"


def _routes():
    # app.api.routes hard-imports the RAG/document/image stack; skip (not fail) on a minimal chatbot install.
    for dep in ("pandas", "pypandoc", "pypdf", "weaviate", "bs4", "aiohttp", "PIL", "pillow_heif", "slowapi", "socketio"):
        pytest.importorskip(dep)
    from app.api import routes
    return routes


class Chat:
    """The real socket.io handlers wired to a fake LLM; sio.emit is recorded instead of sent."""
    def __init__(self, routes, monkeypatch, fake):
        self.routes, self.fake, self.events, self.tasks = routes, fake, [], {}     # events: (room, voice, update)
        if isinstance(fake, FakeLLM):
            monkeypatch.setattr(llm, "API_BASE", fake.url + "/v1"); monkeypatch.setattr(llm, "llm_stream", None)
        else:
            monkeypatch.setattr(llm, "llm_stream", fake)

        async def emit(event, data=None, room=None, **kwargs):         # pylint: disable=unused-argument
            self.events.append((room, data.get("voice"), data.get("update")))
        monkeypatch.setattr(routes.sio, "emit", emit)
        self.footer = f"TinyLLM Chatbot {routes.VERSION} - {routes.MYMODEL} - Tokens: %s - TPS: "

    async def connect(self, *sids):
        for sid in sids:
            before = asyncio.all_tasks()
            await self.routes.handle_connect(sid, {})
            self.tasks[sid], = asyncio.all_tasks() - before            # the session's send_update task

    async def say(self, sid, prompt):
        return await self.routes.handle_message(sid, {"prompt": prompt, "show": True})

    def seen(self, sid, voice=None):
        """Updates emitted to `sid`; the footer's measured tokens-per-second is cut off."""
        out = [(v, u.split("TPS: ")[0] + "TPS: " if v == "footer" else u) for r, v, u in self.events if r == sid]
        return [u for v, u in out if v == voice] if voice else out

    async def until(self, cond):
        end = time.time() + BOUND
        while not cond():
            assert time.time() < end, f"timed out; events so far: {self.events[-8:]}"
            await asyncio.sleep(0.01)

    async def done(self, sid, count=1):
        await self.until(lambda: self.seen(sid, "done") == [""] * count)

    async def stream(self, prompt):
        """The FakeOpenAI request whose last message is `prompt`, once the chatbot has made it."""
        def asked(stream):
            content = stream.sent[-1]["content"]                       # a list when the message carries an image
            return prompt == (content if isinstance(content, str) else content[0]["text"])
        found = []
        await self.until(lambda: found.extend(s for s in self.fake.streams if asked(s)) or found)
        return found[0]

    async def version(self):
        """GET /version through the real FastAPI app."""
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.routes.app), base_url="http://t") as http:
            return (await http.get("/version")).json()["version"]

    def context(self, sid):
        return self.routes.client[sid]["context"][2:]                  # after the two base-prompt turns

    async def ended(self, sid):
        """Wait for the session's send_update task to finish."""
        await asyncio.wait([self.tasks[sid]], timeout=BOUND)
        assert self.tasks[sid].done(), f"the task of session {sid} is still running"

    async def hangup(self, *sids):
        for sid in sids:
            await self.routes.handle_disconnect(sid)
            await self.ended(sid)


@pytest.fixture
def chats(monkeypatch):
    routes, fakes = _routes(), []

    def make(fake):
        fakes.append(fake)
        return Chat(routes, monkeypatch, fake), fake
    saved = dict(routes.client); routes.client.clear()
    yield make
    routes.client.clear(); routes.client.update(saved)
    for fake in fakes:
        if isinstance(fake, FakeLLM):
            fake.close()


@pytest.fixture
def chat(chats):
    """chat(**kwargs) -> (Chat, FakeLLM): the real AsyncOpenAI client against a fake server on loopback."""
    return lambda **kwargs: chats(FakeLLM(**kwargs))


@pytest.fixture
def fakechat(chats):
    """fakechat(hold=False) -> (Chat, FakeOpenAI): the test sends the tokens itself."""
    return lambda **kwargs: chats(FakeOpenAI(**kwargs))


# ── the event loop keeps running ────────────────────────────────────────────
def test_real_client_leaves_the_loop_free_while_it_waits_for_headers_and_for_the_first_token(chat):
    c, fake = chat(n=2, hold=("headers", "first"))

    async def go():
        await c.connect("a"); await c.say("a", "a")
        await reached(fake.at["headers"])                              # the model has the request and says nothing yet
        version = [await c.version()]                                  # ...and the app still answers
        fake.gate["headers"].set()
        await reached(fake.at["first"])                                # headers sent, first token still to come
        version.append(await c.version())
        waiting = c.seen("a", "ai") == [] and not fake.gave_up.is_set()
        fake.gate["first"].set()
        await c.done("a"); await c.hangup("a")
        return version, waiting
    version, waiting = asyncio.run(go())
    # Before the fix the loop was stuck inside the client, so nothing could open the gates: gave_up was set.
    assert waiting and version == [c.routes.VERSION] * 2
    assert c.seen("a", "ai") == ["a-0 ", "a-1 "] and fake.finished == 1


def test_another_session_gets_its_whole_reply_while_one_waits_for_the_model(fakechat):
    c, fake = fakechat(hold=True)

    async def go():
        await c.connect("a", "b")
        await c.say("a", "a")
        a = await c.stream("a")                                        # a's request is waiting for the response headers
        for prompt in ("b1", "b2"):                                    # b2 runs while a waits between two tokens
            await c.say("b", prompt)
            b = await c.stream(prompt)
            b.headers.set(); b.send(f"{prompt}-0 ", f"{prompt}-1 "); b.end()
            await c.done("b", count=1 if prompt == "b1" else 2)
            a.headers.set(); a.send(f"a-{prompt} ")
            await c.until(lambda: f"a-{prompt} " in c.seen("a", "ai"))
        a.end()
        await c.done("a"); await c.hangup("a", "b")
    asyncio.run(go())
    assert [(room, update) for room, voice, update in c.events if voice in ("ai", "done")] == [
        ("b", "b1-0 "), ("b", "b1-1 "), ("b", ""), ("a", "a-b1 "),     # before the fix: all of a, then all of b
        ("b", "b2-0 "), ("b", "b2-1 "), ("b", ""), ("a", "a-b2 "), ("a", "")]
    assert c.seen("b", "ai") == ["b1-0 ", "b1-1 ", "b2-0 ", "b2-1 "]    # each complete, in order, nothing crossed over


def test_models_route_and_model_recheck_do_not_block_the_loop(chat):
    import httpx
    c, fake = chat(hold=("get", "headers"))

    async def release(point):
        """See the server holding a request at `point`, then let it go."""
        await reached(fake.at[point])                                  # only a free loop gets from here...
        fake.gate[point].set()                                         # ...to here before the server gives up

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=c.routes.app), base_url="http://t") as http:
            models = asyncio.create_task(http.get("/models"))
            await release("get")
            models = (await models).json()
        fake.gate["get"].clear(); fake.at["get"].clear()
        check = asyncio.create_task(llm.test_model())                  # ask() calls this when the model has vanished
        await release("get"); await release("headers")                 # its /v1/models, then its test completion
        return models, await check
    model = llm.MYMODEL
    try:
        models, ok = asyncio.run(go())
        switched = llm.MYMODEL
    finally:
        llm.MYMODEL = model
    assert models == ["fake"] and ok is True and switched == "fake"
    assert not fake.gave_up.is_set()                                   # before: the loop was stuck in the request
    assert [call["stream"] for call in fake.calls] == [False]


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


def test_repeat_detector_still_ends_the_reply_and_now_closes_the_stream(fakechat):
    c, _ = fakechat()

    async def go():
        await c.connect("a"); await c.say("a", "a")
        stream = await c.stream("a")
        stream.send(*["abcdefghij"] * 2000)                            # never ends unless the detector stops it
        await c.done("a"); await c.hangup("a")
        return stream
    stream = asyncio.run(go())
    seen = c.seen("a")                                                 # same cut-off point as before the fix: 119 tokens shown
    assert seen[:120] == [("user", "a")] + [("ai", "abcdefghij")] * 119
    assert seen[120:] == [("user", "[Repeating Text Detected - Ending]"), ("footer", c.footer % 120), ("done", "")]
    assert stream.closed                                               # hung up on the LLM, not left to run on


def test_backend_refusing_the_connection_reports_the_same_errors(chat):
    c, fake = chat()
    fake.close(); errors = llm.stats["errors"]                         # nothing listens on that port any more

    async def go():
        await c.connect("a"); await c.say("a", "a"); await c.done("a")
        ctx = c.context("a"); await c.hangup("a")
        return ctx
    ctx = asyncio.run(go())
    seen = c.seen("a")                                                 # seen[1] is the openai client's own text
    assert seen[1] == ("user", "Connection error.") or (seen[1][0] == "user" and "onnect" in seen[1][1])
    assert [seen[0]] + seen[2:] == [("user", "a"), ("ai", "An error occurred - unable to complete."), ("done", "")]
    assert ctx == [] and llm.stats["errors"] == errors + 1             # context reset to the base prompt, as before


def test_backend_dying_mid_stream_reports_the_same_error(chat):
    c, _ = chat(n=6, die_after=3)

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


def test_client_retries_of_a_failing_backend_fail_safe(chat):
    c, fake = chat(status=500)
    errors = llm.stats["errors"]

    async def go():
        await c.connect("a"); await c.say("a", "a"); await c.done("a"); await c.hangup("a")
    asyncio.run(go())
    assert len(fake.calls) == 3                                        # the openai client's own 2 retries, as before
    seen = c.seen("a")
    assert seen[1][0] == "user" and seen[1][1].startswith("Error code: 500")
    assert [seen[0]] + seen[2:] == [("user", "a"), ("ai", "An error occurred - unable to complete."), ("done", "")]
    assert llm.stats["errors"] == errors + 1


# ── other events while a reply is pending ───────────────────────────────────
@pytest.mark.parametrize("waiting_for", ["headers", "token"])
def test_disconnect_while_waiting_for_the_model_ends_the_request(fakechat, waiting_for):
    c, fake = fakechat(hold=waiting_for == "headers")

    async def go():
        await c.connect("a"); await c.say("a", "a")
        stream = await c.stream("a")
        if waiting_for == "token":
            stream.send("a-0 ")
            await c.until(lambda: c.seen("a", "ai") == ["a-0 "])
        await c.routes.handle_disconnect("a")                          # and the model sends nothing more
        await c.ended("a")                                             # send_update is gone all the same
        return stream
    stream = asyncio.run(go())
    assert stream in fake.cancelled if waiting_for == "headers" else stream.closed
    assert "a" not in c.routes.client and not c.seen("a", "done")
    assert "An error occurred - unable to complete." not in c.seen("a", "ai")


@pytest.mark.parametrize("waiting_for", ["headers", "first"])
def test_disconnect_while_the_model_is_silent_hangs_up_on_the_backend(chat, waiting_for):
    c, fake = chat(hold=(waiting_for,))

    async def go():
        await c.connect("a"); await c.say("a", "a")
        await reached(fake.at[waiting_for])                            # the model has the request and sends nothing
        await c.routes.handle_disconnect("a")
        await reached(fake.hung_up)                                    # so it can stop generating
        await c.ended("a")
    asyncio.run(go())
    assert fake.finished == 0 and not fake.gave_up.is_set()


def _png(colour):
    import io
    from PIL import Image
    data = io.BytesIO()
    Image.new("RGB", (2, 2), colour).save(data, format="PNG")
    return data.getvalue()


async def _upload(c, sid, colour):
    """POST an image to /upload through the real FastAPI app; returns it as the session now holds it."""
    import httpx
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=c.routes.app), base_url="http://t") as http:
        reply = await http.post("/upload", data={"session_id": sid}, files={"file": ("image.png", _png(colour), "image/png")})
    assert reply.json()["result"] == "Success"
    return reply.json()["image_data"]


def _images(messages):
    return [part["image_url"]["url"].split(",")[1] for message in messages if isinstance(message["content"], list)
            for part in message["content"] if "image_url" in part]


@pytest.mark.parametrize("answered", [True, False], ids=["answered", "failed"])
def test_image_uploaded_while_a_request_is_pending_is_kept_for_the_next_message(fakechat, answered):
    import openai
    c, fake = fakechat(hold=True)

    async def go():
        await c.connect("a")
        first = await _upload(c, "a", "red")
        await c.say("a", "what is this?")
        one = await c.stream("what is this?")                          # sent with the first image, waiting for headers
        second = await _upload(c, "a", "blue")                         # the user adds the image for the next message
        fake.error = None if answered else openai.OpenAIError("server is on fire")
        one.headers.set(); one.end()
        await c.done("a")
        kept, fake.error = c.routes.client["a"]["image_data"], None
        await c.say("a", "and this?")
        two = await c.stream("and this?")
        two.headers.set(); two.end()
        await c.done("a", count=2); await c.hangup("a")
        return first, second, kept, one, two
    first, second, kept, one, two = asyncio.run(go())
    assert first != second and _images(one.sent) == [first]
    assert kept == second, "the image uploaded during the request was erased"
    assert _images(two.sent)[-1:] == [second]


@pytest.mark.parametrize("first, waiting_for", [("my secret is 42", "headers"), ("my secret is 42", "token"), ("{start}", "token")],
                         ids=["before-headers", "mid-reply", "during-the-greeting"])
def test_reset_during_a_reply_keeps_the_old_answer_out_and_still_greets(fakechat, first, waiting_for):
    c, fake = fakechat(hold=True)

    async def go():
        await c.connect("a"); await c.say("a", first)
        await c.until(lambda: len(fake.streams) == 1)
        old = fake.streams[0]
        if waiting_for == "token":
            old.headers.set(); old.send("old ")
            await c.until(lambda: c.seen("a", "ai") == ["old "])
        await c.say("a", "/reset")
        old.headers.set(); old.send("answer"); old.end()               # the old reply runs to its end
        await c.done("a")
        await c.until(lambda: len(fake.streams) == 2)                  # then the greeting is asked for
        new = fake.streams[1]
        new.headers.set(); new.send("Hello!"); new.end()
        await c.done("a", count=2)
        ctx = c.context("a"); await c.hangup("a")
        return new, ctx
    new, ctx = asyncio.run(go())
    greeting = {"role": "user", "content": c.routes.prompts["greeting"]}
    assert new.sent[2:] == [greeting]                                  # nothing from before the reset
    assert ctx == [greeting, {"role": "assistant", "content": "Hello!"}]
    assert len(fake.streams) == 2


def test_reset_while_chain_of_thought_is_thinking_drops_that_turn_and_greets(fakechat, monkeypatch):
    c, fake = fakechat()

    async def go():
        thinking, go_on = asyncio.Event(), asyncio.Event()

        async def ask_llm(query, model=None):                          # the "does this need deep thought?" check
            thinking.set()
            await go_on.wait()
            return "a"

        async def ask_context(messages, model=None):
            return "deep thoughts"
        monkeypatch.setattr(c.routes, "ask_llm", ask_llm); monkeypatch.setattr(c.routes, "ask_context", ask_context)
        await c.connect("a"); c.routes.client["a"]["cot"] = True
        await c.say("a", "a hard question")
        await thinking.wait()
        await c.say("a", "/reset")
        go_on.set()
        await c.until(lambda: len(fake.streams) == 1)                  # the greeting, not the question
        fake.streams[0].send("Hello!"); fake.streams[0].end()
        await c.done("a")
        ctx = c.context("a"); await c.hangup("a")
        return ctx
    ctx = asyncio.run(go())
    greeting = {"role": "user", "content": c.routes.prompts["greeting"]}
    assert fake.streams[0].sent[2:] == [greeting] and len(fake.streams) == 1
    assert ctx == [greeting, {"role": "assistant", "content": "Hello!"}]


def test_stock_command_cannot_change_a_request_in_flight(fakechat, monkeypatch):
    c, _ = fakechat(hold=True)

    async def company(query, model=None):
        return "ACME"

    async def price(company, model=None):
        return "ACME is at 12."
    monkeypatch.setattr(c.routes, "ask_llm", company); monkeypatch.setattr(c.routes, "get_stock", price)

    async def go():
        await c.connect("a"); await c.say("a", "hello")
        stream = await c.stream("hello")                               # made, and waiting for the response headers
        await c.say("a", "/stock ACME")                                # adds its question and answer to the context
        added = c.context("a")[1:]
        stream.headers.set(); stream.end()
        await c.done("a"); await c.hangup("a")
        return stream, added
    stream, added = asyncio.run(go())
    assert added == [{"role": "user", "content": "What is the stock price for ACME?"}, {"role": "assistant", "content": "ACME is at 12."}]
    assert stream.request["messages"] == stream.sent                   # the request is still what it was when it was made
    assert stream.sent[2:] == [{"role": "user", "content": "hello"}]


def test_message_flood_during_a_reply_cannot_corrupt_the_reply(fakechat):
    c, fake = fakechat()

    async def go():
        await c.connect("a"); await c.say("a", "one")
        stream = await c.stream("one")
        stream.send("one-0 ")
        await c.until(lambda: c.seen("a", "ai") == ["one-0 "])
        acks = await asyncio.gather(*[c.say("a", f"flood{i}") for i in range(300)])   # a hostile client, mid-reply
        stream.send("one-1 ", "one-2 "); stream.end()
        await c.done("a")
        await c.hangup("a")                                            # ...then drops the socket
        return acks
    acks = asyncio.run(go())
    assert acks == [{"status": "Message received"}] * 300
    assert c.seen("a", "ai") == ["one-0 ", "one-1 ", "one-2 "]          # the reply in progress is complete and in order
    assert c.seen("a", "done") == [""] and len(fake.streams) <= 2       # and the flood did not become 300 LLM calls
    assert "a" not in c.routes.client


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
            "assert inspect.iscoroutinefunction(llm.ask) and inspect.iscoroutinefunction(routes.handle_message)\n"
            "assert llm.llm_stream is None and not routes.client\n"
            "print('import-ok')\n")
    env = dict(os.environ, **OFFLINE, PYTHONPATH=str(CHATBOT))
    out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "import-ok" in out.stdout, out.stderr[-2000:]
