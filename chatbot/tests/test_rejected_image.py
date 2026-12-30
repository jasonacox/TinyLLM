"""A rejected image must not leave the chat stuck: the user is told it was removed, and the next plain
message goes out without an image and gets an answer. Uses a fake LLM server and the real chat session.
Run: pytest chatbot/tests -q"""
import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import openai
import pytest

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
from app.core import llm   # noqa: E402

REMOVED = "image was removed"
IMAGE_ERRORS = [
    (500, "Internal Server Error"),
    (400, "At most 0 image(s) may be provided in one request."),
    (400, "m is not a multimodal model"),
]


def _routes():
    for dep in ("pandas", "pypandoc", "pypdf", "weaviate", "bs4", "aiohttp", "PIL", "pillow_heif", "slowapi", "socketio"):
        pytest.importorskip(dep)
    from app.api import routes
    return routes


def _has_image(messages):
    return any(isinstance(m["content"], list) and any("image_url" in part for part in m["content"]) for m in messages)


class FakeLLM:
    """OpenAI-compatible server that refuses requests: those with an image, or all while `down` is set"""
    def __init__(self, status, error):
        self.requests = []                      # the messages of every request, in order
        self.down = False
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
                srv.requests.append(messages)
                if srv.down or _has_image(messages):
                    code, kind, body = status, "application/json", json.dumps({"error": {"message": error}})
                else:
                    chunk = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                             "choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": None}]}
                    code, kind, body = 200, "text/event-stream", f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body.encode())

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def chat(monkeypatch):
    """chat(status, error, prompts, image=True, down=False) sends the prompts one by one, the first with an image,
    and returns (server, [what the user saw for each prompt])"""
    routes = _routes()
    servers = []

    def run(status, error, prompts, image=True, down=False):
        server = FakeLLM(status, error)
        servers.append(server)
        server.down = down
        monkeypatch.setattr(llm, "llm_stream",
                            openai.OpenAI(api_key="x", base_url=server.url, max_retries=0, timeout=10))
        seen = []

        async def go():
            real_sleep = asyncio.sleep
            monkeypatch.setattr(llm, "asyncio", type("NoWait", (), {"sleep": staticmethod(lambda _: real_sleep(0))}))
            finished = asyncio.Event()

            async def emit(_event, data=None, **_kwargs):
                seen[-1].append(data)
                if data.get("voice") == "done":
                    finished.set()

            monkeypatch.setattr(routes.sio, "emit", emit)
            sid = "rejected-image-sid"
            seen.append([])
            await routes.handle_connect(sid, {})
            session = routes.client[sid]
            session.update(cot=False, think=False, intent=False, model="m")
            try:
                session["image_data"] = "SU1BR0U=" if image else ""
                for prompt in prompts:
                    seen.append([])
                    finished.clear()
                    session["prompt"] = prompt
                    await asyncio.wait_for(finished.wait(), 30)
                    while session["prompt"]:
                        await real_sleep(0.01)
            finally:
                session["stop_thread_flag"] = True
                await real_sleep(0.15)
                routes.client.pop(sid, None)

        asyncio.run(go())
        return server, seen[1:]

    yield run
    for server in servers:
        server.close()


def _said(updates, voice):
    return " ".join(str(u.get("update")) for u in updates if u.get("voice") == voice)


@pytest.mark.parametrize("status, error", IMAGE_ERRORS, ids=["internal-error", "at-most-0-images", "not-multimodal"])
def test_next_message_after_a_rejected_image_is_answered(chat, status, error):
    server, (first, second, third) = chat(status, error, ["what is this?", "hello", "still there?"])
    for prompt, updates in (("hello", second), ("still there?", third)):
        sent = [r for r in server.requests if r[-1]["content"] == prompt]
        assert len(sent) == 1, f"{prompt!r} was sent {len(sent)} times as plain text"
        assert not _has_image(sent[0]), f"{prompt!r} was sent with the rejected image"
        assert _said(updates, "ai") == "answer"
        assert REMOVED not in _said(updates, "user")
    assert REMOVED in _said(first, "user"), "the user was not told that the image was removed"


@pytest.mark.parametrize("pending", [True, False], ids=["new-image", "image-in-history"])
@pytest.mark.parametrize("status, error", IMAGE_ERRORS, ids=["internal-error", "at-most-0-images", "not-multimodal"])
def test_ask_leaves_no_image_in_the_history(monkeypatch, status, error, pending):
    """ask() itself cleans up, without relying on the session resetting the history after an error"""
    server, sid, said = FakeLLM(status, error), "ask-sid", []

    class Sio:
        async def emit(self, _event, data, **_kwargs):
            said.append(data)

    image = [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,SU1H"}}]
    monkeypatch.setattr(llm, "llm_stream", openai.OpenAI(api_key="x", base_url=server.url, max_retries=0, timeout=10))
    monkeypatch.setitem(llm.client, sid, {
        "context": [{"role": "system", "content": "sys"}] + ([] if pending else [{"role": "user", "content": image}]),
        "image_data": "SU1BR0U=" if pending else "", "model": "m", "remember": True})

    async def go():
        await llm.ask("what is this?", sid, Sio())
        return await llm.ask("hello", sid, Sio())

    try:
        response = asyncio.run(go())
        assert response, "the next message was not answered"
        assert "".join(e.choices[0].delta.content for e in response) == "answer"
    finally:
        server.close()
    assert not _has_image(server.requests[-1])
    if pending and status != 500:                                       # the 500 branch drops the whole turn
        assert "what is this?" in str(llm.client[sid]["context"])
    if pending:
        assert REMOVED in _said(said, "user")


@pytest.mark.parametrize("error", ["maximum context length exceeded", "server is on fire"])
def test_image_is_dropped_when_every_attempt_fails(chat, error):
    server, (first, _) = chat(400, error, ["what is this?", "hello"], down=True)
    assert REMOVED in _said(first, "user")
    assert _has_image(server.requests[0])
    assert not _has_image(server.requests[-1]), "the next message still carried the image"


def test_image_is_dropped_when_no_other_model_works(chat, monkeypatch):
    async def fail():
        raise llm.LLMConnectionError("no models")
    monkeypatch.setattr(llm, "test_model", fail)
    server, (first, _) = chat(404, "model m does not exist", ["what is this?", "hello"], down=True)
    assert REMOVED in _said(first, "user")
    assert not _has_image(server.requests[-1])


def test_failure_without_an_image_does_not_mention_one(chat):
    _, (first,) = chat(400, "server is on fire", ["hello"], image=False, down=True)
    assert "image" not in _said(first, "user")


def test_at_most_zero_retry_carries_the_text_and_no_image(monkeypatch):
    """A server that accepts no images: the retry drops the new image and carries
    the question as plain text, so the user still gets an answer (no retry loop
    re-sending the image until the question is lost)."""
    server, sid, said = FakeLLM(400, "At most 0 image(s) may be provided in one request."), "at-most-zero-sid", []

    class Sio:
        async def emit(self, _event, data, **_kwargs):
            said.append(data)

    monkeypatch.setattr(llm, "llm_stream", openai.OpenAI(api_key="x", base_url=server.url, max_retries=0, timeout=10))
    monkeypatch.setitem(llm.client, sid, {
        "context": [{"role": "system", "content": "sys"}],
        "image_data": "SU1BR0U=", "model": "m", "remember": True})

    try:
        response = asyncio.run(llm.ask("what is this?", sid, Sio()))
        assert response, "the question was never answered"
        assert "".join(e.choices[0].delta.content for e in response) == "answer"
    finally:
        server.close()
    assert _has_image(server.requests[0]), "the first attempt should have carried the image"
    plain = [r for r in server.requests if r[-1]["content"] == "what is this?"]
    assert len(plain) == 1, "the retry did not send the question as plain text"
    assert not _has_image(plain[0]), "the retry still carried the image"
    assert REMOVED in _said(said, "user")
