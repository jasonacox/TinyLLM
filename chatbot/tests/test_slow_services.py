"""One slow service must not freeze the chatbot for everyone, and an upload must not end another chat.
Run: pytest chatbot/tests -q"""
import asyncio
import io
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
from app.api import routes   # noqa: E402
from app.rag import rag   # noqa: E402

SID = "slow-sid"


class SlowService:
    """A blocking call that ends only when the event loop releases it. If the call blocks the loop,
    nothing can release it and `released` is False, however fast or slow the machine is."""
    def __init__(self, result):
        self.result = result
        self.arrived, self.go = threading.Event(), threading.Event()
        self.released = None

    def __call__(self, *_args, **_kwargs):
        self.arrived.set()
        self.released = self.go.wait(3)
        return self.result


def _response(data):
    return SimpleNamespace(status_code=200, text="sunny", json=lambda: data)


@pytest.fixture(autouse=True)
def session(monkeypatch):
    async def emit(*_args, **_kwargs):
        pass

    async def ask_llm(*_args, **_kwargs):
        return "Tesla"
    monkeypatch.setattr(routes.sio, "emit", emit)
    monkeypatch.setattr(routes, "ask_llm", ask_llm)
    monkeypatch.setattr(rag, "ask_llm", ask_llm)
    monkeypatch.setattr(rag, "ALPHA_KEY", "test")
    monkeypatch.setattr(routes, "SEARXNG", "http://127.0.0.1:1")
    monkeypatch.setattr(rag, "WEAVIATE_HOST", "test")
    monkeypatch.setattr(routes, "WEAVIATE_HOST", "test")
    monkeypatch.setattr(routes, "image_generator", None)
    monkeypatch.setitem(routes.client, SID, {
        "context": [], "prompt": "", "model": "m", "image_data": "", "visible": True, "remember": True,
        "references": "", "library": "tinyllm", "results": 1, "rag_only": False, "internet": False,
        "model_lock": asyncio.Lock()})


CASES = {
    "stats": (routes, "create_configured_image_generator", None, lambda: routes.home("json")),
    "image": (routes, "create_configured_image_generator", None, lambda: routes.handle_image_command(SID, "/image cat")),
    "models": (routes, "get_models", ["m"], routes.list_models),
    "model": (routes, "get_models", ["m", "n"], lambda: routes.handle_model_command(SID, "/model n")),
    "model-dialog": (routes, "get_models", ["m", "n"], lambda: routes.change_model(SID, "n")),
    "weather": (rag.requests, "get", _response({}), lambda: routes.handle_weather_command(SID, "/weather Paris")),
    "stock": (rag.requests, "get", _response({}), lambda: routes.handle_stock_command(SID, "/stock Tesla")),
    "search": (routes.requests, "get", _response({"results": []}), lambda: routes.handle_search_command(SID, "/search cats")),
    "rag": (routes, "query_index", ("text", "refs"), lambda: routes.handle_rag_command(SID, "/rag tinyllm cats")),
    "rag-list": (routes.rag_documents, "all_collections", ["tinyllm"], lambda: routes.handle_rag_command(SID, "/rag list")),
}


@pytest.mark.parametrize("case", CASES)
def test_slow_service_does_not_block_other_users(monkeypatch, case):
    owner, name, result, command = CASES[case]
    slow = SlowService(result)
    monkeypatch.setattr(owner, name, slow)

    async def go():
        task = asyncio.create_task(command())
        while not slow.arrived.is_set() and not task.done():
            await asyncio.sleep(0.01)
        slow.go.set()
        await task

    asyncio.run(go())
    assert slow.released is not None, "the service was never called"
    assert slow.released, "the event loop was blocked while the service was slow"


@pytest.mark.parametrize("meanwhile", [None, "/version"])
def test_greeting_waits_for_the_saved_model(monkeypatch, meanwhile):
    """The page sends the greeting and then the saved model, so the greeting must wait for the model check.
    A command sent during the wait must not lose it."""
    slow, asked = SlowService(["m", "saved"]), []
    monkeypatch.setattr(routes, "get_models", slow)

    async def go():
        answered, wake, waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def sleep(_seconds):              # the session's idle loop: runs again when the test wakes it
            waiting.set()
            await wake.wait()
            await asyncio.sleep(0.01)

        async def ask(prompt, sid, _sio):
            asked.append((routes.client[sid]["model"], prompt == routes.prompts["greeting"]))
            answered.set()
            return []
        monkeypatch.setattr(routes, "ask", ask)
        monkeypatch.setattr(routes.sio, "sleep", sleep)
        await routes.handle_connect("new-sid", {})
        await waiting.wait()
        await routes.handle_message("new-sid", {"prompt": "{start}", "show": False})
        change = asyncio.create_task(routes.change_model("new-sid", "saved"))
        while not slow.arrived.is_set():
            await asyncio.sleep(0.01)
        wake.set()
        await asyncio.sleep(0.1)                # time for the greeting to overtake the check
        if meanwhile:
            await routes.handle_message("new-sid", {"prompt": meanwhile, "show": True})
        slow.go.set()
        await change
        await asyncio.wait_for(answered.wait(), 10)
        await routes.handle_disconnect("new-sid")

    asyncio.run(go())
    assert asked == [("saved", True)]


@pytest.mark.parametrize("change", [routes.change_model, lambda sid, m: routes.handle_model_command(sid, f"/model {m}")],
                         ids=["dialog", "command"])
def test_last_model_change_wins(monkeypatch, change):
    first = SlowService(["m", "a", "b"])
    lookups = iter([first, lambda: ["m", "a", "b"]])
    monkeypatch.setattr(routes, "get_models", lambda: next(lookups)())

    async def go():
        tasks = [asyncio.create_task(change(SID, model)) for model in ("a", "b")]
        await asyncio.sleep(0.2)                # time for "b" to overtake "a"
        first.go.set()
        await asyncio.gather(*tasks)

    asyncio.run(go())
    assert routes.client[SID]["model"] == "b"


@pytest.mark.parametrize("command", ["model", "model-dialog"])
def test_disconnect_during_a_model_check(monkeypatch, command):
    slow = SlowService(["m", "n"])
    monkeypatch.setattr(routes, "get_models", slow)

    async def go():
        task = asyncio.create_task(CASES[command][3]())
        while not slow.arrived.is_set():
            await asyncio.sleep(0.01)
        routes.client.pop(SID)
        slow.go.set()
        await task                              # raised KeyError

    asyncio.run(go())
    assert SID not in routes.client


@pytest.mark.parametrize("command", ["model", "model-dialog"])
def test_disconnect_while_waiting_for_another_change(command):
    async def go():
        lock = routes.client[SID]["model_lock"]
        async with lock:
            task = asyncio.create_task(CASES[command][3]())
            await asyncio.sleep(0)
            routes.client.pop(SID)
        await task                              # raised KeyError

    asyncio.run(go())


def test_failed_check_keeps_a_working_image_generator(monkeypatch):
    def create():
        routes.image_generator = "working"      # another request succeeds while this check runs
    monkeypatch.setattr(routes, "create_configured_image_generator", create)
    assert asyncio.run(routes.get_image_generator()) == "working"


def test_weaviate_calls_run_one_at_a_time():
    running, most = 0, 0

    def query():
        nonlocal running, most
        running += 1
        most = max(most, running)
        threading.Event().wait(0.02)
        running -= 1

    async def go():
        await asyncio.gather(*(routes.run_rag(query) for _ in range(5)))

    asyncio.run(go())
    assert most == 1


def test_upload_keeps_other_sessions(monkeypatch):
    """Uploads used to end the chat of anyone whose own last upload was over an hour old"""
    fastapi_client = pytest.importorskip("fastapi.testclient").TestClient(routes.app)
    monkeypatch.setitem(routes.client, "other", {"image_data": ""})
    image = io.BytesIO()
    Image.new("RGB", (8, 8)).save(image, "PNG")

    def upload(sid):
        reply = fastapi_client.post("/upload", files={"file": ("a.png", image.getvalue())}, data={"session_id": sid})
        assert reply.json()["result"] == "Success"

    now = routes.time.time()
    upload(SID)
    monkeypatch.setattr(routes.time, "time", lambda: now + 7200)
    upload("other")
    assert SID in routes.client
