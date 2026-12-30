"""ask() retries after a context-length / missing-model error must not resend the prompt twice.
Uses a fake OpenAI client; nothing touches a real model.
Run: pytest chatbot/tests -q"""
import asyncio
import os
import sys
from pathlib import Path

import httpx
import openai
import pytest

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
from app.core import llm   # noqa: E402


def _bad_request(msg):
    req = httpx.Request("POST", "http://llm/v1/chat/completions")
    return openai.BadRequestError(msg, response=httpx.Response(400, request=req), body=None)


class FakeCompletions:
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append([dict(m) for m in kwargs["messages"]])
        if self.errors:
            raise _bad_request(self.errors.pop(0))
        return iter(())


class FakeStream:
    def __init__(self, errors):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(errors)


class FakeSio:
    async def emit(self, *args, **kwargs):
        pass


@pytest.fixture
def session(monkeypatch):
    async def no_sleep(*_):
        pass
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    sid = "retry-sid"
    history = [{"role": "system", "content": "sys"}]
    for i in range(4):
        history += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    monkeypatch.setitem(llm.client, sid, {"context": history, "image_data": "", "model": "m", "remember": True})
    return sid


def _content_text(message):
    content = message["content"]
    if isinstance(content, list):
        return " ".join(x.get("text", "") for x in content)
    return content


def _user_turns(messages, text):
    return sum(1 for m in messages if m["role"] == "user" and text in _content_text(m))


def _image_turn(text, tag):
    return {"role": "user",
            "content": [{"type": "text", "text": text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{tag}"}}]}


@pytest.fixture
def image_session(monkeypatch):
    async def no_sleep(*_):
        pass
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    sid = "image-sid"
    history = [{"role": "system", "content": "sys"},
               _image_turn("earlier picture", "OLD"),
               {"role": "assistant", "content": "ok"}]
    monkeypatch.setitem(llm.client, sid, {"context": history, "image_data": "NEW",
                                          "model": "m", "remember": True})
    return sid


def test_image_retry_sends_prompt_once(monkeypatch, image_session):
    fake = FakeStream(["Error: At most 1 image per request"])
    monkeypatch.setattr(llm, "llm_stream", fake)
    asyncio.run(llm.ask("describe this", image_session, FakeSio()))
    first, retry = fake.chat.completions.calls
    assert _user_turns(first, "describe this") == 1
    assert _user_turns(retry, "describe this") == 1, "retry must not resend the prompt twice"
    assert _user_turns(llm.client[image_session]["context"], "describe this") == 1


def test_image_retry_drops_pending_and_one_older_image(monkeypatch, image_session):
    monkeypatch.setattr(llm, "MAX_IMAGES", 2)
    fake = FakeStream(["Error: At most 1 image per request"])
    monkeypatch.setattr(llm, "llm_stream", fake)
    asyncio.run(llm.ask("describe this", image_session, FakeSio()))
    retry = fake.chat.completions.calls[-1]
    images = sum(1 for m in retry if isinstance(m["content"], list)
                 for item in m["content"] if "image_url" in item)
    assert images == 1, "retry should carry one fewer image, not the same count"
    final = llm.client[image_session]["context"]
    assert _user_turns(final, "describe this") == 1
    assert sum(1 for m in final if isinstance(m["content"], list)) == 1


def test_context_length_retry_sends_prompt_once(monkeypatch, session):
    fake = FakeStream(["This model's maximum context length is 4096 tokens"])
    monkeypatch.setattr(llm, "llm_stream", fake)
    asyncio.run(llm.ask("short question", session, FakeSio()))
    first, retry = fake.chat.completions.calls
    assert _user_turns(retry, "short question") == 1
    assert len(retry) < len(first), "retry should send a smaller context, not a larger one"


def test_long_prompt_is_replaced_not_duplicated(monkeypatch, session):
    fake = FakeStream(["maximum context length exceeded"])
    monkeypatch.setattr(llm, "llm_stream", fake)
    long_prompt = "START " + "x" * 4000 + " END"
    asyncio.run(llm.ask(long_prompt, session, FakeSio()))
    retry = fake.chat.completions.calls[-1]
    assert _user_turns(retry, "START") == 1
    assert len(retry[-1]["content"]) < len(long_prompt)


def test_context_after_retry_has_single_prompt(monkeypatch, session):
    fake = FakeStream(["maximum context length", "maximum context length"])
    monkeypatch.setattr(llm, "llm_stream", fake)
    asyncio.run(llm.ask("hello again", session, FakeSio()))
    assert _user_turns(llm.client[session]["context"], "hello again") == 1


def test_model_not_found_retry_sends_prompt_once(monkeypatch, session):
    """When the model does not exist, the prompt must appear exactly once in the retry call.
    Before the fix, drop_pending_prompt() was not called on this path so the loop
    re-appended the prompt and the retry carried it twice."""
    async def fake_test_model():
        return True

    monkeypatch.setattr(llm, "test_model", fake_test_model)
    fake = FakeStream(["The model 'm' does not exist"])
    monkeypatch.setattr(llm, "llm_stream", fake)
    asyncio.run(llm.ask("unique question", session, FakeSio()))
    first, retry = fake.chat.completions.calls
    assert _user_turns(first, "unique question") == 1
    assert _user_turns(retry, "unique question") == 1, "retry must not resend the prompt twice"
    assert _user_turns(llm.client[session]["context"], "unique question") == 1
