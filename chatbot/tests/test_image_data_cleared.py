"""image_data must be cleared when every retry attempt fails so the next plain-text
prompt does not re-send the same image and fail again.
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
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")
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
def image_session(monkeypatch):
    async def no_sleep(*_):
        pass
    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    sid = "image-clear-sid"
    history = [{"role": "system", "content": "sys"}]
    monkeypatch.setitem(llm.client, sid, {
        "context": history,
        "image_data": "PENDING_IMAGE_BASE64",
        "model": "m",
        "remember": True,
    })
    return sid


def test_image_data_cleared_when_retries_exhausted(monkeypatch, image_session):
    """image_data must be '' after all retries fail so the next prompt is plain text."""
    fake = FakeStream([
        "maximum context length exceeded",
        "maximum context length exceeded",
        "maximum context length exceeded",
    ])
    monkeypatch.setattr(llm, "llm_stream", fake)
    with pytest.raises(llm.LLMError):
        asyncio.run(llm.ask("hello", image_session, FakeSio()))
    assert llm.client[image_session]["image_data"] == "", (
        "image_data was not cleared after retries exhausted; next prompt would re-send the image"
    )


def test_image_data_cleared_when_image_retries_exhausted(monkeypatch, image_session):
    """image_data must be '' after the 'At most N image' retry loop runs out."""
    fake = FakeStream([
        "Error: At most 1 image per request",
        "Error: At most 1 image per request",
        "Error: At most 1 image per request",
    ])
    monkeypatch.setattr(llm, "llm_stream", fake)
    asyncio.run(llm.ask("hello", image_session, FakeSio()))
    assert llm.client[image_session]["image_data"] == "", (
        "image_data was not cleared after image retry loop exhausted"
    )
