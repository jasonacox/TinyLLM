"""OpenAI image generator: GPT image defaults, size and quality checks, and the request it sends.
No network: aiohttp.ClientSession is replaced with a fake.
Run: pytest chatbot/tests -q"""
import asyncio
import contextlib
import os
import sys
from pathlib import Path

import pytest

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))


def _module():
    for dep in ("aiohttp", "requests", "PIL"):
        pytest.importorskip(dep)
    from app.image import openai_generator
    return openai_generator


@pytest.fixture
def env(monkeypatch):
    for name in ("OPENAI_IMAGE_MODEL", "OPENAI_IMAGE_SIZE", "OPENAI_IMAGE_QUALITY", "OPENAI_IMAGE_STYLE"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_defaults(env):
    g = _module().OpenAIImageGenerator(api_key="sk-test")
    assert (g.model, g.size, g.quality) == ("gpt-image-2.6-flare", "1024x1024", "auto")


@pytest.mark.parametrize("size", ["auto", "1024x1024", "1536x1024", "1024x1536", "1536x864",
                                  "1024x640", "3840x2160", "3840x1280", "1024x1792"])
def test_valid_sizes(size):
    assert _module().is_valid_size(size)


@pytest.mark.parametrize("size", ["256x256", "512x512", "1000x1000", "4096x2048", "3840x1024",
                                  "1008x640", "3840x2176", "1024", "1024x1024x1", " 1024x1024", "", None])
def test_invalid_sizes(size):
    assert not _module().is_valid_size(size)


@pytest.mark.parametrize("quality, expected", [("standard", "auto"), ("hd", "auto"), ("high", "high"), ("xhigh", "xhigh")])
def test_dalle_quality_falls_back(env, quality, expected):
    env.setenv("OPENAI_IMAGE_QUALITY", quality)
    assert _module().OpenAIImageGenerator(api_key="sk-test").quality == expected


def test_dalle_model_and_size_fall_back(env):
    env.setenv("OPENAI_IMAGE_MODEL", "dall-e-3")
    env.setenv("OPENAI_IMAGE_SIZE", "256x256")
    g = _module().OpenAIImageGenerator(api_key="sk-test")
    assert (g.model, g.size) == ("gpt-image-2.6-flare", "1024x1024")


def test_request_has_no_style_or_response_format(env):
    m = _module()
    env.setenv("OPENAI_IMAGE_STYLE", "vivid")
    sent = {}

    class FakeResponse:
        status = 200

        async def json(self):
            return {"data": [{"b64_json": "aGVsbG8="}]}

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        @contextlib.asynccontextmanager
        async def post(self, url, json=None, **kwargs):
            sent.update(url=url, body=json)
            yield FakeResponse()

    env.setattr(m.aiohttp, "ClientSession", FakeSession)
    g = m.OpenAIImageGenerator(api_key="sk-test")
    assert asyncio.run(g.generate("a red circle", quality="hd")) == "aGVsbG8="
    assert sent["url"] == "https://api.openai.com/v1/images/generations"
    assert sent["body"] == {"model": "gpt-image-2.6-flare", "prompt": "a red circle", "n": 1,
                            "size": "1024x1024", "quality": "auto"}


@pytest.mark.parametrize("model, expected", [("dall-e-3", "gpt-image-2.6-flare"), ("dall-e-2", "gpt-image-2.6-flare"),
                                             ("gpt-image-2.6-sunburst", "gpt-image-2.6-sunburst")])
def test_dalle_model_kwarg_falls_back(env, model, expected):
    m = _module()
    sent = {}

    class FakeResponse:
        status = 200

        async def json(self):
            return {"data": [{"b64_json": "aGVsbG8="}]}

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        @contextlib.asynccontextmanager
        async def post(self, url, json=None, **kwargs):
            sent.update(url=url, body=json)
            yield FakeResponse()

    env.setattr(m.aiohttp, "ClientSession", FakeSession)
    g = m.OpenAIImageGenerator(api_key="sk-test")
    assert asyncio.run(g.generate("a red circle", model=model)) == "aGVsbG8="
    assert sent["body"]["model"] == expected


def test_connection_check_does_not_log_the_key(env):
    m = _module()
    logged = []
    for name in ("log", "debug"):
        env.setattr(m, name, lambda text: logged.append(str(text)))
    env.setattr(m.requests, "get", lambda *args, **kwargs: type("Response", (), {"status_code": 200})())
    assert m.OpenAIImageGenerator(api_key="sk-secret").test_connection()
    assert any("gpt-image-2.6-flare" in line for line in logged)
    assert not any("sk-secret" in line for line in logged)
