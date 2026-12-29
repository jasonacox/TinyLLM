"""Chatbot UI markdown rendering must not execute HTML/script from LLM output.
Runs the real marked.min.js + purify.min.js + safe_markdown.js in a jsdom window (DOMPurify needs a DOM).
Run: npm ci --prefix chatbot/tests && pytest chatbot/tests -q   (skipped without node and jsdom)"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
CHATBOT = TESTS.parent
STATIC = CHATBOT / "app" / "static"
INDEX = CHATBOT / "app" / "templates" / "index.html"


class Harness:
    """One node process running jsdom_harness.js; a JSON line per call."""

    def __init__(self, *scripts):
        if not shutil.which("node") or not (TESTS / "node_modules" / "jsdom").is_dir():
            pytest.skip("needs node and jsdom: npm ci --prefix chatbot/tests")
        self.proc = subprocess.Popen(["node", str(TESTS / "jsdom_harness.js"), *scripts], text=True,
                                     encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.unsafe = []

    def call(self, fn, arg):
        self.proc.stdin.write(json.dumps({"fn": fn, "arg": arg}) + "\n")
        self.proc.stdin.flush()
        reply = json.loads(self.proc.stdout.readline())
        assert "error" not in reply, reply
        self.unsafe = reply["unsafe"]              # what could run script if the result reached innerHTML
        return reply["result"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=30)


@pytest.fixture(scope="module")
def js():
    harness = Harness("marked.min.js", "purify.min.js", "safe_markdown.js")
    yield harness
    harness.close()


def render(ctx, text):
    return ctx.call("renderMarkdownSafe", text)


@pytest.mark.parametrize("payload", [
    "<img src=x onerror=alert(1)>",
    "hello <script>alert(1)</script>",
    "<div>\n<iframe src='https://evil.example'></iframe>\n</div>",
    "<svg onload=alert(1)>",
])
def test_raw_html_is_sanitized(js, payload):
    out = render(js, payload)
    assert "<script" not in out and "<iframe" not in out and "onerror" not in out and "onload" not in out
    assert js.unsafe == []


@pytest.mark.parametrize("payload", [
    "[click](javascript:alert(1))",
    "[click](JavaScript:alert(1))",
    "[click](<java\tscript:alert(1)>)",
    "[click](vbscript:msgbox(1))",
    "[click](data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==)",
    "<javascript:alert(1)>",
    "![x](javascript:alert(1))",
])
def test_unsafe_link_schemes_are_neutralized(js, payload):
    out = render(js, payload).lower()
    for scheme in ("javascript:", "java\tscript:", "vbscript:", "data:text"):
        assert f'="{scheme}' not in out and f"='{scheme}" not in out
    assert js.unsafe == []


@pytest.mark.parametrize("payload", [
    "[click](java&#x73;cript:alert(1))",                       # entity-encoded scheme
    '![<i title="x" onerror="alert(1)">](x)',                  # HTML in an image label breaks out of alt
    "hello <code><img/src=x onerror=alert(1)></code>",         # text inside raw tags
])
def test_review_bypasses_are_blocked(js, payload):
    out = render(js, payload)
    assert "href=" not in out and "onerror" not in out
    assert js.unsafe == []


def test_fails_closed_without_the_sanitizer():
    """No DOMPurify (script missing or blocked): throw, so index.html falls back to escaped plain text."""
    harness = Harness("marked.min.js", "safe_markdown.js")
    with pytest.raises(AssertionError, match="DOMPurify is not available"):
        harness.call("renderMarkdownSafe", "**hi**")
    harness.close()


def test_markdown_still_renders(js):
    out = render(js, "# Title\n\n**bold** and `x < y`\n\n[site](https://example.com)\n\n```python\nprint('<b>')\n```")
    assert "<h1>Title</h1>" in out
    assert "<strong>bold</strong>" in out
    assert "<code>x &lt; y</code>" in out
    assert '<a href="https://example.com">site</a>' in out
    assert "print('&lt;b&gt;')" in out


def test_safe_url_and_escape_helpers(js):
    assert js.call("safeUrl", "https://news.example/a?b=1") == "https://news.example/a?b=1"
    assert js.call("safeUrl", "javascript:alert(1)") == "#"
    assert js.call("escapeHtml", "x' onmouseover='alert(1)") == "x&#039; onmouseover=&#039;alert(1)"


def test_index_uses_safe_renderer():
    html = INDEX.read_text()
    assert 0 < html.index("/static/marked.min.js") < html.index("/static/purify.min.js") < html.index("/static/safe_markdown.js")
    assert "marked.parse(" not in html                     # all markdown goes through renderMarkdownSafe
    assert ">${value}</textarea>" not in html              # settings values are escaped
    assert "\"<a href='\" + linkURL" not in html           # news links are escaped
