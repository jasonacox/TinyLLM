"""Importing a URL must not reach the server's own network, whatever the URL looks like."""
import importlib
import io
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests
from pypdf import PdfWriter
from test_docman_upload import embed, load_docman

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
fetcher = importlib.import_module("app.rag.fetch")

PUBLIC = ["8.8.8.8", "2606:4700:4700::1111", "::ffff:8.8.8.8", "64:ff9b::808:808"]
PRIVATE = ["127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "100.64.0.1", "0.0.0.0", "255.255.255.255",
           "::1", "::", "fd00::1", "::ffff:10.0.0.1", "64:ff9b::a00:1", "2002:a00:1::", "::7f00:1", "fec0::1"]
NEVER = ["169.254.169.254", "fe80::1", "fe80::1%eth0", "::ffff:169.254.169.254", "2002:a9fe:a9fe::",
         "224.0.0.1", "ff02::1"]


@pytest.mark.parametrize("address", PUBLIC + PRIVATE + NEVER)
def test_address_allowed(address):
    assert fetcher.address_allowed(address) is (address in PUBLIC)
    assert fetcher.address_allowed(address, block_private=False) is (address not in NEVER)


@pytest.fixture
def web():
    """A local web server. /to/<url> redirects there; anything else returns text."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.hits.append(self.path)
            if self.path == "/untyped":
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path == "/plain.pdf":
                pdf = io.BytesIO()
                writer = PdfWriter()
                writer.add_blank_page(100, 100)
                writer.metadata = None
                writer.write(pdf)
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Length", str(len(pdf.getvalue())))
                self.end_headers()
                self.wfile.write(pdf.getvalue())
                return
            if self.path.startswith("/to/"):
                self.send_response(302)
                self.send_header("Location", self.path[4:])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "5")
            self.end_headers()
            self.wfile.write(b"hello")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.hits = []
    server.port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def names(monkeypatch):
    """Host names for the tests. The local web server stands in for a public address."""
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    answers = {"public.test": ["127.0.0.1"], "internal.test": ["10.0.0.1"], "both.test": ["127.0.0.1", "10.0.0.1"],
               "fallback.test": ["::1", "127.0.0.1"]}  # the web server does not listen on ::1
    lookups = []
    real = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kwargs):
        if not str(host).endswith(".test"):
            return real(host, port, *args, **kwargs)
        lookups.append(host)
        if host not in answers:
            raise socket.gaierror(f"unknown host {host}")
        found = answers[host]
        if callable(found):
            found = found()
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)) for address in found]

    allowed = fetcher.address_allowed
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(fetcher, "address_allowed",
                        lambda a, block_private: a in ("127.0.0.1", "::1") or allowed(a, block_private))
    answers.update(lookups=lookups, allowed=allowed)
    return answers


def test_public_page_is_fetched_also_after_a_redirect(web, names):
    assert fetcher.fetch(f"http://public.test:{web.port}/page").text == "hello"
    assert fetcher.fetch(f"http://public.test:{web.port}/to//page").text == "hello"


@pytest.mark.parametrize("target", ["http://internal.test/", "http://both.test/", "https://internal.test/"])
def test_private_address_is_refused_directly_and_after_a_redirect(web, names, target):
    for url in (target, f"http://public.test:{web.port}/to/{target}"):
        with pytest.raises(fetcher.UrlBlocked):
            fetcher.fetch(url)


def test_message_offers_the_setting_only_when_it_helps():
    with pytest.raises(fetcher.UrlBlocked, match="URL_BLOCK_PRIVATE=false"):
        fetcher.fetch("http://10.0.0.1/")
    with pytest.raises(fetcher.UrlBlocked, match="cannot be imported"):
        fetcher.fetch("http://169.254.169.254/")


def test_connects_to_the_address_that_was_checked(web, names):
    """A DNS server cannot pass the check with one answer and give another for the connection."""
    replies = iter([["127.0.0.1"], ["10.0.0.1"]])
    names["rebind.test"] = lambda: next(replies)
    assert fetcher.fetch(f"http://rebind.test:{web.port}/").text == "hello"
    assert names["lookups"] == ["rebind.test"]


def test_next_address_is_used_when_the_first_is_down(web, names):
    assert fetcher.fetch(f"http://fallback.test:{web.port}/").text == "hello"


def test_certificate_is_checked_and_timeout_is_set(names, monkeypatch):
    seen = {}
    monkeypatch.setattr(fetcher.HTTPAdapter, "send", lambda self, request, **kwargs: seen.update(kwargs) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        fetcher.fetch("https://public.test/")
    assert seen["verify"] is True
    assert seen["timeout"] == fetcher.TIMEOUT


@pytest.mark.parametrize("url", ["http://a..b/", f"http://{'a' * 64}.test/", "http://[::1", "http://public.test:99999/",
                                 "http://public%20.test/", "http://10.0.0.1%252e/"])
def test_malformed_url_is_a_request_error(web, names, url):
    for bad in (url, f"http://public.test:{web.port}/to/{url}"):
        with pytest.raises(requests.RequestException):
            fetcher.fetch(bad)


def test_only_http_and_https(names, tmp_path):
    (tmp_path / "secret.txt").write_text("secret")
    for url in (f"file://{tmp_path}/secret.txt", "ftp://public.test/", "public.test"):
        with pytest.raises(requests.RequestException):
            fetcher.fetch(url)


def test_proxy_is_used_but_not_for_private_addresses(web, names, monkeypatch):
    monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{web.port}")
    assert fetcher.fetch("http://public.test/page").text == "hello"
    assert len(web.hits) == 1
    for url in ("http://internal.test/", "http://10.0.0.1/", "http://10.0.0.1./", "http://167772161./",
                "http://169.254.169.254./", "http://[fec0::1]/", "http://only-the-proxy-knows.test/"):
        with pytest.raises(fetcher.UrlBlocked):
            fetcher.fetch(url)
    assert len(web.hits) == 1
    # Turned off: the proxy decides, except for link-local addresses
    monkeypatch.setattr(fetcher, "BLOCK_PRIVATE", False)
    assert fetcher.fetch("http://only-the-proxy-knows.test/page").text == "hello"
    with pytest.raises(fetcher.UrlBlocked):
        fetcher.fetch("http://169.254.169.254./")
    # Never send a host the proxy could decode into another one
    hits = len(web.hits)
    with pytest.raises(requests.exceptions.InvalidURL):
        fetcher.fetch("http://169.254.169.254%252e/")
    assert len(web.hits) == hits


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:{port}/", "http://localhost:{port}/", "http://2130706433:{port}/",
    "http://0x7f.1:{port}/", "http://[::ffff:127.0.0.1]:{port}/", "http://0.0.0.0:{port}/"])
def test_document_manager_refuses_private_urls(web, names, monkeypatch, tmp_path, url):
    docman = load_docman(monkeypatch, tmp_path)
    monkeypatch.setattr(fetcher, "address_allowed", names["allowed"])
    url = url.format(port=web.port)
    page = docman.web.post("/upload", data={"collection": "docs", "url": url})
    assert page.status_code == 400
    assert "URL_BLOCK_PRIVATE" in page.json()["detail"]
    assert embed(docman, "", url) == 400
    assert web.hits == []
    assert docman.stored == []


def test_document_manager_imports_private_urls_when_allowed(web, names, monkeypatch, tmp_path):
    docman = load_docman(monkeypatch, tmp_path)
    monkeypatch.setattr(fetcher, "BLOCK_PRIVATE", False)
    url = f"http://127.0.0.1:{web.port}/notes.txt"
    page = docman.web.post("/upload", data={"collection": "docs", "url": url})
    assert page.status_code == 200
    assert f'name="title" value="{url}"' in page.text  # plain text has no title
    assert embed(docman, "", url) == 200
    assert docman.stored == ["hello"]


def test_document_manager_handles_a_pdf_without_metadata_and_a_page_without_a_type(
        web, names, monkeypatch, tmp_path):
    docman = load_docman(monkeypatch, tmp_path)
    url = f"http://public.test:{web.port}"
    page = docman.web.post("/upload", data={"collection": "docs", "url": f"{url}/plain.pdf"})
    assert page.status_code == 200
    assert f"PDF Document {url}/plain.pdf" in page.text
    assert embed(docman, "", f"{url}/untyped") == 400


def test_document_manager_reports_a_url_it_cannot_fetch(names, monkeypatch, tmp_path):
    docman = load_docman(monkeypatch, tmp_path)
    page = docman.web.post("/upload", data={"collection": "docs", "url": "http://gone.test/"})
    assert (page.status_code, page.json()["detail"]) == (400, "Unable to fetch the URL.")
    assert embed(docman, "", "http://gone.test/") == 400  # not a success page
    assert docman.stored == []


@pytest.mark.parametrize("value, blocks", [
    (None, True), ("", True), ("true", True), ("typo", True), ("false", False), (" FALSE ", False), ("0", False)])
def test_blocking_is_on_unless_turned_off(monkeypatch, value, blocks):
    if value is None:
        monkeypatch.delenv("URL_BLOCK_PRIVATE", raising=False)
    else:
        monkeypatch.setenv("URL_BLOCK_PRIVATE", value)
    spec = importlib.util.spec_from_file_location("fetch_copy", fetcher.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.BLOCK_PRIVATE is blocks
