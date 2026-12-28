"""Document Manager security: which files /embed may read and delete, and what needs a login."""
import asyncio
import base64
import importlib
import os
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

CHATBOT = Path(__file__).resolve().parents[1]
UUID_NAME = "11111111-1111-4111-8111-111111111111.txt"


def load_docman(monkeypatch, tmp_path, folder="uploads", username=None, password=None):
    """Import docman with these settings and a stand-in for Weaviate."""
    (tmp_path / "docman").symlink_to(CHATBOT / "docman")  # the page templates
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(CHATBOT))
    monkeypatch.setenv("UPLOAD_FOLDER", folder)
    for name, value in (("USERNAME", username), ("PASSWORD", password)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    documents = importlib.import_module("app.rag.documents").Documents
    stored = []
    monkeypatch.setattr(documents, "connect", lambda self: True)
    monkeypatch.setattr(documents, "all_collections", lambda self: ["docs"])
    monkeypatch.setattr(documents, "add_document",
                        lambda self, *args, content=None, **kwargs: stored.append(content))

    # Import a fresh copy; setitem makes monkeypatch take it out again after the test
    monkeypatch.setitem(sys.modules, "docman", None)
    monkeypatch.delitem(sys.modules, "docman")
    module = importlib.import_module("docman")
    module.stored = stored
    module.web = TestClient(module.app)
    return module


@pytest.fixture(params=["uploads", "./uploads/", "absolute"])
def docman(request, monkeypatch, tmp_path):
    """docman for each way UPLOAD_FOLDER can be written."""
    folder = str(tmp_path / "uploads") if request.param == "absolute" else request.param
    module = load_docman(monkeypatch, tmp_path, folder)
    monkeypatch.setattr(type(module.documents), "add_url", lambda self, *args: module.stored.append(args[2]) or True)
    return module


def embed(docman, tmp_filename, filename="notes.txt"):
    return docman.web.post("/embed", data={
        "filename": filename, "tmp_filename": tmp_filename, "title": "Notes",
        "collection": "docs", "chunk_size": "1024"}).status_code


def upload(docman, name="notes.txt"):
    page = docman.web.post("/upload", data={"collection": "docs", "url": ""},
                           files={"file": (name, b"hello")})
    assert page.status_code == 200
    return re.search(r'name="tmp_filename" value="([^"]*)"', page.text)[1]


# The type decides whether the file is read, but the file was deleted for every one of them
@pytest.mark.parametrize("filename", ["notes.txt", "notes.unsupported", "http://example.com/"])
@pytest.mark.parametrize("path", [
    "{outside}/secret.txt",                    # another folder
    "{outside}/" + UUID_NAME,                  # another folder, name like an upload
    "{uploads}/../outside/" + UUID_NAME,       # climbs out of the upload folder
    "{uploads}/keep.txt",                      # in the upload folder, but not from /upload
    "{uploads}/" + UUID_NAME,                  # symlink to a file outside
])
def test_embed_refuses_any_other_file(docman, tmp_path, path, filename):
    outside = tmp_path / "outside"
    outside.mkdir()
    uploads = Path(docman.UPLOAD_FOLDER)
    files = [outside / "secret.txt", outside / UUID_NAME, uploads / "keep.txt"]
    for file in files:
        file.write_text("secret")
    (uploads / UUID_NAME).symlink_to(outside / "secret.txt")

    path = path.format(outside=outside, uploads=docman.UPLOAD_FOLDER.rstrip("/"))
    assert embed(docman, path, filename) == 400
    assert docman.stored == []
    assert all(file.exists() for file in files)
    assert (uploads / UUID_NAME).is_symlink()


@pytest.mark.parametrize("path", ["", "uploads", "missing\x00.txt"])
def test_embed_refuses_a_file_without_an_upload(docman, path):
    assert embed(docman, path) == 400
    assert docman.stored == []


@pytest.mark.parametrize("name", ["notes.txt", "My Notes.v2.TXT"])
def test_upload_then_embed_stores_and_cleans_up(docman, name):
    path = upload(docman, name)
    assert Path(path).read_bytes() == b"hello"
    assert embed(docman, path, name) == 200
    assert docman.stored == ["hello"]
    assert not os.path.exists(path)
    assert embed(docman, path, name) == 400  # already used


@pytest.mark.parametrize("name", ["notes", "notes.", "notes.zip"])
def test_unsupported_upload_is_still_cleaned_up(docman, name):
    path = upload(docman, name)
    assert embed(docman, path, name) == 200
    assert docman.stored == []
    assert not os.path.exists(path)


def test_url_import_needs_no_upload(docman):
    assert embed(docman, "", "https://example.com/") == 200
    assert docman.stored == ["https://example.com/"]


PASSWORD = "x" * 100


def basic(username, password):
    return "Basic " + base64.b64encode(f"{username}:{password}".encode()).decode()


def socket_connects(docman, authorization=None):
    env = {} if authorization is None else {"HTTP_AUTHORIZATION": authorization}
    results = {asyncio.run(docman.handle_connect("session", env, *auth)) is not False
               for auth in ((), ({"token": "x"},))}  # clients may add an auth payload
    assert len(results) == 1
    return results.pop()


BAD_LOGINS = [None, "", "Basic", "Basic !", "Basic /w==", basic("sam", "wrong"), basic("sam", PASSWORD[:-1] + "y"), basic("jo", PASSWORD),
              basic("sam", ""), basic("sam", PASSWORD).replace("Basic", "Bearer")]


def test_login_is_required_everywhere(monkeypatch, tmp_path):
    docman = load_docman(monkeypatch, tmp_path, username="sam", password=PASSWORD)
    open_paths = {"/version", "/socket.io.js", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
    checked = 0
    for route in docman.app.routes:
        for method in (getattr(route, "methods", None) or set()) - {"HEAD"}:
            if route.path not in open_paths:
                assert docman.web.request(method, route.path).status_code == 401, route.path
                checked += 1
    assert checked >= 10


@pytest.mark.parametrize("authorization", BAD_LOGINS)
def test_wrong_login_is_refused(monkeypatch, tmp_path, authorization):
    docman = load_docman(monkeypatch, tmp_path, username="sam", password=PASSWORD)
    headers = {} if authorization is None else {"Authorization": authorization}
    assert docman.web.get("/stats", headers=headers).status_code == 401
    assert not socket_connects(docman, authorization)
    assert docman.client == {}


def test_right_login_is_accepted(monkeypatch, tmp_path):
    docman = load_docman(monkeypatch, tmp_path, username="sam", password=PASSWORD)
    login = basic("sam", PASSWORD)
    assert docman.web.get("/stats", headers={"Authorization": login}).status_code == 200
    assert socket_connects(docman, login)


def test_no_login_unless_username_is_set(monkeypatch, tmp_path):
    docman = load_docman(monkeypatch, tmp_path)
    assert docman.web.get("/stats").status_code == 200
    assert socket_connects(docman)


@pytest.mark.parametrize("username, password, warns", [
    ("sam", None, True), ("sam", "mine", False), (None, None, False)])
def test_default_password_is_warned_about(monkeypatch, tmp_path, caplog, username, password, warns):
    load_docman(monkeypatch, tmp_path, username=username, password=password)
    assert ("Set PASSWORD" in caplog.text) is warns
