"""Chatbot /sessions must not hand out other users' socket IDs (the ID is all /upload asks for).
Categories: unit, security, performance, retry, integration, functional, frame.
Run: pytest chatbot/tests -q   (the app runs in-process on loopback; no LLM, network or database is used)."""
import asyncio, io, os, re, socket, subprocess, sys, threading, time
from pathlib import Path

import pytest
import requests
import socketio
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
from app.api import routes         # noqa: E402

LABEL = re.compile(r"^\* \d+: ([0-9a-f]{8})( \(you\))?$")


def png(size=(4, 4)):
    buf = io.BytesIO(); Image.new("RGB", size, "red").save(buf, "PNG")
    return buf.getvalue()


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture(autouse=True)
def clean_state():
    routes.limiter.reset()                      # /upload is limited to 15/minute per address
    yield
    for sid in [s for s in routes.client if s.startswith("fake-")]:
        del routes.client[sid]
    routes.last_activity.clear()


@pytest.fixture(scope="module")
def server():
    """The real app (FastAPI + socket.io) served by uvicorn on a free loopback port."""
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    srv = uvicorn.Server(uvicorn.Config(routes.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True); thread.start()
    assert wait_for(lambda: srv.started, 10)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True      # daemon thread; not joined, the clients' abandoned long-polls delay shutdown


class Chat:
    """A browser tab as the server sees it: a socket.io client that records 'update' events."""
    def __init__(self, url):
        self.url, self.got = url, []
        self.sio = socketio.Client()
        self.sio.on("update", self.got.append)
        self.sio.connect(url, transports=["polling"])
        self.sid = self.sio.get_sid()
        assert wait_for(lambda: self.sid in routes.client)

    def say(self, prompt):
        """Send a chat line and return the text of the next 'user' update."""
        n = len(self.got)
        self.sio.emit("message", {"prompt": prompt, "show": False})
        assert wait_for(lambda: len(self.got) > n), f"no reply to {prompt}"
        return self.got[n]["update"]

    def upload(self, session_id, data=None, name="x.png"):
        return requests.post(self.url + "/upload", files={"file": (name, data or png(), "image/png")},
                             data={"session_id": session_id}, timeout=5)

    def close(self):
        # disconnect() joins a long-poll that can take the full ping interval; do not wait for it
        threading.Thread(target=self.sio.disconnect, daemon=True).start()
        assert wait_for(lambda: self.sid not in routes.client)


@pytest.fixture
def two(server):
    victim, attacker = Chat(server), Chat(server)
    yield victim, attacker
    victim.close(); attacker.close()


def run_show_sessions(monkeypatch, sids, caller):
    """Call the real show_sessions() against a seeded session table; return the text it sends."""
    sent = []
    async def emit(event, data, room=None):
        sent.append((event, data, room))
    monkeypatch.setattr(routes.sio, "emit", emit)
    monkeypatch.setattr(routes, "client", {s: {"prompt": "x"} for s in sids})
    asyncio.run(routes.show_sessions(caller))
    assert len(sent) == 1 and sent[0][2] == caller          # answered once, to the caller only
    assert routes.client[caller]["prompt"] == ""
    return sent[0][1]["update"]


# ── unit ────────────────────────────────────────────────────────────────────
def test_label_is_short_hex_stable_and_distinct():
    a, b = routes.session_label("HVxc52zXp0f8l-rNAAAB"), routes.session_label("HVxc52zXp0f8l-rNAAAD")
    assert re.fullmatch(r"[0-9a-f]{8}", a) and a == routes.session_label("HVxc52zXp0f8l-rNAAAB")
    assert a != b                                           # one character apart, different label


def test_label_edge_cases_do_not_raise():
    for sid in ["", " ", "é" * 500, "a\nb", "<script>"]:
        assert re.fullmatch(r"[0-9a-f]{8}", routes.session_label(sid))


def test_show_sessions_counts_and_marks_only_the_caller(monkeypatch):
    out = run_show_sessions(monkeypatch, ["sidA", "sidB", "sidC"], "sidB").splitlines()
    assert out[0] == "[Sessions: 3]"
    rows = [LABEL.match(line) for line in out[1:]]
    assert all(rows) and len(rows) == 3
    assert [bool(r.group(2)) for r in rows] == [False, True, False]
    assert rows[1].group(1) == routes.session_label("sidB")


def test_show_sessions_with_one_session(monkeypatch):
    assert run_show_sessions(monkeypatch, ["only"], "only") == f"[Sessions: 1]\n* 1: {routes.session_label('only')} (you)\n"


# ── security ────────────────────────────────────────────────────────────────
def test_sessions_command_does_not_disclose_other_session_ids(two):
    victim, attacker = two
    out = attacker.say("/sessions")
    assert victim.sid not in out and attacker.sid not in out
    assert victim.sio.eio.sid not in out                    # nor the transport-level ID
    assert not any(victim.sid[i:i + 6] in out for i in range(len(victim.sid) - 5))    # not even a fragment


def test_nothing_shown_by_sessions_works_as_an_upload_target(two):
    victim, attacker = two
    out = attacker.say("/sessions")
    for token in set(re.findall(r"[\w-]+", out)):
        assert attacker.upload(token).json()["result"] == "Bad Session ID"
    assert routes.client[victim.sid]["image_data"] == ""
    assert victim.got == []                                 # the other user saw nothing at all


def test_stats_page_does_not_disclose_session_ids(two, monkeypatch):
    victim, attacker = two
    monkeypatch.setattr(routes, "get_image_generator", lambda: None)   # /stats would otherwise probe for SwarmUI
    for path in ("/stats", "/stats?format=json", "/version", "/models/detail"):
        body = requests.get(attacker.url + path, timeout=5).text
        assert victim.sid not in body and attacker.sid not in body


def test_socket_events_cannot_name_someone_elses_session(two):
    victim, attacker = two
    attacker.sio.emit("image_upload", {"fileName": "x.png", "session_id": victim.sid, "sid": victim.sid,
                                       "data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg"})
    assert wait_for(lambda: routes.client[attacker.sid]["image_data"] != "")
    assert routes.client[victim.sid]["image_data"] == "" and victim.got == []
    attacker.sio.emit("message", {"prompt": "/version", "show": False, "session_id": victim.sid})
    assert wait_for(lambda: any(attacker.sid in u["update"] for u in attacker.got))
    assert victim.got == []


def test_label_cannot_be_turned_back_into_the_id():
    sid = "HVxc52zXp0f8l-rNAAAB"
    label = routes.session_label(sid)
    assert len(label) * 4 == 32                             # 32 bits shown of an ID with 96 random bits
    assert label not in sid and sid[:8] != label and sid[:8].lower() not in label


# ── performance ─────────────────────────────────────────────────────────────
def test_ten_thousand_labels_under_a_second():
    t0 = time.perf_counter()
    labels = {routes.session_label(f"sid-{i}") for i in range(10_000)}
    assert time.perf_counter() - t0 < 1.0
    assert len(labels) > 9_990                              # 8 hex chars: collisions are rare, not impossible


def test_sessions_listing_at_maxclients_is_fast(monkeypatch):
    sids = [f"sid-{i}" for i in range(1000)]
    t0 = time.perf_counter()
    out = run_show_sessions(monkeypatch, sids, "sid-999")
    assert time.perf_counter() - t0 < 0.5
    assert out.count("\n") == 1001 and out.count("(you)") == 1


# ── retry / resilience ──────────────────────────────────────────────────────
def test_repeated_uploads_to_unknown_ids_fail_safe_and_leave_nothing_behind():
    web = TestClient(routes.app)
    before = dict(routes.client)
    for i in range(10):
        r = web.post("/upload", files={"file": ("x.png", png(), "image/png")}, data={"session_id": f"guess-{i}"})
        assert r.status_code == 200 and r.json()["result"] == "Bad Session ID" and "image_data" not in r.json()
    assert routes.client == before                          # an upload never creates a session
    assert routes.last_activity == {}                       # ...nor any other per-session record


def test_unknown_id_with_an_unreadable_file_returns_an_error_not_an_exception():
    web = TestClient(routes.app)
    for sid in ("nope", " ", "../x", "a" * 5000):
        r = web.post("/upload", files={"file": ("x.png", b"not an image", "image/png")}, data={"session_id": sid})
        assert r.status_code == 200 and "error" in r.json()
    assert routes.last_activity == {}


def test_upload_after_the_session_is_gone_is_refused(server):
    chat = Chat(server); sid = chat.sid
    assert chat.upload(sid).json()["result"] == "Success"
    chat.close()
    assert chat.upload(sid).json()["result"] == "Bad Session ID"        # a retry does not bring it back
    assert sid not in routes.client


# ── integration ─────────────────────────────────────────────────────────────
def test_upload_route_still_attaches_to_a_known_session():
    web = TestClient(routes.app)
    routes.client["fake-known"] = {"image_data": ""}
    r = web.post("/upload", files={"file": ("x.png", png(), "image/png")}, data={"session_id": " fake-known "})
    assert r.json()["result"] == "Success" and set(r.json()) == {"result", "filename", "size", "image_data"}
    assert routes.client["fake-known"]["image_data"] == r.json()["image_data"]
    assert "fake-known" in routes.last_activity


def test_upload_route_requires_a_session_id_and_keeps_its_size_limit():
    web = TestClient(routes.app)
    assert web.post("/upload", files={"file": ("x.png", png(), "image/png")}).status_code == 422
    big = b"0" * (routes.MAX_FILE_SIZE + 1)
    assert web.post("/upload", files={"file": ("x.png", big, "image/png")}, data={"session_id": "x"}).status_code == 413


def test_sessions_is_still_a_listed_command(two):
    _, attacker = two
    assert "/sessions" in attacker.say("/")


# ── functional ──────────────────────────────────────────────────────────────
def test_golden_path_two_users_list_sessions_and_upload_to_their_own(two):
    victim, attacker = two
    mine, theirs = victim.say("/sessions").splitlines(), attacker.say("/sessions").splitlines()
    assert mine[0] == theirs[0] == f"[Sessions: {len(routes.client)}]"
    assert [LABEL.match(x).group(1) for x in mine[1:]] == [LABEL.match(x).group(1) for x in theirs[1:]]
    assert [x for x in mine if x.endswith("(you)")] != [x for x in theirs if x.endswith("(you)")]
    assert sum(x.endswith("(you)") for x in mine) == 1 and routes.session_label(victim.sid) in "".join(
        x for x in mine if x.endswith("(you)"))
    # the browser's own upload (it posts its socket.id) works exactly as before
    r = victim.upload(victim.sid).json()
    assert r["result"] == "Success" and routes.client[victim.sid]["image_data"] == r["image_data"]
    assert wait_for(lambda: any(u["update"].startswith("Uploaded image: x.png") for u in victim.got))
    assert routes.client[attacker.sid]["image_data"] == ""


def test_error_path_upload_with_a_label_instead_of_an_id(two):
    victim, attacker = two
    r = attacker.upload(routes.session_label(victim.sid)).json()
    assert r == {"result": "Bad Session ID", "filename": "x.png", "size": r["size"]}
    assert routes.client[victim.sid]["image_data"] == ""


# ── unchanged behaviour ─────────────────────────────────────────────────────
def test_version_still_shows_the_caller_their_own_id_and_only_theirs(two):
    victim, attacker = two
    out = attacker.say("/version")
    assert out == f"[TinyLLM Version: {routes.VERSION} - Session: {attacker.sid}]" and victim.sid not in out


# ── frame ───────────────────────────────────────────────────────────────────
def test_import_smoke_starts_no_server():
    code = ("import sys\n"
            "from app.api import routes\n"
            "assert callable(routes.session_label) and len(routes.client) == 0\n"
            "assert 'uvicorn' not in sys.modules          # nothing is serving\n"
            "print('ok')")
    env = dict(os.environ, PYTHONPATH=str(CHATBOT))
    r = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-800:]
