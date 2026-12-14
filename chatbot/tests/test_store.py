"""Per-user conversation storage — categories: unit, security, performance, retry, integration, functional, frame.
Run: pytest chatbot/tests -q   (SQLite files live in pytest's tmp_path; no network, no LLM)."""
import asyncio, copy, json, logging, os, sqlite3, stat, subprocess, sys, threading, time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
from app.core import identity, store   # noqa: E402

BASE = [{"role": "system", "content": "You are a bot."}]
INJECTIONS = ["' OR '1'='1", "alice' --", "%", "_", "*", "alice%", "x'; DROP TABLE conversations; --",
              '" OR ""="', "../../etc/passwd", "alice\x00", "1 UNION SELECT id, owner, title, 1, 2 FROM conversations"]


@pytest.fixture
def db(tmp_path, monkeypatch):
    """Feature on: a fresh database file and an identity header vouched for by loopback."""
    monkeypatch.setattr(store, "STORE_DB", str(tmp_path / "store.db"))
    monkeypatch.setattr(store, "STORE_RETENTION_DAYS", 0.0)
    monkeypatch.setattr(identity, "IDENTITY_HEADER", "X-Forwarded-User")
    monkeypatch.setattr(identity, "TRUSTED_PROXIES", "127.0.0.1,::1")
    return tmp_path / "store.db"


@pytest.fixture
def api(db):
    app = FastAPI(); app.include_router(store.router)
    with TestClient(app, client=("127.0.0.1", 50000)) as c:               # the "proxy" is on loopback
        yield c


def turns(n, tag="m"):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{tag}-{i}"} for i in range(n)]


def environ(user=None, peer="127.0.0.1", **extra):
    headers = [(b"x-forwarded-user", user.encode())] if user is not None else []
    env = {"asgi.scope": {"client": (peer, 40000), "headers": headers}, "HTTP_HOST": "chat.test"}
    if user is not None:
        env["HTTP_X_FORWARDED_USER"] = user
    return dict(env, **extra)


def as_user(user):
    return {"X-Forwarded-User": user}


def connect(user=None, **extra):
    """A socket session as routes.handle_connect builds it, after the restore hook ran."""
    session = {"context": copy.deepcopy(BASE), "visible": True}
    asyncio.run(store.restore(session, environ(user, **extra)))
    return session


def exchange(session, prompt, answer="ok"):
    """One completed exchange followed by the save hook; returns the hook's notice."""
    session["context"] += [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    return asyncio.run(store.save(session))


def contents(owner):
    return [[m["content"] for m in c["messages"]] for c in store.export_all(owner)["conversations"]]


def raw(db, sql, *args):
    with sqlite3.connect(db) as con:
        return con.execute(sql, args).fetchall()


# ── unit ────────────────────────────────────────────────────────────────────
def test_schema_created_on_first_use_with_version_wal_and_private_file(db):
    assert not db.exists()
    assert store.list_conversations("alice") == []
    assert raw(db, "SELECT value FROM meta WHERE key = 'schema_version'") == [(str(store.SCHEMA_VERSION),)]
    assert raw(db, "PRAGMA journal_mode") == [("wal",)]
    assert {r[0] for r in raw(db, "SELECT name FROM sqlite_master WHERE type = 'table'")} == {"meta", "conversations", "messages"}
    assert stat.S_IMODE(db.stat().st_mode) == 0o600
    with store._txn() as con:
        assert con.execute("PRAGMA foreign_keys").fetchone() == (1,)


def test_save_appends_to_the_same_conversation(db):
    cid, skipped = store.save_messages("alice", None, turns(2))
    again, _ = store.save_messages("alice", cid, turns(6))
    assert again == cid and skipped == 0
    got = store.get_conversation("alice", cid)
    assert [(m["seq"], m["role"], m["content"]) for m in got["messages"]] == [
        (i, "user" if i % 2 == 0 else "assistant", f"m-{i}") for i in range(6)]
    assert store.save_messages("alice", cid, turns(6)) == (cid, 0) and len(contents("alice")[0]) == 6    # idempotent


def test_changed_history_starts_a_new_conversation_and_keeps_the_old_one(db):
    cid, _ = store.save_messages("alice", None, turns(6))
    for snapshot in (turns(2, "reset"), turns(4), turns(6)[2:] + turns(2, "more")):   # /reset, shorter, trimmed
        new, _ = store.save_messages("alice", cid, snapshot)
        assert new != cid
    assert [m["content"] for m in store.get_conversation("alice", cid)["messages"]] == [f"m-{i}" for i in range(6)]
    assert len(store.list_conversations("alice")) == 4


def test_empty_and_odd_input(db):
    assert store.save_messages("alice", None, []) == (None, 0) and store.list_conversations("alice") == []
    assert store.latest("alice") is None and store.get_conversation("alice", "") is None
    assert store.export_all("alice") == {"owner": "alice", "conversations": []}
    assert store.delete_conversations("alice") == 0 and store.delete_conversations("alice", "nope") == 0
    odd = [{"role": "user", "content": None}, {"content": 7}, {"role": "user", "content": "a\x00b \ud800 ✓"}, {}]
    cid, _ = store.save_messages("alice", None, odd)
    assert [(m["role"], m["content"]) for m in store.get_conversation("alice", cid)["messages"]] == [
        ("user", ""), ("", "7"), ("user", "a\x00b ? ✓"), ("", "")]
    assert store.save_messages("alice", cid, odd) == (cid, 0)                  # what was cleaned still compares equal


def test_images_are_dropped_and_only_text_is_stored(db):
    blob = "QUJD" * 100_000
    image_turn = {"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                              {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{blob}"}}]}
    cid, _ = store.save_messages("alice", None, [image_turn, {"role": "assistant", "content": "a cat"}])
    assert store.get_conversation("alice", cid)["messages"][0]["content"] == "what is this? "
    assert blob[:64].encode() not in db.read_bytes() and db.stat().st_size < 100_000
    # llm.py later flattens the same turn to text when it prunes images: still the same conversation
    flat = {"role": "user", "content": " ".join(x.get("text", "") for x in image_turn["content"])}
    assert store.save_messages("alice", cid, [flat, {"role": "assistant", "content": "a cat"}] + turns(2))[0] == cid


def test_title_is_the_first_typed_prompt(db):
    session = connect("alice")
    session["visible"] = False; exchange(session, "Hi")                       # the hidden greeting is not a title
    assert store.list_conversations("alice")[0]["title"] == ""
    session["visible"] = True; exchange(session, "  plan a   trip\nto " + "Z" * 200)
    title = store.list_conversations("alice")[0]["title"]
    assert title.startswith("plan a trip to ZZZ") and len(title) == store.TITLE_LENGTH
    exchange(session, "something else")
    assert store.list_conversations("alice")[0]["title"] == title


def test_newest_conversation_is_listed_and_restored_first(db):
    old, _ = store.save_messages("alice", None, turns(2, "old"), now=1000.0)
    new, _ = store.save_messages("alice", None, turns(2, "new"), now=2000.0)
    assert [c["id"] for c in store.list_conversations("alice")] == [new, old] and store.latest("alice")["id"] == new
    store.save_messages("alice", old, turns(4, "old"), now=3000.0)
    assert store.latest("alice")["id"] == old and store.list_conversations("alice")[0]["updated"] == 3000.0


def test_retention_hides_then_purges_old_conversations(db, monkeypatch):
    now = time.time()
    old, _ = store.save_messages("alice", None, turns(4, "old"), now=now - 40 * 86400)
    keep, _ = store.save_messages("alice", None, turns(2, "keep"), now=now - 5 * 86400)
    assert len(store.list_conversations("alice")) == 2                        # default 0 = keep forever
    monkeypatch.setattr(store, "STORE_RETENTION_DAYS", 30.0)
    assert [c["id"] for c in store.list_conversations("alice")] == [keep]     # hidden straight away ...
    assert store.get_conversation("alice", old) is None and contents("alice") == [["keep-0", "keep-1"]]
    assert raw(db, "SELECT COUNT(*) FROM messages") == [(6,)]                 # ... still on disk until a write
    store.save_messages("bob", None, turns(2))
    assert raw(db, "SELECT id FROM conversations WHERE owner = 'alice'") == [(keep,)]
    assert raw(db, "SELECT COUNT(*) FROM messages WHERE conversation_id = ?", old) == [(0,)]
    assert store.save_messages("alice", old, turns(6, "old"), now=now)[0] != old    # an expired id is not revived


# ── security ────────────────────────────────────────────────────────────────
def test_store_layer_isolates_owners(db):
    a, _ = store.save_messages("alice", None, turns(4, "alice-secret"))
    b, _ = store.save_messages("bob", None, turns(2, "bob"))
    assert [c["id"] for c in store.list_conversations("bob")] == [b]
    assert store.get_conversation("bob", a) is None and store.latest("bob")["id"] == b
    with store._txn() as con:
        assert store._messages(con, "bob", a) == [] and len(store._messages(con, "alice", a)) == 4
    assert "alice-secret" not in json.dumps(store.export_all("bob"))
    assert store.delete_conversations("bob", a) == 0 and store.delete_conversations("bob") == 1
    assert len(store.get_conversation("alice", a)["messages"]) == 4
    # a session that somehow held alice's id cannot append to it or read it: bob gets a conversation of his own
    forked, _ = store.save_messages("bob", a, turns(4, "alice-secret") + turns(2, "bob"))
    assert forked != a and len(store.get_conversation("alice", a)["messages"]) == 4
    assert contents("bob") == [["bob-0", "bob-1"]]


def test_http_other_users_conversation_is_404_not_403_and_not_data(api):
    cid, _ = store.save_messages("alice", None, turns(4, "alice-secret"))
    missing = api.get("/conversations/" + "0" * 32, headers=as_user("bob"))
    for method in (api.get, api.delete):
        r = method(f"/conversations/{cid}", headers=as_user("bob"))
        assert r.status_code == 404 and r.json() == missing.json() == {"detail": "Not Found"}
    assert api.get("/conversations", headers=as_user("bob")).json() == []
    assert api.get("/conversations/export", headers=as_user("bob")).json()["conversations"] == []
    assert api.delete("/conversations", headers=as_user("bob")).json() == {"deleted": 0}
    assert api.get(f"/conversations/{cid}", headers=as_user("alice")).json()["messages"][0]["content"] == "alice-secret-0"


@pytest.mark.parametrize("evil", INJECTIONS)
def test_injection_shaped_ids_and_owners_reach_nothing(api, evil):
    cid, _ = store.save_messages("alice", None, turns(2, "alice-secret"))
    assert store.get_conversation("alice", evil) is None and store.delete_conversations("alice", evil) == 0
    assert store.list_conversations(evil) == [] and store.latest(evil) is None
    assert store.get_conversation(evil, cid) is None and store.export_all(evil)["conversations"] == []
    assert store.delete_conversations(evil) == 0 and store.delete_conversations(evil, cid) == 0
    mine, _ = store.save_messages(evil, cid, turns(2, "evil"))                # an evil owner is just a name
    assert mine != cid and store.list_conversations(evil)[0]["id"] == mine
    if evil.isprintable():                                                    # (identity rejects control characters)
        assert "alice-secret" not in api.get("/conversations/export", headers=as_user(evil)).text
        assert api.get("/conversations/" + evil.replace("/", "%2F").replace("%", "%25"), headers=as_user("bob")).status_code == 404
        assert api.request("DELETE", "/conversations/" + evil.replace("/", "%2F").replace("%", "%25"), headers=as_user("bob")).status_code == 404
    assert contents("alice") == [["alice-secret-0", "alice-secret-1"]]
    assert store.delete_conversations(evil) == 1 and len(store.list_conversations("alice")) == 1


def test_similar_owner_names_do_not_collide(db):
    for owner in ("alice", "Alice", "alice ", "alic", "alice2", "anonymous"):
        store.save_messages(owner, None, turns(2, owner))
    for owner in ("alice", "Alice", "alice ", "alic", "alice2", "anonymous"):
        assert contents(owner) == [[f"{owner}-0", f"{owner}-1"]]


def test_anonymous_http_callers_get_nothing(api, monkeypatch):
    cid, _ = store.save_messages("alice", None, turns(2, "alice-secret"))
    store.save_messages(identity.ANONYMOUS, None, turns(2, "named-anonymous"))    # a real proxied user with that name
    paths = [("GET", "/conversations"), ("GET", "/conversations/export"), ("GET", f"/conversations/{cid}"),
             ("GET", "/conversations/unknown"), ("DELETE", f"/conversations/{cid}"), ("DELETE", "/conversations")]
    def refused(headers=None, **kw):
        replies = [api.request(m, p, headers=headers, **kw) for m, p in paths]
        return all(r.status_code == 403 and "secret" not in r.text and "named" not in r.text for r in replies)
    assert refused()                                                          # no header
    assert refused(as_user(""))                                               # empty header
    assert refused(as_user("bad\x7fname"))                                    # unusable name
    monkeypatch.setattr(identity, "TRUSTED_PROXIES", "10.9.9.9")
    assert refused(as_user("alice"))                                          # header from an untrusted address
    monkeypatch.setattr(identity, "TRUSTED_PROXIES", "127.0.0.1"); monkeypatch.setattr(identity, "IDENTITY_HEADER", "")
    assert refused(as_user("alice"))                                          # identity switched off
    assert len(raw(store.STORE_DB, "SELECT id FROM conversations")) == 2      # and nothing was deleted


def test_anonymous_sockets_are_never_persisted_or_restored(db, monkeypatch):
    store.save_messages("alice", None, turns(2, "alice-secret"))
    store.save_messages(identity.ANONYMOUS, None, turns(2, "named-anonymous"))
    before = raw(db, "SELECT COUNT(*) FROM messages")
    for session in (connect(), connect(""), connect("alice", peer="203.0.113.9"), connect("alice", peer=None)):
        assert session == {"context": BASE, "visible": True}                  # nothing restored, nothing marked
        assert exchange(session, "anonymous words") is None
    monkeypatch.setattr(identity, "IDENTITY_HEADER", "")                      # STORE_DB set but identity off
    session = connect("alice"); exchange(session, "more anonymous words")
    assert "store_owner" not in session and raw(db, "SELECT COUNT(*) FROM messages") == before
    assert b"anonymous words" not in db.read_bytes()


def test_cross_site_socket_gets_no_history(db):
    store.save_messages("alice", None, turns(2, "alice-secret"))
    hostile = [dict(HTTP_ORIGIN="https://evil.test"), dict(HTTP_ORIGIN="null"), dict(HTTP_ORIGIN="https://chat.test.evil.test"),
               dict(HTTP_SEC_FETCH_SITE="cross-site"), dict(HTTP_SEC_FETCH_SITE="same-site", HTTP_ORIGIN="https://chat.test"),
               dict(HTTP_ORIGIN="https://chat.test", HTTP_HOST="")]
    for extra in hostile:
        session = connect("alice", **extra)
        assert session["context"] == BASE and "store_owner" not in session, extra
    for extra in ({}, dict(HTTP_ORIGIN="https://chat.test"), dict(HTTP_ORIGIN="http://CHAT.test", HTTP_SEC_FETCH_SITE="same-origin")):
        assert len(connect("alice", **extra)["context"]) == 3, extra


def test_jsonp_socket_handshake_gets_no_history(db):
    """A <script> tag sends no Origin (and old browsers no Sec-Fetch-Site), and engineio answers it with script."""
    store.save_messages("alice", None, turns(2, "secret"))
    for query in ("EIO=4&transport=polling&j=0", "j=7", "EIO=4&j=1&transport=polling"):
        session = connect("alice", QUERY_STRING=query)
        assert session["context"] == BASE and "store_owner" not in session, query
    assert len(connect("alice", QUERY_STRING="EIO=4&transport=polling&t=jj")["context"]) == 3


def test_erased_history_is_not_written_back_by_an_open_session(db):
    session = connect("alice")
    exchange(session, "my secret plan"); exchange(session, "more secrets")
    assert store.delete_conversations("alice") == 1
    exchange(session, "after erasure")
    assert contents("alice") == [["after erasure", "ok"]]
    exchange(session, "and on")
    assert contents("alice") == [["after erasure", "ok", "and on", "ok"]]
    session["context"] = copy.deepcopy(BASE)                                  # /reset replaces the context list
    exchange(session, "fresh start")
    assert contents("alice")[-1] == ["fresh start", "ok"] and b"secret" not in db.read_bytes()


def test_erased_history_is_not_written_back_after_the_context_is_trimmed(db):
    """llm.py answers "maximum context length" by replacing the context with a shorter copy of itself."""
    session = connect("alice")
    exchange(session, "my secret plan"); exchange(session, "more secrets"); exchange(session, "third")
    assert store.delete_conversations("alice") == 1
    exchange(session, "after erasure")
    session["context"] = session["context"][:1] + session["context"][3:]      # the trim keeps "more secrets" in memory
    exchange(session, "after trim")
    assert contents("alice") == [["after erasure", "ok"], ["after trim", "ok"]] and b"secret" not in db.read_bytes()
    exchange(session, "and on")
    assert contents("alice")[-1] == ["after trim", "ok", "and on", "ok"]
    session["context"] = session["context"][:1] + session["context"][3:]      # trimmed again: still nothing comes back
    exchange(session, "later")
    assert contents("alice")[-1] == ["later", "ok"] and b"secret" not in db.read_bytes()


def test_failures_do_not_log_message_content(db, caplog):
    db.write_bytes(b"this is not a sqlite file" * 100)
    session = {"context": BASE + turns(2, "private-words"), "visible": True, "store_owner": "alice", "store_start": 1}
    with caplog.at_level(logging.DEBUG):
        asyncio.run(store.save(session)); asyncio.run(store.restore({"context": list(BASE)}, environ("alice")))
    ours = [r.getMessage() for r in caplog.records if r.name == "app.core.store"]
    assert len(ours) == 2 and "private-words" not in str(ours) and "alice" not in str(ours)


# ── performance ─────────────────────────────────────────────────────────────
def test_10k_messages_within_bounds(db):
    """Bounds: store 10,000 messages < 3 s, append one exchange to them < 1 s, read them back < 1 s,
    restore-on-connect < 1 s, delete < 1 s (measured: tens of milliseconds each on a laptop)."""
    big = turns(10_000)
    t0 = time.perf_counter(); cid, _ = store.save_messages("alice", None, big); t_save = time.perf_counter() - t0
    t0 = time.perf_counter(); again, _ = store.save_messages("alice", cid, big + turns(2, "x")); t_append = time.perf_counter() - t0
    t0 = time.perf_counter(); got = store.get_conversation("alice", cid); t_read = time.perf_counter() - t0
    t0 = time.perf_counter(); session = connect("alice"); t_restore = time.perf_counter() - t0
    assert again == cid and len(got["messages"]) == 10_002 and len(session["context"]) == 10_003
    t0 = time.perf_counter(); assert store.delete_conversations("alice", cid) == 1; t_delete = time.perf_counter() - t0
    assert t_save < 3 and t_append < 1 and t_read < 1 and t_restore < 1 and t_delete < 1, (t_save, t_append, t_read, t_restore, t_delete)


def test_hot_path_500_exchange_saves_under_5s(db):
    session = connect("alice"); t0 = time.perf_counter()
    for i in range(500):
        exchange(session, f"q{i}")
    assert time.perf_counter() - t0 < 5 and len(contents("alice")[0]) == 1000


def test_slow_database_does_not_block_the_event_loop(db, monkeypatch):
    monkeypatch.setattr(store, "BUSY_SECONDS", 0.6)
    store.list_conversations("alice")
    session = {"context": BASE + turns(2), "visible": True, "store_owner": "alice", "store_start": 1}
    async def go():
        task, ticks = asyncio.ensure_future(store.save(session)), 0
        while not task.done():
            await asyncio.sleep(0.01); ticks += 1
        return ticks
    with sqlite3.connect(db) as blocker:
        blocker.execute("BEGIN EXCLUSIVE")                                    # another writer holds the file
        t0 = time.perf_counter(); ticks = asyncio.run(go()); waited = time.perf_counter() - t0
        blocker.execute("ROLLBACK")
    assert waited >= 0.5 and ticks >= 20, f"save blocked the loop: {ticks} ticks in {waited:.2f}s"


# ── retry / resilience ──────────────────────────────────────────────────────
def test_brief_lock_is_waited_out(db):
    store.list_conversations("alice")
    blocker = sqlite3.connect(db, check_same_thread=False); blocker.execute("BEGIN IMMEDIATE")
    threading.Timer(0.3, lambda: (blocker.execute("ROLLBACK"), blocker.close())).start()
    t0 = time.perf_counter(); cid, _ = store.save_messages("alice", None, turns(2))       # sqlite retries inside BUSY_SECONDS
    assert time.perf_counter() - t0 >= 0.2 and len(store.get_conversation("alice", cid)["messages"]) == 2


def test_locked_database_fails_open_then_catches_up(db, monkeypatch, caplog):
    monkeypatch.setattr(store, "BUSY_SECONDS", 0.1)
    session = connect("alice"); exchange(session, "one")
    with sqlite3.connect(db) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        assert exchange(session, "two") is None and "save failed" in caplog.text   # logged, not raised
        blocker.execute("ROLLBACK")
    assert contents("alice") == [["one", "ok"]]
    exchange(session, "three")                                                # the next save carries the missed exchange
    assert contents("alice") == [["one", "ok", "two", "ok", "three", "ok"]]


@pytest.mark.parametrize("breakage", ["corrupt", "directory", "missing-dir", "read-only", "newer-schema"])
def test_broken_database_never_breaks_a_chat(db, api, monkeypatch, caplog, breakage):
    if breakage == "corrupt":
        db.write_bytes(os.urandom(4096))
    elif breakage == "directory":
        db.mkdir()
    elif breakage == "missing-dir":
        monkeypatch.setattr(store, "STORE_DB", str(db.parent / "no" / "such" / "dir" / "store.db"))
    elif breakage == "read-only":
        store.save_messages("alice", None, turns(2, "old")); os.chmod(db, 0o400)
        for suffix in ("-wal", "-shm"):
            Path(str(db) + suffix).unlink(missing_ok=True)
        os.chmod(db.parent, 0o500)
    else:
        store.list_conversations("alice"); raw(db, "UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    try:
        session = connect("alice")                                            # restore: no exception
        assert session["store_owner"] == "alice" and len(session["context"]) <= 3
        assert exchange(session, "hello", "world") is None                    # save: no exception
        assert session["context"][-2:] == [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]
        assert "store:" in caplog.text
        for method, path in (("GET", "/conversations"), ("GET", "/conversations/export"), ("DELETE", "/conversations")):
            r = api.request(method, path, headers=as_user("alice"))
            if not (breakage == "read-only" and method == "GET"):             # a read-only file can still be read
                assert r.status_code == 503 and r.json() == {"detail": "Conversation storage is unavailable"}
    finally:
        os.chmod(db.parent, 0o700)


def test_concurrent_writers_do_not_corrupt_or_deadlock(db):
    errors, ids = [], {}
    def writer(n):
        try:
            owner, cid = f"user{n % 4}", None
            for i in range(1, 26):
                cid, _ = store.save_messages(owner, cid, turns(2 * i, f"t{n}"))
                store.list_conversations(owner)
            ids[n] = (owner, cid)
        except Exception as err:        # pragma: no cover - reported below
            errors.append(repr(err))
    threads = [threading.Thread(target=writer, args=(n,), daemon=True) for n in range(8)]   # first use races too
    t0 = time.perf_counter(); [t.start() for t in threads]; [t.join(20) for t in threads]
    assert not any(t.is_alive() for t in threads), "deadlock"
    assert not errors and time.perf_counter() - t0 < 20, errors
    assert raw(db, "PRAGMA integrity_check") == [("ok",)] and raw(db, "PRAGMA foreign_key_check") == []
    for n, (owner, cid) in ids.items():
        assert [m["content"] for m in store.get_conversation(owner, cid)["messages"]] == [f"t{n}-{i}" for i in range(50)]
    assert raw(db, "SELECT COUNT(*) FROM conversations") == [(8,)] and raw(db, "SELECT COUNT(*) FROM messages") == [(400,)]


def test_two_tabs_on_one_conversation_fork_instead_of_interleaving(db):
    cid, _ = store.save_messages("alice", None, turns(2))
    results = []
    def tab(tag):
        results.append(store.save_messages("alice", cid, turns(2) + turns(2, tag))[0])
    threads = [threading.Thread(target=tab, args=(t,)) for t in ("left", "right")]
    [t.start() for t in threads]; [t.join(10) for t in threads]
    assert sorted(contents("alice"), key=str) == sorted([["m-0", "m-1", "left-0", "left-1"], ["m-0", "m-1", "right-0", "right-1"]], key=str)
    assert results.count(cid) == 1 and raw(db, "PRAGMA integrity_check") == [("ok",)]


# ── integration (HTTP router in a real FastAPI app; real routes module when importable) ──
def test_http_endpoints_list_fetch_export_delete(api):
    a, _ = store.save_messages("alice", None, turns(4, "a"), title="first", now=1000.0)
    b, _ = store.save_messages("alice", None, turns(2, "b"), title="second", now=2000.0)
    me = as_user("alice")
    assert api.get("/conversations", headers=me).json() == [
        {"id": b, "title": "second", "created": 2000.0, "updated": 2000.0}, {"id": a, "title": "first", "created": 1000.0, "updated": 1000.0}]
    one = api.get(f"/conversations/{a}", headers=me).json()
    assert one["title"] == "first" and [m["content"] for m in one["messages"]] == ["a-0", "a-1", "a-2", "a-3"]
    assert one["messages"][1] == {"seq": 1, "role": "assistant", "content": "a-1", "created": 1000.0}
    export = api.get("/conversations/export", headers=me)                     # not swallowed by /{cid}
    assert "attachment" in export.headers["content-disposition"] and export.json()["owner"] == "alice"
    assert [c["id"] for c in export.json()["conversations"]] == [a, b] and export.json()["exported"] > 2000
    assert api.delete(f"/conversations/{a}", headers=me).json() == {"deleted": 1}
    assert api.delete(f"/conversations/{a}", headers=me).status_code == 404
    assert api.delete("/conversations", headers=me).json() == {"deleted": 1}
    assert api.get("/conversations", headers=me).json() == [] and api.get(f"/conversations/{b}", headers=me).status_code == 404


def test_deleting_removes_the_text_from_the_database_file(api):
    store.save_messages("alice", None, turns(50, "erase-me-please"))
    store.save_messages("bob", None, turns(2, "bob"))
    with sqlite3.connect(store.STORE_DB) as con:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert b"erase-me-please" in Path(store.STORE_DB).read_bytes()
    assert api.delete("/conversations", headers=as_user("alice")).json() == {"deleted": 1}
    with sqlite3.connect(store.STORE_DB) as con:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert b"erase-me-please" not in Path(store.STORE_DB).read_bytes() and contents("bob") == [["bob-0", "bob-1"]]


# app.api.routes hard-imports the RAG/document/image stack; skip (not fail) on a minimal chatbot install.
ROUTES_DEPS = ("pandas", "pypandoc", "pypdf", "weaviate", "bs4", "aiohttp", "PIL", "pillow_heif", "slowapi", "socketio")


def _routes():
    for dep in ROUTES_DEPS:
        pytest.importorskip(dep)
    from app.api import routes
    return routes


def _real_app_in_subprocess(tmp_path, **env):
    """Start the real app in a clean interpreter and ask it for the endpoints as a proxied user."""
    code = ("import json, os\nfrom fastapi.testclient import TestClient\nfrom app.api import routes\n"
            "with TestClient(routes.app, client=('127.0.0.1', 50000)) as c:\n"
            "    h = {'X-Forwarded-User': 'alice'}\n"
            "    r = [c.get('/conversations', headers=h), c.get('/conversations/export', headers=h), c.get('/no-such-page', headers=h)]\n"
            "    print(json.dumps([[x.status_code for x in r], r[0].text == r[2].text, 'conversations' in c.get('/openapi.json').text,\n"
            "                      os.path.exists(os.environ.get('STORE_DB') or 'x')]))")
    keep = {k: v for k, v in os.environ.items() if k in ("PATH", "PYTHONPATH", "HOME")}
    out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, capture_output=True, text=True, timeout=60,
                         env=dict(keep, OPENAI_API_BASE="http://127.0.0.1:1/v1", PROMPT_FILE=str(tmp_path / "prompts.json"),
                                  IDENTITY_HEADER="X-Forwarded-User", **env))
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_real_app_serves_endpoints_only_when_store_db_is_set(tmp_path):
    _routes()
    assert _real_app_in_subprocess(tmp_path) == [[404, 404, 404], True, False, False]     # off: same 404 as any unknown page
    assert _real_app_in_subprocess(tmp_path, STORE_DB=str(tmp_path / "s.db")) == [[200, 200, 404], False, True, True]


class _Chunk:
    def __init__(self, text):
        self.choices = [type("Choice", (), {"delta": type("Delta", (), {"content": text})()})()]


def _drive_real_handlers(routes, monkeypatch, sid, user, prompts_to_send):
    """connect -> (message -> streamed answer)* -> disconnect on the real socket handlers, with a fake LLM."""
    emitted = []
    async def emit(event, data, **kw): emitted.append(data)
    async def ask(prompt, session_id, sio):                                   # what llm.ask does to the context
        routes.client[session_id]["context"].append({"role": "user", "content": prompt})
        return [_Chunk("answer to "), _Chunk(prompt)]
    monkeypatch.setattr(routes.sio, "emit", emit); monkeypatch.setattr(routes, "ask", ask)
    async def go():
        await routes.handle_connect(sid, environ(user))
        restored = copy.deepcopy(routes.client[sid]["context"])
        for prompt in prompts_to_send:
            await routes.handle_message(sid, {"prompt": prompt, "show": True})
            for _ in range(300):
                await asyncio.sleep(0.01)
                if any(e.get("voice") == "done" for e in emitted) and routes.client[sid]["prompt"] == "":
                    break
            emitted.append({"voice": "test-marker"})
            assert routes.client[sid]["prompt"] == ""
        session = copy.deepcopy(routes.client[sid])
        await routes.handle_disconnect(sid); await asyncio.sleep(0.15)        # let the update task end
        return restored, session
    restored, session = asyncio.run(go())
    return restored, session, emitted


def test_real_socket_handlers_save_and_restore_across_a_restart(db, monkeypatch):
    routes = _routes()
    monkeypatch.setattr(routes, "TOXIC_THRESHOLD", 99); monkeypatch.setattr(routes, "ONESHOT", False)
    base = len(routes.base_prompt())
    restored, session, emitted = _drive_real_handlers(routes, monkeypatch, "sid-a1", "alice", ["first question", "second question"])
    assert len(restored) == base and not any("Restored" in str(e.get("update")) for e in emitted)
    assert contents("alice") == [["first question", "answer to first question", "second question", "answer to second question"]]
    assert store.list_conversations("alice")[0]["title"] == "first question"
    routes.client.clear()                                                     # "restart": memory gone, file stays
    restored, session, emitted = _drive_real_handlers(routes, monkeypatch, "sid-a2", "alice", ["third question"])
    assert [m["content"] for m in restored[base:]] == contents("alice")[0][:4]
    assert [m["content"] for m in session["context"][base:]][-2:] == ["third question", "answer to third question"]
    assert [e["update"] for e in emitted if "Restored" in str(e.get("update"))] == [
        "[Restored your last conversation (4 messages) - /reset starts a new one]"]
    assert len(contents("alice")) == 1 and len(contents("alice")[0]) == 6
    restored, _, _ = _drive_real_handlers(routes, monkeypatch, "sid-b1", "bob", ["bob question"])     # another user
    assert len(restored) == base and contents("bob") == [["bob question", "answer to bob question"]]
    restored, session, _ = _drive_real_handlers(routes, monkeypatch, "sid-anon", None, ["anonymous question"])
    assert len(restored) == base and not [k for k in session if k.startswith("store_")]
    assert raw(db, "SELECT COUNT(*) FROM messages") == [(8,)]


def test_real_socket_handlers_untouched_when_off(tmp_path, monkeypatch):
    routes = _routes()
    monkeypatch.setattr(store, "STORE_DB", ""); monkeypatch.setattr(identity, "IDENTITY_HEADER", "X-Forwarded-User")
    monkeypatch.setattr(routes, "TOXIC_THRESHOLD", 99); monkeypatch.setattr(routes, "ONESHOT", False)
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: pytest.fail("database opened while the feature is off"))
    restored, session, emitted = _drive_real_handlers(routes, monkeypatch, "sid-off", "alice", ["hello"])
    assert len(restored) == len(routes.base_prompt()) and not [k for k in session if k.startswith("store_")]
    assert [e.get("voice") for e in emitted] == ["user", "ai", "ai", "footer", "done", "test-marker"]
    assert not list(tmp_path.iterdir())


# ── functional ──────────────────────────────────────────────────────────────
def test_golden_path_chat_restart_restore_export_erase(api, db):
    session = connect("alice")
    assert session["store_owner"] == "alice" and "store_note" not in session and len(session["context"]) == 1
    session["visible"] = False; assert exchange(session, "Hi", "Hello!") is None
    session["visible"] = True; exchange(session, "What is WAL?", "A write-ahead log."); exchange(session, "Thanks", "Welcome")
    del session                                                               # server restart / browser reload
    session = connect("alice")
    assert session["context"] == BASE + [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
                                         {"role": "user", "content": "What is WAL?"}, {"role": "assistant", "content": "A write-ahead log."},
                                         {"role": "user", "content": "Thanks"}, {"role": "assistant", "content": "Welcome"}]
    assert exchange(session, "Hi", "Hello again!") == "[Restored your last conversation (6 messages) - /reset starts a new one]"
    assert exchange(session, "next") is None                                  # the notice is shown once
    session["context"] = copy.deepcopy(BASE); exchange(session, "a new topic")    # /reset
    listed = api.get("/conversations", headers=as_user("alice")).json()
    assert [c["title"] for c in listed] == ["a new topic", "What is WAL?"]
    assert len(api.get(f"/conversations/{listed[1]['id']}", headers=as_user("alice")).json()["messages"]) == 10
    exported = api.get("/conversations/export", headers=as_user("alice")).json()
    assert [len(c["messages"]) for c in exported["conversations"]] == [10, 2]
    assert connect("bob")["context"] == BASE                                  # someone else starts empty
    assert api.delete("/conversations", headers=as_user("alice")).json() == {"deleted": 2}
    assert connect("alice")["context"] == BASE and raw(db, "SELECT COUNT(*) FROM messages") == [(0,)]


def test_error_path_unknown_and_deleted_ids(api):
    cid, _ = store.save_messages("alice", None, turns(2))
    me = as_user("alice")
    assert api.get("/conversations/does-not-exist", headers=me).status_code == 404
    assert api.delete(f"/conversations/{cid}", headers=me).status_code == 200
    assert api.get(f"/conversations/{cid}", headers=me).status_code == 404
    assert api.delete(f"/conversations/{cid}", headers=me).json() == {"detail": "Not Found"}
    assert api.post("/conversations", headers=me).status_code == 405 and api.put(f"/conversations/{cid}", headers=me).status_code == 405


# ── frame ───────────────────────────────────────────────────────────────────
def test_module_imports_standalone_and_starts_nothing(tmp_path):
    code = ("import threading\nfrom app.core import store\n"
            "print(store.enabled(), store.STORE_RETENTION_DAYS, threading.active_count())")
    def run(**env):
        out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, capture_output=True, text=True, timeout=30,
                             env=dict({"PATH": "/usr/bin:/bin"}, **env))
        assert out.returncode == 0, out.stderr[-2000:]
        return out.stdout.split()
    assert run() == ["False", "0.0", "1"]
    assert run(STORE_DB=str(tmp_path / "s.db"), STORE_RETENTION_DAYS="30") == ["True", "30.0", "1"]
    assert run(STORE_DB="  ", STORE_RETENTION_DAYS="") == ["False", "0.0", "1"]
    assert not list(tmp_path.iterdir())                                       # importing never creates the file


def test_env_vars_documented_and_sql_is_parameterised():
    readme = (CHATBOT / "README.md").read_text()
    assert "`STORE_DB`" in readme and "`STORE_RETENTION_DAYS`" in readme
    source = (CHATBOT / "app/core/store.py").read_text()
    sql_lines = [l for l in source.splitlines() if "execute" in l or "SELECT" in l or "DELETE" in l or "INSERT" in l]
    assert sql_lines and not any('f"' in l or "f'" in l or "%" in l or ".format" in l for l in sql_lines)


# ── inert when off ──────────────────────────────────────────────────────────
def test_inert_when_store_db_is_unset(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "STORE_DB", ""); monkeypatch.setattr(identity, "IDENTITY_HEADER", "X-Forwarded-User")
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: pytest.fail("database opened while the feature is off"))
    monkeypatch.chdir(tmp_path)
    assert not store.enabled()
    session = connect("alice"); pristine = copy.deepcopy(session)
    assert exchange(session, "hello") is None
    assert session == dict(pristine, context=pristine["context"] + [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "ok"}])
    app = FastAPI(); app.include_router(store.router)                         # even if the router were mounted
    with TestClient(app, client=("127.0.0.1", 50000)) as c:
        assert c.get("/conversations", headers=as_user("alice")).status_code == 403
    routes_source = (CHATBOT / "app/api/routes.py").read_text()
    assert "if store.enabled():\n    app.include_router(store.router)" in routes_source   # the real app mounts it only when on
    assert not list(tmp_path.iterdir())
