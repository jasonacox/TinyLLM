"""Permissions on retrieved documents (RAG_ACL) - categories: unit, security, performance, retry, integration, functional, frame.
Run: pytest chatbot/tests/test_rag_acl.py -q
Offline: FakeWeaviate below stands in for the weaviate-client collection/query interface and evaluates the
filter object it is handed the way Weaviate documents ContainsAny on a text[] property with field tokenization
(exact, case-sensitive). It proves what we SEND, not what a real server does with it. Skips without weaviate-client."""
import asyncio, os, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

import pytest

for _dep in ("weaviate", "pandas", "pypandoc", "pypdf", "bs4", "aiohttp", "requests"):   # what app.rag imports
    pytest.importorskip(_dep)

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
from weaviate.classes.config import DataType, Tokenization   # noqa: E402
from weaviate.exceptions import WeaviateConnectionError      # noqa: E402
from app.core import identity                                # noqa: E402
from app.rag import acl, documents as documents_mod          # noqa: E402
from app.rag import rag as rag_mod                           # noqa: E402


# ── fake Weaviate (collection / query / config / data) ──────────────────────
def matches(flt, props):
    """Evaluate the one filter shape the feature may send. Anything else is a test failure."""
    if flt is None:
        return True
    assert type(flt).__name__ == "_FilterValue" and flt.operator.value == "ContainsAny", f"unexpected filter {flt!r}"
    return any(v in (props.get(flt.target) or []) for v in flt.value)


class FakeCollection:
    def __init__(self, acl_property="field"):
        self.objects, self.calls, self.config_reads, self.added, self.fail = [], [], 0, [], []
        self.properties = [SimpleNamespace(name="title", data_type=DataType.TEXT, tokenization=Tokenization.WORD)]
        if acl_property:
            self.properties.append(SimpleNamespace(name="allowed_groups", data_type=DataType.TEXT_ARRAY,
                                                   tokenization=Tokenization(acl_property)))
        self.query = SimpleNamespace(near_text=self._near_text, fetch_objects=self._fetch_objects)
        self.config = SimpleNamespace(get=self._config_get, add_property=self._add_property)
        self.data = SimpleNamespace(insert_many=self._insert_many)

    def add(self, title, groups=None, content=None):
        props = {"title": title, "file": title + ".txt", "chunk": title, "doc_type": "TXT",
                 "content": content or f"secret of {title}", "creation_time": 1.0}
        if groups is not None:
            props["allowed_groups"] = groups
        self.objects.append(SimpleNamespace(uuid=f"u{len(self.objects)}", properties=props))

    def _run(self, name, kwargs):
        self.calls.append((name, kwargs))
        if self.fail:
            raise self.fail.pop(0)
        hits = [o for o in self.objects if matches(kwargs.get("filters"), o.properties)]
        return SimpleNamespace(objects=hits[:kwargs["limit"]])

    def _near_text(self, **kwargs): return self._run("near_text", kwargs)
    def _fetch_objects(self, **kwargs): return self._run("fetch_objects", kwargs)

    def _config_get(self):
        self.config_reads += 1
        if self.fail:
            raise self.fail.pop(0)
        return SimpleNamespace(properties=list(self.properties))

    def _add_property(self, prop):
        self.added.append(prop)
        self.properties.append(SimpleNamespace(name=prop.name, data_type=prop.dataType, tokenization=prop.tokenization))

    def _insert_many(self, rows):
        for row in rows:
            self.objects.append(SimpleNamespace(uuid=f"u{len(self.objects)}", properties=dict(row)))


class FakeWeaviate:
    def __init__(self, **collections):
        self.cols = collections
        self.collections = SimpleNamespace(get=self._get, list_all=lambda simple=True: list(self.cols))

    def _get(self, name):
        if name not in self.cols:
            raise RuntimeError("no such collection")
        return self.cols[name]

    def close(self): pass


def who(user, *groups):
    return identity.Identity(user=user, groups=tuple(groups), authenticated=True)


def seeded():
    """Library with one chunk per kind of ACL, restricted ones ranked first."""
    lib = FakeCollection()
    lib.add("hr-plan", ["hr"]); lib.add("eng-spec", ["eng"]); lib.add("alice-notes", ["user:alice"])
    lib.add("handbook", ["public"]); lib.add("legacy")                      # legacy: ingested before the feature
    return lib


@pytest.fixture
def store(monkeypatch, tmp_path):
    """RAG_ACL on (default private), the chatbot's own rag_documents wired to a fake Weaviate."""
    monkeypatch.setattr(acl, "RAG_ACL", True); monkeypatch.setattr(acl, "RAG_ACL_DEFAULT", "private")
    monkeypatch.setattr(acl, "_callers", {}); monkeypatch.setattr(acl, "_has_property", {})
    fake = FakeWeaviate(Lib=seeded(), Old=FakeCollection(acl_property=None), Hr=FakeCollection())
    fake.cols["Old"].add("old-memo"); fake.cols["Hr"].add("salaries", ["hr"])
    monkeypatch.setattr(rag_mod.rag_documents, "client", fake); monkeypatch.setattr(rag_mod.rag_documents, "cache", {})
    monkeypatch.setattr(rag_mod, "MAXTOKENS", 10**6)
    return fake


def titles(fake, caller, library="Lib", n=10):
    return [d["title"] for d in rag_mod.rag_documents.get_documents(
        library, query="q", num_results=n, **acl.query_kwargs(rag_mod.rag_documents, library, caller))]


# ── unit ────────────────────────────────────────────────────────────────────
def test_parse_groups_cleans_and_dedupes():
    assert acl.parse_groups(None) == [] and acl.parse_groups("") == [] and acl.parse_groups(" , ,") == []
    assert acl.parse_groups(" eng, user:alice ,public,eng") == ["eng", "user:alice", "public"]
    assert acl.parse_groups(["Team.A_1", "a@b.example", "x+y-z"]) == ["Team.A_1", "a@b.example", "x+y-z"]
    assert acl.parse_groups(",".join(f"g{i}" for i in range(acl.MAX_GROUPS))) and acl.parse_groups("g" * 64)


def test_caller_tokens():
    assert acl.caller_tokens(None) == ["public"]
    assert acl.caller_tokens(identity.Identity()) == ["public"]                       # anonymous: never user:anonymous
    assert acl.caller_tokens(identity.Identity("alice", ("eng",), False)) == ["public"]  # not vouched for by the proxy
    assert acl.caller_tokens(who("alice", "eng", "ops", "eng")) == ["public", "user:alice", "eng", "ops"]


def test_filter_object_handed_to_weaviate(store):
    flt = acl.query_filter(who("alice", "eng"))
    assert type(flt).__name__ == "_FilterValue" and flt.target == "allowed_groups"
    assert flt.operator.value == "ContainsAny" and flt.value == ["public", "user:alice", "eng"]
    assert titles(store, who("alice", "eng")) == ["eng-spec", "alice-notes", "handbook"]
    name, sent = store.cols["Lib"].calls[-1]
    assert name == "near_text" and set(sent) == {"query", "limit", "filters"} and sent["filters"] == flt


def test_group_user_public_and_no_groups(store):
    assert titles(store, who("bob", "eng")) == ["eng-spec", "handbook"]              # group match
    assert titles(store, who("alice")) == ["alice-notes", "handbook"]                # user match, zero groups
    assert titles(store, who("bob")) == ["handbook"]                                 # zero groups: public only
    assert titles(store, None) == ["handbook"] == titles(store, identity.Identity()) # anonymous: public only
    assert titles(store, who("carol", "hr", "eng")) == ["hr-plan", "eng-spec", "handbook"]
    assert titles(store, who("Alice", "ENG")) == ["handbook"]                        # exact, case-sensitive


@pytest.mark.parametrize("default,expected", [("private", None), ("public", {})])
def test_collection_from_before_the_feature(store, monkeypatch, default, expected):
    monkeypatch.setattr(acl, "RAG_ACL_DEFAULT", default)
    assert acl.query_kwargs(rag_mod.rag_documents, "Old", who("alice", "eng")) == expected
    content, refs = rag_mod.query_index("memo", "Old", 5, who("alice", "eng"))
    old = store.cols["Old"]
    if default == "private":
        assert (content, refs) == (None, None) and not old.calls and not old.added      # never queried, schema untouched
    else:
        assert "old-memo" in content and old.calls == [("near_text", {"query": "memo", "limit": 5})]


@pytest.mark.parametrize("default", ["private", "public"])
def test_unstamped_chunk_in_a_collection_that_has_the_property_is_hidden(store, monkeypatch, default):
    monkeypatch.setattr(acl, "RAG_ACL_DEFAULT", default)
    assert "legacy" not in titles(store, who("alice", "eng", "hr"))


def test_ingest_groups_defaults_and_property_creation(store, monkeypatch):
    docs, old = rag_mod.rag_documents, store.cols["Old"]
    assert acl.ingest_groups(docs, "Old", "") is None and not old.added                 # private: stored without ACL
    assert acl.ingest_groups(docs, "Old", "eng, user:alice") == ["eng", "user:alice"]
    assert len(old.added) == 1
    prop = old.added[0]
    assert prop.name == "allowed_groups" and prop.dataType == DataType.TEXT_ARRAY
    assert prop.tokenization == Tokenization.FIELD and prop.skip_vectorization and not prop.vectorize_property_name
    assert acl.ingest_groups(docs, "Old", "hr") == ["hr"] and len(old.added) == 1       # not added twice
    monkeypatch.setattr(acl, "RAG_ACL_DEFAULT", "public")
    assert acl.ingest_groups(docs, "Lib", None) == ["public"]


def test_add_document_stores_groups_on_every_chunk(store):
    docs = rag_mod.rag_documents
    docs.add_document("Hr", "T", "TXT", "t.txt", content="a\n" * 40, chunk_size=20, allowed_groups=["hr"])
    new = store.cols["Hr"].objects[1:]
    assert len(new) > 1 and all(o.properties["allowed_groups"] == ["hr"] for o in new)
    docs.add_document("Hr", "U", "TXT", "u.txt", content="plain")
    assert set(store.cols["Hr"].objects[-1].properties) == {"title", "chunk", "doc_type", "file", "content", "creation_time"}


# ── security ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("bad", [
    "eng;drop", "a b", "user:", "user:a:b", "user:user:x", ":eng", "*", "eng\nhr", "eng\x00", "équipe", "eng/../hr",
    '"public"', "-eng", "g" * 65, "user:" + "g" * 65, ",".join(f"g{i}" for i in range(acl.MAX_GROUPS + 1)),
    "g," * 3000, ["eng", 7], [["eng"]], ["ok", "{$ne:1}"], 7, b"eng", {"eng": 1}, object()])
def test_hostile_group_names_rejected_at_ingest(store, bad):
    with pytest.raises(ValueError) as err:
        acl.ingest_groups(rag_mod.rag_documents, "Old", bad)
    assert "eng;drop" not in str(err.value) and not store.cols["Old"].added      # input not echoed, schema untouched


def test_hostile_caller_groups_cannot_widen_access(store):
    mallory = who("mallory", "user:alice", "public", "eng,hr", "*", "hr ", "g" * 65, "eng\x00", " eng", 7)
    assert acl.caller_tokens(mallory) == ["public", "user:mallory"]
    assert titles(store, mallory) == ["handbook"]
    for name in ("alice,public", "user:alice", "alice\n", "*", ""):            # a user name that is not a plain name
        assert acl.caller_tokens(who(name, "eng")) == ["public", "eng"]


def test_wrongly_tokenized_property_fails_closed(store, monkeypatch):
    # Weaviate auto-schema would create allowed_groups with word tokenization, where "eng-team" matches "team".
    store.cols["Auto"] = FakeCollection(acl_property="word"); store.cols["Auto"].add("x", ["public"])
    for default in ("private", "public"):
        monkeypatch.setattr(acl, "RAG_ACL_DEFAULT", default)
        assert acl.query_kwargs(rag_mod.rag_documents, "Auto", who("alice", "eng")) is None
        assert acl.visible_libraries(rag_mod.rag_documents, ["Auto"], None) == []
    with pytest.raises(RuntimeError):
        acl.ingest_groups(rag_mod.rag_documents, "Auto", "eng")
    assert not store.cols["Auto"].calls and not store.cols["Auto"].added


def test_filter_is_inside_the_query_so_top_k_is_not_starved(store):
    lib = FakeCollection()
    for i in range(50):
        lib.add(f"hr-{i}", ["hr"])                                                 # 50 better-ranked chunks bob may not see
    lib.add("eng-spec", ["eng"], content="the eng answer"); store.cols["Big"] = lib
    content, refs = rag_mod.query_index("q", "Big", 1, who("bob", "eng"))
    assert "the eng answer" in content and "hr-" not in content + refs
    assert lib.calls[-1][1]["limit"] == 1 and lib.calls[-1][1]["filters"] is not None


def test_hidden_missing_and_empty_libraries_look_the_same(store):
    bob = who("bob", "eng")
    hidden, missing = rag_mod.query_index("q", "Hr", 5, bob), rag_mod.query_index("q", "Nope", 5, bob)
    assert not hidden[0] and not missing[0]                                        # route prints one message for both
    assert "salaries" not in str(hidden)
    assert acl.visible_libraries(rag_mod.rag_documents, ["Lib", "Hr", "Old", "Nope"], bob) == ["Lib"]
    assert acl.visible_libraries(rag_mod.rag_documents, ["Lib", "Hr", "Old"], who("dan", "hr")) == ["Lib", "Hr"]


def test_public_default_discards_an_unfiltered_search_that_raced_the_first_restricted_ingest(store, monkeypatch):
    monkeypatch.setattr(acl, "RAG_ACL_DEFAULT", "public")
    old = store.cols["Old"]; search = old.query.near_text
    def racing_search(**kwargs):                      # docman restricts the library after our schema read
        acl.ingest_groups(rag_mod.rag_documents, "Old", "hr"); old.add("new-hr", ["hr"])
        return search(**kwargs)
    old.query.near_text = racing_search
    assert rag_mod.query_index("memo", "Old", 5, who("bob", "eng")) == (None, None)   # held "secret of new-hr"
    assert old.calls == [("near_text", {"query": "memo", "limit": 5})]


# ── performance ─────────────────────────────────────────────────────────────
def test_hot_path_10k_filters_and_cached_schema_lookup(store):
    bob = who("bob", *[f"group-{i}" for i in range(20)])
    t0 = time.time()
    for _ in range(10_000):
        acl.query_filter(bob)
    assert time.time() - t0 < 3.0
    t0 = time.time()
    for _ in range(10_000):
        acl.query_kwargs(rag_mod.rag_documents, "Lib", bob)
    assert time.time() - t0 < 3.0 and store.cols["Lib"].config_reads == 1          # one schema read, then cached
    t0 = time.time()
    for _ in range(10_000):
        acl.parse_groups("eng, hr, user:alice, public")
    assert time.time() - t0 < 2.0


def test_missing_property_is_never_cached(store, monkeypatch):
    monkeypatch.setattr(acl, "RAG_ACL_DEFAULT", "public")
    docs, old = rag_mod.rag_documents, store.cols["Old"]
    assert acl.query_kwargs(docs, "Old", None) == {} and acl.query_kwargs(docs, "Old", None) == {}
    assert old.config_reads == 2
    acl.ingest_groups(docs, "Old", "hr"); old.add("new-hr", ["hr"])               # docman restricts the collection
    assert titles(store, None, "Old") == []                                        # the very next query is filtered


# ── retry / fail safe ───────────────────────────────────────────────────────
def test_schema_lookup_error_denies_without_raising_then_recovers(store):
    lib = store.cols["Lib"]; lib.fail = [WeaviateConnectionError("down"), RuntimeError("boom")]
    bob = who("bob", "eng")
    assert acl.query_kwargs(rag_mod.rag_documents, "Lib", bob) is None
    assert rag_mod.query_index("q", "Lib", 5, bob) == (None, None) and not lib.calls   # denied, never queried
    assert titles(store, bob) == ["eng-spec", "handbook"]                              # failure was not cached


def test_visible_libraries_hides_on_query_error(store):
    acl.query_kwargs(rag_mod.rag_documents, "Lib", None)                               # schema cached
    store.cols["Lib"].fail = [RuntimeError("boom")]
    assert acl.visible_libraries(rag_mod.rag_documents, ["Lib"], None) == []
    assert acl.visible_libraries(rag_mod.rag_documents, ["Lib"], None) == ["Lib"]


def test_existing_connection_retry_resends_the_same_filter(store, monkeypatch):
    docs, lib = rag_mod.rag_documents, store.cols["Lib"]
    monkeypatch.setattr(documents_mod.time, "sleep", lambda s: None); monkeypatch.setattr(docs, "connect", lambda: True)
    kwargs = acl.query_kwargs(docs, "Lib", who("bob", "eng"))
    lib.fail = [WeaviateConnectionError("blip")]
    got = docs.get_documents("Lib", query="q", num_results=5, **kwargs)
    assert [d["title"] for d in got] == ["eng-spec", "handbook"]
    assert [c[1]["filters"] for c in lib.calls] == [kwargs["filters"]] * 2


# ── inert when off ──────────────────────────────────────────────────────────
def test_off_by_default_nothing_changes(store, monkeypatch, tmp_path):
    monkeypatch.setattr(acl, "RAG_ACL", False)
    docs, lib, seen = rag_mod.rag_documents, store.cols["Lib"], []
    real = docs.get_documents
    monkeypatch.setattr(docs, "get_documents", lambda *a, **k: seen.append((a, k)) or real(*a, **k))
    content, refs = rag_mod.query_index("q", "Lib", 10, who("bob"))
    assert seen == [(("Lib",), {"query": "q", "num_results": 10})]                 # same call as before the feature
    assert lib.calls == [("near_text", {"query": "q", "limit": 10})]               # no filter reaches Weaviate
    assert all(t in refs for t in ("hr-plan", "eng-spec", "alice-notes", "handbook", "legacy"))
    assert lib.config_reads == 0
    libs = ["Lib", "Hr", "Old"]
    assert acl.visible_libraries(docs, libs, None) is libs and acl.query_kwargs(docs, "Nope", None) == {}
    acl.connect("sid", {"REMOTE_ADDR": "127.0.0.1"}); assert acl.caller("sid") is None and not acl._callers
    assert acl.ingest_groups(docs, "Old", "not a valid name!!") is None            # field is not even parsed
    src = tmp_path / "n.txt"; src.write_text("hello")
    docs.add_file("Old", "N", "n.txt", str(src), chunk_size=0, allowed_groups=None)
    assert "allowed_groups" not in store.cols["Old"].objects[-1].properties and not store.cols["Old"].added


# ── functional ──────────────────────────────────────────────────────────────
def test_ingest_then_retrieve_end_to_end(store, tmp_path):
    docs = rag_mod.rag_documents
    store.cols["Team"] = FakeCollection(acl_property=None)                          # a brand new library
    src = tmp_path / "roadmap.txt"; src.write_text("ship the widget in March")
    groups = acl.ingest_groups(docs, "Team", "eng, user:alice")                     # what docman /embed does
    docs.add_file("Team", "Roadmap", "roadmap.txt", str(src), chunk_size=0, allowed_groups=groups)
    assert store.cols["Team"].objects[-1].properties["allowed_groups"] == ["eng", "user:alice"]
    for caller in (who("bob", "eng"), who("alice")):
        content, refs = rag_mod.query_index("when do we ship", "Team", 3, caller)
        assert "ship the widget in March" in content and "Roadmap - roadmap.txt" in refs
    for caller in (who("carol", "hr"), None):
        content, refs = rag_mod.query_index("when do we ship", "Team", 3, caller)
        assert not content and "Roadmap" not in str(refs)


def test_bad_groups_stop_the_ingest(store, tmp_path):
    with pytest.raises(ValueError):
        acl.ingest_groups(rag_mod.rag_documents, "Lib", "eng, not a group!")
    assert len(store.cols["Lib"].objects) == 5


def test_docman_form_field_only_when_enabled():
    # docman.py connects to Weaviate at import and cannot be imported offline: check its template and wiring statically.
    jinja2 = pytest.importorskip("jinja2")
    template = jinja2.Environment().from_string((CHATBOT / "docman/embed.html").read_text())
    ctx = dict(filename="f", tmp_filename="t", title="T", chunk_size=1, collection="c", version="v")
    assert 'name="allowed_groups"' in template.render(rag_acl=True, **ctx)
    assert "allowed_groups" not in template.render(rag_acl=False, **ctx) + template.render(**ctx)
    source = (CHATBOT / "docman.py").read_text(); compile(source, "docman.py", "exec")
    assert "acl.ingest_groups" in source and "allowed_groups=allowed_groups" in source and "status_code=400" in source


# ── integration (real routes module + socket.io handlers) ───────────────────
def _routes():
    for dep in ("PIL", "pillow_heif", "slowapi", "socketio"):                       # the rest of what routes imports
        pytest.importorskip(dep)
    from app.api import routes
    return routes


@pytest.fixture
def chat(store, monkeypatch):
    routes = _routes(); emitted = []
    async def emit(event, data, **k): emitted.append(data["update"])
    monkeypatch.setattr(routes.sio, "emit", emit); monkeypatch.setattr(routes, "WEAVIATE_HOST", "fake")
    monkeypatch.setattr(routes, "RAG_ONLY", False); monkeypatch.setattr(routes, "ONESHOT", True)
    monkeypatch.setattr(identity, "IDENTITY_HEADER", "X-Forwarded-User")
    monkeypatch.setattr(identity, "IDENTITY_GROUPS_HEADER", "X-Forwarded-Groups")
    monkeypatch.setattr(identity, "TRUSTED_PROXIES", "127.0.0.1")
    def env(user, groups, peer="127.0.0.1"):
        return {"asgi.scope": {"client": (peer, 40000), "headers": [(b"x-forwarded-user", user.encode()), (b"x-forwarded-groups", groups.encode())]}}
    async def session(sid, environ, *commands):
        await routes.handle_connect(sid, environ)
        try:
            for command in commands:
                await routes.handle_rag_command(sid, command)
            return routes.client[sid]["prompt"]
        finally:
            routes.client[sid]["stop_thread_flag"] = True
            await routes.handle_disconnect(sid)
    return SimpleNamespace(routes=routes, emitted=emitted, env=env, run=lambda *a: asyncio.run(session(*a)))


def test_rag_commands_respect_the_socket_callers_identity(chat, store):
    prompt = chat.run("s1", chat.env("bob", "eng"), "/rag list", "/rag Lib 10 what is the plan")
    assert chat.emitted[0] == "[Available Libraries: Lib]"                          # Hr and Old are not revealed
    assert "secret of eng-spec" in prompt and "secret of handbook" in prompt
    assert "hr-plan" not in prompt and "alice-notes" not in prompt and "legacy" not in prompt
    assert store.cols["Lib"].calls[-1][1]["filters"].value == ["public", "user:bob", "eng"]
    assert acl.caller("s1") is None                                                 # forgotten on disconnect


def test_spoofed_header_from_untrusted_peer_and_hidden_library(chat, store):
    prompt = chat.run("s2", chat.env("alice", "hr,eng", peer="203.0.113.9"), "/rag list", "/rag Hr 5 salaries?",
                      "/rag on Hr", "/rag Nope 5 salaries?")
    assert chat.emitted[0] == "[Available Libraries: Lib]" and prompt == ""          # public handbook only; no Hr content
    assert chat.emitted[1] == "[Unable to access Vector Database for Hr]"            # same text as a missing library
    assert chat.emitted[3] == "[Unable to access Vector Database for Nope]"
    assert not any("salaries" in e and "secret" in e for e in chat.emitted)


def test_routes_inert_when_off(chat, store, monkeypatch):
    monkeypatch.setattr(acl, "RAG_ACL", False)
    prompt = chat.run("s3", chat.env("bob", "eng"), "/rag list", "/rag Lib 10 what is the plan")
    assert chat.emitted[0] == "[Available Libraries: Lib, Old, Hr]" and not acl._callers
    assert "secret of hr-plan" in prompt and store.cols["Lib"].calls == [("near_text", {"query": "what is the plan", "limit": 10})]


# ── real Weaviate (opt-in) ──────────────────────────────────────────────────
# WEAVIATE_EMBEDDED_TEST=1 downloads (once, to the user cache dir) and runs Embedded Weaviate on free loopback ports
# (macOS / Linux). A few lines of HTTP server stand in for the text2vec-transformers inference container, so the
# app's own create / add_document / near_text and this feature's add_property and filter run against a real server.
@pytest.fixture
def real(monkeypatch, tmp_path):
    if os.environ.get("WEAVIATE_EMBEDDED_TEST") != "1":
        pytest.skip("set WEAVIATE_EMBEDDED_TEST=1 to run against Embedded Weaviate")
    import hashlib, json, re, socket, threading, weaviate
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from weaviate.embedded import EmbeddedOptions
    vectorized = []
    class Inference(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, code, body=b""):
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self): self.reply(204) if "ready" in self.path else self.reply(200, b"{}")
        def do_POST(self):
            text = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["text"]; vectorized.append(text)
            vec = [0.0] * 32                                                        # bag of words: shared words rank first
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 32] += 1.0
            self.reply(200, json.dumps({"text": text, "vector": vec, "dim": 32}).encode())
    def free_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0)); return sock.getsockname()[1]
    inference = ThreadingHTTPServer(("127.0.0.1", 0), Inference)
    threading.Thread(target=inference.serve_forever, daemon=True).start()
    port, grpc = free_port(), free_port()
    server = weaviate.WeaviateClient(embedded_options=EmbeddedOptions(
        persistence_data_path=str(tmp_path / "data"), port=port, grpc_port=grpc, additional_env_vars={
            "ENABLE_MODULES": "text2vec-transformers", "DISABLE_TELEMETRY": "true", "LOG_LEVEL": "error",
            "TRANSFORMERS_INFERENCE_API": f"http://127.0.0.1:{inference.server_address[1]}"}))
    server.connect()
    docs = documents_mod.Documents(host="127.0.0.1", port=port, grpc_port=grpc, filepath=str(tmp_path))
    monkeypatch.setattr(acl, "RAG_ACL", True); monkeypatch.setattr(acl, "RAG_ACL_DEFAULT", "private")
    monkeypatch.setattr(acl, "_has_property", {}); monkeypatch.setattr(rag_mod, "rag_documents", docs)
    try:
        docs.connect()
        yield SimpleNamespace(docs=docs, vectorized=vectorized)
    finally:
        docs.close(); server.close(); inference.shutdown()


def test_real_weaviate_filter_schema_and_pre_feature_documents(real, monkeypatch):
    docs = real.docs
    def see(caller, n=20, query="pumps"):
        found = docs.get_documents("Acl", query=query, num_results=n, **acl.query_kwargs(docs, "Acl", caller))
        return sorted(x["title"] for x in found)
    docs.create("Acl"); docs.add_document("Acl", "Legacy", "TXT", "legacy.txt", content="legacy text about pumps")
    # a library from before the feature: private denies without querying, public searches it unfiltered
    assert acl.query_kwargs(docs, "Acl", who("alice", "eng")) is None
    assert rag_mod.query_index("pumps", "Acl", 5, who("alice", "eng")) == (None, None)
    monkeypatch.setattr(acl, "RAG_ACL_DEFAULT", "public")
    assert acl.query_kwargs(docs, "Acl", None) == {} and see(None) == ["Legacy"]
    # add_property on a collection that holds objects; config.get() reports what the safety check compares
    for title, groups in [("EngTeam", "eng-team"), ("Team", "team"), ("EngCap", "Eng"), ("Eng", "eng"), ("Alice", "user:alice"),
                          ("Pub", "public"), ("Mail", "a@b.example")]:
        docs.add_document("Acl", title, "TXT", title + ".txt", content=title + " text about pumps",
                          allowed_groups=acl.ingest_groups(docs, "Acl", groups))
    prop = [p for p in docs.client.collections.get("Acl").config.get().properties if p.name == "allowed_groups"][0]
    assert prop.data_type == DataType.TEXT_ARRAY and prop.tokenization == Tokenization.FIELD
    assert prop.vectorizer_config.skip and not any("eng-team" in t or "user:alice" in t for t in real.vectorized)
    # exact and case-sensitive; a chunk with no value is hidden under either default
    for default in ("private", "public"):
        monkeypatch.setattr(acl, "RAG_ACL_DEFAULT", default); acl._has_property.clear()
        assert see(None) == ["Pub"] and see(who("bob", "team")) == ["Pub", "Team"]
        assert see(who("carol", "eng-team")) == ["EngTeam", "Pub"] and see(who("dan", "eng")) == ["Eng", "Pub"]
        assert see(who("erin", "Eng")) == ["EngCap", "Pub"] and see(who("frank", "ENG-TEAM", "Team", "e", "eng-")) == ["Pub"]
        assert see(who("alice")) == ["Alice", "Pub"] and see(who("Alice", "alice", "user")) == ["Pub"]
        assert see(who("gail", "a@b.example")) == ["Mail", "Pub"] and see(who("gail", "b.example", "a", "a@b")) == ["Pub"]
        assert "Legacy" not in see(who("root", "eng-team", "team", "Eng", "eng", "a@b.example"), 50)
    # the filter is part of the search: the best match is hidden from carol, she still gets one result
    question = "Team text about pumps"
    assert [x["title"] for x in docs.get_documents("Acl", query=question, num_results=1)] == ["Team"]
    assert see(who("carol", "eng-team"), 1, question)[0] in ("EngTeam", "Pub")
    assert acl.visible_libraries(docs, ["Acl", "Nosuch"], None) == ["Acl"]
    # a property auto-created by Weaviate is word-tokenized ("team" matches "eng-team"): every query is denied
    docs.create("Auto"); docs.add_document("Auto", "AutoEng", "TXT", "a.txt", content="pumps", allowed_groups=["eng-team"])
    loose = docs.client.collections.get("Auto").query.fetch_objects(limit=5, filters=acl.query_filter(who("bob", "team")))
    assert [o.properties["title"] for o in loose.objects] == ["AutoEng"]            # what the check protects against
    assert acl.query_kwargs(docs, "Auto", who("bob", "team")) is None
    assert acl.visible_libraries(docs, ["Auto"], who("bob", "eng-team")) == []
    with pytest.raises(RuntimeError):
        acl.ingest_groups(docs, "Auto", "eng")
    # a collection deleted and re-created inside the 60 s cache: the filter names a missing property, Weaviate refuses
    docs.delete("Acl"); docs.create("Acl"); docs.add_document("Acl", "Fresh", "TXT", "f.txt", content="pumps")
    assert rag_mod.query_index("pumps", "Acl", 5, who("dan", "eng")) == (None, None)
    assert acl.visible_libraries(docs, ["Acl"], who("dan", "eng")) == []


# ── frame ───────────────────────────────────────────────────────────────────
def test_import_smoke_in_subprocess_and_env_documented():
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAG_ACL")}
    code = ("import sys, threading; from app.rag import acl; "
            "assert acl.enabled() is False and acl.RAG_ACL_DEFAULT == 'private'; "
            "assert 'app.api.routes' not in sys.modules and 'uvicorn' not in sys.modules; "
            "assert threading.active_count() == 1; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
    env.update(RAG_ACL="TRUE", RAG_ACL_DEFAULT="everyone")                          # unknown default -> private
    code = "from app.rag import acl; assert acl.enabled() and acl.RAG_ACL_DEFAULT == 'private'; print('ok')"
    out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
    readme = (CHATBOT / "README.md").read_text()
    assert "`RAG_ACL`" in readme and "`RAG_ACL_DEFAULT`" in readme
