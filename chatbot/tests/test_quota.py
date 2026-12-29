"""Per-user quotas and model policy - categories: unit, security, performance, retry, integration, functional, frame.
Run: pytest chatbot/tests/test_quota.py -q   (offline; a fake clock, so no sleeping through minutes or midnights).
Tests that need app.api.routes skip on an install without the full chatbot requirements."""
import asyncio, base64, io, os, socket, subprocess, sys, threading, time
from pathlib import Path
from types import SimpleNamespace

import pytest

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")      # never a real server during import
os.environ.setdefault("PROMPT_FILE", str(CHATBOT / ".pytest-prompts.json"))
from app.core import identity, quota   # noqa: E402

T0 = 1_800_000_000                      # 08:00:00 UTC on some day: 16 h before the daily reset
MODELS = ["llama3:8b", "llama3.2:3b", "gpt-big", "Llama3:8B"]


class Clock:
    def __init__(self, t=T0): self.t = float(t)
    def __call__(self): return self.t


def environ(peer="203.0.113.5", **headers):
    """A socket.io connect environ as engineio builds it for ASGI: the request's own headers in the scope
    (x_forwarded_user=... is the header X-Forwarded-User) and the HTTP_* copies made from them."""
    raw = [(k.replace("_", "-").encode(), str(v).encode()) for k, v in headers.items()]
    env = {"asgi.scope": {"client": (peer, 40000), "headers": raw}, "REMOTE_ADDR": peer}
    env.update({"HTTP_" + k.upper(): v for k, v in headers.items()})
    return env


def spend(sio, sid, messages, text, usage=None):
    """Read a one-chunk reply through the token meter, as the send loop in routes does."""
    return list(quota.metered(sio, sid, [_chunk(text, usage)], messages))


@pytest.fixture
def clock(monkeypatch):
    """Quotas off, no model policy, identity on with loopback as the only trusted proxy; returns the fake clock."""
    c = Clock()
    monkeypatch.setattr(quota, "LIMITS", quota.Limits(clock=c))
    monkeypatch.setattr(quota, "EXEMPT_GROUPS", frozenset())
    monkeypatch.setattr(quota, "MODEL_ALLOW", ())
    monkeypatch.setattr(identity, "IDENTITY_HEADER", "X-Forwarded-User")
    monkeypatch.setattr(identity, "IDENTITY_GROUPS_HEADER", "X-Forwarded-Groups")
    monkeypatch.setattr(identity, "TRUSTED_PROXIES", "127.0.0.1,::1")
    return c


def limits(monkeypatch, clock, **kw):
    lim = quota.Limits(clock=clock, **kw)
    monkeypatch.setattr(quota, "LIMITS", lim)
    return lim


class FakeSio:
    """Just enough of socketio.AsyncServer for the quota hooks."""
    def __init__(self, environs=None): self.environs, self.sent = environs or {}, []
    def get_environ(self, sid, namespace=None): return self.environs.get(sid)
    async def emit(self, event, data=None, room=None): self.sent.append((room, data["update"]))


# ── unit ────────────────────────────────────────────────────────────────────
def test_token_bucket_allows_a_burst_then_refills_one_at_a_time():
    c = Clock(); lim = quota.Limits(per_minute=3, clock=c)
    assert [lim.check("u") for _ in range(3)] == ["", "", ""]
    msg = lim.check("u")
    assert "3 messages per minute" in msg and "Try again in 20 seconds" in msg and "conversation is kept" in msg
    c.t += 19; assert "Try again in 1 seconds" in lim.check("u")          # refusals cost nothing and count down
    c.t += 1; assert lim.check("u") == "" and lim.check("u") != ""        # exactly one came back
    c.t += 60; assert [lim.check("u") for _ in range(4)][:3] == ["", "", ""]   # full again, never more than 3
    assert lim.check("u") != ""


def test_daily_token_budget_blocks_and_resets_at_utc_midnight():
    c = Clock(); lim = quota.Limits(tokens_per_day=100, clock=c)
    lim.add_tokens("u", 60); assert lim.check("u") == ""                  # under budget
    lim.add_tokens("u", 60)                                               # the reply that crosses the line is delivered
    msg = lim.check("u")
    assert "Daily token budget used up (120 of 100 tokens)" in msg and "00:00 UTC, in 16h 00m" in msg
    c.t = T0 + 16 * 3600 - 1; assert "in 0h 00m" in lim.check("u")       # 23:59:59 UTC
    c.t += 1; assert lim.check("u") == ""                                 # 00:00:00 UTC
    lim.add_tokens("u", 99); assert lim.check("u") == ""                  # and it is a fresh budget


def test_daily_image_limit_blocks_and_resets():
    c = Clock(); lim = quota.Limits(images_per_day=2, clock=c)
    assert lim.check("u", "image") == "" and lim.check("u", "image") == ""
    msg = lim.check("u", "image")
    assert "Daily image limit reached (2 per day)" in msg and "00:00 UTC, in 16h 00m" in msg
    assert lim.check("u") == ""                                           # chatting is not affected
    c.t += 16 * 3600; assert lim.check("u", "image") == ""


def test_users_are_counted_separately():
    c = Clock(); lim = quota.Limits(per_minute=1, tokens_per_day=10, images_per_day=1, clock=c)
    assert lim.check("alice") == "" and lim.check("alice") != ""
    assert lim.check("bob") == ""                                         # alice's bucket is not bob's
    c.t += 60; lim.add_tokens("alice", 10); assert lim.check("alice", "image") == ""
    assert "token budget" in lim.check("alice") and "image limit" in lim.check("alice", "image")
    assert lim.check("bob") == "" and lim.check("bob", "image") == ""


def test_clock_going_backwards_neither_raises_nor_refills():
    c = Clock(); lim = quota.Limits(per_minute=1, clock=c)
    assert lim.check("u") == ""
    c.t -= 3600; assert lim.check("u") != ""
    c.t += 60; assert lim.check("u") == ""


def test_count_tokens_prefers_usage_and_estimates_otherwise():
    ctx = [{"role": "system", "content": "x" * 40}, {"role": "user", "content": [{"type": "text", "text": "y" * 20},
           {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + "A" * 9000}}]}]
    assert quota.count_tokens(ctx, "z" * 21, SimpleNamespace(total_tokens=1234)) == 1234
    assert quota.count_tokens(ctx, "z" * 21) == 21                        # ceil(81 chars / 4); the image is not counted
    assert quota.count_tokens([], "") == 0 and quota.count_tokens(None, None) == 0
    for junk in (SimpleNamespace(total_tokens=-5), SimpleNamespace(total_tokens=0), SimpleNamespace(total_tokens="9"),
                 SimpleNamespace(total_tokens=True), SimpleNamespace(), {"total_tokens": 7}, "usage"):
        assert quota.count_tokens(ctx, "z" * 21, junk) == 21              # nonsense usage -> estimate
    assert quota.count_tokens([None, 7, {"content": None}, {"content": [None, "s", {"text": 5}]}], "abcd") == 2


def test_a_reply_is_charged_however_the_reader_stops(clock, monkeypatch):
    lim = limits(monkeypatch, clock, tokens_per_day=1000)
    sio = FakeSio({"s": environ("127.0.0.1", x_forwarded_user="alice")})
    ctx = [{"role": "user", "content": "x" * 40}]
    tokens = lambda: lim._users["user:alice"].tokens
    for event in quota.metered(sio, "s", [_chunk("y" * 20), _chunk("y" * 20), _chunk("never read")], ctx):
        if event.choices[0].delta.content is None: continue
        break                                                             # e.g. repeat detection
    assert tokens() == 15                                                 # ceil((40 + 20) / 4): what was sent and read
    with pytest.raises(KeyError):
        for event in quota.metered(sio, "s", [_chunk("y" * 20), _chunk("z")], ctx):
            sio.environs.clear(); raise KeyError("session gone")          # the client disconnected mid-reply
    assert tokens() == 30
    list(quota.metered(sio, "s", [_chunk(None), SimpleNamespace(choices=[]), object(), _chunk("y" * 20)], ctx))
    assert tokens() == 30 and lim._users["addr:unknown"].tokens == 15     # odd chunks are skipped, never raise
    assert quota.metered(sio, "s", False, ctx) is False                   # ask() gave up: nothing to read or charge


def test_settings_parse_and_bad_numbers_are_refused(monkeypatch):
    monkeypatch.delenv("QUOTA_TOKENS_PER_DAY", raising=False); assert quota._limit("QUOTA_TOKENS_PER_DAY") == 0
    for raw, want in (("", 0), ("  ", 0), ("0", 0), (" 25 ", 25)):
        monkeypatch.setenv("QUOTA_TOKENS_PER_DAY", raw); assert quota._limit("QUOTA_TOKENS_PER_DAY") == want
    for raw in ("-1", "ten", "1.5", "1e3", "+5", "5;rm", "\u00b2"):      # "\u00b2" (superscript two) is a digit int() cannot read
        monkeypatch.setenv("QUOTA_TOKENS_PER_DAY", raw)
        with pytest.raises(ValueError, match="QUOTA_TOKENS_PER_DAY"):
            quota._limit("QUOTA_TOKENS_PER_DAY")
    monkeypatch.setenv("MODEL_ALLOW", " llama3:8b, ,gpt-*,"); assert quota._names("MODEL_ALLOW") == ("llama3:8b", "gpt-*")
    monkeypatch.delenv("MODEL_ALLOW"); assert quota._names("MODEL_ALLOW") == ()


@pytest.mark.parametrize("allow,name,ok", [
    (("llama3:8b",), "llama3:8b", True), (("llama3:8b",), "llama3:8b-instruct", False),      # exact means exact
    (("llama3:8b",), "Llama3:8B", False), (("llama3*",), "llama3.2:3b", True),               # case sensitive
    (("llama3:?b",), "llama3:8b", True), (("llama3:?b",), "llama3:70b", False),
    (("llama3:[78]b",), "llama3:7b", True), (("llama3:[78]b",), "llama3:9b", False),
    (("*",), "anything/at:all", True), (("gpt-*", "llama3:8b"), "gpt-big", True),
    (("gpt-*",), "xgpt-big", False), (("gpt-*",), "", False), (("[",), "[", True), (("[",), "x", False),
    (("models/*.gguf",), "models/7B/q4.gguf", True), (("nothing-matches",), "llama3:8b", False)])
def test_model_allow_globs(clock, monkeypatch, allow, name, ok):
    monkeypatch.setattr(quota, "MODEL_ALLOW", allow)
    assert quota.model_allowed(name) is ok


def test_allowed_models_filters_names_and_detail_dicts(clock, monkeypatch):
    detail = [{"id": m, "resident": None} for m in MODELS] + [{"resident": True}]
    assert quota.allowed_models(MODELS) is MODELS and quota.allowed_models(detail) is detail    # unset: untouched
    monkeypatch.setattr(quota, "MODEL_ALLOW", ("llama3*",))
    assert quota.allowed_models(MODELS) == ["llama3:8b", "llama3.2:3b"]
    assert quota.allowed_models(detail) == [{"id": "llama3:8b", "resident": None}, {"id": "llama3.2:3b", "resident": None}]
    assert quota.allowed_models([]) == []


def test_caller_key_user_or_address(clock):
    assert quota.caller(environ("127.0.0.1", x_forwarded_user="alice")) == "user:alice"
    assert quota.caller(environ("203.0.113.5")) == "addr:203.0.113.5"
    assert quota.caller(environ("::ffff:203.0.113.5")) == "addr:203.0.113.5"
    assert quota.caller(environ("2001:db8:1:2:aaaa::1")) == quota.caller(environ("2001:db8:1:2:bbbb::2")) == "addr:2001:db8:1:2::"
    assert quota.caller(environ("2001:db8:1:3::1")) != quota.caller(environ("2001:db8:1:2::1"))


def test_exempt_group_has_no_limits(clock, monkeypatch):
    lim = limits(monkeypatch, clock, per_minute=1, tokens_per_day=1, images_per_day=1)
    monkeypatch.setattr(quota, "EXEMPT_GROUPS", frozenset({"admins"}))
    sio = FakeSio({"boss": environ("127.0.0.1", x_forwarded_user="root", x_forwarded_groups="staff, admins"),
                   "user": environ("127.0.0.1", x_forwarded_user="alice", x_forwarded_groups="staff")})
    async def go():
        spend(sio, "boss", [], "x" * 400); spend(sio, "user", [], "x" * 400)
        boss = [await quota.blocked(sio, "boss") for _ in range(5)] + [await quota.blocked(sio, "boss", "image") for _ in range(5)]
        return boss, await quota.blocked(sio, "user")
    boss, user = asyncio.run(go())
    assert boss == [False] * 10 and user is True
    assert list(lim._users) == ["user:alice"]                             # the exempt user is not even tracked
    assert sio.sent == [("user", sio.sent[0][1])] and sio.sent[0][1].startswith("[Daily token budget used up (100 of 1 tokens)")


# ── security ────────────────────────────────────────────────────────────────
def test_forwarded_for_is_believed_only_from_a_trusted_proxy(clock, monkeypatch):
    spoof = "198.51.100.77"
    assert quota.client_address(environ("203.0.113.5", x_forwarded_for=spoof)) == "203.0.113.5"       # direct client: ignored
    assert quota.client_address(environ("127.0.0.1", x_forwarded_for="198.51.100.9")) == "198.51.100.9"
    # a client-supplied entry is to the LEFT of the one the proxy appended; the rightmost untrusted hop wins
    assert quota.client_address(environ("127.0.0.1", x_forwarded_for=f"{spoof}, 198.51.100.9")) == "198.51.100.9"
    monkeypatch.setattr(identity, "TRUSTED_PROXIES", "127.0.0.1,10.0.0.0/8")
    assert quota.client_address(environ("127.0.0.1", x_forwarded_for=f"{spoof}, 198.51.100.9, 10.0.0.2")) == "198.51.100.9"
    assert quota.client_address(environ("127.0.0.1", x_forwarded_for="10.0.0.3, 10.0.0.2")) == "127.0.0.1"   # all proxies
    for junk in ("", "   ", "not-an-ip", "198.51.100.9; drop", "1.2.3.4\n5.6.7.8", ",,,", "x" * 5000, "999.1.1.1"):
        assert quota.client_address(environ("127.0.0.1", x_forwarded_for=junk)) == "127.0.0.1"
    assert quota.client_address(environ("127.0.0.1", x_forwarded_for=", ".join(["127.0.0.1"] * 5000))) == "127.0.0.1"


def test_identity_header_from_an_untrusted_peer_buys_nothing(clock, monkeypatch):
    lim = limits(monkeypatch, clock, per_minute=1)
    monkeypatch.setattr(quota, "EXEMPT_GROUPS", frozenset({"admins"}))
    forged = environ("203.0.113.5", x_forwarded_user="root", x_forwarded_groups="admins", x_forwarded_for="198.51.100.1")
    assert quota.caller(forged) == "addr:203.0.113.5"                     # not exempt, not "root", not the forged address
    sio = FakeSio({"s": forged})
    assert asyncio.run(quota.blocked(sio, "s")) is False and asyncio.run(quota.blocked(sio, "s")) is True
    assert list(lim._users) == ["addr:203.0.113.5"]


def test_underscore_spelled_headers_are_not_merged_into_the_proxy_headers(clock, monkeypatch):
    """engineio turns '-' into '_' when it builds HTTP_* keys, so a client's own X_Forwarded_* header lands in the
    same key as the one the proxy set. A proxy replaces only the hyphen spelling, so those keys must not be used."""
    limits(monkeypatch, clock, per_minute=1)
    monkeypatch.setattr(quota, "EXEMPT_GROUPS", frozenset({"admins"}))
    env = environ("127.0.0.1", x_forwarded_user="alice", x_forwarded_groups="staff", x_forwarded_for="198.51.100.9")
    env["asgi.scope"]["headers"] += [(b"x_forwarded_user", b"mallory"), (b"x_forwarded_groups", b"admins"), (b"x_forwarded_for", b"192.0.2.66")]
    env.update(HTTP_X_FORWARDED_USER="alice,mallory", HTTP_X_FORWARDED_GROUPS="staff,admins", HTTP_X_FORWARDED_FOR="198.51.100.9,192.0.2.66")
    assert quota.caller(env) == "user:alice"                              # not exempt, not a made-up name with a fresh budget
    assert quota.client_address(env) == "198.51.100.9"                    # not the address the client asked for
    sio = FakeSio({"s": env})
    assert asyncio.run(quota.blocked(sio, "s")) is False and asyncio.run(quota.blocked(sio, "s")) is True
    for junk in (None, "x", [None, 7, (b"x-forwarded-for",), ("x-forwarded-for", "192.0.2.66"), (b"x-forwarded-for", None)]):
        env["asgi.scope"]["headers"] = junk                               # a scope that is not what ASGI promises: no exception
        assert quota.caller(env) == "addr:127.0.0.1"


def test_underscore_headers_through_the_real_engineio_translation(clock, monkeypatch):
    asgi = pytest.importorskip("engineio.async_drivers.asgi")
    monkeypatch.setattr(quota, "EXEMPT_GROUPS", frozenset({"admins"}))
    scope = {"type": "http", "path": "/socket.io/", "method": "GET", "query_string": b"", "client": ("127.0.0.1", 40000),
             "headers": [(b"x-forwarded-for", b"203.0.113.7"), (b"x-forwarded-for", b"198.51.100.9"), (b"x-forwarded-user", b"alice"),
                         (b"x_forwarded_for", b"192.0.2.66"), (b"x_forwarded_groups", b"admins"), (b"x_forwarded_user", b"mallory")]}
    async def receive(): return {"type": "http.request", "body": b""}
    env = asyncio.run(asgi.translate_request(scope, receive, None))
    assert env["HTTP_X_FORWARDED_GROUPS"] == "admins" and env["HTTP_X_FORWARDED_USER"] == "alice,mallory"   # what must not be read
    assert quota.caller(env) == "user:alice"
    assert quota.client_address(env) == "198.51.100.9"                    # two real X-Forwarded-For lines still join in order


def test_user_and_address_keys_cannot_collide(clock):
    assert quota.caller(environ("127.0.0.1", x_forwarded_user="addr:203.0.113.5")) == "user:addr:203.0.113.5"
    assert quota.caller(environ("203.0.113.5")) == "addr:203.0.113.5"


@pytest.mark.parametrize("name", ["*", "llama3*", "?", "[", "llama3:8b\n", " llama3:8b", "llama3:8b\x00", "../llama3:8b",
                                  "LLAMA3:8B", "x" * 100_000, "", None, 0, True, 3.5, b"llama3:8b", ["llama3:8b"],
                                  {"id": "llama3:8b"}, ("llama3:8b",)])
def test_hostile_model_names_are_refused_without_error(clock, monkeypatch, name):
    monkeypatch.setattr(quota, "MODEL_ALLOW", ("llama3:8b", "gpt-?"))
    assert quota.model_allowed(name) is False
    assert name not in quota.allowed_models(MODELS)


def test_memory_stays_bounded_under_100k_distinct_keys():
    c = Clock(); lim = quota.Limits(per_minute=5, tokens_per_day=1000, images_per_day=5, clock=c)
    t0 = time.perf_counter()
    for i in range(100_000):                                              # a client cycling identities / addresses
        lim.check(f"addr:10.{i >> 16 & 255}.{i >> 8 & 255}.{i & 255}"); c.t += 0.001
    assert time.perf_counter() - t0 < 5.0
    assert len(lim) == quota.MAX_USERS == 10_000
    small = quota.Limits(per_minute=5, clock=c, max_users=3)
    for key in "abcd":
        small.check(key)
    assert list(small._users) == ["b", "c", "d"]                          # least recently seen goes first
    small.check("b"); small.check("e"); assert list(small._users) == ["d", "b", "e"]


def test_idle_users_are_evicted_after_the_day_rolls_over():
    c = Clock(); lim = quota.Limits(per_minute=5, tokens_per_day=1000, clock=c)
    for i in range(500):
        lim.add_tokens(f"user:{i}", 10)
    c.t += 3600; lim.check("user:new"); assert len(lim) == 501            # same UTC day: daily counts are still needed
    c.t += DAY_AND_A_BIT; lim.check("user:newer")
    assert list(lim._users) == ["user:newer"]                             # yesterday's idle callers are gone


DAY_AND_A_BIT = 86400 + 61


def test_a_blocked_user_cannot_reset_themselves_by_reconnecting(clock, monkeypatch):
    limits(monkeypatch, clock, per_minute=1)
    sio = FakeSio({f"sid{i}": environ("127.0.0.1", x_forwarded_user="alice") for i in range(5)})
    async def go(): return [await quota.blocked(sio, f"sid{i}") for i in range(5)]
    assert asyncio.run(go()) == [False, True, True, True, True]           # keyed on the user, not the socket session


# ── performance ─────────────────────────────────────────────────────────────
def test_10k_checks_under_half_a_second(clock, monkeypatch):
    lim = quota.Limits(per_minute=60, tokens_per_day=10**9, images_per_day=10, clock=clock)
    t0 = time.perf_counter()
    for i in range(10_000):
        lim.check(f"user:{i % 50}")
    assert time.perf_counter() - t0 < 0.5
    limits(monkeypatch, clock, per_minute=60)
    sio = FakeSio({"s": environ("127.0.0.1", x_forwarded_user="alice", x_forwarded_for="198.51.100.9")})
    async def go():
        for _ in range(10_000):
            await quota.blocked(sio, "s")                                 # the whole hook: identity, key, bucket, message
    t0 = time.perf_counter(); asyncio.run(go()); assert time.perf_counter() - t0 < 2.0
    assert len(sio.sent) == 10_000 - 60


def test_hook_is_a_cheap_noop_when_off(clock):
    class Untouchable:
        def __getattr__(self, name): raise AssertionError(f"the idle hook touched sio.{name}")
    sio, stream = Untouchable(), [_chunk("text")]
    async def go():
        for _ in range(10_000):
            assert await quota.blocked(sio, "s") is False and await quota.blocked(sio, "s", "image") is False
            assert quota.metered(sio, "s", stream, []) is stream            # the reply stream is handed back unwrapped
    t0 = time.perf_counter(); asyncio.run(go()); assert time.perf_counter() - t0 < 0.5
    assert len(quota.LIMITS) == 0 and quota.model_allowed("anything") is True


# ── retry / resilience (no external calls: prove it fails safe and never raises) ──
def test_counters_are_exact_under_threads():
    c = Clock(); lim = quota.Limits(per_minute=500, tokens_per_day=10**9, clock=c)
    allowed, start = [], threading.Barrier(8)
    def work():
        start.wait(); mine = 0
        for _ in range(1000):
            mine += lim.check("shared") == ""; lim.add_tokens("shared", 3); lim.check(f"t{threading.get_ident()}")
        allowed.append(mine)
    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert sum(allowed) == 500                                            # frozen clock: exactly the bucket, no more
    assert lim._users["shared"].tokens == 8 * 1000 * 3


def test_counters_are_exact_under_concurrent_tasks_and_worker_threads(clock, monkeypatch):
    limits(monkeypatch, clock, per_minute=50)
    sio = FakeSio({"s": environ("127.0.0.1", x_forwarded_user="alice")})
    async def go():
        on_loop = [quota.blocked(sio, "s") for _ in range(100)]
        off_loop = [asyncio.to_thread(quota.LIMITS.check, "user:alice") for _ in range(100)]
        return await asyncio.gather(*on_loop), await asyncio.gather(*off_loop)
    on_loop, off_loop = asyncio.run(go())
    assert on_loop.count(False) + off_loop.count("") == 50


@pytest.mark.parametrize("env", [None, {}, "junk", 7, {"asgi.scope": None}, {"asgi.scope": {"client": None}},
                                 {"asgi.scope": {"client": ()}}, {"REMOTE_ADDR": "not-an-ip"}, {"REMOTE_ADDR": ""},
                                 {"asgi.scope": {"client": (None, 1)}}, {"asgi.scope": {"client": ("127.0.0.1", 1)}, "HTTP_X_FORWARDED_FOR": 99}])
def test_unusable_environ_fails_closed_into_one_shared_bucket(clock, monkeypatch, env):
    limits(monkeypatch, clock, per_minute=1, tokens_per_day=50)
    sio = FakeSio({"s": env})
    spend(sio, "s", "not a list", object(), usage=object())  # garbage in: no exception
    assert asyncio.run(quota.blocked(sio, "s")) is False
    assert asyncio.run(quota.blocked(sio, "s")) is True                   # still limited, never waved through
    assert all(k in ("addr:unknown", "addr:127.0.0.1") for k in quota.LIMITS._users)


def test_refusal_stands_even_if_the_notice_cannot_be_delivered(clock, monkeypatch):
    limits(monkeypatch, clock, per_minute=1)
    class DeadSocket(FakeSio):
        async def emit(self, *a, **k): raise ConnectionError("client went away")
    sio = DeadSocket({"s": environ()})
    assert asyncio.run(quota.blocked(sio, "s")) is False
    with pytest.raises(ConnectionError):                                  # the handler stops here: nothing reaches the LLM
        asyncio.run(quota.blocked(sio, "s"))


# ── integration (the real routes module) ────────────────────────────────────
def _routes():
    for dep in ("pandas", "pypandoc", "pypdf", "weaviate", "bs4", "aiohttp", "PIL", "pillow_heif", "slowapi", "socketio"):
        pytest.importorskip(dep)
    from app.api import routes
    return routes


@pytest.fixture
def chat(clock, monkeypatch):
    """routes with a captured sio.emit, a fake model list, and join(sid, peer, **headers) to add a session."""
    routes = _routes()
    from app.core import llm
    ns = SimpleNamespace(routes=routes, sent=[], environs={}, clock=clock)
    async def emit(event, data=None, room=None): ns.sent.append((event, data))
    monkeypatch.setattr(routes.sio, "emit", emit)
    monkeypatch.setattr(routes.sio, "get_environ", lambda sid, namespace=None: ns.environs.get(sid))
    monkeypatch.setattr(routes, "get_models", lambda: list(MODELS))
    monkeypatch.setattr(llm, "get_models", lambda: list(MODELS))
    monkeypatch.setattr(llm, "resident_models", lambda ttl=5.0: None)
    monkeypatch.setattr(llm, "KEEP_ALIVE", None)
    def join(sid, peer="203.0.113.5", model="llama3:8b", **headers):
        ns.environs[sid] = environ(peer, **headers)
        monkeypatch.setitem(routes.client, sid, {
            "context": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
            "prompt": "", "visible": True, "remember": True, "intent": False, "rag_only": False, "image_data": "", "model": model})
        return routes.client[sid]
    ns.join = join
    ns.notes = lambda: [d["update"] for e, d in ns.sent if d.get("voice") == "user"]
    return ns


def test_models_routes_offer_only_allowed_models(chat, monkeypatch):
    from fastapi.testclient import TestClient
    with TestClient(chat.routes.app) as c:
        assert c.get("/models").json() == MODELS                          # no policy: the full list, as before
        assert [d["id"] for d in c.get("/models/detail").json()] == sorted(MODELS)
        monkeypatch.setattr(quota, "MODEL_ALLOW", ("llama3*",))
        assert c.get("/models").json() == ["llama3:8b", "llama3.2:3b"]
        assert c.get("/models/detail").json() == [{"id": "llama3.2:3b", "resident": None}, {"id": "llama3:8b", "resident": None}]
        monkeypatch.setattr(quota, "MODEL_ALLOW", ("no-such-model",))
        assert c.get("/models").json() == [] and c.get("/models/detail").json() == []


def test_socket_model_event_cannot_bypass_the_filtered_list(chat, monkeypatch):
    """The browser only offers allowed models, but a client can emit 'model' with any name it likes."""
    session = chat.join("s1")
    monkeypatch.setattr(quota, "MODEL_ALLOW", ("llama3*",))
    for hostile in ("gpt-big", "Llama3:8B", "*", "llama3*", ["gpt-big"], {"id": "gpt-big"}, None, 7, "gpt-big\n"):
        asyncio.run(chat.routes.change_model("s1", hostile))
        assert session["model"] == "llama3:8b", f"switched to {hostile!r}"
    assert "Model not found: gpt-big" in chat.notes() and not any("Model changed" in n for n in chat.notes())
    asyncio.run(chat.routes.change_model("s1", "llama3.2:3b"))            # an allowed model still works
    assert session["model"] == "llama3.2:3b" and "[Model changed to llama3.2:3b]" in chat.notes()


def test_model_command_refuses_and_lists_only_allowed_models(chat, monkeypatch):
    session = chat.join("s1")
    monkeypatch.setattr(quota, "MODEL_ALLOW", ("llama3*",))
    for cmd in ("/model gpt-big", "/model GPT-BIG", "/model Llama3:8B", "/model *", "/model llama3*"):
        asyncio.run(chat.routes.handle_message("s1", {"prompt": cmd, "show": True}))
        assert session["model"] == "llama3:8b", cmd
    assert "[Model gpt-big not found]" in chat.notes()
    asyncio.run(chat.routes.handle_message("s1", {"prompt": "/model list", "show": True}))
    assert "llama3.2:3b" in chat.notes()[-1] and "gpt-big" not in chat.notes()[-1] and "Llama3:8B" not in chat.notes()[-1]
    asyncio.run(chat.routes.handle_message("s1", {"prompt": "/model llama3.2:3b", "show": True}))
    assert session["model"] == "llama3.2:3b"
    from app.core import llm
    monkeypatch.setattr(llm, "resident_models", lambda ttl=5.0: {"gpt-big:latest"})     # an Ollama backend: the list with ● / ○ marks
    asyncio.run(chat.routes.handle_message("s1", {"prompt": "/model list", "show": True}))
    assert "○ llama3:8b" in chat.notes()[-1] and "gpt-big" not in chat.notes()[-1] and "Llama3:8B" not in chat.notes()[-1]


def test_message_over_the_rate_limit_never_reaches_the_llm_and_keeps_the_conversation(chat, monkeypatch):
    limits(monkeypatch, chat.clock, per_minute=2)
    alice, bob = chat.join("a", "127.0.0.1", x_forwarded_user="alice"), chat.join("b", "127.0.0.1", x_forwarded_user="bob")
    before = [dict(turn) for turn in alice["context"]]
    send = lambda sid, text: asyncio.run(chat.routes.handle_message(sid, {"prompt": text, "show": True}))
    assert send("a", "one") == {"status": "Message received"} and alice["prompt"] == "one"
    alice["prompt"] = ""                                                  # (the send_update loop would have consumed it)
    assert send("a", "two") == {"status": "Message received"}; alice["prompt"] = ""
    chat.sent.clear()
    for text in ("three", "/reset", "/news", "https://example.invalid/", "{start}"):   # every way in is counted
        assert send("a", text) == {"status": "Quota exceeded"}
    assert alice["prompt"] == "" and alice["context"] == before           # nothing queued for the LLM, nothing forgotten
    assert len(chat.sent) == 5 and all(n.startswith("[Slow down: the limit is 2 messages per minute. Try again in 30 seconds.")
                                       for n in chat.notes())
    assert send("b", "hello") == {"status": "Message received"} and bob["prompt"] == "hello"   # bob is unaffected
    chat.clock.t += 30
    assert send("a", "four") == {"status": "Message received"} and alice["prompt"] == "four"


def test_image_limit_stops_before_the_generator_is_called(chat, monkeypatch):
    from PIL import Image
    limits(monkeypatch, chat.clock, images_per_day=1)
    buf = io.BytesIO(); Image.new("RGB", (4, 4)).save(buf, format="PNG")
    calls = []
    class Generator:
        async def generate(self, prompt, **kw):
            calls.append(prompt); return base64.b64encode(buf.getvalue()).decode()
    monkeypatch.setattr(chat.routes, "get_image_generator", Generator)
    session = chat.join("s1")
    send = lambda text: asyncio.run(chat.routes.handle_message("s1", {"prompt": text, "show": True}))
    send("/image a red kite"); assert calls == ["a red kite"] and "[Image Generated]" in chat.notes()
    session["prompt"] = ""
    send("/image a blue kite")
    assert calls == ["a red kite"] and session["prompt"] == ""
    assert chat.notes()[-1].startswith("[Daily image limit reached (1 per day). It resets at 00:00 UTC, in 16h 00m.")
    send("/image"); send("/image edit"); assert calls == ["a red kite"]   # usage errors are not charged
    chat.clock.t += 16 * 3600
    send("/image a green kite"); assert calls == ["a red kite", "a green kite"]


def test_disconnecting_mid_reply_does_not_avoid_the_token_charge(chat, monkeypatch):
    """The real send loop. The session is removed while the reply streams, as handle_disconnect does when the
    browser tab closes; the loop then dies on the missing session, and the part that was generated is charged."""
    lim = limits(monkeypatch, chat.clock, tokens_per_day=1000)
    routes = chat.routes
    chat.environs["gone"] = environ("127.0.0.1", x_forwarded_user="alice")
    def stream(sid):
        yield _chunk("y" * 200)
        routes.client.pop(sid)                                            # handle_disconnect
        chat.environs.pop(sid)
        yield _chunk("y" * 200)
        yield _chunk("never read")
    async def fake_ask(prompt, sid=None, sio=None):
        routes.client[sid]["context"].append({"role": "user", "content": prompt}); return stream(sid)
    monkeypatch.setattr(routes, "ask", fake_ask)
    async def go():
        await routes.handle_connect("gone", {})
        routes.client["gone"].update(cot=False, think=False, context=[], prompt="x" * 400)
        for _ in range(100):
            if "user:alice" in lim._users and "gone" not in routes.client: return
            await asyncio.sleep(0.05)
    try:
        asyncio.run(go())
    finally:
        routes.client.pop("gone", None)
    assert lim._users["user:alice"].tokens == 200                         # ceil((400 + 200 + 200) / 4)


def test_inert_when_off_handlers_behave_exactly_as_before(chat, monkeypatch):
    """No quota variables set: same emits, same return values, same session state - and the hooks never
    look up who the caller is or remember anything."""
    def boom(sid, namespace=None): raise AssertionError("caller looked up while quotas are off")
    monkeypatch.setattr(chat.routes.sio, "get_environ", boom)
    session = chat.join("s1")
    run = asyncio.run
    assert run(chat.routes.handle_message("s1", {"prompt": "hello", "show": True})) == {"status": "Message received"}
    assert chat.sent == [("update", {"update": "hello", "voice": "user"})] and session["prompt"] == "hello"
    chat.sent.clear()
    assert run(chat.routes.change_model("s1", "gpt-big")) == {"status": "Model changed"} and session["model"] == "gpt-big"
    version = chat.routes.VERSION
    assert chat.sent == [("update", {"update": f"TinyLLM Chatbot {version} - gpt-big", "voice": "footer", "model": "gpt-big"}),
                         ("update", {"update": "[Model changed to gpt-big]", "voice": "user"})]
    chat.sent.clear()
    run(chat.routes.handle_message("s1", {"prompt": "/model Llama3:8B", "show": True}))
    assert session["model"] == "Llama3:8B" and chat.sent[0] == ("update", {"update": "[Model changed to Llama3:8B]", "voice": "user"})
    run(chat.routes.handle_message("s1", {"prompt": "/model list", "show": True}))
    assert chat.notes()[-1] == f"Current LLM Model: Llama3:8B\n- Available Models: {', '.join(MODELS)}\n- Usage: /model {{model_name}}"
    assert run(chat.routes.list_models()) == MODELS
    assert len(quota.LIMITS) == 0 and not quota.LIMITS.active


# ── functional (a real socket.io client against the real app on loopback) ────
def _chunk(text, usage=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))], usage=usage)


def test_end_to_end_over_a_real_socket(clock, monkeypatch):
    """Golden path: alice chats, the reply's usage is charged to her. Error paths: her next message is refused
    with the reset time and nothing is sent to the LLM; a hand-made 'model' event for a model that is not on
    the list is refused; bob, on the same proxy, is not affected."""
    routes = _routes()
    import socketio, uvicorn
    from app.core import llm
    limits(monkeypatch, clock, tokens_per_day=25)
    monkeypatch.setattr(quota, "MODEL_ALLOW", ("llama3*",))
    monkeypatch.setattr(routes, "get_models", lambda: list(MODELS))
    monkeypatch.setattr(llm, "KEEP_ALIVE", None)
    asked = []
    async def fake_ask(prompt, sid=None, sio=None):
        asked.append(prompt); routes.client[sid]["context"].append({"role": "user", "content": prompt})
        return [_chunk("Hello"), _chunk(" there", usage=SimpleNamespace(total_tokens=30))]
    monkeypatch.setattr(routes, "ask", fake_ask)

    sock = socket.socket(); sock.bind(("127.0.0.1", 0)); url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(routes.app, log_level="error", lifespan="off", timeout_graceful_shutdown=1))
    thread = threading.Thread(target=lambda: asyncio.run(server.serve(sockets=[sock])), daemon=True); thread.start()
    def wait(condition, what):
        deadline = time.time() + 5
        while not condition():
            assert time.time() < deadline, f"timed out waiting for {what}"
            time.sleep(0.02)
    wait(lambda: server.started, "the server")
    alice, bob = socketio.Client(), socketio.Client()
    got = {"alice": [], "bob": []}
    alice.on("update", lambda d: got["alice"].append(d)); bob.on("update", lambda d: got["bob"].append(d))
    try:
        alice.connect(url, headers={"X-Forwarded-User": "alice"}, transports=["polling"])
        bob.connect(url, headers={"X-Forwarded-User": "bob"}, transports=["polling"])
        session = routes.client[alice.get_sid()]
        start_model = session["model"]

        alice.call("model", "gpt-big", timeout=5)                         # not in MODEL_ALLOW, sent by hand
        assert session["model"] == start_model
        alice.call("model", "llama3.2:3b", timeout=5)
        assert session["model"] == "llama3.2:3b"

        assert alice.call("message", {"prompt": "hi there", "show": True}, timeout=5) == {"status": "Message received"}
        wait(lambda: any(d.get("voice") == "done" for d in got["alice"]), "the reply")
        assert "".join(d["update"] for d in got["alice"] if d.get("voice") == "ai") == "Hello there"
        assert quota.LIMITS._users["user:alice"].tokens == 30             # the stream's usage figure, not an estimate
        kept = [dict(turn) for turn in session["context"]]
        assert kept[-2:] == [{"role": "user", "content": "hi there"}, {"role": "assistant", "content": "Hello there"}]

        seen = len(got["alice"])
        assert alice.call("message", {"prompt": "and again", "show": True}, timeout=5) == {"status": "Quota exceeded"}
        wait(lambda: len(got["alice"]) > seen, "the refusal")
        assert got["alice"][-1] == {"voice": "user", "update": "[Daily token budget used up (30 of 25 tokens). It resets at "
                                    "00:00 UTC, in 16h 00m. Your conversation is kept.]"}
        time.sleep(0.3)                                                   # three turns of the 0.1 s send loop
        assert asked == ["hi there"] and session["prompt"] == "" and session["context"] == kept

        assert bob.call("message", {"prompt": "bob here", "show": True}, timeout=5) == {"status": "Message received"}
        wait(lambda: any(d.get("voice") == "done" for d in got["bob"]), "bob's reply")
        assert asked == ["hi there", "bob here"]

        clock.t += 16 * 3600                                              # 00:00 UTC
        got["alice"].clear()
        assert alice.call("message", {"prompt": "new day", "show": True}, timeout=5) == {"status": "Message received"}
        wait(lambda: any(d.get("voice") == "done" for d in got["alice"]), "the next day's reply")
        assert asked[-1] == "new day"
    finally:
        for c in (alice, bob):
            c.eio.disconnect(abort=True)                                  # a polite polling disconnect waits ~30 s
        server.should_exit = True; thread.join(5)


def test_estimate_is_charged_when_the_stream_has_no_usage(clock, monkeypatch):
    lim = limits(monkeypatch, clock, tokens_per_day=1000)
    sio = FakeSio({"s": environ("127.0.0.1", x_forwarded_user="alice")})
    spend(sio, "s", [{"role": "user", "content": "x" * 400}], "y" * 400, None)
    assert lim._users["user:alice"].tokens == 200


# ── frame ───────────────────────────────────────────────────────────────────
def _python(code, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("QUOTA_", "MODEL_ALLOW", "IDENTITY_", "TRUSTED_"))}
    return subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, env={**clean, **env}, capture_output=True, text=True, timeout=30)


def test_import_is_inert_and_starts_nothing():
    r = _python("import sys; from app.core import quota as q; "
                "assert not q.LIMITS.active and q.MODEL_ALLOW == () and q.EXEMPT_GROUPS == frozenset() and len(q.LIMITS) == 0; "
                "heavy = {'fastapi', 'socketio', 'uvicorn', 'openai', 'requests', 'asyncio'} & set(sys.modules); "
                "assert not heavy, heavy; print('ok')")
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_settings_are_read_from_the_environment_and_a_typo_stops_startup():
    r = _python("from app.core import quota as q; print(q.LIMITS.per_minute, q.LIMITS.tokens_per_day, q.LIMITS.images_per_day, "
                "sorted(q.EXEMPT_GROUPS), q.MODEL_ALLOW)", QUOTA_REQUESTS_PER_MINUTE="10", QUOTA_TOKENS_PER_DAY="50000",
                QUOTA_IMAGES_PER_DAY="5", QUOTA_EXEMPT_GROUPS="admins, ops", MODEL_ALLOW="llama3:8b, gpt-*")
    assert r.stdout.strip() == "10 50000 5 ['admins', 'ops'] ('llama3:8b', 'gpt-*')", r.stderr
    r = _python("from app.core import quota", QUOTA_REQUESTS_PER_MINUTE="1O")
    assert r.returncode != 0 and "QUOTA_REQUESTS_PER_MINUTE must be a whole number" in r.stderr


def test_env_vars_are_documented():
    readme = (CHATBOT / "README.md").read_text()
    for name in ("QUOTA_REQUESTS_PER_MINUTE", "QUOTA_TOKENS_PER_DAY", "QUOTA_IMAGES_PER_DAY", "QUOTA_EXEMPT_GROUPS", "MODEL_ALLOW"):
        assert f"`{name}`" in readme, name
