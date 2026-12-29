"""Request identity helper - categories: unit, security, performance, retry, integration, functional, frame.
Run: pytest chatbot/tests/test_identity.py -q   (offline, stdlib only)."""
import subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

import pytest

CHATBOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CHATBOT))
from app.core import identity   # noqa: E402


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(identity, "IDENTITY_HEADER", "X-Forwarded-User")
    monkeypatch.setattr(identity, "IDENTITY_GROUPS_HEADER", "X-Forwarded-Groups")
    monkeypatch.setattr(identity, "TRUSTED_PROXIES", "127.0.0.1,::1,10.1.0.0/16")


# ── unit ────────────────────────────────────────────────────────────────────
def test_off_by_default_everyone_is_anonymous(monkeypatch):
    monkeypatch.setattr(identity, "IDENTITY_HEADER", "")
    who = identity.identify({"X-Forwarded-User": "alice"}, "127.0.0.1")
    assert who == identity.Identity() and who.user == "anonymous" and not who.authenticated


def test_user_and_groups_from_trusted_proxy(on):
    who = identity.identify({"x-forwarded-user": " alice ", "X-FORWARDED-GROUPS": "eng, admins,eng,,"}, "10.1.2.3")
    assert who.user == "alice" and who.groups == ("eng", "admins") and who.authenticated


def test_missing_or_empty_header_is_anonymous(on):
    assert identity.identify({}, "127.0.0.1") == identity.Identity()
    assert identity.identify({"X-Forwarded-User": "   "}, "127.0.0.1") == identity.Identity()


# ── security ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("peer", ["203.0.113.9", "10.2.0.1", "", None, "not-an-ip", "127.0.0.1; drop", "::ffff:203.0.113.9", 2130706433, b"127.0.0.1", ("127.0.0.1", 1)])
def test_header_from_untrusted_peer_is_ignored(on, peer):
    assert identity.identify({"X-Forwarded-User": "admin", "X-Forwarded-Groups": "admins"}, peer) == identity.Identity()


def test_ipv4_mapped_trusted_peer_is_trusted(on):
    assert identity.identify({"X-Forwarded-User": "alice"}, "::ffff:127.0.0.1").user == "alice"


@pytest.mark.parametrize("name", ["a\nb", "a\x00b", "x" * 257, "\x7f", 42, None])
def test_hostile_names_are_rejected(on, name):
    assert identity.identify({"X-Forwarded-User": name}, "127.0.0.1") == identity.Identity()


def test_bad_trusted_proxies_entry_trusts_nobody(on, monkeypatch):
    monkeypatch.setattr(identity, "TRUSTED_PROXIES", "everyone, 999.1.1.1/8, ")
    assert identity.identify({"X-Forwarded-User": "alice"}, "127.0.0.1") == identity.Identity()


def test_hostile_groups_are_dropped_not_fatal(on):
    who = identity.identify({"X-Forwarded-User": "alice", "X-Forwarded-Groups": "ok,bad\x01group," + "g" * 300}, "127.0.0.1")
    assert who.user == "alice" and who.groups == ("ok",)


# ── performance ─────────────────────────────────────────────────────────────
def test_ten_thousand_lookups_are_fast(on):
    headers = {"X-Forwarded-User": "alice", "X-Forwarded-Groups": "a,b,c"}
    start = time.perf_counter()
    for _ in range(10_000):
        identity.identify(headers, "10.1.9.9")
    assert time.perf_counter() - start < 2.0


# ── retry (no external calls: the helper must fail closed, never raise) ──────
@pytest.mark.parametrize("headers", [{}, {"X-Forwarded-User": object()}, {1: 2}])
def test_never_raises_and_fails_closed(on, headers):
    for _ in range(3):
        assert identity.identify(headers, "127.0.0.1") == identity.Identity()


# ── integration ─────────────────────────────────────────────────────────────
def scope(headers, peer="127.0.0.1"):
    return {"headers": [(k.lower().encode(), v if isinstance(v, bytes) else v.encode()) for k, v in headers],
            "client": (peer, 40000) if peer else None}


def test_from_request_and_from_environ_agree_on_the_same_bytes(on):
    raw = scope([("X-Forwarded-User", "José"), ("X-Forwarded-Groups", "ops,café")])
    by_http = identity.from_request(SimpleNamespace(scope=raw))
    by_socket = identity.from_environ({"asgi.scope": raw, "HTTP_X_FORWARDED_USER": "ignored", "REMOTE_ADDR": "127.0.0.1"})
    assert by_http == by_socket and by_http.user == "José" and by_http.groups == ("ops", "café")


def test_no_client_or_no_scope_is_anonymous(on):
    assert identity.from_request(SimpleNamespace(scope=scope([("X-Forwarded-User", "bob")], peer=None))) == identity.Identity()
    assert identity.from_environ({"HTTP_X_FORWARDED_USER": "carol", "REMOTE_ADDR": "203.0.113.9"}) == identity.Identity()
    assert identity.from_scope(None) == identity.Identity()


def test_from_environ_never_trusts_engineio_remote_addr(on):
    # engineio hard-codes REMOTE_ADDR to 127.0.0.1; without asgi.scope there is no real peer to trust
    assert identity.from_environ({"HTTP_X_FORWARDED_USER": "mallory", "REMOTE_ADDR": "127.0.0.1"}) == identity.Identity()
    env = {"REMOTE_ADDR": "127.0.0.1", "asgi.scope": scope([("X-Forwarded-User", "mallory")], peer="203.0.113.9")}
    assert identity.from_environ(env) == identity.Identity()


def test_header_sent_twice_is_believed_by_neither_path(on):
    twice = scope([("X-Forwarded-User", "victim"), ("X-Forwarded-User", "mallory")])
    assert identity.from_scope(twice) == identity.Identity()
    groups_twice = scope([("X-Forwarded-User", "alice"), ("X-Forwarded-Groups", "staff"), ("x-forwarded-groups", "admins")])
    assert identity.from_scope(groups_twice) == identity.Identity()
    assert identity.identify({"X-Forwarded-User": "victim,mallory"}, "127.0.0.1") == identity.Identity()


def test_underscore_spelling_cannot_add_groups_or_rename_the_user(on):
    # engineio folds X_Forwarded_Groups into the same HTTP_* key as X-Forwarded-Groups; the ASGI scope does not
    raw = scope([("X-Forwarded-User", "alice"), ("X-Forwarded-Groups", "users"), ("X_Forwarded_Groups", "admins"), ("X_Forwarded_User", "root")])
    env = {"asgi.scope": raw, "HTTP_X_FORWARDED_GROUPS": "admins,users", "HTTP_X_FORWARDED_USER": "root,alice"}
    who = identity.from_environ(env)
    assert (who.user, who.groups) == ("alice", ("users",))


def test_header_that_is_not_utf8_is_ignored(on):
    assert identity.from_scope(scope([("X-Forwarded-User", b"Jos\xe9")])) == identity.Identity()


@pytest.mark.parametrize("headers", [
    [("X-Forwarded-User", "root"), ("X-Forwarded-User", b"Jos\xe9")],          # the client's copy, then the proxy's
    [("X-Forwarded-User", b"Jos\xe9"), ("X-Forwarded-User", "root")],
    [("X-Forwarded-User", "root"), ("X-FORWARDED-USER", b"\xff")],
    [("X-Forwarded-User", "alice"), ("X-Forwarded-Groups", "admins"), ("X-Forwarded-Groups", b"caf\xe9")],
    [("X-Forwarded-User", "alice"), ("X-Forwarded-Groups", b"caf\xe9"), ("X-Forwarded-Groups", "admins")],
    [("X-Forwarded-User", "alice"), ("X-Forwarded-Groups", b"staff,\xff")]])
def test_undecodable_identity_or_groups_header_is_not_signed_in(on, headers):
    # dropping the copy that is not UTF-8 would leave the other one looking like the only one
    assert identity.from_scope(scope(headers)) == identity.Identity()
    raw = scope(headers)
    raw["headers"] = [(k.upper(), v) for k, v in raw["headers"]]               # whatever the case of the name
    assert identity.from_scope(raw) == identity.Identity()


def test_undecodable_unrelated_header_does_not_sign_anyone_out(on):
    who = identity.from_scope(scope([("X-Forwarded-User", "alice"), ("Cookie", b"\xff"), ("X-Forwarded-Userx", b"\xff")]))
    assert who.user == "alice" and who.authenticated


# ── functional ──────────────────────────────────────────────────────────────
def test_spoofed_request_then_proxied_request(on):
    spoof = SimpleNamespace(scope=scope([("X-Forwarded-User", "admin")], peer="198.51.100.4"))
    real = SimpleNamespace(scope=scope([("X-Forwarded-User", "dave"), ("X-Forwarded-Groups", "staff")], peer="::1"))
    assert not identity.from_request(spoof).authenticated
    who = identity.from_request(real)
    assert (who.user, who.groups, who.authenticated) == ("dave", ("staff",), True)


# ── frame ───────────────────────────────────────────────────────────────────
def test_module_imports_standalone_with_env():
    code = "from app.core import identity as i; print(i.enabled(), i.identify({'X-User':'z'}, '127.0.0.1').user)"
    out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, capture_output=True, text=True, timeout=30,
                         env={"PATH": "/usr/bin:/bin", "IDENTITY_HEADER": "X-User"})
    assert out.returncode == 0 and out.stdout.split() == ["True", "z"]
