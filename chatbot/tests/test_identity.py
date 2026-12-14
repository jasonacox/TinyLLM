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
def test_from_request_uses_client_address(on):
    req = SimpleNamespace(headers={"x-forwarded-user": "bob"}, client=SimpleNamespace(host="127.0.0.1"))
    assert identity.from_request(req).user == "bob"
    req = SimpleNamespace(headers={"x-forwarded-user": "bob"}, client=None)
    assert identity.from_request(req) == identity.Identity()


def test_from_environ_reads_socketio_environ(on):
    env = {"HTTP_X_FORWARDED_USER": "carol", "HTTP_X_FORWARDED_GROUPS": "ops", "REMOTE_ADDR": "203.0.113.9",
           "asgi.scope": {"client": ("10.1.0.7", 5555)}}
    who = identity.from_environ(env)
    assert who.user == "carol" and who.groups == ("ops",)        # asgi.scope client wins over REMOTE_ADDR
    assert identity.from_environ({"HTTP_X_FORWARDED_USER": "carol", "REMOTE_ADDR": "203.0.113.9"}) == identity.Identity()


def test_from_environ_never_trusts_engineio_remote_addr(on):
    # engineio hard-codes REMOTE_ADDR to 127.0.0.1; without asgi.scope there is no real peer to trust
    assert identity.from_environ({"HTTP_X_FORWARDED_USER": "mallory", "REMOTE_ADDR": "127.0.0.1"}) == identity.Identity()
    env = {"HTTP_X_FORWARDED_USER": "mallory", "REMOTE_ADDR": "127.0.0.1", "asgi.scope": {"client": ("203.0.113.9", 1)}}
    assert identity.from_environ(env) == identity.Identity()


# ── functional ──────────────────────────────────────────────────────────────
def test_spoofed_request_then_proxied_request(on):
    spoof = SimpleNamespace(headers={"X-Forwarded-User": "admin"}, client=SimpleNamespace(host="198.51.100.4"))
    real = SimpleNamespace(headers={"X-Forwarded-User": "dave", "X-Forwarded-Groups": "staff"}, client=SimpleNamespace(host="::1"))
    assert not identity.from_request(spoof).authenticated
    who = identity.from_request(real)
    assert (who.user, who.groups, who.authenticated) == ("dave", ("staff",), True)


# ── frame ───────────────────────────────────────────────────────────────────
def test_module_imports_standalone_with_env():
    code = "from app.core import identity as i; print(i.enabled(), i.identify({'X-User':'z'}, '127.0.0.1').user)"
    out = subprocess.run([sys.executable, "-c", code], cwd=CHATBOT, capture_output=True, text=True, timeout=30,
                         env={"PATH": "/usr/bin:/bin", "IDENTITY_HEADER": "X-User"})
    assert out.returncode == 0 and out.stdout.split() == ["True", "z"]
