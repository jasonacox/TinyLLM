"""
ChatBot - Operations: health checks and Prometheus metrics

GET /healthz  - liveness: the process answers. No external calls.
GET /readyz   - readiness: the LLM backend answered GET {OPENAI_API_BASE}/models recently.
                The probe runs on a worker thread, is bounded by a timeout and is cached
                for a few seconds, so a probe storm never reaches the backend.
GET /metrics  - Prometheus text exposition format, written with the standard library.
                Only registered when METRICS_ENABLED=true; optional METRICS_TOKEN bearer.

Author: Jordan Koch
14 Dec 2026
github.com/jasonacox/TinyLLM
"""

# Imports
import asyncio
import hmac
import os
import time
import requests
from fastapi import Request
from fastapi.responses import JSONResponse, Response
from app.core.config import (client, stats, API_KEY, API_BASE, VERSION, log)

# Settings
METRICS_ENABLED = os.environ.get("METRICS_ENABLED", "false").lower() == "true"  # Serve GET /metrics
METRICS_TOKEN = os.environ.get("METRICS_TOKEN", "")                            # Optional - bearer token required to read /metrics

READY_TTL = 5.0             # Seconds a readiness result (good or bad) is reused
READY_TIMEOUT = 2.0         # Seconds allowed for connect, and again for the response headers
MAX_MODEL_LABELS = 20       # Distinct model label values kept; later ones are counted as "other"
MAX_LABEL_LENGTH = 64       # Model names are cut to this before use as a label value
BUCKETS = (0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)    # Seconds, for the LLM stream histogram
PREFIX = "tinyllm_chatbot_"

# Globals
_READY = {"ts": float("-inf"), "ok": False, "reason": "not_checked", "busy": False}
_MODELS = {}                # label -> [count per bucket..., +Inf count, seconds sum, chunks]
_COUNTS = {"messages": 0}

#
# Health
#

def _probe():
    """Blocking readiness probe - worker thread only. Records the result; never raises."""
    ok, reason = False, "llm_unreachable"
    try:
        r = requests.get(f"{API_BASE.rstrip('/')}/models", headers={"Authorization": f"Bearer {API_KEY}"},
                         timeout=READY_TIMEOUT, stream=True)        # stream: status line only, body is not read
        r.close()
        ok = 200 <= r.status_code < 300
        reason = "" if ok else "llm_http_error"
    except requests.Timeout:
        reason = "llm_timeout"
    except Exception:       # refused, DNS, bad URL ... detail stays out of the response and the log
        pass
    if ok != _READY["ok"] or reason != _READY["reason"]:
        log(f"readyz: LLM backend {'ready' if ok else 'not ready - ' + reason}")
    _READY.update(ts=time.monotonic(), ok=ok, reason=reason, busy=False)

async def readiness():
    """(ready, reason). At most one probe is in flight; callers meanwhile get the last result."""
    if not _READY["busy"] and time.monotonic() - _READY["ts"] >= READY_TTL:
        _READY["busy"] = True
        try:
            await asyncio.wait_for(asyncio.to_thread(_probe), READY_TIMEOUT * 2 + 1)
        except asyncio.TimeoutError:    # the thread is still out; it clears "busy" when it returns
            _READY.update(ts=time.monotonic(), ok=False, reason="llm_timeout")
        except Exception:
            _READY.update(ts=time.monotonic(), ok=False, reason="probe_failed", busy=False)
    return _READY["ok"], _READY["reason"]

async def healthz():
    return {"status": "ok"}

async def readyz():
    ok, reason = await readiness()
    if ok:
        return {"status": "ready"}
    return JSONResponse(status_code=503, content={"status": "not ready", "reason": reason})

#
# Metrics
#

def count_message():
    """One user message arrived on the socket."""
    if METRICS_ENABLED:
        _COUNTS["messages"] += 1

def model_label(model):
    """Bounded label value for a model name: printable, cut to length, and at most
    MAX_MODEL_LABELS distinct values - a client-chosen name can never grow the series count."""
    label = "".join(c if c.isprintable() else "?" for c in str(model)[:MAX_LABEL_LENGTH])
    if label in _MODELS or len(_MODELS) < MAX_MODEL_LABELS:
        return label
    return "other"

def observe_llm(model, seconds, chunks):
    """One completed LLM response stream: duration in seconds and the chunks received."""
    if not METRICS_ENABLED:
        return
    row = _MODELS.setdefault(model_label(model), [0] * (len(BUCKETS) + 3))
    for i, bound in enumerate(BUCKETS):
        if seconds <= bound:
            row[i] += 1
    row[-3] += 1
    row[-2] += seconds
    row[-1] += chunks

def escape_label(value):
    """Escape a label value for the text exposition format (backslash, double quote, newline)."""
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

def render_metrics():
    """The current metrics as Prometheus text exposition format (version 0.0.4)."""
    out = []
    def family(name, kind, text, samples):
        out.append(f"# HELP {PREFIX}{name} {text}")
        out.append(f"# TYPE {PREFIX}{name} {kind}")
        for suffix, labels, value in samples:
            pairs = ",".join(f'{k}="{escape_label(v)}"' for k, v in labels)
            out.append(f"{PREFIX}{name}{suffix}{'{' + pairs + '}' if pairs else ''} {value}")
    family("build_info", "gauge", "Chatbot version.", [("", [("version", VERSION)], 1)])
    family("uptime_seconds", "gauge", "Seconds since the chatbot started.", [("", [], round(time.time() - stats["start_time"], 3))])
    family("sessions_active", "gauge", "Connected chat sessions.", [("", [], len(client))])
    family("messages_total", "counter", "User messages received on the socket.", [("", [], _COUNTS["messages"])])
    family("llm_requests_total", "counter", "LLM requests started, by kind.",
           [("", [("kind", kind)], stats[key]) for kind, key in (("chat", "ask"), ("helper", "ask_llm"), ("context", "ask_context"))])
    family("errors_total", "counter", "LLM API errors reported to a user.", [("", [], stats["errors"])])
    duration, chunks = [], []
    for label, row in sorted(_MODELS.items()):
        bounds = [str(b) for b in BUCKETS] + ["+Inf"]
        duration += [("_bucket", [("model", label), ("le", le)], row[i]) for i, le in enumerate(bounds)]
        duration += [("_sum", [("model", label)], round(row[-2], 6)), ("_count", [("model", label)], row[-3])]
        chunks.append(("", [("model", label)], row[-1]))
    family("llm_stream_duration_seconds", "histogram", "Seconds spent reading one LLM response stream.", duration)
    family("llm_stream_chunks_total", "counter", "Streamed chunks received from the LLM (about one token each).", chunks)
    return "\n".join(out) + "\n"

async def metrics(request: Request):
    if METRICS_TOKEN:
        given = request.headers.get("authorization", "").encode("latin-1", "replace")    # back to the bytes sent
        if not hmac.compare_digest(given, f"Bearer {METRICS_TOKEN}".encode()):
            return Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})
    return Response(render_metrics(), media_type="text/plain; version=0.0.4; charset=utf-8")

def install(app):
    """Add the routes. /metrics is not registered at all unless METRICS_ENABLED=true."""
    app.add_api_route("/healthz", healthz, methods=["GET"])
    app.add_api_route("/readyz", readyz, methods=["GET"])
    if METRICS_ENABLED:
        app.add_api_route("/metrics", metrics, methods=["GET"])
