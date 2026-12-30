# TinyLLM Router — keep models resident, route to the warm one

Two small tools for running TinyLLM across more than one local LLM server without paying a model
load on every turn.

| Tool | What it does |
|------|--------------|
| `tinyrouter.py` | OpenAI-compatible front door (`/v1/chat/completions`, `/v1/embeddings`, `/v1/models`). Pools of backends; health-checked; prefers backends where the model is **resident** (Ollama `/api/ps`); least-loaded within that; fails over on an error, a timeout, a missing model (404) or a busy server (429); per-backend inflight cap; streaming passthrough. |
| `warm.py` | Reads a placement (which models live on which Ollama server) and re-asserts `keep_alive=-1` for each — loads cold ones, pins warm ones. Run from cron every 10 minutes. `--status` shows loaded / missing / unpinned per server. |

## The problem these solve

A chat turn on a home cluster is often slow not because of generation but because of a **model load**:

- Ollama unloads idle models after **5 minutes** (`OLLAMA_KEEP_ALIVE` default `5m`).
- Ollama keeps at most **3 models loaded** by default (`OLLAMA_MAX_LOADED_MODELS`), evicting the oldest.
- Models load with their **full default context** (Qwen3 family: 262,144 tokens). The KV cache for that
  context is counted up front, so an 18 GB model is "predicted" at 29 GiB and evicts its neighbours —
  `sched.go: model predicted to exceed available memory, evicting` in the Ollama log.
- A client that picks "the fastest-pinging server" lands on a different box each turn, usually one
  where the model just went cold.

Measured on an 8-node Apple Silicon + Linux fleet before/after: chat time-to-first-token p50 **31.8 s → ~9 s**,
with the remaining time being prompt prefill, not loading.

## Setup

```bash
pip install -r router/requirements.txt
cp router/router.yaml.example router/router.yaml        # pools -> backends
cp router/placement.yaml.example router/placement.yaml  # what to keep resident where
python3 router/warm.py --status                         # see what is loaded now
python3 router/warm.py                                  # pin the placement
python3 router/tinyrouter.py                            # listens on 127.0.0.1:8000
```

Point the chatbot at the router: `OPENAI_API_BASE=http://<router>:8000/v1 LLM_MODEL=chat`.

> **Security:** the router has **no authentication**, so by default it listens only on `127.0.0.1`. To reach it from
> other machines, or from a container that can't reach the host's loopback, start it with
> `HOST=0.0.0.0 python3 router/tinyrouter.py` and keep it behind your LAN/firewall. It never forwards the client's
> `Authorization` header to backends.

Cron (every 10 minutes keeps the placement true across Ollama restarts). `warm.py` needs PyYAML, so run it
with an interpreter that has `router/requirements.txt` installed — the system `python3` often does not:

```
*/10 * * * * /path/to/venv/bin/python3 /path/to/TinyLLM/router/warm.py >> /var/log/tinyllm-warm.log 2>&1
```

## Router options

Top level of `router.yaml`, all optional:

| Option | Default | What it does |
|--------|---------|--------------|
| `health_interval` | `15` | Seconds between health sweeps. A `kind: ollama` backend is healthy only if `/api/tags` lists its model. |
| `request_timeout` | `120` | Seconds allowed per backend attempt. |
| `queue_timeout` | `0` | When every healthy backend for a request is at its `max_inflight`, wait up to this many seconds for a slot before answering 503. `0` fails fast. A failover never waits. |
| `keep_alive` | unset | e.g. `-1` or `30m`. On each health sweep the router re-pins models that are **already resident** on `kind: ollama` backends with a native `/api/generate` (or `/api/embed` for embedding models). It is not added to the requests the router forwards: Ollama's `/v1` endpoint ignores a body `keep_alive`. A cold model is never loaded this way, and `kind: openai` backends are never pinned. Use `warm.py` to load a placement. |

A backend listed in more than one pool (same `url` and `model`) is one backend: its `max_inflight` is counted
once across those pools, and the first listing's `max_inflight` applies.

**Reload without a restart:** `kill -HUP <router pid>` re-reads `router.yaml`. Backends that stay keep their
live state, new ones are health-checked straight away, removed ones finish their in-flight requests. A config
that fails to load is logged and ignored. Not available on Windows.

## Per-server Ollama settings

Set these in the Ollama service environment (systemd drop-in on Linux; the LaunchDaemon/LaunchAgent
plist `EnvironmentVariables` on macOS — the Ollama.app menu-bar version does not read them reliably,
use the plain `ollama serve` binary as a service):

| Variable | Why | Suggested |
|----------|-----|-----------|
| `OLLAMA_KEEP_ALIVE=-1` | never unload on idle | always |
| `OLLAMA_MAX_LOADED_MODELS=N` | how many stay resident | 3 on 16–32 GB, more on big boxes (8 on 512 GB) |
| `OLLAMA_CONTEXT_LENGTH=N` | caps the KV cache reservation; the single biggest memory lever | 8192 on 16 GB, 16384 on 24–32 GB, 32768 on 64 GB+ |
| `OLLAMA_NUM_PARALLEL=N` | concurrent requests per model (each multiplies KV memory) | 1–2 |

A request that asks for a different `num_ctx` than the server default spawns a **new runner** — that is a
reload. Keep clients on the server default.

### Apple Silicon notes

Unified memory is shared by the OS, Ollama and anything else (an MLX server, a browser). Ollama's
"available" estimate is ~75% of RAM minus what other processes hold, so pin conservatively on 16 GB
machines (one 3B + one 8B at 8k context is comfortable; two 8Bs are not). The M-series Ultra/Max
machines can hold a whole fleet's worth of models — put the big and the persona models there and
route to it first (hardware order, not ping order: a fast ping from a small box does not mean fast
prefill).

## Endpoints

- `POST /v1/chat/completions` — OpenAI format; `model` is a pool name or an exact model. Streams if `stream: true`.
- `POST /v1/embeddings` — same pool, residency and failover routing, for embedding models. Never streams.
- `GET /v1/models` — pools and models with `resident` / `healthy` flags, so pickers can prefer warm ones.
- `GET /health` — `{ok, backends, healthy, resident}`.
- `GET /pools` — full per-backend state (inflight, latency EMA, last error).
- `GET /metrics` — the same per-backend state in Prometheus text format (`tinyrouter_backend_*`).

A body that is not a JSON object gets a 400. If every backend refuses a request with 404 or 429, the client
gets that reply; if they all fail any other way, a 503.

## Tests

```bash
pip install -r router/requirements-test.txt
pytest router/tests -q
```

The tests spin up a fake Ollama server in-process; nothing touches a real model.
