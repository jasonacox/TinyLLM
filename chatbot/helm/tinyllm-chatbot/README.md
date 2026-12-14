# TinyLLM Chatbot Helm chart

A minimal chart for running the chatbot on Kubernetes: one Deployment, a Service, a ConfigMap for the
environment variables and an optional Ingress.

```bash
# Secrets stay out of values.yaml - create them once
kubectl create secret generic chatbot-secrets \
    --from-literal=OPENAI_API_KEY=your-key --from-literal=TOKEN=your-admin-token

helm install chatbot ./chatbot/helm/tinyllm-chatbot \
    --set env.OPENAI_API_BASE=http://llm.default.svc:8000/v1 \
    --set env.LLM_MODEL=tinyllm \
    --set existingSecret=chatbot-secrets

kubectl port-forward svc/chatbot-tinyllm-chatbot 5000:5000     # then open http://localhost:5000
```

Every variable in the [chatbot README](../../README.md#environmental-variables) can be set under `env:`
(plain values) or in the Secret named by `existingSecret` (keys and tokens). `PORT` is fixed at 5000.

## Why `replicaCount: 1`

Do not raise it. The chatbot keeps each session - conversation context, selected model, pending
prompt - in a Python dict inside the process, and socket.io long-polling needs every request of a
session to land on the same pod. With two pods a browser would lose its conversation whenever a request
reached the other one, and `/alert` broadcasts would only reach the clients of one pod. The Deployment
therefore uses the `Recreate` strategy: a rollout or a pod restart drops all connected sessions and
browsers reconnect with an empty context.

Running more than one replica needs two things that do not exist yet: a shared session store, and a
socket.io message queue (for example `socketio.AsyncRedisManager`) together with sticky sessions at
the ingress. That is follow-up work, not part of this chart.

## Probes

| Probe     | Path       | Meaning |
|-----------|------------|---------|
| liveness  | `/healthz` | The process answers. No external calls. |
| readiness | `/readyz`  | The LLM backend answered `GET {OPENAI_API_BASE}/models` within the last few seconds. |

While readiness fails the pod is removed from the Service, so the chat page is unreachable when the
LLM is down. To keep serving the page instead, set `readinessProbe.httpGet.path=/healthz`.
The liveness timings are lenient on purpose: the app reads LLM responses on its event loop and can be
unresponsive for up to 30 seconds while it waits for the model.

## Metrics

Set `env.METRICS_ENABLED=true` to serve `/metrics` in Prometheus text format, and put `METRICS_TOKEN`
in the Secret to require `Authorization: Bearer <token>`. If the Ingress is enabled `/metrics` is
reachable through it, so set the token or block the path at the ingress controller.

## Security context and storage

The published image has no `USER` line and runs as root unless told otherwise. The chart runs it as
uid 10001 with a read-only root filesystem, no capabilities and no service account token, and mounts
the three paths the app writes to:

| Path                  | Used for                              | Volume |
|-----------------------|---------------------------------------|--------|
| `/tmp`                | uploads (`UPLOAD_FOLDER`), temp files | emptyDir |
| `/app/.tinyllm`       | saved prompts (`PROMPT_FILE`)         | emptyDir, or `persistence.existingClaim` |
| `/app/generated_docs` | generated PDF/Word/Excel/PowerPoint   | emptyDir |

If the image misbehaves under these settings, relax them with
`--set securityContext.readOnlyRootFilesystem=false` or by overriding `podSecurityContext`.

Requests and limits in `values.yaml` are starting points, not measurements.
