# Lucidic AI Python SDK

`lucidicai` is the official Python observability SDK that instruments AI agents to send telemetry (sessions, events, traces) to the [Lucidic AI](https://lucidic.ai) platform for monitoring, evaluation, and optimization.

## Installation

```bash
pip install lucidicai
```

## Quick Start

```python
from lucidicai import LucidicAI
from openai import OpenAI

client = LucidicAI(
    api_key="...",          # or set LUCIDIC_API_KEY
    agent_id="...",         # or set LUCIDIC_AGENT_ID
    providers=["openai"],   # auto-instrument these providers via OpenTelemetry
)

with client.sessions.create(session_name="My Session") as session:
    openai_client = OpenAI()
    response = openai_client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": "Hello"}],
    )
    # The OpenAI call is captured automatically as an event on this session.

client.close()
```

`LucidicAI` and `Session` both support context-manager use; the session is
bound to a `contextvar` so concurrent / async work in the same context is
attributed correctly. With the default `auto_end=True`, sessions also end on
process exit if you forget to close them explicitly.

## Configuration

Constructor arguments take precedence over environment variables.

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `LUCIDIC_API_KEY` | Yes | — | API authentication key |
| `LUCIDIC_AGENT_ID` | Yes | — | Agent identifier |
| `LUCIDIC_DEBUG` | No | `false` | Debug logging |
| `LUCIDIC_VERBOSE` | No | `false` | Verbose event logging |
| `LUCIDIC_PRODUCTION` | No | `false` | Suppress SDK errors in production |
| `LUCIDIC_AUTO_END` | No | `true` | Auto-end sessions on process exit |
| `LUCIDIC_REGION` | No | `"us"` | `"us"` or `"india"` |
| `LUCIDIC_BASE_URL` | No | — | Custom API URL (overrides region) |
| `LUCIDIC_REQUIRE_BASE_URL` | No | `false` | Refuse to fall back to Lucidic SaaS (see below) |
| `LUCIDIC_WEBHOOK_SECRET` | For webhook runs | — | Eval-run webhook signing secret (comma-separated while rotating) |

### Self-hosted Lucidic (BYOC)

Without a base URL the SDK sends telemetry (prompts, outputs, tool calls) to
Lucidic SaaS at `https://backend.lucidic.ai/api`. When Lucidic runs in your own
cloud account, set the URL and turn on the guard so a missing URL fails loudly
instead of sending data out of your account:

```bash
export LUCIDIC_BASE_URL="https://lucidic.internal.example.com/api"
export LUCIDIC_REQUIRE_BASE_URL=true
```

With the guard on, the SDK raises `ValueError` at `LucidicAI(...)` (or at the
first config read on the older module-level paths) if neither `base_url=` nor
`LUCIDIC_BASE_URL` is set, or if a region (`region=` or `LUCIDIC_REGION`) is
set, since a region only selects a Lucidic SaaS URL. It raises even with
`LUCIDIC_PRODUCTION=true`, before any HTTP client exists. `true`, `1`, `yes`
and `on` turn it on; `false`, `0`, `no`, `off` or unset leave it off; any
other value raises. `LUCIDIC_DEBUG=true` still wins and uses
`http://localhost:8000/api`, which never leaves the machine.

`LucidicAI(require_base_url=True)` turns the guard on for that one client;
`require_base_url=False` doesn't turn the environment variable off. A client the
SDK builds for you, such as `lucidicai.load()` without `client=`, reads only the
environment, so in a deployment prefer the environment variable.

## Supported Providers

OpenAI, Anthropic, LangChain, Google Generative AI (Gemini), Vertex AI, AWS Bedrock, Cohere, Groq, LiteLLM, Pydantic AI, OpenAI Agents.

Pass the provider names you want auto-instrumented:

```python
client = LucidicAI(providers=["openai", "anthropic"])
```

## Lucidic Endpoint

Lucidic Endpoint, the LLM gateway, records every call that goes through it as a Lucidic event. If you also
instrument the same client with the SDK, each call is recorded once, by Endpoint, in your SDK session:

```python
client = LucidicAI(providers=["openai"])
llm = openai.OpenAI(base_url="https://endpoint.lucidic.ai/t/<endpoint token>/openai/v1")

with client.sessions.create(session_name="Support run"):
    llm.chat.completions.create(model="gpt-4o-mini", messages=[...])  # one event, in this session
```

For each request to Endpoint, the SDK:

- adds `X-Lucidic-Session` (the active session's id) and `X-Lucidic-Parent-Event` (the current parent event, for
  example the `@client.event` function making the call), so Endpoint puts its event in your session under that
  parent. Endpoint removes both headers before it forwards the call, so the provider never sees them;
- sends no event of its own for that call.

A request goes to Endpoint when its host is `endpoint.lucidic.ai`, or a host listed in `LUCIDIC_ENDPOINT_HOSTS`
(comma separated, `host` or `host:port`, for a self-hosted Endpoint), or its path starts with `/t/lce_` (an Endpoint
token in the base URL). Requests to any other host are left alone. The headers are added to OpenAI, Anthropic and
Google GenAI clients, sync and async (their `httpx`, `httpx2` and `aiohttp` requests), whether or not you list the
provider in `providers`. A header you set yourself is never replaced; if you set `X-Lucidic-Session`, the SDK adds
no parent either. The session id must be 1 to 128 letters, digits, `.`, `_`, `:` or `-` (Endpoint's rule for the
header); a custom `session_id` that isn't is not sent, and Endpoint groups those calls by time instead.

If Endpoint doesn't record calls for your organization or token (its tracing is off), set
`LUCIDIC_ENDPOINT_KEEP_SDK_EVENTS=true`: the SDK then keeps sending its own events for calls through Endpoint, and
the headers are still sent.

**Older SDK versions** (4.2.0 and earlier) don't know about Endpoint. With them, a provider you list in `providers`
and also call through Endpoint is recorded twice, in two sessions, with its cost counted twice. Either:

- leave that provider out of `providers` and let Endpoint record its calls, sending your session id yourself to keep
  them in the SDK's session: `default_headers={"X-Lucidic-Session": session_id}` on the client, or per call with
  `extra_headers`; or
- don't send that client through Endpoint.

Lucidic counts the duplicates it suspects (an SDK event and an Endpoint event for the same agent, model and token
counts within 5 seconds) and flags Endpoint's event, but keeps both.

## Resources

The `LucidicAI` instance exposes resource handlers as properties:
`client.sessions`, `client.events`, `client.experiments`, `client.prompts`,
`client.datasets`, `client.feature_flags`, `client.evals`.

Use `@client.event` to track an arbitrary function as a nested event on the
current session.

## Eval runs over a webhook

Lucidic sends each eval case to your runner as a signed webhook. `lucidicai.serve`
verifies it, dedupes re-deliveries, replies `202` at once and calls your
function on a bounded thread pool (stdlib only). Signing and re-send need a
backend release that includes World Evals (LUC-997).

```python
import lucidicai as lucidic

client = lucidic.LucidicAI(providers=["openai"])

def run_case(run: lucidic.Run):
    with run:                    # the case's session; ends and flushes evals on exit
        return my_agent(run.input)

# host defaults to 127.0.0.1; 0.0.0.0 listens on all interfaces
lucidic.serve(run_case, host="0.0.0.0", port=8080, workers=4, client=client)
```

Call `serve` from the main thread. On SIGTERM or SIGINT it stops accepting,
waits for the cases already accepted, and returns. A second signal force quits:
the previous handler runs (the client still ends its sessions), then the process
exits with 128 + the signal number, even with cases still running.

Set `LUCIDIC_WEBHOOK_SECRET` (or pass `secret=`); without one `serve` refuses to
start. Replies: `202` accepted, `200` duplicate, `401` bad or stale signature
(keep the clock NTP-synced), `412` no secret, `413` body over `max_body`
(1 MiB), `503` full (`workers * 2` cases running or queued; the backend
re-sends). Dedupe is in memory for an hour by default; pass `dedupe=` a store
with `claim(key) -> bool` and `release(key)` to share it across replicas. In
your own server, call `lucidic.Runner(run_case).handle(body, headers)`.

## Eval runs by polling

Start an eval run without a `webhook_url` and it runs in pull mode: Lucidic
queues the cases and `lucidicai.poll` claims them. The poller needs outbound
access only, so it suits a runner behind a firewall, on SaaS and on a
self-hosted (BYOC) Lucidic alike. Push mode (a `webhook_url` and `serve`) stays
available. The backend needs a release with the pull queue (see Releasing).

```python
import lucidicai as lucidic

client = lucidic.LucidicAI(providers=["openai"])

def run_case(run: lucidic.Run):  # the same run_case as for serve
    with run:
        return my_agent(run.input)

lucidic.poll(run_case, workers=4, client=client)  # polls for client.agent_id
```

There are three kinds of run. Each without a `webhook_url` runs in pull mode:

```python
run = client.datasets.start_run(dataset_id)                       # every case, repeats 3
run = client.datasets.start_run(dataset_id, item_ids=[id1, id2])  # chosen items
run = client.agents.start_run(agent_id, [                         # one-offs, repeats 1
    {"input": {"question": "What changed in v2?"}},
    {"input": "ping", "expected_output": "pong", "name": "smoke"},  # only input is required
])
```

`agents.start_run` saves the inputs as new items of the agent's "Ad-hoc runs"
Dataset (created on first use) and runs just those: `run.item_ids` are the new
items, in input order, and `run.dataset_id` is that Dataset, so
`client.datasets.runs(run.dataset_id)` lists the runs. One-off cases are
ungraded, and the run completes when their sessions end, unless the "Ad-hoc
runs" Dataset has a fallback evaluator. Cancel any run with
`client.evosims.cancel(run.evosim_id)`.

A run started without a `webhook_url` logs a warning: its cases wait for a
poller and fail as never delivered at the deadline. `EvalRun` and `EvoSim` carry
`delivery` (`"pull"` or `"push"`) and the queue counts `queued`, `claimed` and
`oldest_queued_seconds`.

- `agent_ids=` lists the agents to poll for; it defaults to `[client.agent_id]`.
  Agents the key cannot serve (another org's, or outside the key's agent binding)
  are logged as dropped.
- The poller builds its own client per agent (`run.client`), copying the passed
  client's API key, base URL, providers, `eval_flush_timeout` and `auto_end`, or
  reading the environment when no client is passed. These clients have
  `production=False`, so a failed session start is reported instead of hidden, and
  errors from `run.client` calls inside `run_case` (evals, prompts, events) raise
  instead of being logged. The poller closes them on exit, never the passed client.
- It claims up to the number of free workers (at most 10) and backs off on errors
  (up to 60 s; 401, 403 and a backend without the pull queue retry every 60 s).
  It never exits on an error.
- `poll` requires a base URL: with neither `LUCIDIC_BASE_URL` nor a client with
  its own `base_url` it raises at startup instead of polling Lucidic SaaS. On SaaS,
  set `LUCIDIC_BASE_URL=https://backend.lucidic.ai/api` or pass
  `require_base_url=False`.
- Call `poll` from the main thread. SIGTERM or SIGINT stops claiming, waits for
  the jobs in flight, closes the clients and returns. A second signal force quits.

**The claim timeout.** There are no heartbeats. A claimed case must have its
session opened (an InitSession with the job's `session_id`; `with run:` sends
it) before `claim_expires_at`, the claim time plus `claim_timeout_seconds`
(default 600, so 10 min; 60 s to 12 h). Otherwise the case returns to the
queue. A case is claimed at most 3 times; if the third claim also lapses, it
fails as never delivered. Once its session is open, the case runs like any
session until the session ends or the repeat deadline passes, and is never
claimed again. The poller never opens a session itself: a `run_case` that
returns or raises before `with run:` gets one warning, and its case returns to
the queue unless something else opens the session. A runner killed mid-case
holds its window slot until the repeat deadline, so keep
`repeat_deadline_seconds` close to your longest case. Pick a claim timeout
above your worst gap from claim to session start:

```python
lucidic.poll(run_case, client=client, claim_timeout_seconds=1800)
```

**A `Poller` on any thread.** `poll` installs signal handlers, so it needs the
main thread. Elsewhere, for example inside a web server, use `Poller`, which
takes the same arguments and installs none:

```python
p = lucidic.Poller(run_case, client=client)
p.start()       # polls on a daemon thread named lucidic-poller
...
p.stop()        # stop claiming; never blocks
p.join()        # True once the jobs in flight are done and the clients closed
```

`p.run()` blocks the calling thread instead of `start()`. A Poller runs once.

**Hand-off.** With `handoff=True` the handler gets the claimed `Job`, not a
`Run`, and should return once the job is queued elsewhere: a task queue, a
Kubernetes Job, a subprocess. The poller never opens or ends the session, and
`workers` caps the handler calls at once. If the handler raises, the error is
logged and the case returns to the queue after its claim timeout.

```python
import os
import subprocess

def hand_off(job: lucidic.Job):
    env = {**os.environ, "LUCIDIC_RUN": job.to_json()}
    subprocess.Popen(["python", "lucidic_entry.py"], env=env)  # runs load() and with run:

lucidic.poll(hand_off, client=client, handoff=True)
```

The process that runs the job calls `lucidic.load()` (it reads `LUCIDIC_RUN`)
or `lucidic.load(payload=job_json)`, then `with run:`. It must open the
session before `job.claim_expires_at`. The Run's own client uses the job's
agent; if you pass a client for another agent, `with run:` warns, because that
InitSession will not start the case.

An agent not written in Python takes the same steps over HTTP. With
`Authorization: Api-Key <key>` (any key of the org with `session:write`):

1. `POST {base}/initsession` with
   `{"agent_id": job.agent_id, "session_id": job.session_id, "current_time": <ISO-8601 now>}`
   plus `datasetitem_id`, `experiment_id` and `checkpoint_id` from `job.payload`
   when set. The case input is `job.payload["input"]`.
2. Run the case, reporting events to that session.
3. `PUT {base}/updatesession` with
   `{"session_id": job.session_id, "is_finished": true, "current_time": <ISO-8601 now>}`.

## Releasing

Release a 4.2.x only against a backend with the pull queue without heartbeats
(LUC-1449) and one-off runs (LUC-1451), and only
after `tests/e2e/test_poll_live.py` passes against the backend conformance stack: in
AnalyticsAPIBackend, `docker compose -f docker-compose.conformance.yml -p conformance up -d --wait`,
then `manage.py upgrade` and the conformance bootstrap for an API key (see
`smoke_tests/conformance.py`), then here
`LUCIDIC_E2E_BASE_URL=http://127.0.0.1:8000/api LUCIDIC_E2E_API_KEY=... pytest tests/e2e`.

## Documentation

A full reference is on the way. For now, the source under `lucidicai/` is the
authoritative documentation — start at `client.py` and the resource modules in
`lucidicai/api/resources/`.

## License

MIT.
