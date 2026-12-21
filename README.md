# uni-agent trajectory record/replay

Record what a uni-agent run sends to its model endpoint, then replay the run
with **no model at all**: the boundary server answers from the recording,
agents and sandboxes keep running for real, and anything that cannot be
matched fails closed.

Design: record/replay at the model HTTP boundary while tasks, agents, tools
and sandboxes keep executing for real; uni-agent itself stays untouched (the
plugin only talks to the public `TaskConfigResolver` / `get_task` /
`Task.run()` APIs).

## Layout

    src/uni_agent_replay/
    ├── httpapp.py        # in-process aiohttp hosting
    ├── canonical.py      # canonical JSON + digests
    ├── models.py         # manifest / run / exchange records
    ├── protocols.py      # request structure summaries (chat-aware)
    ├── matcher.py        # per-run fail-closed matching
    ├── store.py          # recording layout, atomic writes, verified loading
    ├── server.py         # RecordBoundary / ReplayBoundary
    ├── fake_upstream.py  # scripted OpenAI-compatible endpoint for tests
    ├── runner.py         # drives real uni-agent tasks (the only uni-agent layer)
    ├── smoke.py          # example "replay_smoke" task
    ├── selfcheck.py      # offline end-to-end verification
    └── cli.py            # record / replay / selfcheck

`uni_agent` is imported only by `runner.py` and `smoke.py`; everything else is
framework-free pure Python.

## Install (no changes to uni-agent)

    cd /home/xc/trajectory-record-replay/uni-agent-trajectory-replay
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -e ".[dev]"
    export UNI_AGENT_REPO=/home/xc/agent/uni-agent-official

The plugin only needs uni-agent's task/agent/tool layer, so a checkout on
`PYTHONPATH` is enough; nothing is installed into uni-agent's own repo.
`run.sh` wraps the last two lines.

## Self-check (no real model needed)

    ./run.sh selfcheck --sandbox auto --image uni-demo:python312

* Case 1 streams an SSE response through the boundary, then replays it
  byte-for-byte after the upstream is gone; a request whose tool-result text
  differs must still match (the summarizer ignores tool content).
* Case 2 records a scripted ReAct episode against a fake model, shuts the
  model down, and replays the same task in a fresh sandbox: reward, finished
  flag, file content and exchange consumption must all match.

## Record

    ./run.sh record --job examples/smoke-job.json --upstream http://127.0.0.1:8000/v1

Job format: an object with `model_name`, optional `timeout_s`, optional
`imports` (modules that register custom tasks, e.g.
`uni_agent_replay.smoke`), and a `runs` list. Each run has a `run_id` and a
model-free `task` config (the same shape a dataset sample carries). The
per-run model URL is injected at resolve time; the upstream auth token is
read from `UNI_REPLAY_UPSTREAM_TOKEN` (env only — never on the command
line, never stored).

Batch mode reads a JSONL dataset in the uni-agent inference shape instead
(one run per row, prompt carried from the row):

    ./run.sh record --dataset rows.jsonl --model-name my-model \
        --upstream http://127.0.0.1:8000/v1 --timeout 1800

## Replay

    ./run.sh replay --recording-id rec-20261217-... --replicas 1 --out report.json

Replay re-uses the task configs stored in the recording, runs each episode in
a fresh sandbox, and exits non-zero on any of: task error, unconsumed
exchanges, replay misses, or reward/accuracy/finished divergence from the
recorded run. `--replicas N` runs N copies of each recorded run (distinct
run ids, distinct match states) for later stress work.
`--pacing` serves each exchange with its recorded model service time for
scheduler research. `--relocate FROM:TO` rewrites recorded absolute paths in
served responses when the replay runs in a different workdir (a deliberate,
logged transform of the recorded bytes). Retried/4xx/5xx model responses are
recorded and replayed faithfully by design — a replay reproduces the
recorded trajectory, failures included.

## Verify

    ./run.sh verify --recording-id rec-20261217-... --report runs/report.json

Deep-checks a replay report against its recording later (reward, finished,
extra_info, stats), without re-running anything.

## Guarantees

- Replay configures no upstream; misses return HTTP 409 and never fall back.
- Requests and responses are stored as raw bytes with sha256; replay serves
  the recorded bytes with the recorded status and content headers.
- Matching keys on conversation structure (roles, user/system content,
  assistant tool calls, tool schemas, model, stream flag) and deliberately
  ignores tool-result *text*; anything else diverges -> fail closed.
- Each replay run (including each replica) has its own cursor over the
  immutable recording.
- A recording only loads when its manifest is complete (every exchange
  finished); crash-truncated recordings fail loudly.

## Security

- Two separate secrets, both env-only: `UNI_REPLAY_UPSTREAM_TOKEN` (boundary →
  real model, injected upstream, never stored) and `UNI_REPLAY_BOUNDARY_TOKEN`
  (agent → boundary, sent as the agent api key and verified on every data
  route and on `/stats`).
- The boundary refuses to start without a token on a non-loopback interface.
  Without it, anyone reaching `--host 0.0.0.0` could drain your model budget
  through `/rec/...` or read whole conversations through `/rep/...`.
- Recordings contain full prompts, source snippets and tool output; treat the
  recordings directory as sensitive (e.g. `chmod 700`) and never commit it.

## AgentEnv sandboxes (uni-agent + PR #345)

With uni-agent + [verl-project/uni-agent#345] applied, `provider: agentenv`
sandboxes work like any other provider: connection settings come from
`AGENTENV_API_URL` / `AGENTENV_SANDBOX_URL` / `AGENTENV_API_KEY` (or
`sandbox_kwargs`), and `sandbox_kwargs.template` is preferred over `image`
(see `examples/smoke-job-agentenv.json`). Because the sandbox is remote,
in-sandbox agents reach the boundary through the deployment's port mapping:
give the task `sandbox_kwargs.proxy_port` — the same contract the framework's
Gateway uses — and the runner rewrites the agent-facing URL port to it
automatically. Run the boundary on a routable interface:

    UNI_AGENT_REPO=... ./run.sh record --job examples/smoke-job-agentenv.json \
        --upstream http://model:8000/v1 \
        --host 0.0.0.0 --boundary-token ... --agent-host <routable-host>

`--agent-host` / `--agent-port` override the endpoint explicitly for any
provider. White-box agents (ReAct, mem_agent) need none of this: they call
the model from the host process directly.

## Phase-1 scope

- OpenAI Chat Completions is the only protocol-aware summarizer; other
  bodies fall back to an opaque digest and fail closed if bytes differ.
  (Updated: Chat Completions, Anthropic Messages and OpenAI Responses all
  have protocol-aware summarizers now; unknown bodies stay opaque.)
- Host-side agents (ReAct, mem_agent, ...) work as-is. In-sandbox agents
  (Claude Code, Codex, DSH) run with `--host 0.0.0.0 --boundary-token ...`
  `--agent-host host.docker.internal`: the runner rewrites the agent-facing
  URL and injects the docker host-gateway route into the sandbox config
  automatically. Other providers need a tunnel or a reachable address.
- One process hosts the boundary and the runner together; scaling the data
  plane out is a later step.
