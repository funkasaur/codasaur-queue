<h1 align="center">codasaur-queue</h1>

<p align="center">Run background jobs in otherwise idle inference slots.</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/github/license/funkasaur/codasaur-queue"></a>
  <a href="https://github.com/funkasaur/codasaur-queue/commits/"><img alt="Last commit" src="https://img.shields.io/github/last-commit/funkasaur/codasaur-queue"></a>
</p>

## Overview

A small job queue for background LLM work on an inference server that runs one model at a time.
It works with any model served by [llama-swap](https://github.com/mostlygeek/llama-swap), with llama.cpp's
`llama-server` (or a fork of it) as the backend. The model is a setting; nothing in the queue is tied to one model family.

## Features

Live callers (a chat UI, an agent, a voice assistant) keep calling llama-swap directly. Background jobs
(nightly reports, log digests, batch evaluations) go through `cdq` instead, and the worker runs them only
when they won't get in the way:

- **One job at a time**, and only when the main model is already loaded and its slot is idle. A background
  job never makes llama-swap load a different model, so it can't evict the main model or its prompt cache.
  (On an empty router, a job for the main model may load it, as a live caller would.)
- **Hourly budget**: at most `CDQ_BUDGET_S` seconds of generation per rolling hour. Low-priority jobs
  (priority >= 6) get 75 % of it, so bulk work can't starve a nightly report. Set it to `0` to disable
  both hourly budget checks.
- **Per-job limits**: priority (lower runs first), a deadline for queue wait, an output-token cap,
  bounded retries with exponential backoff, and a per-attempt wall-clock run cap (`capped`, never retried).
- **Safety holds (optional)**: GPU temperature and UPS state. Hot GPUs or a UPS off mains hold new starts;
  very hot GPUs or a UPS on battery also stop the running job, which goes back to the queue without losing
  a retry. Holds release only after readings stay good for 180 s.
- **Incomplete answers fail**: reasoning-only answers and interrupted streams are retried. A generation
  limit produces a terminal `capped` result, including for truncated JSON.
- **Everything persists in SQLite**: jobs, every run, timings, token usage, results.
- **Watch a job live**: `cdq tail running` streams the reasoning and answer while it runs.

It is one Python file with no dependencies beyond the standard library (Python 3.11+, Linux).

## Repository structure

```text
codasaur-queue/
├── codasaur_queue.py  # Queue CLI and worker
├── systemd/           # User service
├── examples/          # Client and monitoring examples
└── tests/             # Offline unit tests
```

## Why

On a single-GPU-slot server, a background script that calls the model directly competes with whoever is
chatting: it either loads another model (throwing away the main model and its warm prompt cache), or
makes the live request wait behind a 20-minute digest. The idle gate and the budget keep background work in
the gaps. The gate is advisory: a live request can still arrive between the check and the job's POST, and a
started job is not preempted, so keep `max_tokens` and run caps modest.

## Install

```sh
git clone https://github.com/funkasaur/codasaur-queue.git ~/codasaur-queue
mkdir -p ~/.local/bin ~/.config/codasaur-queue ~/.config/systemd/user
ln -s ~/codasaur-queue/codasaur_queue.py ~/.local/bin/codasaur-queue
ln -s ~/codasaur-queue/codasaur_queue.py ~/.local/bin/cdq    # short alias
cp ~/codasaur-queue/env.example ~/.config/codasaur-queue/env      # then edit: CDQ_MODEL at least
cp ~/codasaur-queue/systemd/codasaur-queue.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now codasaur-queue
journalctl --user -u codasaur-queue -f
```

To keep the worker running while you're logged out: `loginctl enable-linger $USER`.

Requirements on the server side: llama-swap's `/running` endpoint and its `/upstream/<model>/slots`
passthrough to `llama-server`'s `GET /slots` endpoint. The llama.cpp server README lists `--slots, --no-slots`
as "expose slots monitoring endpoint (default: enabled)", so don't start the backend with `--no-slots`.
The idle gate uses llama-swap's `/running`, so a bare `llama-server` without llama-swap in front is not supported.

## Usage

```sh
cdq submit --kind test --max-run-min 20 --prompt "Say hi" --wait
cdq submit --kind digest --priority 2 --topic "Nightly log digest" --file request.json
cdq list                  # newest jobs
cdq get <id>              # one job as JSON (result in "content")
cdq failures --since 7d   # retained stopped streams; optional --kind filter
cdq failure <id>          # partial reasoning and answer (or select --attempt N)
cdq cancel <id>           # pending: cancelled at once; running: the stream is closed within ~2 s
cdq tail running          # follow the running job (or `tail <id>`); Ctrl-C detaches
cdq stats --hours 24      # counts, queue wait and run time percentiles, budget used, current hold
cdq metrics --out /var/lib/node_exporter/textfile_collector/cdq.prom   # Prometheus textfile
cdq prune --older-than 30 # delete terminal jobs and completed runs older than 30 days
```

`--file` (or stdin) takes an OpenAI-style chat request body: `messages` plus any extra fields
(`temperature`, `chat_template_kwargs`, `model`, ...), which are passed through. `topic` and `max_run_s`
in that body are read as job settings, not sent to the server.
`--max-tokens` overrides all token limits in the request body. Without that flag, `max_tokens`,
`n_predict`, or `max_completion_tokens` sets the limit, and any supplied values must agree. If none
are supplied, the default is 4096. Requests above `CDQ_MAX_TOKENS_CAP` (default 16384) are rejected.
Set this variable on both the client and worker when raising or lowering the ceiling. Keep routine
requests small and choose a ceiling appropriate for your server. Requests in JSON mode
(`response_format.type` of `json_object` or `json_schema`) must produce valid JSON to succeed.

Pruning uses the completion time and requires a positive whole number of days. For legacy terminal jobs
without a completion time it uses creation time. Pending and running jobs and unfinished runs are kept.
History and metrics reflect the remaining rows, and dedupe keys from deleted jobs can be reused.
Pruning jobs and completed runs preserves stopped-stream records for their own retention window.

**Stopped attempts.** `cdq get` includes `stop_reason` for each stopped job, including the model's finish
reason on success when supplied. Pending jobs that have never run have no stop reason. Existing terminal
jobs without a recorded reason are migrated using their status where possible, or `unknown`. Failed
attempts, retries, safety holds, cancellations during generation and capped streams keep their available
content, reasoning and usage in a separate SQLite record. A worker restart saves the latest available
live snapshot and counts the interrupted attempt toward the retry limit. Pending cancellations and expired
jobs have a stop reason without a stream record.

By default, retained attempts are kept for 14 days, with cleanup at worker startup and approximately
hourly thereafter, or when running `cdq prune`. Change the window with `CDQ_FAILURE_KEEP_DAYS` on the worker
and clients. Each retained content and reasoning field keeps up to 2 MiB of UTF-8 text (the tail for
larger fields). The `failure` command displays the most recent retained attempt, or the specific stream
number shown by `failures`. Stream numbers can differ from retry counts after safety holds.

From Python (put the repo on `sys.path`):

```python
import codasaur_queue as cdq
jid = cdq.submit([{"role": "user", "content": "Summarize: ..."}], kind="digest", priority=3,
                   max_tokens=4096, max_run_s=1200, deadline_s=6 * 3600, topic="Nightly digest",
                   dedupe_key="digest-2026-11-21")
job = cdq.wait(jid, timeout=None)     # returns at done / failed / cancelled / expired / capped
print(job["status"], job["content"])
```

Job states: `pending`, `running`, `done`, `failed` (retries used up or rejected by the worker),
`cancelled`, `expired` (deadline passed before it started), `capped` (hit its run cap or generation
limit). With `dedupe_key`, submitting the same key again returns the existing job.

**Deadlines and holds.** The deadline is a waiting allowance: it runs while a job is pending (including retry
backoff) and pauses while the queue is held or the job is running. `wait(timeout=...)` also excludes hold
time. Omitting `max_run_s` logs a warning and uses `CDQ_MAX_RUN_S`.

## Configuration

All settings are environment variables (the unit reads `~/.config/codasaur-queue/env`). Give the worker and
any client the same `CDQ_DB`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `CDQ_MODEL` | (required) | llama-swap model name background jobs run on |
| `CDQ_SWAP` | `http://127.0.0.1:8080` | llama-swap HTTP or HTTPS base URL |
| `CDQ_API_KEY` | (off) | bearer token for llama-swap discovery, slot checks, and chat requests |
| `CDQ_DB` | `~/.local/share/codasaur-queue/queue.db` | SQLite database |
| `CDQ_BUDGET_S` | `1200` | generation seconds per rolling hour (0 disables hourly limits) |
| `CDQ_LOW_PRIORITY` / `CDQ_LOW_SHARE` | `6` / `0.75` | jobs at or above this priority get this share of the budget |
| `CDQ_MAX_RUN_S` | `1200` | default per-attempt run cap |
| `CDQ_MAX_TOKENS_CAP` | `16384` | reject requests above this output-token ceiling |
| `CDQ_FAILURE_KEEP_DAYS` | `14` | days to retain failed and interrupted streams; positive whole number |
| `CDQ_IDLE_CHECKS` / `CDQ_IDLE_GAP_S` | `2` / `3` | consecutive idle slot samples (and gap) before a start |
| `CDQ_POLL_S` | `10` | worker poll interval when nothing can start |
| `CDQ_READ_TIMEOUT_S` | `300` | max silence between stream chunks |
| `CDQ_RESUME_AFTER_S` | `180` | how long readings must stay good before a hold releases |
| `CDQ_LIVE_FILE` | (off) | also write the running job's partial text as JSON to this path, for your own viewer |

**GPU heat hold.** Off by default.

| Variable | Default | Meaning |
| --- | --- | --- |
| `CDQ_HEAT_SOURCE` | `off` | `textfile`, `nvidia-smi` or `off` |
| `CDQ_HEAT_HOLD_C` / `CDQ_HEAT_STOP_C` / `CDQ_HEAT_RESUME_C` | `90` / `92` / `84` | hold starts / also stop the running job / release below this |
| `CDQ_VRAM_FILE` | `/var/lib/node_exporter/textfile_collector/gpu_vram_temps.prom` | textfile source |
| `CDQ_VRAM_METRIC` | `gpu_vram_temp_celsius` | metric name in that file; one sample per `gpu="..."` label |
| `CDQ_GPU_COUNT` | `0` | readings required per sample (0 = at least one) |
| `CDQ_VRAM_STALE_S` | `60` | file older than this = no reading |
| `CDQ_NVIDIA_SMI` | `nvidia-smi` | binary for the `nvidia-smi` source |

The defaults are for GDDR6X memory-junction temperatures, which `nvidia-smi` does not report on GeForce
cards; you need a separate reader writing a node-exporter textfile, for example
[olealgoritme/gddr6](https://github.com/olealgoritme/gddr6) or `gputemps` from
[ThomasBaruzier/gddr6-core-junction-vram-temps](https://github.com/ThomasBaruzier/gddr6-core-junction-vram-temps)
(both read the memory temperature directly and need root), plus a small script that writes their output as
`gpu_vram_temp_celsius{gpu="0"} 78` lines. Check that the tool supports your card. With `nvidia-smi` the worker reads core temperature, which runs much cooler:
lower the thresholds to match (for example 80 / 85 / 75). The hottest GPU counts.

**UPS hold.** Off unless `CDQ_UPS_SELECTOR` is set. The worker queries Prometheus for that one series.

| Variable | Default | Meaning |
| --- | --- | --- |
| `CDQ_PROM_URL` | `http://127.0.0.1:9090` | Prometheus base URL |
| `CDQ_UPS_SELECTOR` | (off) | PromQL selector, no range, matching exactly one series |
| `CDQ_UPS_ONLINE` | `2` | values meaning "on mains" (comma-separated) |
| `CDQ_UPS_ON_BATTERY` | `3` | values meaning "on battery": stop the running job |
| `CDQ_UPS_UNKNOWN` | `0,1` | values treated as no reading |
| `CDQ_UPS_STALE_S` | `120` | sample older than this = no reading |

Any other value (boost, buck, bypass, off...) holds new starts without stopping the running job. The
defaults match CyberPower's `upsBaseOutputStatus` from SNMP (`onLine(2)`, `onBattery(3)`, `unknown(1)`):

```sh
CDQ_UPS_SELECTOR='upsBaseOutputStatus{job="cyberpower_ups"}'
```

For a NUT exporter that exposes one series per status flag, watch the on-battery flag:

```sh
CDQ_UPS_SELECTOR='network_ups_tools_ups_status{flag="OB"}'
CDQ_UPS_ONLINE=0
CDQ_UPS_ON_BATTERY=1
CDQ_UPS_UNKNOWN=
```

**Sensor failures.** With a sensor enabled, a missing or stale reading holds new starts (hold `sensor`)
but never stops a running job. If the UPS endpoint is unreachable, the last sample counts until it is
`CDQ_UPS_STALE_S` old. When heat and UPS holds both apply, the hold shows as `ups`. A worker restart
restarts the recovery timers, and a job left `running` by a crash goes back to the queue (that attempt
counts).

## Metrics

`cdq metrics` prints `cdq_jobs{status}`, `cdq_jobs_capped_total{kind}`, `cdq_budget_used_seconds`,
`cdq_budget_seconds` and `cdq_hold{hold}`. Run it from cron or a timer with `--out` into
node-exporter's textfile directory (the write is atomic).

For a user timer, save the following as `~/.config/systemd/user/codasaur-queue-metrics.service`.
Set `CDQ_DB` to the same database the worker uses and give the service user write access to the collector directory.

```ini
[Service]
Type=oneshot
Environment=CDQ_DB=%h/.local/share/codasaur-queue/queue.db
ExecStart=%h/.local/bin/cdq metrics --out /var/lib/node_exporter/textfile_collector/cdq.prom
```

Save this as `~/.config/systemd/user/codasaur-queue-metrics.timer` and run
`systemctl --user daemon-reload` followed by `systemctl --user enable --now codasaur-queue-metrics.timer`.

```ini
[Timer]
OnCalendar=minutely

[Install]
WantedBy=timers.target
```

## Example: digest a big log

[`examples/digest.py`](examples/digest.py) numbers a large text (a log, scan output, a document), sends it
through the queue at priority 2 and prints a short summary plus the most relevant lines quoted with their line
numbers, so you can check them:

```sh
docker logs myapp 2>&1 | python3 examples/digest.py -q "errors after 04:00"
python3 examples/digest.py -q "why did the service restart?" app.log
```

It uses the same `CDQ_*` settings as the worker (the model comes from `CDQ_MODEL`). It's a triage aid, not proof:
read the quoted lines before acting on them.

## Tests

Offline; they use temporary databases, fake streams and fake slots.

```sh
python3 -B -m unittest discover -s tests -t . -v
```

## License

MIT, see [LICENSE](LICENSE).
