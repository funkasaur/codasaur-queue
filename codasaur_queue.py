#!/usr/bin/env python3
"""codasaur-queue (cdq) — a small, bounded queue for background LLM work on a single-slot llama-swap server.

Background jobs (nightly digests, log summaries, document work) go through here instead of calling
llama-swap directly, so they share one set of rules:

  * one request in flight, run by a single worker (`cdq worker`, systemd user service codasaur-queue);
  * a job starts only when the main model is already loaded and its slot is idle — background work never
    loads another model (that would evict the main model and its prompt cache) and yields to live callers;
  * an hourly occupancy budget (seconds of generation per rolling hour) caps how much GPU time it takes;
  * per-job priority (lower runs first), deadline, output cap, bounded retries with exponential backoff;
  * deadlines bound queue wait. Cancel, safety stops, and the per-attempt run cap close the stream;
  * optional safety holds: GPU temperature (textfile collector or nvidia-smi) and UPS state (Prometheus);
  * an answer with no final content (a reasoning-only stop) is a failure, not a success;
  * every job, its timings and its result persist in SQLite (queue wait, run time, tokens).

Live callers (chat UIs, agents, voice assistants) still call llama-swap directly and are not
queued; the idle gate is what keeps background work out of their way. Limits of that, by design:
  * the gate is advisory — a live request or a model swap can arrive between the check and the POST;
  * if the router is EMPTY, a job for the main model loads it (what a live caller would do anyway);
  * the budget is checked when a job starts, so one job can run past the hour's remainder; background jobs
    (priority >= 6) get only 75% of it, the rest is kept for higher-priority work;
  * a job that has started cannot be preempted by priority, so keep max_tokens modest.

Library:  import cdq; jid = cdq.submit(messages, kind="digest", max_run_s=1200); job = cdq.wait(jid, timeout=None)
CLI:      cdq submit --kind test --max-run-min 20 --prompt "Say hi" --wait
          cdq list | get <id> | cancel <id> | tail <id|running> | stats | metrics | prune | worker
          cdq failures [--since 7d] [--kind K] | failure <id> [--attempt N]
Config:   environment variables, see README.md (CDQ_MODEL is required).
"""
import argparse
import http.client
import json
import logging
import math
import os
import re
import socket
import subprocess
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

def _values(name, default):
    raw = os.environ.get(name, default)
    return frozenset(int(v) for v in raw.replace(" ", "").split(",") if v)


SWAP = os.environ.get("CDQ_SWAP", "http://127.0.0.1:8080")            # llama-swap base URL
SWAP_API_KEY = os.environ.get("CDQ_API_KEY", "")
MAIN_MODEL = os.environ.get("CDQ_MODEL", "")                          # llama-swap model name; required
DB_PATH = os.path.expanduser(os.environ.get("CDQ_DB", "~/.local/share/codasaur-queue/queue.db"))
BUDGET_S = int(os.environ.get("CDQ_BUDGET_S", "1200"))      # generation seconds per rolling hour; 0 = unlimited
MAX_RUN_S = int(os.environ.get("CDQ_MAX_RUN_S", "1200"))
RESUME_AFTER_S = float(os.environ.get("CDQ_RESUME_AFTER_S", "180"))
# GPU heat hold. Source: "textfile" (node-exporter textfile metric), "nvidia-smi" (core temperature), or "off".
HEAT_SOURCE = os.environ.get("CDQ_HEAT_SOURCE", "off")
HEAT_HOLD_C = float(os.environ.get("CDQ_HEAT_HOLD_C", "90"))
HEAT_STOP_C = float(os.environ.get("CDQ_HEAT_STOP_C", "92"))
HEAT_RESUME_C = float(os.environ.get("CDQ_HEAT_RESUME_C", "84"))
VRAM_FILE = Path(os.environ.get("CDQ_VRAM_FILE", "/var/lib/node_exporter/textfile_collector/gpu_vram_temps.prom"))
VRAM_METRIC = os.environ.get("CDQ_VRAM_METRIC", "gpu_vram_temp_celsius")
GPU_COUNT = int(os.environ.get("CDQ_GPU_COUNT", "0"))      # readings required per sample; 0 = at least one
VRAM_STALE_S = float(os.environ.get("CDQ_VRAM_STALE_S", "60"))
NVIDIA_SMI = os.environ.get("CDQ_NVIDIA_SMI", "nvidia-smi")
# UPS hold: a PromQL selector (no range) for one series, e.g. a CyberPower or NUT exporter metric. Empty = off.
PROM_URL = os.environ.get("CDQ_PROM_URL", "http://127.0.0.1:9090")
UPS_SELECTOR = os.environ.get("CDQ_UPS_SELECTOR", "")
UPS_ONLINE = _values("CDQ_UPS_ONLINE", "2")           # CyberPower upsBaseOutputStatus onLine(2)
UPS_ON_BATTERY = _values("CDQ_UPS_ON_BATTERY", "3")   # onBattery(3): stops a running job
UPS_UNKNOWN = _values("CDQ_UPS_UNKNOWN", "0,1")       # unknown(1): treated as a sensor fault
UPS_STALE_S = float(os.environ.get("CDQ_UPS_STALE_S", "120"))
SENSOR_POLL_S = 3
MAX_TOKENS_CAP = int(os.environ.get("CDQ_MAX_TOKENS_CAP", "16384"))
IDLE_CHECKS = int(os.environ.get("CDQ_IDLE_CHECKS", "2"))     # consecutive idle samples before starting
IDLE_GAP_S = float(os.environ.get("CDQ_IDLE_GAP_S", "3"))
POLL_S = float(os.environ.get("CDQ_POLL_S", "10"))
# Background-priority jobs (priority >= LOW_PRIORITY) may use only this share of the hourly budget, so bulk work
# (batch sweeps) can never starve a higher-priority job (a nightly report) of the whole hour.
LOW_PRIORITY = int(os.environ.get("CDQ_LOW_PRIORITY", "6"))
LOW_SHARE = float(os.environ.get("CDQ_LOW_SHARE", "0.75"))
READ_TIMEOUT_S = int(os.environ.get("CDQ_READ_TIMEOUT_S", "300"))  # max silence between stream chunks
TERMINAL = ("done", "failed", "cancelled", "expired", "capped")
LIVE_INTERVAL = 5
TAIL_INTERVAL = 3
DAY_S = 86400
FAILURE_KEEP_DAYS = int(os.environ.get("CDQ_FAILURE_KEEP_DAYS", "14"))
FAILURE_TEXT_BYTES = 2 * 1024 * 1024
if FAILURE_KEEP_DAYS < 1:
    raise ValueError("CDQ_FAILURE_KEEP_DAYS must be a positive whole number")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  priority INTEGER NOT NULL DEFAULT 5,
  status TEXT NOT NULL DEFAULT 'pending',
  request TEXT NOT NULL,
  dedupe_key TEXT,
  created REAL NOT NULL,
  deadline REAL NOT NULL,
  max_attempts INTEGER NOT NULL DEFAULT 3,
  attempts INTEGER NOT NULL DEFAULT 0,
  next_try REAL NOT NULL DEFAULT 0,
  started REAL,
  finished REAL,
  run_s REAL NOT NULL DEFAULT 0,
  content TEXT,
  reasoning TEXT,
  usage TEXT,
  error TEXT,
  cancel INTEGER NOT NULL DEFAULT 0,
  topic TEXT,
  max_run_s REAL,
  held_s REAL NOT NULL DEFAULT 0,
  stop_reason TEXT
);
CREATE INDEX IF NOT EXISTS jobs_pick ON jobs(status, priority, created);
CREATE UNIQUE INDEX IF NOT EXISTS jobs_dedupe ON jobs(dedupe_key) WHERE dedupe_key IS NOT NULL;
CREATE TABLE IF NOT EXISTS runs (          -- one row per stream; held streams may reuse an attempt number
  job_id TEXT NOT NULL, attempt INTEGER NOT NULL, started REAL NOT NULL, finished REAL, outcome TEXT
);
CREATE INDEX IF NOT EXISTS runs_time ON runs(started);
CREATE TABLE IF NOT EXISTS worker_state (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  budget_s INTEGER NOT NULL, max_run_s REAL NOT NULL,
  hold TEXT NOT NULL, hold_since REAL,
  heat_held INTEGER NOT NULL, ups_held INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS live (
  job_id TEXT PRIMARY KEY, attempt INTEGER NOT NULL, content TEXT NOT NULL, reasoning TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS failures (
  job_id TEXT NOT NULL, attempt INTEGER NOT NULL, kind TEXT NOT NULL, topic TEXT,
  outcome TEXT NOT NULL, stop_reason TEXT NOT NULL, content TEXT NOT NULL, reasoning TEXT NOT NULL,
  usage TEXT NOT NULL, started REAL NOT NULL, finished REAL NOT NULL,
  PRIMARY KEY (job_id, attempt)
);
CREATE INDEX IF NOT EXISTS failures_time ON failures(finished);
CREATE TRIGGER IF NOT EXISTS live_clear AFTER UPDATE OF status ON jobs
WHEN OLD.status = 'running' AND NEW.status != 'running'
BEGIN
  DELETE FROM live WHERE job_id = OLD.id;
END;
"""


def db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=30, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.executescript(SCHEMA)
    migrations = {"topic": "TEXT", "max_run_s": "REAL", "held_s": "REAL NOT NULL DEFAULT 0", "stop_reason": "TEXT"}
    columns = {col["name"] for col in c.execute("PRAGMA table_info(jobs)")}
    if migrations.keys() - columns:
        with write_transaction(c):
            # Recheck after taking the write lock in case another client has migrated the database.
            columns = {col["name"] for col in c.execute("PRAGMA table_info(jobs)")}
            for name, definition in migrations.items():
                if name not in columns:
                    c.execute(f"ALTER TABLE jobs ADD COLUMN {name} {definition}")
            if "stop_reason" not in columns:
                c.execute("UPDATE jobs SET stop_reason=CASE WHEN status IN ('cancelled','expired','capped') "
                          "THEN status ELSE 'unknown' END "
                          "WHERE status IN ('done','failed','cancelled','expired','capped')")
    return c


@contextmanager
def write_transaction(c):
    c.execute("BEGIN IMMEDIATE")
    with c:
        yield


def worker_state(c):
    return c.execute("SELECT * FROM worker_state WHERE id=1").fetchone()


# ── client API ──────────────────────────────────────────────────────────────────────────────────────
TOKEN_LIMIT_ALIASES = ("n_predict", "max_completion_tokens")
_TOKEN_LIMIT_UNSET = object()


def validate_token_cap(max_tokens, body):
    try:
        requested = int(max_tokens)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("max_tokens must be a positive integer") from exc
    if isinstance(max_tokens, bool) or (not isinstance(max_tokens, str) and max_tokens != requested) or requested <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if requested > MAX_TOKENS_CAP:
        raise ValueError(f"max_tokens {requested} exceeds queue cap {MAX_TOKENS_CAP} (CDQ_MAX_TOKENS_CAP)")
    for alias in TOKEN_LIMIT_ALIASES:
        if alias in body and (type(body[alias]) is not int or body[alias] != requested):
            raise ValueError(f"{alias} conflicts with max_tokens")
    return requested


def submit(messages, kind="adhoc", priority=5, deadline_s=3600, max_tokens=_TOKEN_LIMIT_UNSET, max_attempts=3,
           dedupe_key=None, *, topic=None, max_run_s=None, **params):
    """Queue a chat request. `params` go into the request body (temperature, chat_template_kwargs, ...).
    The token limit defaults to 4096 when neither max_tokens nor an alias is supplied.
    With dedupe_key, an existing job with the same key is returned instead of queuing a duplicate.
    Deadline limits pending time. max_run_s limits each started attempt.
    An optional topic is display metadata for live viewers."""
    body = dict(params)
    body["messages"] = messages
    if max_tokens is _TOKEN_LIMIT_UNSET:
        max_tokens = next((body[alias] for alias in TOKEN_LIMIT_ALIASES if alias in body), 4096)
    body["max_tokens"] = validate_token_cap(max_tokens, body)
    for alias in TOKEN_LIMIT_ALIASES:
        body.pop(alias, None)
    body.setdefault("model", MAIN_MODEL)
    if not body["model"]:
        raise ValueError("no model: set CDQ_MODEL or pass model=")
    now = time.time()
    jid = uuid.uuid4().hex[:12]
    with closing(db()) as c, write_transaction(c):
        if dedupe_key:
            row = c.execute("SELECT id FROM jobs WHERE dedupe_key=?", (dedupe_key,)).fetchone()
            if row:
                return row["id"]
        if max_run_s is None:
            state = worker_state(c)
            max_run_s = state["max_run_s"] if state and "CDQ_MAX_RUN_S" not in os.environ else MAX_RUN_S
            logging.warning("cdq submit kind=%s omitted max_run_s; using %gs", kind, max_run_s)
        max_run_s = float(max_run_s)
        if not math.isfinite(max_run_s) or max_run_s <= 0:
            raise ValueError("max_run_s must be a finite positive number")
        c.execute("INSERT INTO jobs(id,kind,priority,request,dedupe_key,created,deadline,max_attempts,topic,max_run_s) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?)",
                  (jid, kind, int(priority), json.dumps(body), dedupe_key, now, now + deadline_s,
                   int(max_attempts), topic, max_run_s))
    return jid


def get(jid):
    with closing(db()) as c:
        row = c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
    return dict(row) if row else None


def get_failure(jid, attempt=None):
    """Return the latest retained failed stream, or a specific stream number."""
    with closing(db()) as c:
        row = c.execute("SELECT * FROM failures WHERE job_id=? AND (? IS NULL OR attempt=?) "
                        "AND finished >= ? ORDER BY attempt DESC LIMIT 1",
                        (jid, attempt, attempt, time.time() - FAILURE_KEEP_DAYS * DAY_S)).fetchone()
    return dict(row) if row else None


def wait(jid, timeout=3600, poll=5):
    """Return at terminal status or after a timeout, crediting holds and interrupted runs."""
    started = time.monotonic()
    wall = time.time()
    baseline = None
    with closing(db()) as c:
        while True:
            row = c.execute("SELECT jobs.*, (SELECT hold_since FROM worker_state WHERE id=1) AS hold_since "
                            "FROM jobs WHERE id=?", (jid,)).fetchone()
            if row is None:
                return None
            job = dict(row)
            hold_since = job.pop("hold_since")
            if job["status"] in TERMINAL or (timeout is not None and timeout <= 0):
                return job
            current_hold = max(0, time.time() - max(hold_since, job["created"])) if hold_since is not None else 0
            if baseline is None:
                already_held = max(0, wall - max(hold_since, job["created"])) if hold_since is not None else 0
                baseline = job["held_s"] + already_held
            elapsed = time.monotonic() - started - max(0, job["held_s"] + current_hold - baseline)
            if timeout is not None and elapsed >= timeout:
                return job
            time.sleep(poll)


def cancel(jid):
    with closing(db()) as c, write_transaction(c):
        c.execute("UPDATE jobs SET status='cancelled', finished=?, error='cancelled before start', stop_reason='cancelled' "
                  "WHERE id=? AND status='pending'", (time.time(), jid))
        c.execute("UPDATE jobs SET cancel=1 WHERE id=? AND status='running'", (jid,))


# ── worker ──────────────────────────────────────────────────────────────────────────────────────────
def _hottest(readings):
    if not readings or (GPU_COUNT and len(readings) != GPU_COUNT) \
            or not all(math.isfinite(value) for value in readings.values()):
        raise ValueError("missing or invalid GPU temperature readings")
    return max(readings.values())


def read_vram(now):
    """Hottest GPU from a node-exporter textfile: lines like `gpu_vram_temp_celsius{gpu="0"} 78`."""
    pattern = re.compile(re.escape(VRAM_METRIC) + r'\{(?:[^}]*,)?gpu="([^"]+)"[^}]*\}\s+(\S+)(?:\s+\d+)?\s*')
    with VRAM_FILE.open(encoding="utf-8") as stream:
        if now - os.fstat(stream.fileno()).st_mtime > VRAM_STALE_S:
            raise ValueError("stale VRAM sample")
        readings = {}
        for line in stream:
            match = pattern.fullmatch(line)
            if match:
                readings[match[1]] = float(match[2])
    return _hottest(readings)


def read_nvidia_smi(now):
    """Hottest GPU core temperature from nvidia-smi (consumer cards don't report memory temperature here)."""
    out = subprocess.run([NVIDIA_SMI, "--query-gpu=index,temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=5, check=True).stdout
    readings = {}
    for line in out.splitlines():
        if line.strip():
            index, value = (part.strip() for part in line.split(","))
            readings[index] = float(value)
    return _hottest(readings)


def read_heat(now):
    if HEAT_SOURCE == "textfile":
        return read_vram(now)
    if HEAT_SOURCE == "nvidia-smi":
        try:
            return read_nvidia_smi(now)
        except subprocess.SubprocessError as exc:
            raise OSError(f"nvidia-smi: {exc}") from exc
    raise ValueError(f"unknown CDQ_HEAT_SOURCE {HEAT_SOURCE!r}")


def read_ups():
    # A range selector returns the original scrape timestamps, unlike an instant vector.
    query = urllib.parse.urlencode({"query": f"{UPS_SELECTOR}[{math.ceil(UPS_STALE_S) + 1}s]"})
    with urllib.request.urlopen(PROM_URL.rstrip("/") + "/api/v1/query?" + query, timeout=1) as response:
        data = json.load(response)
    series = data["data"]["result"]
    if data["status"] != "success" or len(series) != 1:
        raise ValueError("missing or ambiguous UPS series")
    timestamp, raw_status = series[0]["values"][-1]
    status = float(raw_status)
    if not math.isfinite(timestamp) or not math.isfinite(status) or not status.is_integer():
        raise ValueError("invalid UPS sample")
    return timestamp, int(status)


def expire_pending(c, now):
    c.execute("UPDATE jobs SET status='expired', finished=?, stop_reason='expired', "
              "error=COALESCE(error,'deadline passed before start') "
              "WHERE status='pending' AND deadline < ?", (now, now))


def prune_failures(c, now):
    c.execute("DELETE FROM failures WHERE finished < ?", (now - FAILURE_KEEP_DAYS * DAY_S,))


def failure_tail(value):
    encoded = value.encode("utf-8", "replace")
    if len(encoded) <= FAILURE_TEXT_BYTES:
        return encoded.decode("utf-8")
    marker = "[truncated, showing the tail]\n"
    return marker + encoded[-(FAILURE_TEXT_BYTES - len(marker)):].decode("utf-8", "ignore")


def save_failure(c, job, outcome, reason, content, reasoning, usage, started, finished):
    # A safety hold refunds a retry, but each stopped stream needs a distinct number.
    # Explicit history pruning can remove earlier runs while a job is still pending.
    attempt = c.execute("SELECT MAX((SELECT COUNT(*) FROM runs WHERE job_id=?), "
                        "COALESCE((SELECT MAX(attempt) FROM failures WHERE job_id=?), 0) + 1)",
                        (job["id"], job["id"])).fetchone()[0]
    c.execute("INSERT INTO failures VALUES(?,?,?,?,?,?,?,?,?,?,?)",
              (job["id"], attempt, job["kind"], job["topic"], outcome, reason, failure_tail(content),
               failure_tail(reasoning), usage, started, finished))


class QueueLimits:
    """Poll sensors off the stream path, and persist start holds and deadline credits together."""

    def __init__(self, c, log, *, clock=time.time, monotonic=time.monotonic, vram=read_heat, ups=read_ups,
                 heat_on=None, ups_on=None):
        self.log, self.clock, self.monotonic = log, clock, monotonic
        self.vram, self.ups = vram, ups
        # A disabled sensor never holds or stops anything.
        self.heat_on = HEAT_SOURCE != "off" if heat_on is None else heat_on
        self.ups_on = bool(UPS_SELECTOR) if ups_on is None else ups_on
        previous = worker_state(c)
        self.heat_held = bool(self.heat_on and previous and previous["heat_held"])
        self.ups_held = bool(self.ups_on and previous and previous["ups_held"])
        self.cool_since = self.online_since = None
        self.last_ups = None
        self.faults = None
        self.stop_reason = None
        self.published = None
        self.publish(c, "sensor" if self.heat_on or self.ups_on else "none")

    def publish(self, c, hold):
        state = (hold, self.heat_held, self.ups_held)
        if state == self.published:
            return
        with write_transaction(c):
            now = self.clock()
            previous = worker_state(c)
            since = previous["hold_since"] if previous else None
            if hold == "none" and since is not None:
                expire_pending(c, since)
                c.execute("UPDATE jobs SET deadline=deadline + MAX(0, ? - MAX(?, created)) "
                          "WHERE status='pending'", (now, since))
                c.execute("UPDATE jobs SET held_s=held_s + MAX(0, ? - MAX(?, created)) "
                          "WHERE status IN ('pending','running')", (now, since))
            since = (now if since is None else since) if hold != "none" else None
            c.execute("INSERT OR REPLACE INTO worker_state VALUES(1,?,?,?,?,?,?)",
                      (BUDGET_S, MAX_RUN_S, hold, since, self.heat_held, self.ups_held))
        if not previous or previous["hold"] != hold:
            self.log(f"queue hold: {hold}")
        self.published = state

    def sample(self, c):
        heat = None
        if self.heat_on:
            try:
                heat = self.vram(self.clock())
            except (OSError, ValueError):
                pass
        ups_reached = not self.ups_on
        if self.ups_on:
            try:
                self.last_ups = self.ups()
                ups_reached = True
            except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError):
                pass
        now = self.monotonic()
        # UPS state: "online", "battery", "other" (any other reported mode), or None (no usable sample).
        output = None if self.ups_on else "online"
        if self.ups_on and self.last_ups and self.clock() - self.last_ups[0] <= UPS_STALE_S:
            value = self.last_ups[1]
            output = ("online" if value in UPS_ONLINE else "battery" if value in UPS_ON_BATTERY else
                      None if value in UPS_UNKNOWN else "other")
        faults = (self.heat_on and heat is None, output is None)
        if faults != self.faults:
            for i, name in enumerate(("VRAM", "UPS")):
                if not (self.heat_on, self.ups_on)[i]:
                    continue
                if self.faults is None or faults[i] != self.faults[i]:
                    self.log(f"{name} sensor {'unavailable or stale' if faults[i] else 'ready'}")
            self.faults = faults

        if heat is not None and heat >= HEAT_HOLD_C:
            self.heat_held = True
        if self.heat_held and heat is not None and heat < HEAT_RESUME_C:
            self.cool_since = now if self.cool_since is None else self.cool_since
            if now - self.cool_since >= RESUME_AFTER_S:
                self.heat_held = False
        else:
            self.cool_since = None

        # Only battery stops a running job; any other non-online mode (boost/buck/bypass/off...) holds new
        # starts until RESUME_AFTER_S of online reports.
        unsafe_power = output == "battery"
        if output is not None and output != "online":
            self.ups_held = True
        if self.ups_held and output == "online" and ups_reached:
            self.online_since = now if self.online_since is None else self.online_since
            if now - self.online_since >= RESUME_AFTER_S:
                self.ups_held = False
        else:
            self.online_since = None

        self.stop_reason = ("held-ups" if unsafe_power else
                            "held-heat" if heat is not None and heat >= HEAT_STOP_C else None)
        hold = "ups" if self.ups_held else "heat" if self.heat_held else "sensor" if any(faults) else "none"
        self.publish(c, hold)

    def run(self, done):
        with closing(db()) as c:
            while not done.wait(SENSOR_POLL_S):
                try:
                    self.sample(c)
                except sqlite3.Error as exc:
                    self.log(f"sensor state: {exc}")


def _swap_headers():
    return {"Authorization": f"Bearer {SWAP_API_KEY}"} if SWAP_API_KEY else {}


def _http_json(path, timeout=10):
    request = urllib.request.Request(SWAP.rstrip("/") + path)
    for name, value in _swap_headers().items():
        request.add_unredirected_header(name, value)
    with urllib.request.urlopen(request, timeout=timeout) as r:
        return json.load(r)


def slot_progress(model):
    """A best-effort sample. Concurrent requests can make slot ownership ambiguous."""
    if not isinstance(model, str):
        return None
    try:
        slots = _http_json(f"/upstream/{urllib.parse.quote(model, safe='')}/slots", timeout=1)
    except (OSError, ValueError, http.client.HTTPException):
        return None
    if not isinstance(slots, list) or any(not isinstance(s, dict) for s in slots):
        return None
    active = [s for s in slots if s.get("is_processing")]
    if len(active) != 1:
        return {"is_processing": False} if not active else None
    slot = active[0]
    counters = slot.get("next_token")
    if isinstance(counters, list) and counters:
        counters = counters[0]
    if not isinstance(counters, dict):
        counters = {}
    progress = {"is_processing": True}
    for key in ("n_prompt_tokens", "n_prompt_tokens_processed", "n_decoded", "n_remain"):
        value = slot.get(key, counters.get(key))
        if type(value) is int and value >= 0:
            progress[key] = value
    return progress


def display_topic(job, body):
    return job["topic"] or None


def atomic_live_file(path, snapshot):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".live-",
                                     delete=False) as tmp:
        try:
            json.dump(snapshot, tmp, ensure_ascii=False)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


class LiveWriter:
    """A single background writer. The stream thread only appends to its existing lists."""

    def __init__(self, path, report):
        self.path = path
        self.report = report
        self.current = None
        self.changed = threading.Event()
        self.stopping = False

    def follow(self, metadata, content, reasoning):
        self.current = (metadata, content, reasoning)
        self.changed.set()

    def clear(self):
        self.current = None
        self.changed.set()

    def stop(self):
        self.stopping = True
        self.changed.set()

    def save(self, conn, metadata, content, reasoning):
        # Finalization or a restart can win while this thread is waiting for SQLite.
        result = conn.execute(
            "INSERT INTO live(job_id, attempt, content, reasoning) "
            "SELECT id, attempts, ?, ? FROM jobs WHERE id=? AND attempts=? AND status='running' "
            "AND (? IS NULL OR ?=(SELECT MAX(rowid) FROM runs WHERE job_id=jobs.id)) "
            "ON CONFLICT(job_id) DO UPDATE SET attempt=excluded.attempt, content=excluded.content, "
            "reasoning=excluded.reasoning",
            (content, reasoning, metadata["id"], metadata["attempt"], metadata.get("run_id"), metadata.get("run_id")),
        )
        if result.rowcount and self.path:
            atomic_live_file(self.path, dict(metadata, content=content, reasoning=reasoning))

    def run(self):
        with closing(sqlite3.connect(DB_PATH, timeout=0.1, isolation_level=None)) as conn:
            self.publish(conn)

    def publish(self, conn):
        previous = object()
        counts = None
        next_sample = 0
        last_error = None
        while True:
            self.changed.clear()
            if self.stopping:
                return
            current = self.current
            if current is not previous:
                counts = None
                next_sample = 0
                previous = current
            delay = None
            try:
                if current is None:
                    if self.path:
                        self.path.unlink(missing_ok=True)
                else:
                    delay = max(0, next_sample - time.monotonic())
                    if delay == 0:
                        metadata, content, reasoning = current
                        lengths = (len(content), len(reasoning))
                        if lengths != counts:
                            self.save(conn, metadata, "".join(content[:lengths[0]]),
                                      "".join(reasoning[:lengths[1]]))
                            counts = lengths
                        next_sample = time.monotonic() + LIVE_INTERVAL
                        delay = LIVE_INTERVAL
                last_error = None
            except (OSError, sqlite3.Error, ValueError) as exc:
                if str(exc) != last_error:
                    self.report(f"live snapshot: {exc}")
                    last_error = str(exc)
                next_sample = time.monotonic() + LIVE_INTERVAL
                delay = LIVE_INTERVAL
            self.changed.wait(delay)


def gate(model):
    """Return None if `model` may run now, else a short reason to wait."""
    try:
        running = _http_json("/running").get("running", [])
    except Exception as e:
        return f"llama-swap unreachable ({type(e).__name__})"
    loaded = {x.get("model"): x.get("state") for x in running}
    if model not in loaded:
        # Never trigger a swap: only the main model may be loaded on demand, and only onto an empty router.
        if loaded or model != MAIN_MODEL:
            return f"{model} not loaded (loaded: {', '.join(loaded) or 'none'})"
        return None
    if loaded[model] != "ready":
        return f"{model} is {loaded[model]}"
    for i in range(IDLE_CHECKS):
        try:
            slots = _http_json(f"/upstream/{urllib.parse.quote(model, safe='')}/slots")
        except Exception as e:
            return f"slots unreadable ({type(e).__name__})"
        if any(s.get("is_processing") for s in slots):
            return "model busy"
        if i + 1 < IDLE_CHECKS:
            time.sleep(IDLE_GAP_S)
    return None


def budget_used(c, now):
    """Seconds of generation in the last hour, counting the overlap of each attempt with the window."""
    lo = now - 3600
    used = 0.0
    for r in c.execute("SELECT started, finished FROM runs WHERE COALESCE(finished, ?) > ?", (now, lo)):
        used += (r["finished"] or now) - max(r["started"], lo)
    return used


class StreamStopped(Exception):
    def __init__(self, outcome, message):
        super().__init__(message)
        self.outcome = outcome


@dataclass
class StreamOutput:
    content: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None


def run_request(job, body, live, started, run_id, limits, clock, tick, output):
    """Stream one chat completion, interrupting even a silent stream when the watcher stops it."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    url = urllib.parse.urlsplit(SWAP)
    connection, port = (http.client.HTTPSConnection, 443) if url.scheme == "https" else (http.client.HTTPConnection, 80)
    conn = connection(url.hostname, url.port or port, timeout=min(2, job["max_run_s"]))
    stopped = {}
    done = threading.Event()

    def check_stop(wc):
        row = wc.execute("SELECT cancel FROM jobs WHERE id=?", (job["id"],)).fetchone()
        if row["cancel"]:
            return StreamStopped("cancelled", "cancelled while running")
        elapsed = clock() - tick
        cap = job["max_run_s"]
        if elapsed >= cap:
            return StreamStopped("capped", f"run cap {cap:g}s reached after {elapsed:.1f}s")
        hold = limits.stop_reason if limits else None
        if hold:
            return StreamStopped(hold, "stream stopped by queue hold")
        return None

    def watch():
        # HTTPResponse can take ownership of the socket; keep the original to interrupt a silent read.
        with closing(read_db()) as wc:
            while not done.is_set():
                reason = check_stop(wc)
                if reason:
                    stopped["why"] = reason
                    if stream_socket:
                        try:
                            stream_socket.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                    return
                done.wait(min(2, max(0, tick + job["max_run_s"] - clock())))

    watcher = threading.Thread(target=watch, daemon=True)
    try:
        if live:
            live.follow(dict(id=job["id"], kind=job["kind"], topic=display_topic(job, body),
                             attempt=job["attempts"] + 1, started=started, run_id=run_id,
                             max_run_s=job["max_run_s"], model=body.get("model", MAIN_MODEL)),
                        output.content, output.reasoning)
        conn.connect()
        stream_socket = getattr(conn, "sock", None)
        if stream_socket:
            stream_socket.settimeout(READ_TIMEOUT_S)
        watcher.start()
        conn.request("POST", (url.path.rstrip("/") or "") + "/v1/chat/completions", body=json.dumps(body),
                     headers={"Content-Type": "application/json", **_swap_headers()})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read(500).decode('utf-8', 'replace')}")
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                output.usage.update(ev["usage"])
            if ev.get("timings"):
                output.usage["timings"] = ev["timings"]
            if ev.get("error"):
                raise RuntimeError(f"server error: {ev['error']}")
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                for key, chunks in (("content", output.content), ("reasoning_content", output.reasoning)):
                    value = d.get(key)
                    if value:
                        if not isinstance(value, str):
                            raise ValueError(f"invalid stream delta for {key}")
                        chunks.append(value)
                if ch.get("finish_reason"):
                    output.finish_reason = str(ch["finish_reason"])
        else:
            if output.finish_reason is None:
                raise RuntimeError("stream ended before a finish reason or [DONE]")
        with closing(read_db()) as wc:
            reason = check_stop(wc)
            if reason:
                raise reason
    except (OSError, http.client.HTTPException, ValueError, RuntimeError, TypeError, AttributeError) as exc:
        with closing(read_db()) as wc:
            reason = stopped.get("why") or check_stop(wc)
        if reason:
            raise reason from exc
        raise
    finally:
        done.set()
        if watcher.ident is not None:
            watcher.join()
        conn.close()
        if live:
            live.clear()
    if stopped:
        raise stopped["why"]


def work_one(c, log, live=None, limits=None, *, clock=time.time, monotonic=time.monotonic):
    with write_transaction(c):
        now = clock()
        state = worker_state(c)
        hold_since = state["hold_since"] if state else None
        expire_pending(c, now if hold_since is None else hold_since)
        if hold_since is not None:
            return False
        jobs = c.execute("SELECT * FROM jobs WHERE status='pending' AND next_try <= ? "
                         "ORDER BY priority, created", (now,)).fetchall()
    if not jobs:
        return False
    used = budget_used(c, now)
    low_cap = BUDGET_S * LOW_SHARE
    if BUDGET_S > 0 and (used >= BUDGET_S or all(j["priority"] >= LOW_PRIORITY for j in jobs) and used >= low_cap):
        log(f"budget: {used:.0f}/{BUDGET_S}s used this hour (background share {low_cap:.0f}s); waiting")
        return False
    # Gate once per model, in queue order, so a job waiting for an unloaded model doesn't block the rest.
    job, verdicts = None, {}
    for cand in jobs:
        if BUDGET_S > 0 and cand["priority"] >= LOW_PRIORITY and used >= low_cap:
            continue
        model = json.loads(cand["request"]).get("model", MAIN_MODEL)
        if model not in verdicts:
            verdicts[model] = gate(model)
        if verdicts[model] is None:
            job = cand
            break
    if job is None:
        log("waiting: " + "; ".join(f"{m}: {w}" for m, w in verdicts.items()))
        return False
    body = json.loads(job["request"])
    job = dict(job)
    job["max_run_s"] = job["max_run_s"] if job["max_run_s"] is not None else MAX_RUN_S
    attempt = job["attempts"] + 1
    with write_transaction(c):
        state = worker_state(c)
        if state and state["hold_since"] is not None:
            return False
        t0, tick = clock(), monotonic()
        if "max_tokens" in body or any(alias in body for alias in TOKEN_LIMIT_ALIASES):
            try:
                validate_token_cap(body.get("max_tokens", 4096), body)
            except ValueError as exc:
                rejected = c.execute("UPDATE jobs SET status='failed', finished=?, error=?, stop_reason='token-cap' "
                                     "WHERE id=? AND status='pending' AND deadline >= ?",
                                     (t0, str(exc), job["id"], t0))
                if rejected.rowcount:
                    log(f"reject {job['id']}: {exc}")
                return bool(rejected.rowcount)
        claimed = c.execute("UPDATE jobs SET status='running', attempts=?, started=COALESCE(started, ?), max_run_s=? "
                            "WHERE id=? AND status='pending' AND deadline >= ?",
                            (attempt, t0, job["max_run_s"], job["id"], t0))
        if not claimed.rowcount:
            return False
        run_id = c.execute("INSERT INTO runs(job_id, attempt, started) VALUES(?,?,?)",
                           (job["id"], attempt, t0)).lastrowid
    log(f"start {job['id']} ({job['kind']}, p{job['priority']}, attempt {attempt}/{job['max_attempts']}, "
        f"waited {t0 - job['created']:.0f}s)")
    output = StreamOutput()
    try:
        run_request(job, body, live, t0, run_id, limits, monotonic, tick, output)
    except StreamStopped as e:
        outcome, reason, err = e.outcome, e.outcome, str(e)
    except (http.client.HTTPException, OSError, ValueError, RuntimeError, TypeError, AttributeError) as e:
        outcome, reason, err = "retry", "stream-error", f"{type(e).__name__}: {e}"
    else:
        outcome, reason, err = "done", output.finish_reason or "unknown", None
        completion = output.usage.get("completion_tokens")
        max_tokens = body.get("max_tokens")
        if output.finish_reason is None and type(completion) is int and type(max_tokens) is int:
            if completion >= max_tokens:
                reason = "length"
        if reason in ("length", "context-full"):
            outcome, err = "capped", f"incomplete: generation reached {reason}"
    content, reasoning = "".join(output.content), "".join(output.reasoning)
    usage = json.dumps(output.usage)
    if outcome == "done" and not content.strip():
        outcome, reason = "retry", "reasoning-only"
        err = f"ValueError: reasoning-only stop: no final content ({len(reasoning)} reasoning chars)"
    elif outcome == "capped" and reason in ("length", "context-full") and not content.strip() and reasoning.strip():
        err += f"; reasoning-only stop: no final content ({len(reasoning)} reasoning chars)"
    response_format = body.get("response_format")
    if outcome == "done" and isinstance(response_format, dict) and response_format.get("type") in ("json_object", "json_schema"):
        try:
            json.loads(content)
        except ValueError as exc:
            outcome, reason, err = "retry", "invalid-json", f"incomplete or invalid JSON: {exc}"
    t1, duration = clock(), monotonic() - tick
    run_s = job["run_s"] + duration
    with write_transaction(c):
        if c.execute("SELECT cancel FROM jobs WHERE id=?", (job["id"],)).fetchone()["cancel"]:
            outcome, reason, err = "cancelled", "cancelled", "cancelled while running"
        c.execute("UPDATE runs SET finished=?, outcome=? WHERE rowid=?", (t1, outcome, run_id))
        held = outcome in ("held-heat", "held-ups")
        requeue = held or (outcome == "retry" and attempt < job["max_attempts"])
        final = "failed" if outcome == "retry" and not requeue else outcome
        if outcome != "done":
            save_failure(c, job, final, reason, content, reasoning, usage, t0, t1)
        if outcome == "done":
            c.execute("UPDATE jobs SET status='done', finished=?, run_s=?, content=?, reasoning=?, usage=?, "
                      "error=NULL, stop_reason=? WHERE id=?", (t1, run_s, content, reasoning, usage, reason, job["id"]))
        elif requeue:
            state = worker_state(c)
            since = state["hold_since"] if state else None
            # Active time does not use up the pending deadline. The current hold will credit its own time.
            deadline_credit = max(0, (t1 if since is None else min(t1, since)) - t0)
            backoff = 0 if held else 60 * 2 ** (attempt - 1)
            c.execute("UPDATE jobs SET status='pending', attempts=?, next_try=?, run_s=?, error=?, "
                      "deadline=deadline + ?, held_s=held_s + ?, stop_reason=? WHERE id=?",
                      (attempt - int(held), t1 + backoff, run_s, outcome if held else err,
                       deadline_credit, deadline_credit if held else 0, reason, job["id"]))
            if not held:
                outcome = f"retry in {backoff}s"
        else:
            c.execute("UPDATE jobs SET status=?, finished=?, run_s=?, error=?, stop_reason=? WHERE id=?",
                      (final, t1, run_s, err, reason, job["id"]))
    log(f"end {job['id']}: {outcome} in {duration:.0f}s" + (f" — {err}" if err else ""))
    return True


def recover_running(c, now):
    with write_transaction(c):
        jobs = c.execute(
            "SELECT jobs.*, runs.started AS run_started, live.content AS live_content, "
            "live.reasoning AS live_reasoning FROM jobs "
            "LEFT JOIN runs ON runs.job_id=jobs.id AND runs.finished IS NULL "
            "LEFT JOIN live ON live.job_id=jobs.id AND live.attempt=jobs.attempts "
            "WHERE jobs.status='running'"
        ).fetchall()
        for job in jobs:
            status = ("cancelled" if job["cancel"] else
                      "failed" if job["attempts"] >= job["max_attempts"] else "pending")
            reason = "cancelled" if job["cancel"] else "worker-restart"
            outcome = "retry" if status == "pending" else status
            save_failure(c, job, outcome, reason, job["live_content"] or "", job["live_reasoning"] or "",
                         "{}", job["run_started"] or job["started"] or now, now)
            c.execute("UPDATE jobs SET status=?, finished=?, error='worker restarted mid-run', stop_reason=? "
                      "WHERE id=?", (status, None if status == "pending" else now, reason, job["id"]))
        c.execute("UPDATE runs SET finished=started, outcome='worker restart' WHERE finished IS NULL")
        return sum(job["attempts"] < job["max_attempts"] and not job["cancel"] for job in jobs)


def worker():
    def log(msg, _last=[None]):
        if msg != _last[0]:                  # don't repeat the same waiting line every poll
            print(time.strftime("%F %T"), msg, flush=True)
            _last[0] = msg
    if not MAIN_MODEL:
        sys.exit("cdq worker: set CDQ_MODEL to the llama-swap model name background jobs run on")
    if HEAT_SOURCE not in ("off", "textfile", "nvidia-smi"):
        sys.exit(f"cdq worker: CDQ_HEAT_SOURCE must be off, textfile or nvidia-smi, not {HEAT_SOURCE!r}")
    c = db()
    # A job left 'running' by a crash or restart goes back to the queue (counts as a used attempt).
    n = recover_running(c, time.time())
    limits = QueueLimits(c, log)
    limits.sample(c)
    done = threading.Event()
    threading.Thread(target=limits.run, args=(done,), daemon=True, name="cdq-sensors").start()
    path = os.environ.get("CDQ_LIVE_FILE")
    live = LiveWriter(Path(path).expanduser() if path else None,
                      lambda msg: print(msg, file=sys.stderr, flush=True))
    threading.Thread(target=live.run, daemon=True, name="cdq-live").start()
    log(f"worker up: db={DB_PATH} model={MAIN_MODEL} budget={BUDGET_S}s/h heat={HEAT_SOURCE} "
        f"ups={'on' if UPS_SELECTOR else 'off'} requeued={n}")
    next_prune = 0
    try:
        while True:
            try:
                if time.monotonic() >= next_prune:
                    prune_failures(c, time.time())
                    next_prune = time.monotonic() + 3600
                if not work_one(c, log, live, limits):
                    time.sleep(POLL_S)
            except Exception as e:            # keep the worker alive; the job row keeps its state
                log(f"worker error: {type(e).__name__}: {e}")
                time.sleep(POLL_S)
    finally:
        done.set()
        live.stop()


# ── live viewers ────────────────────────────────────────────────────────────────────────────────────
def read_db():
    conn = sqlite3.connect(Path(DB_PATH).resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    conn.row_factory = sqlite3.Row
    return conn


def is_running(conn, jid, attempt, run_id=None):
    return conn.execute("SELECT 1 FROM jobs WHERE id=? AND attempts=? AND status='running' "
                        "AND (? IS NULL OR ?=(SELECT MAX(rowid) FROM runs WHERE job_id=jobs.id))",
                        (jid, attempt, run_id, run_id)).fetchone() is not None


def progress_text(progress):
    if progress is None:
        return "slots unavailable"
    if not progress["is_processing"]:
        return "slot idle"
    total = progress.get("n_prompt_tokens", "?")
    processed = progress.get("n_prompt_tokens_processed", "?")
    decoded = progress.get("n_decoded", "?")
    remain = progress.get("n_remain", "?")
    return f"prompt {processed}/{total} · decoded {decoded} · remaining {remain}"


def terminal_text(text):
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text)


def tail(jid, poll=TAIL_INTERVAL):
    with closing(read_db()) as conn:
        if jid == "running":
            row = conn.execute("SELECT id FROM jobs WHERE status='running' LIMIT 1").fetchone()
            if row is None:
                print("No running job.", file=sys.stderr)
                return
            jid = row["id"]
        run_id = None
        while True:
            row = conn.execute(
                "SELECT j.kind, j.topic, j.status, j.error, j.attempts, r.started, r.rowid AS run_id, "
                "COALESCE(l.reasoning, j.reasoning, '') AS reasoning, "
                "COALESCE(l.content, j.content, '') AS content FROM jobs j "
                "LEFT JOIN live l ON l.job_id=j.id AND l.attempt=j.attempts "
                "LEFT JOIN runs r ON r.rowid=(SELECT MAX(rowid) FROM runs WHERE job_id=j.id AND attempt=j.attempts) "
                "WHERE j.id=?", (jid,)).fetchone()
            if row is None:
                sys.exit(f"no job {jid}")
            if row["run_id"] != run_id or run_id is None:
                run_id = row["run_id"]
                offsets = dict(reasoning=0, content=0)
                body = json.loads(conn.execute("SELECT request FROM jobs WHERE id=?", (jid,)).fetchone()[0])
                model = body.get("model", MAIN_MODEL)
                topic = display_topic(row, body)
                label = f"{jid} ({row['kind']}" + (f" / {topic}" if topic else "") + f") attempt {row['attempts']}"
            for key, heading in (("reasoning", "Reasoning"), ("content", "Answer")):
                text = row[key][offsets[key]:]
                if text:
                    print(terminal_text(f"[{heading}] {text}"), flush=True)
                    offsets[key] = len(row[key])
            status = row["status"]
            if status == "running":
                elapsed = f"{max(0, time.time() - row['started']):.0f}s" if row["started"] else "?"
                status = f"{status} · {elapsed} · {progress_text(slot_progress(model))}"
            elif row["error"]:
                status = f"{status} · {row['error']}"
            print(terminal_text(f"{label} · {status}"), file=sys.stderr, flush=True)
            if row["status"] in TERMINAL:
                return
            time.sleep(poll)


# ── stats / CLI ─────────────────────────────────────────────────────────────────────────────────────
def queue_status(c):
    state = worker_state(c)
    return {"budget_used_s_last_hour": round(budget_used(c, time.time()), 1),
            "budget_s": state["budget_s"] if state else None,
            "hold": state["hold"] if state else None}


def recent_jobs(c, limit=20):
    return c.execute(
        "SELECT id, kind, status, COALESCE(max_run_s, CASE WHEN status IN ('running','pending') THEN "
        "(SELECT max_run_s FROM worker_state WHERE id=1) END) AS cap "
        "FROM jobs ORDER BY (status IN ('running','pending')) DESC, created DESC LIMIT ?", (limit,)).fetchall()


def stats(hours=24):
    with closing(db()) as c:
        since = time.time() - hours * 3600
        by = {r["status"]: r["n"] for r in c.execute(
            "SELECT status, COUNT(*) n FROM jobs WHERE created >= ? OR status IN ('pending','running') GROUP BY status",
            (since,))}
        waits = sorted(r["w"] for r in c.execute(
            "SELECT started - created w FROM jobs WHERE started IS NOT NULL AND created >= ?", (since,)))
        runs = sorted(r["run_s"] for r in c.execute(
            "SELECT run_s FROM jobs WHERE status='done' AND created >= ?", (since,)))
        oldest = c.execute("SELECT MIN(created) m FROM jobs WHERE status='pending'").fetchone()["m"]
        outcomes = {r["outcome"]: r["n"] for r in c.execute(
            "SELECT outcome, COUNT(*) n FROM runs WHERE started >= ? AND outcome IS NOT NULL GROUP BY outcome", (since,))}
        status = queue_status(c)

    def pct(xs, p):
        return round(xs[min(len(xs) - 1, int(p * len(xs)))], 1) if xs else None
    return {"hours": hours, "by_status": by, "run_outcomes": outcomes,
            "queue_wait_s": {"p50": pct(waits, .5), "p95": pct(waits, .95)},
            "run_s": {"p50": pct(runs, .5), "p95": pct(runs, .95), "total": round(sum(runs), 1)},
            **status,
            "oldest_pending_age_s": round(time.time() - oldest, 1) if oldest else None}


def prune(older_than):
    if not isinstance(older_than, int) or older_than < 1:
        raise ValueError("--older-than must be a positive whole number of days")
    cutoff = time.time() - older_than * 86400
    conditions = f"status IN ({','.join('?' for _ in TERMINAL)}) AND COALESCE(finished, created) < ?"
    params = (*TERMINAL, cutoff)
    with closing(db()) as c, write_transaction(c):
        c.execute(f"DELETE FROM live WHERE job_id IN (SELECT id FROM jobs WHERE {conditions})", params)
        jobs = c.execute(f"DELETE FROM jobs WHERE {conditions}", params).rowcount
        runs = c.execute("DELETE FROM runs WHERE finished < ?", (cutoff,)).rowcount
        prune_failures(c, time.time())
    return {"jobs": jobs, "runs": runs}


def since_days(value):
    match = re.fullmatch(r"([0-9]+)d", value)
    if not match:
        raise argparse.ArgumentTypeError("expected a duration in days, for example 7d")
    return int(match[1])


def list_failures(since=None, kind=None):
    days = FAILURE_KEEP_DAYS if since is None else min(since, FAILURE_KEEP_DAYS)
    with closing(db()) as c:
        rows = c.execute(
            "SELECT job_id, attempt, kind, topic, outcome, stop_reason, "
            "length(content) + length(reasoning) AS chars FROM failures "
            "WHERE finished >= ? AND (? IS NULL OR kind=?) ORDER BY finished DESC, attempt DESC",
            (time.time() - days * DAY_S, kind, kind))
        print("id\tattempt\tkind\ttopic\toutcome\tstop reason\tchars")
        for row in rows:
            print("\t".join(terminal_text(str(value)).replace("\t", " ").replace("\n", " ")
                            if value is not None else "" for value in row))


def _label(value):
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def metrics():
    """Prometheus text format, e.g. for node-exporter's textfile collector (write to a temp file, then rename)."""
    with closing(db()) as c:
        status = queue_status(c)
        lines = ["# HELP cdq_jobs Jobs by status (all time).", "# TYPE cdq_jobs gauge"]
        for r in c.execute("SELECT status, COUNT(*) n FROM jobs GROUP BY status ORDER BY status"):
            lines.append(f'cdq_jobs{{status="{_label(r["status"])}"}} {r["n"]}')
        lines += ["# HELP cdq_jobs_capped_total Jobs that reached a runtime or generation limit, by kind.",
                  "# TYPE cdq_jobs_capped_total counter"]
        for r in c.execute("SELECT kind, SUM(status='capped') n FROM jobs GROUP BY kind ORDER BY kind"):
            lines.append(f'cdq_jobs_capped_total{{kind="{_label(r["kind"])}"}} {r["n"]}')
        lines += ["# HELP cdq_budget_used_seconds Generation seconds used in the last hour.",
                  "# TYPE cdq_budget_used_seconds gauge",
                  f"cdq_budget_used_seconds {status['budget_used_s_last_hour']}",
                  "# HELP cdq_budget_seconds Hourly generation budget of the worker.",
                  "# TYPE cdq_budget_seconds gauge",
                  f"cdq_budget_seconds {status['budget_s'] if status['budget_s'] is not None else 'NaN'}",
                  "# HELP cdq_hold Current start hold of the worker (1 = active).",
                  "# TYPE cdq_hold gauge"]
        for hold in ("none", "sensor", "heat", "ups"):
            lines.append(f'cdq_hold{{hold="{hold}"}} {int(status["hold"] == hold)}')
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit", help="queue a job (request JSON on stdin/--file, or --prompt)")
    s.add_argument("--kind", default="adhoc")
    s.add_argument("--topic")
    s.add_argument("--priority", type=int, default=5)
    s.add_argument("--deadline-min", type=float, default=60)
    s.add_argument("--max-run-min", type=float, help="per-attempt runtime cap in minutes")
    s.add_argument("--max-tokens", type=int)
    s.add_argument("--attempts", type=int, default=3)
    s.add_argument("--dedupe")
    s.add_argument("--prompt")
    s.add_argument("--system")
    s.add_argument("--file")
    s.add_argument("--wait", action="store_true")
    for name in ("get", "cancel", "tail"):
        sub.add_parser(name).add_argument("id")
    fp = sub.add_parser("failures", help="list retained failed attempts")
    fp.add_argument("--since", type=since_days, metavar="Nd")
    fp.add_argument("--kind")
    detail = sub.add_parser("failure", help="show a retained failed attempt")
    detail.add_argument("id")
    detail.add_argument("--attempt", type=int)
    lp = sub.add_parser("list")
    lp.add_argument("-n", type=int, default=20)
    sp = sub.add_parser("stats")
    sp.add_argument("--hours", type=float, default=24)
    pp = sub.add_parser("prune", help="delete old terminal jobs and completed runs")
    pp.add_argument("--older-than", type=int, metavar="DAYS", required=True)
    mp = sub.add_parser("metrics", help="print Prometheus metrics (or write them atomically with --out)")
    mp.add_argument("--out")
    sub.add_parser("worker")
    a = ap.parse_args()

    if a.cmd == "worker":
        worker()
    elif a.cmd == "submit":
        if a.prompt:
            msgs = ([{"role": "system", "content": a.system}] if a.system else []) + \
                   [{"role": "user", "content": a.prompt}]
            extra = {}
        else:
            if a.file:
                with open(a.file, encoding="utf-8") as source:
                    extra = json.load(source)
            else:
                extra = json.load(sys.stdin)
            msgs = extra.pop("messages")
        if a.max_tokens is not None:
            extra["max_tokens"] = a.max_tokens
            for alias in TOKEN_LIMIT_ALIASES:
                extra.pop(alias, None)
        topic = extra.pop("topic", None)
        max_run_s = extra.pop("max_run_s", None)
        if a.max_run_min is not None:
            max_run_s = a.max_run_min * 60
        try:
            jid = submit(msgs, kind=a.kind, topic=a.topic if a.topic is not None else topic,
                         priority=a.priority, deadline_s=a.deadline_min * 60,
                         max_attempts=a.attempts, dedupe_key=a.dedupe, max_run_s=max_run_s, **extra)
        except ValueError as exc:
            s.error(str(exc))
        if not a.wait:
            print(jid)
            return
        job = wait(jid, timeout=None)
        print(json.dumps({k: job[k] for k in ("id", "status", "error", "run_s", "usage")}, indent=1))
        if job["status"] == "done":
            print("\n" + job["content"])
        sys.exit(0 if job["status"] == "done" else 1)
    elif a.cmd == "get":
        job = get(a.id)
        if not job:
            sys.exit(f"no job {a.id}")
        job.pop("reasoning", None)
        print(json.dumps(job, indent=1))
    elif a.cmd == "failures":
        list_failures(a.since, a.kind)
    elif a.cmd == "failure":
        failure = get_failure(a.id, a.attempt)
        if failure is None:
            sys.exit(f"no retained failure for {a.id}")
        print(terminal_text(f"{failure['job_id']} attempt {failure['attempt']} · "
                            f"{failure['outcome']} · {failure['stop_reason']}"))
        print("\nReasoning\n" + terminal_text(failure["reasoning"]))
        print("\nContent\n" + terminal_text(failure["content"]))
    elif a.cmd == "cancel":
        cancel(a.id)
        print(json.dumps({k: get(a.id)[k] for k in ("id", "status", "cancel")}))
    elif a.cmd == "tail":
        try:
            tail(a.id)
        except KeyboardInterrupt:
            sys.exit(130)
        except sqlite3.Error as exc:
            sys.exit(f"cannot read queue: {exc}")
    elif a.cmd == "list":
        with closing(db()) as c:
            for r in c.execute("SELECT id, kind, priority, status, attempts, created, run_s, error FROM jobs "
                               "ORDER BY created DESC LIMIT ?", (a.n,)):
                print(f"{r['id']}  {time.strftime('%m-%d %H:%M', time.localtime(r['created']))}  {r['kind']:<16} "
                      f"p{r['priority']} {r['status']:<9} a{r['attempts']} {r['run_s']:6.0f}s  {r['error'] or ''}")
    elif a.cmd == "stats":
        print(json.dumps(stats(a.hours), indent=1))
    elif a.cmd == "prune":
        try:
            print(json.dumps(prune(a.older_than)))
        except ValueError as exc:
            pp.error(str(exc))
    elif a.cmd == "metrics":
        text = metrics()
        if not a.out:
            sys.stdout.write(text)
            return
        out = Path(a.out).expanduser()
        with tempfile.NamedTemporaryFile("w", dir=out.parent, prefix=".cdq-", delete=False) as tmp:
            tmp.write(text)
        os.chmod(tmp.name, 0o644)
        os.replace(tmp.name, out)


if __name__ == "__main__":
    main()
