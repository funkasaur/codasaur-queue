import io
import json
import os
import sqlite3
import subprocess
import tempfile
import threading
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import codasaur_queue as cdq


OLD_SCHEMA = """
CREATE TABLE jobs (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, priority INTEGER NOT NULL DEFAULT 5,
  status TEXT NOT NULL DEFAULT 'pending', request TEXT NOT NULL, dedupe_key TEXT,
  created REAL NOT NULL, deadline REAL NOT NULL, max_attempts INTEGER NOT NULL DEFAULT 3,
  attempts INTEGER NOT NULL DEFAULT 0, next_try REAL NOT NULL DEFAULT 0, started REAL,
  finished REAL, run_s REAL NOT NULL DEFAULT 0, content TEXT, reasoning TEXT, usage TEXT,
  error TEXT, cancel INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE runs (
  job_id TEXT NOT NULL, attempt INTEGER NOT NULL, started REAL NOT NULL, finished REAL, outcome TEXT
);
INSERT INTO jobs(id, kind, request, created, deadline) VALUES ('old', 'legacy', '{}', 10000, 10100);
"""

PARTIAL = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
ANSWER = b'data: {"choices":[{"delta":{"content":"answer"}}]}\n'


class Clock:
    def __init__(self):
        self.now = 10000

    def time(self):
        return self.now

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeStream:
    status = 200

    def __init__(self, chunks):
        self.chunks = chunks
        self.sock = self
        self.socket_stopped = threading.Event()

    def connect(self):
        pass

    def settimeout(self, seconds):
        pass

    def request(self, *args, **kwargs):
        pass

    def getresponse(self):
        self.sock = None  # Simulate HTTPResponse taking ownership.
        return self

    def shutdown(self, how):
        self.socket_stopped.set()

    def close(self):
        pass

    def __iter__(self):
        yield from self.chunks
        yield b"data: [DONE]\n"


class QueueTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).parent))
        self.root = Path(directory)
        self.clock = Clock()
        self.prom = self.root / "vram.prom"
        self.logs = []
        self.ups = 2
        self.ups_available = True
        self.enterContext(patch.multiple(cdq, DB_PATH=str(self.root / "queue.db"), VRAM_FILE=self.prom,
                                         time=self.clock, RESUME_AFTER_S=180, MAIN_MODEL="test-model",
                                         HEAT_SOURCE="textfile", GPU_COUNT=2,
                                         UPS_SELECTOR='ups_status{instance="ups1"}'))
        self.real_gate = cdq.gate
        self.enterContext(patch.object(cdq, "gate", return_value=None))

    def test_https_chat_and_discovery_send_bearer_auth(self):
        stream = FakeStream([ANSWER])
        stream.request = Mock()
        with (patch.multiple(cdq, SWAP="https://swap.example.test/router/", SWAP_API_KEY="example-key"),
              patch.object(cdq.http.client, "HTTPSConnection", return_value=stream) as https,
              patch.object(cdq.urllib.request, "urlopen", return_value=io.BytesIO(b"[]")) as urlopen,
              closing(cdq.db()) as c):
            jid = cdq.submit([])
            self.assertTrue(cdq.work_one(c, self.logs.append, clock=self.clock.time,
                                         monotonic=self.clock.monotonic))
            self.assertEqual(cdq.get(jid)["status"], "done")
            https.assert_called_once_with("swap.example.test", 443, timeout=2)
            self.assertEqual(stream.request.call_args.args, ("POST", "/router/v1/chat/completions"))
            self.assertEqual(stream.request.call_args.kwargs["headers"]["Authorization"], "Bearer example-key")
            cdq._http_json("/running")
            request = urlopen.call_args.args[0]
            self.assertEqual(request.full_url, "https://swap.example.test/router/running")
            self.assertEqual(request.get_header("Authorization"), "Bearer example-key")

    def test_submit_file_token_limit_and_cli_override(self):
        request = self.root / "request.json"
        request.write_text(json.dumps({"messages": [], "max_tokens": 512}))
        for extra, expected in (([], 512), (["--max-tokens", "128"], 128)):
            with (patch.object(cdq.sys, "argv", ["cdq", "submit", "--file", str(request), *extra]),
                  redirect_stdout(io.StringIO()) as output):
                cdq.main()
            self.assertEqual(json.loads(cdq.get(output.getvalue().strip())["request"])["max_tokens"], expected)

    def test_submit_token_aliases_from_file_and_api(self):
        request = self.root / "request.json"
        for alias in ("max_completion_tokens", "n_predict"):
            with self.subTest(alias=alias, source="api"):
                jid = cdq.submit([], max_run_s=600, **{alias: 512})
                body = json.loads(cdq.get(jid)["request"])
                self.assertEqual(body["max_tokens"], 512)
                self.assertNotIn(alias, body)
            for extra, expected in (([], 512), (["--max-tokens", "128"], 128)):
                with self.subTest(alias=alias, flags=extra):
                    request.write_text(json.dumps({"messages": [], alias: 512}))
                    with (patch.object(cdq.sys, "argv", ["cdq", "submit", "--file", str(request), *extra]),
                          redirect_stdout(io.StringIO()) as output):
                        cdq.main()
                    body = json.loads(cdq.get(output.getvalue().strip())["request"])
                    self.assertEqual(body["max_tokens"], expected)
                    self.assertNotIn(alias, body)

    def test_submit_rejects_conflicting_explicit_token_limits(self):
        request = self.root / "request.json"
        for limits in ({"max_tokens": 256, "max_completion_tokens": 512},
                       {"n_predict": 256, "max_completion_tokens": 512}):
            with self.subTest(limits=limits):
                request.write_text(json.dumps({"messages": [], **limits}))
                with (patch.object(cdq.sys, "argv", ["cdq", "submit", "--file", str(request)]),
                      redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exit_code):
                    cdq.main()
                self.assertEqual(exit_code.exception.code, 2)
                self.assertIn("max_completion_tokens conflicts with max_tokens", err.getvalue())

    def test_zero_budget_allows_both_priority_classes(self):
        running = {"running": [{"model": cdq.MAIN_MODEL, "state": "ready"}]}
        with (closing(cdq.db()) as c, patch.object(cdq, "BUDGET_S", 0),
              patch.object(cdq, "gate", self.real_gate), patch.object(cdq, "IDLE_CHECKS", 1),
              patch.object(cdq, "_http_json", side_effect=[running, [{"is_processing": True}],
                                                         running, [{"is_processing": False}],
                                                         running, [{"is_processing": False}]])):
            c.execute("INSERT INTO runs VALUES('past',1,9000,9999,'done')")
            low = cdq.submit([], priority=6, max_run_s=600)
            high = cdq.submit([], priority=1, max_run_s=600)
            self.assertFalse(self.work(c, None))
            self.assertEqual(cdq.get(high)["status"], "pending")
            self.assertTrue(self.work(c, None))
            self.assertEqual(cdq.get(high)["status"], "done")
            self.assertTrue(self.work(c, None))
            self.assertEqual(cdq.get(low)["status"], "done")

    def test_failure_retains_retry_and_final_output(self):
        jid = cdq.submit([], kind="review", topic="Test", max_attempts=2, max_run_s=600)
        reason = b'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}],"usage":{"completion_tokens":3}}\n'
        error = b'data: {"error":"test failure"}\n'
        with closing(cdq.db()) as c:
            self.assertTrue(self.work(c, None, [PARTIAL, reason, error]))
            self.assertEqual(cdq.get(jid)["status"], "pending")
            self.assertEqual(cdq.get(jid)["stop_reason"], "stream-error")
            self.clock.sleep(60)
            self.assertTrue(self.work(c, None, [reason, error]))
            self.assertEqual(cdq.get(jid)["status"], "failed")
            first = cdq.get_failure(jid, 1)
            latest = cdq.get_failure(jid)
            self.assertEqual((first["outcome"], first["content"], first["reasoning"], first["topic"]),
                             ("retry", "partial", "thinking", "Test"))
            self.assertEqual(json.loads(first["usage"]), {"completion_tokens": 3})
            self.assertEqual((latest["attempt"], latest["outcome"], latest["stop_reason"]),
                             (2, "failed", "stream-error"))
            for args, expected in ((["failures", "--since", "7d", "--kind", "review"], "stream-error"),
                                   (["failure", jid, "--attempt", "1"], "partial")):
                with (patch.object(cdq.sys, "argv", ["cdq", *args]), redirect_stdout(io.StringIO()) as output):
                    cdq.main()
                self.assertIn(expected, output.getvalue())
            # Explicit job pruning does not shorten the failure archive's retention.
            with patch.object(cdq, "FAILURE_KEEP_DAYS", 2):
                self.clock.sleep(86401)
                cdq.prune(1)
                self.assertIsNone(cdq.get(jid))
                self.assertIsNotNone(cdq.get_failure(jid))
                self.clock.sleep(86400)
                cdq.prune_failures(c, self.clock.time())
                self.assertIsNone(cdq.get_failure(jid))
                self.assertEqual(c.execute("SELECT COUNT(*) FROM failures").fetchone()[0], 0)

    def test_cancelled_stream_retains_partial_output(self):
        jid = cdq.submit([], max_run_s=600)

        def chunks():
            yield PARTIAL
            cdq.cancel(jid)

        with closing(cdq.db()) as c:
            self.assertTrue(self.work(c, None, chunks()))
        self.assertEqual(cdq.get(jid)["stop_reason"], "cancelled")
        self.assertEqual(cdq.get_failure(jid)["content"], "partial")
        self.assertIsNone(cdq.get(jid)["content"])

    def test_pending_cancel_and_expiry_have_stop_reasons(self):
        cancelled = cdq.submit([], max_run_s=600)
        expired = cdq.submit([], deadline_s=1, max_run_s=600)
        cdq.cancel(cancelled)
        self.clock.sleep(2)
        with closing(cdq.db()) as c:
            self.assertFalse(self.work(c, None))
        self.assertEqual(cdq.get(cancelled)["stop_reason"], "cancelled")
        self.assertEqual(cdq.get(expired)["stop_reason"], "expired")

    def test_restart_archives_live_snapshot_and_respects_retry_limit(self):
        jid = cdq.submit([], max_attempts=1, max_run_s=600)
        with closing(cdq.db()) as c:
            c.execute("UPDATE jobs SET status='running', attempts=1, started=? WHERE id=?", (self.clock.now, jid))
            c.execute("INSERT INTO runs(job_id, attempt, started) VALUES(?, 1, ?)", (jid, self.clock.now))
            c.execute("INSERT INTO live VALUES(?,1,'partial','thinking')", (jid,))
            self.clock.sleep(1)
            self.assertEqual(cdq.recover_running(c, self.clock.time()), 0)
            self.assertEqual(cdq.recover_running(c, self.clock.time()), 0)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM live").fetchone()[0], 0)
            self.assertFalse(self.work(c, None))
        self.assertEqual((cdq.get(jid)["status"], cdq.get(jid)["stop_reason"]), ("failed", "worker-restart"))
        self.assertEqual((cdq.get_failure(jid)["content"], cdq.get_failure(jid)["reasoning"]),
                         ("partial", "thinking"))

    def test_token_cap_rejects_oversized_requests_from_cli_and_api(self):
        with patch.object(cdq, "MAX_TOKENS_CAP", 512):
            with self.assertRaisesRegex(ValueError, "513 exceeds queue cap 512"):
                cdq.submit([], max_tokens=513)
            with self.assertRaisesRegex(ValueError, "n_predict conflicts"):
                cdq.submit([], max_tokens=512, n_predict=513)
            jid = cdq.submit([], max_tokens=512, max_completion_tokens=512, max_run_s=600)
            body = json.loads(cdq.get(jid)["request"])
            self.assertEqual(body["max_tokens"], 512)
            self.assertNotIn("max_completion_tokens", body)
            request = self.root / "request.json"
            request.write_text(json.dumps({"messages": [], "max_tokens": 513}))
            with (patch.object(cdq.sys, "argv", ["cdq", "submit", "--file", str(request)]),
                  redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exit_code):
                cdq.main()
            self.assertEqual(exit_code.exception.code, 2)
            self.assertIn("513 exceeds queue cap 512", err.getvalue())
            with closing(cdq.db()) as c:
                self.assertEqual(c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 1)
                with patch.object(cdq, "MAX_TOKENS_CAP", 511), patch.object(cdq.http.client, "HTTPConnection") as http:
                    self.assertTrue(cdq.work_one(c, self.logs.append, clock=self.clock.time,
                                                 monotonic=self.clock.monotonic))
                    http.assert_not_called()
            self.assertEqual((cdq.get(jid)["status"], cdq.get(jid)["stop_reason"]), ("failed", "token-cap"))

    def test_complete_answer_at_token_limit_is_done(self):
        for content, params in (("answer", {}), ('{"value":1}', {"response_format": {"type": "json_object"}})):
            with self.subTest(params=params):
                jid = cdq.submit([], max_tokens=20, max_run_s=600, **params)
                event = {"choices": [{"delta": {"content": content}, "finish_reason": "stop"}],
                         "usage": {"completion_tokens": 20}}
                with closing(cdq.db()) as c:
                    self.assertTrue(self.work(c, None, [("data: " + json.dumps(event)).encode()]))
                job = cdq.get(jid)
                self.assertEqual((job["status"], job["stop_reason"], job["content"]), ("done", "stop", content))

    def test_truncated_json_at_token_limit_is_capped(self):
        for finish, completion in (("length", 10), (None, 20)):
            with self.subTest(finish=finish):
                jid = cdq.submit([], max_tokens=20, max_run_s=600, response_format={"type": "json_object"})
                event = {"choices": [{"delta": {"content": '{"value":', "reasoning_content": "thinking"},
                                      "finish_reason": finish}], "usage": {"completion_tokens": completion}}
                with closing(cdq.db()) as c:
                    self.assertTrue(self.work(c, None, [("data: " + json.dumps(event)).encode()]))
                    self.assertFalse(self.work(c, None))
                self.assertEqual(cdq.get(jid)["status"], "capped")
                self.assertEqual(cdq.get(jid)["stop_reason"], "length")
                self.assertEqual(cdq.get_failure(jid)["content"], '{"value":')

    def test_json_mode_retries_invalid_json_and_accepts_complete_json(self):
        jid = cdq.submit([], max_tokens=20, max_run_s=600, response_format={"type": "json_schema"})
        with closing(cdq.db()) as c:
            event = {"choices": [{"delta": {"content": "partial"}, "finish_reason": "stop"}],
                     "usage": {"completion_tokens": 20}}
            self.assertTrue(self.work(c, None, [("data: " + json.dumps(event)).encode()]))
            self.assertEqual(cdq.get(jid)["stop_reason"], "invalid-json")
            self.clock.sleep(60)
            event = {"choices": [{"delta": {"content": '{"value":1}'}, "finish_reason": "stop"}]}
            self.assertTrue(self.work(c, None, [("data: " + json.dumps(event)).encode()]))
        self.assertEqual((cdq.get(jid)["status"], cdq.get(jid)["stop_reason"]), ("done", "stop"))
        self.assertEqual(cdq.get_failure(jid)["content"], "partial")

    def test_disabled_sensors_clear_stale_hold_at_startup(self):
        with closing(cdq.db()) as c:
            c.execute("INSERT INTO worker_state VALUES(1, 1200, 1200, 'ups', 9000, 1, 1)")
            limits = cdq.QueueLimits(c, self.logs.append, clock=self.clock.time,
                                     monotonic=self.clock.monotonic, heat_on=False, ups_on=False)
            limits.sample(c)
            self.assertEqual(self.logs, ["queue hold: none"])
            self.assertIsNone(cdq.worker_state(c)["hold_since"])
            self.assertIsNone(limits.stop_reason)

    def test_prune_keeps_active_rows_and_recent_completions(self):
        old, recent, pending, active = [cdq.submit([]) for _ in range(4)]
        past = self.clock.now - 2 * 86400
        with closing(cdq.db()) as c:
            c.execute("UPDATE jobs SET created=?", (past,))
            c.executemany("UPDATE jobs SET status='done', finished=? WHERE id=?",
                          [(past, old), (self.clock.now, recent)])
            c.execute("UPDATE jobs SET status='running' WHERE id=?", (active,))
            c.executemany("INSERT INTO runs VALUES (?, 1, ?, ?, 'done')",
                          [(old, past, past), (recent, past, self.clock.now), (active, past, None)])
            with (patch.object(cdq.sys, "argv", ["cdq", "prune", "--older-than", "1"]),
                  redirect_stdout(io.StringIO()) as output):
                cdq.main()
            self.assertEqual(json.loads(output.getvalue()), {"jobs": 1, "runs": 1})
            self.assertEqual({row["id"] for row in c.execute("SELECT id FROM jobs")}, {recent, pending, active})
            self.assertEqual({row["job_id"] for row in c.execute("SELECT job_id FROM runs")}, {recent, active})

    def test_stats_and_list_close_their_connections(self):
        for args in (["stats"], ["list"]):
            c = cdq.db()
            with (patch.object(cdq, "db", return_value=c), patch.object(cdq.sys, "argv", ["cdq", *args]),
                  redirect_stdout(io.StringIO())):
                cdq.main()
            with self.assertRaises(sqlite3.ProgrammingError):
                c.execute("SELECT 1")

    def setup_limits(self, c):
        limits = cdq.QueueLimits(c, self.logs.append, clock=self.clock.time,
                                  monotonic=self.clock.monotonic, ups=self.read_ups)
        self.sample(c, limits)
        return limits

    def read_ups(self):
        if not self.ups_available:
            raise OSError("offline")
        return self.clock.time(), self.ups

    def sample(self, c, limits, heat=82):
        if heat is not None:
            self.prom.write_text(f'gpu_vram_temp_celsius{{gpu="0"}} 78\ngpu_vram_temp_celsius{{gpu="1"}} {heat}\n')
            os.utime(self.prom, (self.clock.time(), self.clock.time()))
        limits.sample(c)

    def work(self, c, limits, chunks=(ANSWER,)):
        stream = FakeStream(chunks)
        with patch.object(cdq.http.client, "HTTPConnection", return_value=stream):
            return cdq.work_one(c, self.logs.append, limits=limits, clock=self.clock.time,
                                  monotonic=self.clock.monotonic)

    def assert_stop(self, c, limits, trigger, expected):
        jid = cdq.submit([], max_run_s=600, max_attempts=1, deadline_s=5)

        def chunks():
            yield PARTIAL
            self.clock.sleep(10)
            trigger()
            self.assertTrue(active_stream.socket_stopped.wait(4), "watcher did not close the stream")

        active_stream = FakeStream(chunks())
        with patch.object(cdq.http.client, "HTTPConnection", return_value=active_stream):
            self.assertTrue(cdq.work_one(c, self.logs.append, limits=limits, clock=self.clock.time,
                                           monotonic=self.clock.monotonic))
        job = cdq.get(jid)
        self.assertEqual((job["status"], job["attempts"], job["content"]), ("pending", 0, None))
        self.assertEqual(job["error"], expected)
        self.assertEqual(job["held_s"], 10)
        self.assertEqual(cdq.get_failure(jid)["content"], "partial")
        self.assertEqual(job["stop_reason"], expected)
        self.assertEqual(cdq.budget_used(c, self.clock.time()), 10)
        self.assertFalse(self.work(c, limits))
        return jid

    def assert_rerun(self, c, limits, jid, outcome):
        self.assertTrue(self.work(c, limits))
        job = cdq.get(jid)
        self.assertEqual((job["status"], job["attempts"], job["content"]), ("done", 1, "answer"))
        rows = c.execute("SELECT attempt, outcome FROM runs WHERE job_id=? ORDER BY rowid", (jid,))
        self.assertEqual([tuple(row) for row in rows], [(1, outcome), (1, "done")])

    def test_heat_holds_at_90_and_resets_cooldown_at_86(self):
        with closing(cdq.db()) as c:
            limits = self.setup_limits(c)
            original = cdq.submit([], deadline_s=30, max_run_s=600)
            self.sample(c, limits, 90)
            self.assertEqual(cdq.worker_state(c)["hold"], "heat")
            self.assertIsNone(limits.stop_reason)
            self.assertFalse(self.work(c, limits))
            self.clock.sleep(90)
            submitted_during = cdq.submit([], deadline_s=30, max_run_s=600)
            self.sample(c, limits, 82)
            self.clock.sleep(179)
            self.sample(c, limits, 86)
            self.clock.sleep(1)
            self.sample(c, limits, 82)
            self.clock.sleep(179)
            self.sample(c, limits, 82)
            self.assertFalse(self.work(c, limits))
            self.clock.sleep(1)
            self.sample(c, limits, 82)
            self.assertEqual(cdq.worker_state(c)["hold"], "none")
            self.assertEqual(cdq.get(original)["deadline"], self.clock.time() + 30)
            self.assertEqual(cdq.get(submitted_during)["deadline"], self.clock.time() + 30)
            self.assertTrue(self.work(c, limits))

    def test_heat_stop_and_restart_preserve_hold_and_retry_allowance(self):
        with closing(cdq.db()) as c:
            limits = self.setup_limits(c)
            jid = self.assert_stop(c, limits, lambda: self.sample(c, limits, 92), "held-heat")
            restarted = self.setup_limits(c)
            self.assertEqual(cdq.worker_state(c)["hold"], "heat")
            self.clock.sleep(180)
            self.sample(c, restarted, 82)
            self.assert_rerun(c, restarted, jid, "held-heat")

    def test_ups_stop_and_require_180_seconds_online(self):
        with closing(cdq.db()) as c:
            limits = self.setup_limits(c)

            def battery():
                self.ups = 3
                self.sample(c, limits)

            jid = self.assert_stop(c, limits, battery, "held-ups")
            self.ups = 2
            self.sample(c, limits)
            self.clock.sleep(179)
            self.sample(c, limits)
            self.assertFalse(self.work(c, limits))
            self.clock.sleep(1)
            self.sample(c, limits)
            self.assert_rerun(c, limits, jid, "held-ups")

    def test_ups_non_battery_mode_holds_starts_without_stopping(self):
        with closing(cdq.db()) as c:
            limits = self.setup_limits(c)
            self.ups = 4  # e.g. onBoost: still on mains power
            self.sample(c, limits)
            self.assertIsNone(limits.stop_reason)
            self.assertEqual(cdq.worker_state(c)["hold"], "ups")
            cdq.submit([], max_run_s=600)
            self.assertFalse(self.work(c, limits))
            self.ups = 2
            self.sample(c, limits)
            self.clock.sleep(180)
            self.sample(c, limits)
            self.assertTrue(self.work(c, limits))

    def test_capped_while_stream_is_silent_and_never_retried(self):
        with closing(cdq.db()) as c:
            limits = self.setup_limits(c)
            jid = cdq.submit([], max_run_s=0.1, max_attempts=3)

            def chunks():
                yield PARTIAL
                self.clock.sleep(1)
                self.assertTrue(stream.socket_stopped.wait(3))

            stream = FakeStream(chunks())
            with patch.object(cdq.http.client, "HTTPConnection", return_value=stream):
                self.assertTrue(cdq.work_one(c, self.logs.append, limits=limits, clock=self.clock.time,
                                               monotonic=self.clock.monotonic))
            job = cdq.wait(jid, timeout=0)
            self.assertEqual((job["status"], job["attempts"], job["content"]), ("capped", 1, None))
            self.assertEqual(job["error"], "run cap 0.1s reached after 1.0s")
            self.assertEqual(job["stop_reason"], "capped")
            self.assertEqual(cdq.get_failure(jid)["content"], "partial")
            self.assertFalse(self.work(c, limits))
            self.assertEqual(cdq.stats()["run_outcomes"], {"capped": 1})

    def test_default_cap_warns_and_stays_out_of_request(self):
        with patch.object(cdq, "MAX_RUN_S", 1200), self.assertLogs(level="WARNING") as logs:
            jid = cdq.submit([], kind="omitted")
        self.assertIn("kind=omitted omitted max_run_s", logs.output[0])
        self.assertEqual(cdq.get(jid)["max_run_s"], 1200)
        self.assertNotIn("max_run_s", json.loads(cdq.get(jid)["request"]))

    def test_sensor_staleness_holds_starts_without_stopping_a_stream(self):
        with closing(cdq.db()) as c:
            limits = self.setup_limits(c)
            jid = cdq.submit([], deadline_s=1, max_run_s=600)

            def chunks():
                self.ups_available = False
                self.clock.sleep(61)
                self.sample(c, limits, None)
                self.assertEqual(cdq.worker_state(c)["hold"], "sensor")
                self.assertEqual(limits.faults, (True, False))
                self.clock.sleep(60)
                self.sample(c, limits, None)
                self.sample(c, limits, None)
                self.assertEqual(limits.faults, (True, True))
                self.assertIsNone(limits.stop_reason)
                yield ANSWER

            self.assertTrue(self.work(c, limits, chunks()))
            self.assertEqual(cdq.get(jid)["status"], "done")
            pending = cdq.submit([], max_run_s=600)
            self.assertFalse(self.work(c, limits))
            self.assertEqual(cdq.get(pending)["status"], "pending")
            self.assertEqual(self.logs.count("UPS sensor unavailable or stale"), 1)
            self.assertEqual(self.logs.count("VRAM sensor unavailable or stale"), 1)

    def test_wait_timeout_excludes_hold_across_release(self):
        with closing(cdq.db()) as c:
            limits = self.setup_limits(c)
            jid = cdq.submit([], deadline_s=5, max_run_s=600)
            self.sample(c, limits, 90)
            sleep = self.clock.sleep
            self.sample(c, limits)

            def advance(seconds):
                sleep(seconds)
                self.sample(c, limits)
                if cdq.worker_state(c)["hold"] == "none":
                    self.assertTrue(self.work(c, limits))

            with patch.object(self.clock, "sleep", side_effect=advance):
                self.assertEqual(cdq.wait(jid, timeout=5, poll=3)["status"], "done")
            self.assertEqual(cdq.get(jid)["held_s"], 180)

    def test_worker_budget_and_hold_reach_metrics(self):
        with closing(cdq.db()) as c, patch.object(cdq, "BUDGET_S", 3000):
            limits = self.setup_limits(c)
            self.sample(c, limits, 90)
        lines = cdq.metrics().splitlines()
        self.assertIn("cdq_budget_seconds 3000", lines)
        self.assertIn('cdq_hold{hold="heat"} 1', lines)
        self.assertIn('cdq_hold{hold="none"} 0', lines)
        self.assertEqual(cdq.stats()["budget_s"], 3000)

    def test_metrics_exports_counter_per_kind(self):
        with closing(cdq.db()) as c:
            capped = cdq.submit([], kind='quoted"kind', max_run_s=600)
            cdq.submit([], kind="pending", max_run_s=600)
            c.execute("UPDATE jobs SET status='capped' WHERE id=?", (capped,))
        lines = cdq.metrics().splitlines()
        self.assertIn("# TYPE cdq_jobs_capped_total counter", lines)
        self.assertIn(r'cdq_jobs_capped_total{kind="quoted\"kind"} 1', lines)
        self.assertIn('cdq_jobs_capped_total{kind="pending"} 0', lines)
        self.assertIn('cdq_jobs{status="capped"} 1', lines)

    def test_disabled_sensors_never_hold(self):
        with closing(cdq.db()) as c:
            limits = cdq.QueueLimits(c, self.logs.append, clock=self.clock.time, monotonic=self.clock.monotonic,
                                      vram=self.fail, ups=self.fail, heat_on=False, ups_on=False)
            limits.sample(c)
            self.assertEqual(cdq.worker_state(c)["hold"], "none")
            self.assertIsNone(limits.stop_reason)
            cdq.submit([], max_run_s=600)
            self.assertTrue(self.work(c, limits))

    def test_nut_style_flag_mapping(self):
        # NUT exporter: network_ups_tools_ups_status{flag="OB"} is 1 on battery, 0 otherwise.
        with closing(cdq.db()) as c, patch.multiple(cdq, UPS_ONLINE=frozenset({0}),
                                                       UPS_ON_BATTERY=frozenset({1}), UPS_UNKNOWN=frozenset()):
            self.ups = 0
            limits = self.setup_limits(c)
            self.assertEqual(cdq.worker_state(c)["hold"], "none")
            self.ups = 1
            self.sample(c, limits)
            self.assertEqual((cdq.worker_state(c)["hold"], limits.stop_reason), ("ups", "held-ups"))

    def test_textfile_extra_labels_and_gpu_count(self):
        self.prom.write_text('# HELP x\ngpu_vram_temp_celsius{host="a",gpu="0"} 70\n'
                             'gpu_vram_temp_celsius{gpu="1",host="a"} 75 1700000000000\nother{gpu="2"} 99\n')
        os.utime(self.prom, (self.clock.time(), self.clock.time()))
        self.assertEqual(cdq.read_vram(self.clock.time()), 75)
        with patch.object(cdq, "GPU_COUNT", 3), self.assertRaises(ValueError):
            cdq.read_vram(self.clock.time())
        self.clock.sleep(61)
        with self.assertRaises(ValueError):
            cdq.read_vram(self.clock.time())

    def test_nvidia_smi_source(self):
        done = subprocess.CompletedProcess([], 0, stdout="0, 61\n1, 67\n")
        with patch.object(cdq.subprocess, "run", return_value=done) as run, \
                patch.object(cdq, "HEAT_SOURCE", "nvidia-smi"):
            self.assertEqual(cdq.read_heat(0), 67)
        self.assertIn("--query-gpu=index,temperature.gpu", run.call_args.args[0])
        with patch.object(cdq.subprocess, "run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 5)), \
                patch.object(cdq, "HEAT_SOURCE", "nvidia-smi"), self.assertRaises(OSError):
            cdq.read_heat(0)

    def test_submit_needs_a_model(self):
        with patch.object(cdq, "MAIN_MODEL", ""), self.assertRaises(ValueError):
            cdq.submit([], max_run_s=600)
        jid = cdq.submit([], max_run_s=600, model="other")
        self.assertEqual(json.loads(cdq.get(jid)["request"])["model"], "other")

    def test_migrate_old_database_and_run_legacy_job(self):
        with closing(sqlite3.connect(cdq.DB_PATH)) as c:
            c.executescript(OLD_SCHEMA)
            c.execute("INSERT INTO jobs(id, kind, request, created, deadline, status, content) "
                      "VALUES('finished', 'legacy', '{}', 0, 1, 'done', 'old answer')")
            c.commit()
        with closing(cdq.db()) as c, patch.object(cdq, "MAX_RUN_S", 123):
            job = cdq.get("old")
            self.assertIsNone(job["topic"])
            self.assertIsNone(job["max_run_s"])
            self.assertEqual(job["held_s"], 0)
            self.assertIsNone(job["stop_reason"])
            self.assertEqual(cdq.get("finished")["stop_reason"], "unknown")
            self.assertEqual(cdq.get("finished")["content"], "old answer")
            limits = self.setup_limits(c)
            self.assertTrue(self.work(c, limits))
            job = cdq.get("old")
            self.assertEqual((job["status"], job["max_run_s"]), ("done", 123))

    def test_prometheus_range_preserves_original_timestamp(self):
        payload = {"status": "success", "data": {"result": [{"values": [[9876.4, "3"]]}]}}
        response = io.BytesIO(json.dumps(payload).encode())
        with patch.object(cdq.urllib.request, "urlopen", return_value=response) as request:
            self.assertEqual(cdq.read_ups(), (9876.4, 3))
        url = request.call_args.args[0]
        self.assertIn('ups_status{instance="ups1"}[121s]',
                      cdq.urllib.parse.parse_qs(cdq.urllib.parse.urlsplit(url).query)["query"][0])
        self.assertEqual(request.call_args.kwargs["timeout"], 1)


if __name__ == "__main__":
    unittest.main()
