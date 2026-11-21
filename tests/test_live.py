"""Offline live-snapshot and tail tests. Run from the repo root: python3 -B -m unittest discover -s tests -t ."""
import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import codasaur_queue as cdq


HERE = Path(__file__).resolve().parent
SLOTS = [
    {"is_processing": False},
    {"is_processing": True, "n_prompt_tokens": 12000, "n_prompt_tokens_processed": 7800,
     "next_token": {"n_decoded": 0, "n_remain": 4096}},
]


def chunk(**delta):
    return ("data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n").encode()


class FakeHTTP:
    status = 200

    def __init__(self, chunks):
        self.chunks = chunks

    def connect(self):
        pass

    def request(self, *args, **kwargs):
        pass

    def getresponse(self):
        return self

    def __iter__(self):
        yield from self.chunks
        yield b"data: [DONE]\n\n"

    def close(self):
        pass


@contextlib.contextmanager
def temp_queue():
    with tempfile.TemporaryDirectory(prefix=".test-live-", dir=HERE) as directory:
        with mock.patch.multiple(cdq, DB_PATH=str(Path(directory) / "queue.db"), MAIN_MODEL="test-model"):
            yield Path(directory)


@contextlib.contextmanager
def publishing(writer):
    thread = threading.Thread(target=writer.run, daemon=True)
    thread.start()
    try:
        yield
    finally:
        writer.stop()
        thread.join(3)
        if thread.is_alive():
            raise AssertionError("publisher did not stop")


def running_job(topic=None):
    jid = cdq.submit([{"role": "user", "content": "Test"}], kind="digest", topic=topic)
    now = time.time()
    with contextlib.closing(cdq.db()) as db:
        db.execute("UPDATE jobs SET status='running', attempts=1, started=? WHERE id=?", (now, jid))
        db.execute("INSERT INTO runs(job_id, attempt, started) VALUES(?,1,?)", (jid, now))
    return jid, now


class LiveTests(unittest.TestCase):
    def test_legacy_database_migrates(self):
        with temp_queue(), contextlib.closing(sqlite3.connect(cdq.DB_PATH)) as legacy:
            legacy.executescript(cdq.SCHEMA.split("CREATE TABLE IF NOT EXISTS live")[0]
                                 .replace("cancel INTEGER NOT NULL DEFAULT 0,\n  topic TEXT",
                                          "cancel INTEGER NOT NULL DEFAULT 0"))
            legacy.execute("INSERT INTO jobs(id, kind, request, created, deadline, content, status) "
                           "VALUES('old', 'adhoc', '{}', 0, 1, 'old answer', 'done')")
            legacy.commit()
            self.assertEqual(cdq.get("old")["content"], "old answer")
            self.assertIsNone(cdq.get("old")["topic"])
            jid = cdq.submit([], topic="New topic")
            self.assertEqual(cdq.get(jid)["topic"], "New topic")
            self.assertNotIn("topic", json.loads(cdq.get(jid)["request"]))

    def test_write_cadence_over_simulated_minute(self):
        with temp_queue() as directory:
            jid, started = running_job("Load test")
            writer = cdq.LiveWriter(directory / "live.json", self.fail)
            clock, content, reasoning, writes = 0, [], [], []
            writer.follow(dict(id=jid, attempt=1, started=started), content, reasoning)

            def simulate_stream(delay):
                nonlocal clock
                self.assertEqual(delay, 5)
                for _ in range(delay * 50):
                    content.append("x")
                    reasoning.append("y")
                clock += delay
                if clock == 60:
                    writer.stop()

            def record_write(statement):
                if statement.startswith("INSERT INTO live"):
                    writes.append(clock)

            with (contextlib.closing(cdq.db()) as db,
                  mock.patch.object(cdq.time, "monotonic", side_effect=lambda: clock),
                  mock.patch.object(writer.changed, "wait", side_effect=simulate_stream)):
                db.set_trace_callback(record_write)
                writer.publish(db)
                live = db.execute("SELECT content, reasoning FROM live").fetchone()
                self.assertEqual(tuple(live), ("x" * 2750, "y" * 2750))
                self.assertEqual(json.loads(writer.path.read_text())["content"], live["content"])
            self.assertEqual(writes, list(range(0, 60, 5)))

    def test_stalled_sqlite_write_does_not_stall_stream(self):
        with temp_queue() as directory, contextlib.closing(cdq.db()) as db:
            jid = cdq.submit([], topic="Blocked writer")
            blocked, release, finished, save_returned = (threading.Event() for _ in range(4))
            writer = cdq.LiveWriter(directory / "live.json", self.fail)
            save = writer.save

            def stall(conn, *args):
                def trace(statement):
                    if statement.startswith("INSERT INTO live"):
                        blocked.set()
                        release.wait(5)
                conn.set_trace_callback(trace)
                try:
                    save(conn, *args)
                finally:
                    conn.set_trace_callback(None)
                    save_returned.set()

            def stream():
                self.assertTrue(blocked.wait(2))
                yield chunk(reasoning_content="Read while SQLite was stalled.")
                yield chunk(content="Final answer.")
                finished.set()

            try:
                with (mock.patch.object(writer, "save", side_effect=stall),
                      mock.patch.object(cdq, "gate", return_value=None),
                      mock.patch.object(cdq, "slot_progress") as progress,
                      mock.patch.object(cdq.http.client, "HTTPConnection", return_value=FakeHTTP(stream())),
                      publishing(writer)):
                    try:
                        self.assertTrue(cdq.work_one(db, lambda _: None, writer))
                        self.assertTrue(finished.is_set())
                        self.assertFalse(save_returned.is_set())
                        self.assertEqual(cdq.get(jid)["content"], "Final answer.")
                        progress.assert_not_called()
                    finally:
                        release.set()
                    self.assertTrue(save_returned.wait(2))
                self.assertEqual(db.execute("SELECT count(*) FROM live").fetchone()[0], 0)
                self.assertFalse(writer.path.exists())
            finally:
                release.set()

    def test_tail_prints_deltas_and_exits_on_finish(self):
        with temp_queue(), contextlib.closing(cdq.db()) as db:
            jid, _ = running_job("Fake slots")
            writer = cdq.LiveWriter(None, self.fail)
            metadata = dict(id=jid, attempt=1)
            writer.save(db, metadata, "", "Reading sources.")
            updates = [
                lambda: writer.save(db, metadata, "Found ", "Reading sources."),
                lambda: db.execute("UPDATE jobs SET status='done', content='Found it.', "
                                   "reasoning='Reading sources.' WHERE id=?", (jid,)),
            ]
            out, err = io.StringIO(), io.StringIO()
            with (contextlib.redirect_stdout(out), contextlib.redirect_stderr(err),
                  mock.patch.object(cdq.time, "sleep", side_effect=lambda _: updates.pop(0)()),
                  mock.patch.object(cdq, "_http_json", return_value=SLOTS) as slots):
                cdq.tail("running")
            self.assertEqual(out.getvalue().splitlines(),
                             ["[Reasoning] Reading sources.", "[Answer] Found ", "[Answer] it."])
            self.assertIn("prompt 7800/12000 · decoded 0 · remaining 4096", err.getvalue())
            self.assertTrue(err.getvalue().endswith(" · done\n"))
            self.assertEqual(slots.call_args_list, [
                mock.call(f"/upstream/{cdq.MAIN_MODEL}/slots", timeout=1),
                mock.call(f"/upstream/{cdq.MAIN_MODEL}/slots", timeout=1),
            ])
            self.assertEqual(db.execute("SELECT count(*) FROM live").fetchone()[0], 0)

    def test_slots_are_best_effort(self):
        model = "model with/slash"
        with mock.patch.object(cdq, "_http_json", return_value=[SLOTS[1], SLOTS[1]]) as slots:
            self.assertIsNone(cdq.slot_progress(model))
            slots.assert_called_once_with("/upstream/model%20with%2Fslash/slots", timeout=1)
        with mock.patch.object(cdq, "_http_json", return_value=[SLOTS[0]]):
            self.assertEqual(cdq.slot_progress(model), {"is_processing": False})
        with mock.patch.object(cdq, "_http_json", side_effect=TimeoutError):
            self.assertIsNone(cdq.slot_progress(model))

    def test_topic_comes_only_from_the_job(self):
        self.assertEqual(cdq.display_topic({"kind": "digest", "topic": "Nightly"}, {}), "Nightly")
        self.assertIsNone(cdq.display_topic({"kind": "digest", "topic": None}, {}))


def benchmark(enabled):
    """Run a fixed-rate fake stream for 60 wall-clock seconds and measure worker process CPU."""
    with temp_queue() as directory, contextlib.closing(cdq.db()) as db:
        jid = cdq.submit([], kind="benchmark", topic="60 second stream")
        writer = cdq.LiveWriter(directory / "live.json", print)
        write = writer.save
        writes = 0
        reason = chunk(reasoning_content="Reasoning token ")
        answer = chunk(content="Answer token ")

        def count(*args):
            nonlocal writes
            write(*args)
            writes += 1

        def stream():
            start = time.monotonic()
            for index in range(3000):
                time.sleep(max(0, start + (index + 1) / 50 - time.monotonic()))
                yield reason if index < 2250 else answer

        with (mock.patch.object(cdq, "gate", return_value=None),
              mock.patch.object(cdq.http.client, "HTTPConnection", return_value=FakeHTTP(stream())),
              mock.patch.object(writer, "save", side_effect=count)):
            cpu = time.process_time()
            start = time.monotonic()
            with publishing(writer) if enabled else contextlib.nullcontext():
                cdq.work_one(db, lambda _: None, writer if enabled else None)
            print(f"{'live' if enabled else 'baseline'}: {time.monotonic() - start:.3f} wall s, "
                  f"{time.process_time() - cpu:.6f} worker CPU s, "
                  f"{writes} extra SQLite snapshots, {writes if enabled else 0} atomic JSON publications")
            assert cdq.get(jid)["status"] == "done"


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--benchmark" and sys.argv[2] in ("baseline", "live"):
        benchmark(sys.argv[2] == "live")
    else:
        unittest.main()
