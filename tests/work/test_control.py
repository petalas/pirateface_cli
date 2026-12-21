"""Worker status and event output. All checkpoints are temporary and HTTP stays offline."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock
from urllib.request import OpenerDirector

from pirateface import cli
from pirateface._internal import key
from pirateface.seed import user
from pirateface.work import checkpoint, control


class WorkerStatus(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(checkpoint, "STATE_FILE", self.directory / "work-lease.json"))
        self.enterContext(mock.patch.object(key, "KEY_FILE", self.directory / "key"))
        self.enterContext(mock.patch.object(user, "YES", False))
        self.enterContext(mock.patch.dict(os.environ, {"PF_NO_BLOCK_PROOFS": "1", "HF_TOKEN": ""}))
        os.environ.pop("PIRATEFACE_KEY", None)
        self.http = self.enterContext(mock.patch.object(OpenerDirector, "open", side_effect=AssertionError("offline")))

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["pf", "work", *args]), redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(cli.main(), 0)
        return out.getvalue(), err.getvalue()

    def status(self, *args):
        out, err = self.run_cli("--status", "--json", *args)
        self.assertEqual(err, "")
        data = json.loads(out)
        self.assertEqual(data["schema"], 1)
        return data["lanes"]

    def test_empty_or_invalid_snapshots_need_no_key_or_network(self):
        self.assertEqual(self.run_cli("--status"), ("No local workers.\n", ""))
        (self.directory / "work-status-broken.json").write_text("{")
        self.assertEqual(self.status(), [])
        self.http.assert_not_called()

    def test_stale_marker_does_not_make_a_stopped_worker_active(self):
        with control.running("box") as worker:
            worker.publish("listed", "org/model")
            worker.publish("polling")
        worker.live_path.touch()
        (row,) = self.status()
        self.assertFalse(row["active"])
        self.assertIsNone(row["repo"])
        self.assertEqual((row["last_repo"], row["last_result"]), ("org/model", "listed"))
        with control.running("box"):
            (row,) = self.status()
            self.assertTrue(row["active"])
            self.assertIsNone(row["last_repo"])

    def test_status_distinguishes_a_live_worker_from_its_last_snapshot(self):
        events = io.StringIO()
        with control.running(None, events) as worker:
            worker.publish("hashing", "org/model")
            worker.progress(2, 4)
            worker.publish("retrying", "org/model", delay=30, error="unreachable", status=503)
            text, _ = self.run_cli("--status")
            for part in ("(unnamed)", "running", "retrying", "50.0%", "HTTP 503", "30 s"):
                self.assertIn(part, text)
            (row,) = self.status()
            self.assertIsNone(row["name"])
            self.assertTrue(row.pop("active"))
            event = json.loads(events.getvalue().splitlines()[-1])
            self.assertEqual(event, {"schema": 1, **row})
            self.assertNotIn("run_id", event)
            self.assertEqual((event["retries"], event["retry_seconds"]), (1, 30))
        with control.running("box") as other:
            other.publish("pending", "org/other")
            (named,) = self.status("--name", "box")
            self.assertEqual((named["name"], named["last_result"]), ("box", "pending"))
            self.assertEqual({r["name"]: r["active"] for r in self.status()}, {None: False, "box": True})
        self.assertIn("stopped", self.run_cli("--status", "--name", "box")[0])
        self.http.assert_not_called()

    def test_conflicting_flags_are_rejected_before_acting(self):
        for flags in (
            ("--drain", "--status"),
            ("--drain", "--log-json"),
            ("--status", "--log-json"),
            ("--status", "--clear-progress"),
            ("--status", "--once"),
            ("--allowance", "--log-json"),
        ):
            with self.subTest(flags=flags):
                with self.assertRaises(SystemExit) as caught:
                    self.run_cli(*flags)
                self.assertNotEqual(caught.exception.code, 0)
        self.http.assert_not_called()

    def run_job(self, status, *flags):
        job = {
            "leaseId": "private-lease",
            "repoId": "org/model",
            "revision": "a" * 40,
            "files": [{"path": "model.gguf", "size": 4}],
        }

        def reply(request, timeout):
            url = request.full_url
            if "/resolve/" in url:
                stream = io.BytesIO(b"data")
                stream.status = 206
                stream.headers = {"Content-Range": "bytes 0-3/4"}
                stream.geturl = lambda: url
                return stream
            if url.endswith("/api/work/lease"):
                answer = {} if "leaseId" in json.loads(request.data) else job
            elif url.endswith("/api/work/complete"):
                answer = {"ok": True, "status": status, "message": "private-message"}
            elif "/api/models/" in url or url.endswith("/api/trackers"):
                answer = {}  # public repository and no extra trackers
            else:
                self.fail(f"unexpected request: {url}")
            stream = io.BytesIO(json.dumps(answer).encode())
            stream.status = 200
            return stream

        self.http.side_effect = reply
        os.environ["PIRATEFACE_KEY"] = "pfct_private"
        out, err = self.run_cli("--once", "-y", "--log-json", *flags)
        self.assertIn("leased", err)
        events = [json.loads(line) for line in out.splitlines()]
        for event in events:
            self.assertEqual(event["schema"], 1)
        self.assertEqual((events[-1]["bytes_done"], events[-1]["bytes_total"]), (4, 4))
        for secret in ("pfct_private", "private-lease", "private-message", "run_id"):
            self.assertNotIn(secret, out)
        return events, err

    def test_log_json_keeps_the_job_summary_and_result_on_stderr(self):
        events, err = self.run_job("approved")
        self.assertIn("\n    listed ", err)
        self.assertEqual(
            [e["phase"] for e in events], ["starting", "polling", "verifying", "hashing", "submitting", "listed"]
        )
        for event in events:
            self.assertIsNone(event["name"])

    def test_pending_review_is_not_reported_as_listed(self):
        events, err = self.run_job("pending", "--name", "box")
        self.assertIn("\n    pending ", err)
        self.assertNotIn("\n    listed ", err)
        self.assertNotIn("listed", [event["phase"] for event in events])
        (row,) = self.status("--name", "box")
        self.assertEqual((row["phase"], row["last_result"]), ("pending", "pending"))
        self.assertEqual(events[-1]["name"], "box")
