import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import experiment_finalize as ef
import research_sync as rs

class FinalizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.evidence = self.root / "evidence"
        self.evidence.mkdir()
        self.journals = self.root / "journals"
        self.state = self.root / "state"
        (self.state / "receipts").mkdir(parents=True)
        self.config = self.root / "config.toml"
        self.config.write_text("state_dir = " + json.dumps(str(self.state)))
        self.spec = dict(project="broadcast-station", experiment_id="FINALIZE-TEST",
            revision=1, source=dict(repository_id=1471026644, commit="a"*40),
            evidence_class="engineering",
            application_update=dict(status="not-required", reason="synthetic test"),
            public_context={"protocol": "synthetic finalization test"},
            public_files=["reproduce.py", "results.json", "missing.json", "restricted.txt"])
        (self.evidence / "reproduce.py").write_text("print('reproduction')")
        (self.evidence / "results.json").write_text('{"value": 3}')
        (self.evidence / "restricted.txt").write_text("/home/example/private")
        self.real_run = subprocess.run
        self.calls = []

    def coordinator(self, args, **kwargs):
        if args[0] != "fake-coordinator":
            return self.real_run(args, **kwargs)
        self.calls.append(args[3])
        if args[3] == "submit":
            self.package = Path(args[4])
        elif args[3] == "run":
            m, data = rs.validate_package(self.package)
            key = ef.job_key(m)
            base = f"{m['project']}/experiments/{m['experiment_id']}/revisions/{m['revision']:04d}/"
            digest = rs.sha(rs.canonical(m))
            files = {base + p: rs.sha(b) for p, b in data.items()}
            files[base + "manifest.json"] = digest
            ef.save(self.state / "receipts" / (key + ".json"), dict(
                key=key, repository_id=rs.DEST_ID, repository=rs.DEST,
                branch="main", commit="b"*40, verified_at=rs.now(),
                manifest_sha256=digest, files=files, source=m["source"],
                application_update=m["application_update"]))
        return subprocess.CompletedProcess(args, 0)

    def register(self, code="pass"):
        return ef.register(self.spec, self.evidence, self.journals,
            [sys.executable, "-c", code], self.evidence)

    def test_success_and_eligible_scripts(self):
        with self.register() as (journal, lock):
            self.assertTrue((journal / "registration.json").is_file())
            with patch.object(ef.subprocess, "run", side_effect=self.coordinator):
                result = ef.execute(journal, lock, self.config, "fake-coordinator")
        self.assertEqual(result["academic"], "verified")
        self.assertEqual(self.calls, ["submit", "run"])
        m, data = rs.validate_package(journal / "package")
        self.assertEqual(m["scientific_status"], "executed")
        self.assertIn("reproduce.py", data)
        self.assertNotIn("restricted.txt", data)
        record = json.loads(data["execution-report.json"])
        self.assertEqual(len(record["omitted_evidence"]), 2)
        self.assertNotIn(str(self.evidence).encode(), data["execution-report.json"])

    def test_failure_reported(self):
        with self.register("raise SystemExit(7)") as (journal, lock):
            with patch.object(ef.subprocess, "run", side_effect=self.coordinator):
                result = ef.execute(journal, lock, self.config, "fake-coordinator")
        self.assertEqual(result["outcome"], "failed")
        self.assertEqual(result["exit_code"], 7)
        self.assertEqual(result["academic"], "verified")

    def test_interrupted_child_reported(self):
        with self.register("import os,signal; os.kill(os.getpid(), signal.SIGTERM)") as (journal, lock):
            with patch.object(ef.subprocess, "run", side_effect=self.coordinator):
                result = ef.execute(journal, lock, self.config, "fake-coordinator")
        self.assertEqual(result["outcome"], "incomplete")
        self.assertEqual(result["academic"], "verified")

    def test_abandoned_recovery_does_not_execute(self):
        with self.register("raise AssertionError('never rerun')") as (journal, lock):
            pass
        with patch.object(ef.subprocess, "run", side_effect=self.coordinator):
            result = ef.recover(journal, self.config, "fake-coordinator")
        self.assertEqual(result["outcome"], "incomplete")
        self.assertIsNone(result["exit_code"])
        self.assertEqual(result["academic"], "verified")
        self.assertFalse((journal / "execution.log").exists())
        with patch.object(ef.subprocess, "run", side_effect=AssertionError("duplicate coordinator call")):
            second = ef.recover(journal, self.config, "fake-coordinator")
        self.assertEqual(second["commit"], result["commit"])

    def test_pending_then_recovery_preserves_frozen_package(self):
        with self.register() as (journal, lock):
            with patch.object(ef.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)):
                result = ef.execute(journal, lock, self.config, "fake-coordinator")
        self.assertEqual(result["academic"], "pending")
        before = (journal / "package" / "manifest.json").read_bytes()
        (self.evidence / "results.json").write_text('{"value": 99}')
        with patch.object(ef.subprocess, "run", side_effect=self.coordinator):
            result = ef.recover(journal, self.config, "fake-coordinator")
        self.assertEqual(result["academic"], "verified")
        self.assertEqual(before, (journal / "package" / "manifest.json").read_bytes())
        self.assertEqual((journal / "package" / "results.json").read_text(), '{"value": 3}')

    def test_duplicate_registration_rejected(self):
        with self.register():
            pass
        with self.assertRaises(FileExistsError):
            with self.register():
                pass

    def test_active_execution_recovery_blocked(self):
        with self.register() as (journal, lock):
            with self.assertRaises(BlockingIOError):
                ef.recover(journal, self.config, "fake-coordinator")

    def test_unsafe_metadata_rejected_before_launch(self):
        self.spec["public_context"]["path"] = "/home/example/private"
        with self.assertRaises(rs.Reject):
            with self.register():
                pass
        self.assertFalse(self.journals.exists())

    def test_inconclusive_declared_result(self):
        self.spec["result_status_file"] = "status.json"
        (self.evidence / "status.json").write_text('{"scientific_status":"unknown"}')
        with self.register() as (journal, lock):
            with patch.object(ef.subprocess, "run", side_effect=self.coordinator):
                result = ef.execute(journal, lock, self.config, "fake-coordinator")
        self.assertEqual(result["outcome"], "unknown")
        self.assertEqual(result["academic"], "verified")

    def test_recover_all_skips_active_and_verified(self):
        with self.register() as (journal, lock):
            self.assertEqual(ef.recover_all(self.journals, self.config, "fake-coordinator")[0]["academic"], "active")
        with patch.object(ef.subprocess, "run", side_effect=self.coordinator):
            self.assertEqual(ef.recover_all(self.journals, self.config, "fake-coordinator")[0]["academic"], "verified")
        with patch.object(ef.subprocess, "run", side_effect=AssertionError("unexpected retry")):
            self.assertEqual(ef.recover_all(self.journals, self.config, "fake-coordinator"), [])

    def test_wrong_receipt_cannot_certify(self):
        with self.register() as (journal, lock):
            with patch.object(ef.subprocess, "run", side_effect=self.coordinator):
                ef.execute(journal, lock, self.config, "fake-coordinator")
        p = self.state / "receipts" / (ef.job_key(self.spec) + ".json")
        bad = ef.load(p)
        bad["manifest_sha256"] = "0"*64
        ef.save(p, bad)
        result = ef.recover(journal, self.config, "fake-coordinator")
        self.assertEqual(result["academic"], "pending")
        self.assertIn("mismatch", result["error"])

if __name__ == "__main__":
    unittest.main()
