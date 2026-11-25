"""Software-only runner checks: fake executable/proc records, mocked subprocess.

No application starts, no model imports/hashes, and no user audio is opened.
Any WAV bytes are a tiny synthetic test fixture created within this directory.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("prepared_synthesis_runner", ROOT / "run_cpu_comparison.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class PreparedRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="synthetic-runner-", dir=ROOT)
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def args(self, **updates):
        values = dict(source=False, frozen_executable=None, expected_executable_sha256=None,
                      expected_commit=runner.PLANNED_COMMIT, owned_source_report=None, owned_source_proof=None)
        values.update(updates)
        return SimpleNamespace(**values)

    def proof_fixture(self):
        app = self.root / "fixture-app"; app.write_bytes(b"synthetic executable fixture\n"); app.chmod(0o755)
        (self.root / "BUILD-INFO.json").write_text(json.dumps({
            "commit": runner.PLANNED_COMMIT, "python": "3.12.15", "edition": "Synthetic CPU fixture"}))
        report = self.root / "source-proof.json"
        checks = {key: True for key in ("chatterbox_studio.engine", "chatterbox_studio.jobs",
            "chatterbox_studio.speech_check", "chatterbox_studio.paths", "chatterbox_studio.model_downloads", "plagued_ai", "launcher")}
        report.write_text(json.dumps({"status": "passed", "checks": checks}))
        digest = hashlib.sha256(app.read_bytes()).hexdigest()
        proof = self.root / "source-provenance.json"
        proof.write_text(json.dumps({"candidate_commit": runner.PLANNED_COMMIT,
            "executable_path": str(app), "executable_sha256": digest,
            "build_info_path": str(self.root / "BUILD-INFO.json"),
            "owned_source_report": str(report), "owned_source_report_sha256": hashlib.sha256(report.read_bytes()).hexdigest()}))
        return self.args(frozen_executable=app, expected_executable_sha256=digest,
                         owned_source_report=report, owned_source_proof=proof)

    def test_frozen_mode_pins_executable_and_build_source(self):
        args = self.proof_fixture()
        proof = runner.qualify_execution(args)
        self.assertIs(proof["frozen"], True)
        self.assertEqual(proof["command_prefix"], [str(args.frozen_executable)])
        self.assertEqual(proof["build_info"]["commit"], runner.PLANNED_COMMIT)
        args.expected_executable_sha256 = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "SHA256 pin"):
            runner.qualify_execution(args)

    def test_wrong_build_commit_is_rejected(self):
        args = self.proof_fixture()
        args.expected_commit = "0" * 40
        with self.assertRaisesRegex(RuntimeError, "BUILD-INFO commit"):
            runner.qualify_execution(args)

    def test_stale_source_provenance_cannot_qualify_another_artifact(self):
        args = self.proof_fixture()
        proof = json.loads(args.owned_source_proof.read_text()); proof["executable_sha256"] = "1" * 64
        args.owned_source_proof.write_text(json.dumps(proof))
        with self.assertRaisesRegex(RuntimeError, "provenance does not bind"):
            runner.qualify_execution(args)

    def test_changed_passing_boolean_report_is_rejected(self):
        args = self.proof_fixture()
        data = json.loads(args.owned_source_report.read_text()); data["checks"]["extra"] = True
        args.owned_source_report.write_text(json.dumps(data))
        with self.assertRaisesRegex(RuntimeError, "bound provenance report"):
            runner.qualify_execution(args)

    def test_modes_are_explicit_and_frozen_pin_is_required(self):
        with self.assertRaisesRegex(RuntimeError, "Select --frozen-executable"):
            runner.qualify_execution(self.args())
        args = self.proof_fixture(); args.expected_executable_sha256 = None
        with self.assertRaisesRegex(RuntimeError, "exact --expected-executable-sha256"):
            runner.qualify_execution(args)
        with self.assertRaisesRegex(RuntimeError, "do not apply"):
            runner.qualify_execution(self.args(source=True, expected_executable_sha256="0" * 64))

    def test_group_rss_includes_reparented_child_and_excludes_other_sessions(self):
        proc = self.root / "proc"; proc.mkdir()
        for pid, ppid, group, session, state, rss in (
            (100, 77, 100, 100, "S", 10), (101, 1, 100, 100, "S", 20),
            (102, 1, 100, 100, "Z", 90), (200, 1, 200, 200, "S", 80),
            (201, 1, 100, 999, "S", 70),
        ):
            folder = proc / str(pid); folder.mkdir()
            (folder / "stat").write_text(f"{pid} (fixture ) (worker)) {state} {ppid} {group} {session} 0 0\n")
            (folder / "status").write_text(f"Name:\tfixture\nVmRSS:\t{rss} kB\n")
        sample = runner.process_group_snapshot(100, proc)
        self.assertEqual(sample["rss_bytes"], 30 * 1024)
        self.assertEqual(set(sample["members"]), {100, 101})

    def execute_mocked(self, *, frozen=True, rss=1024, timeout=False, hard_kill=False):
        execution = {"mode": "frozen", "frozen": True,
                     "command_prefix": ["SYNTHETIC-NOT-EXECUTED"], "working_directory": str(self.root)}
        process = SimpleNamespace(pid=100, returncode=None)
        usage = SimpleNamespace(ru_maxrss=10, ru_utime=.01, ru_stime=.002)

        def fake_launch(command, **kwargs):
            # This stub replaces Popen entirely. It never starts the prefix.
            request = json.loads(Path(command[-2]).read_text())
            audio = Path(request["output_path"])
            with wave.open(str(audio), "wb") as sound:
                sound.setnchannels(1); sound.setsampwidth(2); sound.setframerate(8000)
                sound.writeframes(struct.pack("<h", 1000) * 80)
            metadata = {**request, "original_text": request["text"], "device_used": "cpu",
                "effective_settings": runner.EXPECTED_SETTINGS,
                "generation_kwargs": {"temperature": .8, "exaggeration": .5, "cfg_weight": .5},
                "render_plan": [{"kind": "speech", "text": request["prepared_text"], "pause_ms": 0,
                                 "rate": 1., "volume": 1., "emphasis": False}]}
            audio.with_suffix(".json").write_text(json.dumps(metadata))
            Path(command[-1]).write_text(json.dumps({"status": "passed", "frozen": frozen, "audio": str(audio)}))
            return process

        group_samples = [{"rss_bytes": rss, "members": [101]}, {"rss_bytes": 0, "members": []}]
        with patch.object(runner.subprocess, "Popen", side_effect=fake_launch), \
             patch.object(runner.os, "wait4", return_value=(100, 0, usage)) as waited, \
             patch.object(runner, "process_group_snapshot", side_effect=group_samples) as groups, \
             patch.object(runner, "memory_available", return_value=40 * 1024**3), \
             patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(free=100 * 1024**3)), \
             patch.object(runner.os, "killpg") as killed, \
             patch.object(runner.time, "sleep"), \
             patch.object(runner.time, "monotonic", side_effect=[0., 299. if hard_kill else 295. if timeout else .1,
                                                               299.2 if hard_kill else 295.2 if timeout else .2]):
            if timeout or hard_kill or rss >= runner.RSS_BUDGET_BYTES or not frozen:
                with self.assertRaises(RuntimeError):
                    runner.run_one("baseline", self.root, {}, execution)
                result = json.loads((self.root / "baseline/resource-report.json").read_text())
            else:
                result = runner.run_one("baseline", self.root, {}, execution)
            waited.assert_called_once()  # parent already reaped on first iteration
            self.assertEqual(groups.call_count, 2)  # remaining group was still monitored
            return result, killed.call_args_list

    def test_bootloader_parent_exit_does_not_end_monitoring(self):
        result, killed = self.execute_mocked()
        self.assertEqual(result["software_acceptance"], "passed")
        self.assertIs(result["application_frozen"], True)
        self.assertEqual(killed, [])

    def test_entire_group_gets_timeout_signal_after_parent_exit(self):
        result, killed = self.execute_mocked(timeout=True)
        self.assertEqual(result["stop_reason"], runner.DEADLINE_REASON)
        self.assertEqual(killed[0].args, (100, signal.SIGTERM))
        self.assertLess(result["wall_seconds"], 300)

    def test_entire_group_is_hard_killed_before_300_seconds(self):
        result, killed = self.execute_mocked(hard_kill=True)
        self.assertEqual(killed[0].args, (100, signal.SIGKILL))
        self.assertEqual(result["deadline_hard_kill_at_seconds"], 299)
        self.assertLess(result["wall_seconds"], 300)

    def test_entire_group_rss_limit_is_enforced(self):
        result, killed = self.execute_mocked(rss=runner.RSS_BUDGET_BYTES)
        self.assertIn("process-group RSS", result["stop_reason"])
        self.assertEqual(killed[0].args, (100, signal.SIGTERM))

    def test_source_report_cannot_pass_as_frozen_acceptance(self):
        result, _ = self.execute_mocked(frozen=False)
        self.assertNotIn("software_acceptance", result)

    def test_emergency_cleanup_waits_for_group_after_entry_was_reaped(self):
        process = SimpleNamespace(pid=100, returncode=0)
        with patch.object(runner.os, "killpg") as killed, \
             patch.object(runner, "process_group_snapshot", side_effect=[{"members": [101]}, {"members": []}]) as groups, \
             patch.object(runner.time, "sleep"):
            result = runner.emergency_cleanup(process, True, self.root, ValueError("synthetic monitor failure"))
        self.assertEqual(groups.call_count, 2)
        self.assertEqual(killed.call_args.args, (100, signal.SIGKILL))
        self.assertTrue(result["group_drained"])
        self.assertFalse(result["resource_gate_retained"])

    def test_incomplete_cleanup_persists_resource_hold(self):
        process = SimpleNamespace(pid=100, returncode=0)
        with patch.object(runner.os, "killpg"), \
             patch.object(runner.time, "monotonic", side_effect=[0., 6., 6.]):
            result = runner.emergency_cleanup(process, True, self.root, ValueError("synthetic monitor failure"))
        self.assertFalse(result["group_drained"])
        self.assertTrue(result["resource_gate_retained"])
        self.assertTrue(json.loads((self.root / "emergency-cleanup.json").read_text())["resource_gate_retained"])


if __name__ == "__main__":
    unittest.main()
