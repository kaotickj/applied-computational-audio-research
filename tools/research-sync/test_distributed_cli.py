import contextlib
import io
import json
import sys
import unittest

from unittest.mock import patch

import research_sync as rs
import distributed_intake as di
import test_distributed_intake as fixtures


class CoordinatorTests(unittest.TestCase):

    setUp = fixtures.DistributedTests.setUp
    git = fixtures.DistributedTests.git
    save = fixtures.DistributedTests.save
    fake = fixtures.DistributedTests.fake
    runok = fixtures.DistributedTests.runok
    producer = fixtures.DistributedTests.producer
    intake = fixtures.DistributedTests.intake
    main_head = fixtures.DistributedTests.main_head

    def cli(self, *args):
        output = io.StringIO()

        with (
            patch.object(sys, "argv", ["research-sync", *args]),
            patch.object(rs, "Sync", return_value=self.s),
            patch.object(rs, "command", side_effect=self.fake),
            contextlib.redirect_stdout(output)
        ):
            code = rs.main()

        return code, json.loads(output.getvalue())

    def test_cli_remote_run_and_receipt(self):
        self.producer("1" * 32)

        code, result = self.cli("run", "--remote")

        self.assertEqual(code, 0)
        self.assertEqual(len(result), 2)

        code, result = self.cli("remote-status")

        self.assertEqual(code, 0)
        row = result["submissions"][0]

        self.assertEqual(row["queue_state"], "verified")
        self.assertEqual(
            row["verified_commit"], self.main_head()
        )

    def test_cli_dry_run_remote_refused(self):
        with (
            patch.object(
                sys, "argv",
                ["research-sync", "run",
                 "--remote", "--dry-run"]
            ),
            patch.object(rs, "Sync") as constructor,
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error
        ):
            rs.main()

        self.assertEqual(error.exception.code, 2)
        constructor.assert_not_called()

    def test_malformed_manifest_rejected(self):
        (self.pkg / "manifest.json").write_text("[]")

        self.producer("1" * 32)

        result = self.intake()

        self.assertEqual(result[0]["state"], "rejected")
        self.assertEqual(self.s.report(), [])

    def test_branch_anomaly_recorded_once(self):
        clone = self.producer("1" * 32)
        self.intake()

        (clone / "extra.txt").write_text("changed")

        self.git("-C", str(clone), "add", "extra.txt")
        self.git("-C", str(clone), "commit", "-m", "Changed")
        self.git("-C", str(clone), "push", "origin", "HEAD")

        self.assertEqual(
            self.intake()[0]["state"], "rejected"
        )

        self.assertEqual(self.intake(), [])
        self.assertEqual(
            len(di.status(self.s)["branch_anomalies"]), 1
        )

    def test_original_run_does_not_poll_remote(self):
        with patch.object(
            di, "poll",
            side_effect=AssertionError("unexpected polling")
        ):
            code, result = self.cli("run")

        self.assertEqual(code, 0)
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
