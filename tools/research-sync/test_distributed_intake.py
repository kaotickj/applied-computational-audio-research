import json
import shutil
import unittest

from unittest.mock import patch

import research_sync as rs
import distributed_intake as di
import test_research_sync as legacy


class DistributedTests(unittest.TestCase):

    setUp = legacy.Tests.setUp
    git = legacy.Tests.git
    save = legacy.Tests.save
    fake = legacy.Tests.fake
    runok = legacy.Tests.runok

    def producer(self, identifier, extra=False,
                 symlink=False):
        clone = self.p / ("producer-" + identifier)

        self.git(
            "clone", "-b", "main",
            str(self.remote), str(clone)
        )

        def g(*args):
            return self.git("-C", str(clone), *args)

        g("config", "user.name", "Synthetic agent")
        g("config", "user.email", "test@example.invalid")
        g("switch", "-c", "research-submit/" + identifier)

        target = clone / "submissions" / identifier
        target.parent.mkdir(exist_ok=True)
        shutil.copytree(self.pkg, target)

        if symlink:
            (target / "result.json").unlink()
            (target / "result.json").symlink_to(
                "/synthetic/target"
            )

        g("add", "--", str(target))

        if extra:
            (clone / "handoff.md").write_text("overwrite")
            g("add", "--", "handoff.md")

        g("commit", "-m", "Synthetic research submission")
        g("push", "origin", "HEAD")

        return clone

    def intake(self):
        with patch.object(rs, "command",
                          side_effect=self.fake):
            return di.poll(self.s)

    def main_head(self):
        return self.git(
            "--git-dir", str(self.remote),
            "rev-parse", "main"
        )

    def test_two_agents_sequential_integration(self):
        before = self.main_head()

        self.producer("1" * 32)
        self.m["experiment_id"] = "SECOND"
        self.save()
        self.producer("2" * 32)

        results = self.intake()

        self.assertEqual(len(results), 2)
        self.assertEqual(before, self.main_head())
        self.assertEqual(len(self.s.report()), 2)

        self.runok()

        self.assertTrue(all(
            row["state"] == "verified"
            for row in self.s.report()
        ))

        self.assertEqual(self.intake(), [])

    def test_duplicate_submissions(self):
        self.producer("1" * 32)
        self.producer("2" * 32)

        results = self.intake()

        self.assertEqual(len(results), 2)
        self.assertEqual(len(self.s.report()), 1)
        self.assertTrue(results[1]["duplicate"])

    def test_shared_document_overwrite_rejected(self):
        before = self.main_head()

        self.producer("1" * 32, extra=True)
        result = self.intake()[0]

        self.assertEqual(result["state"], "rejected")
        self.assertEqual(self.s.report(), [])
        self.assertEqual(before, self.main_head())

    def test_symlink_rejected(self):
        self.producer("1" * 32, symlink=True)

        self.assertEqual(
            self.intake()[0]["state"], "rejected"
        )
        self.assertEqual(self.s.report(), [])

    def test_immutable_revision_conflict(self):
        self.producer("1" * 32)
        self.intake()

        self.m["scientific_status"] = "superseded"
        self.save()
        self.producer("2" * 32)

        self.assertEqual(
            self.intake()[0]["state"], "rejected"
        )
        self.assertEqual(len(self.s.report()), 1)

    def test_moved_submission_branch_rejected(self):
        clone = self.producer("1" * 32)
        self.intake()

        (clone / "additional.txt").write_text("changed")
        self.git("-C", str(clone), "add", "additional.txt")
        self.git("-C", str(clone), "commit", "-m", "Changed")
        self.git("-C", str(clone), "push", "origin", "HEAD")

        result = self.intake()[0]

        self.assertEqual(result["state"], "rejected")
        self.assertEqual(len(self.s.report()), 1)

    def test_large_submission_history_does_not_block(self):
        refs = "".join(
            f"{'a'*40}\t{di.PREFIX}{i:032x}\n"
            for i in range(1001)
        ).encode()
        with patch.object(di, "git_bytes", return_value=refs):
            self.assertEqual(len(di.remote_refs(self.s)), 1001)

    def test_configurable_batch(self):
        self.s.remote_batch = 1
        self.producer("1" * 32)
        self.m["experiment_id"] = "SECOND"
        self.save()
        self.producer("2" * 32)
        self.assertEqual(len(self.intake()), 1)
        self.assertEqual(len(self.intake()), 1)
        self.assertEqual(len(self.s.report()), 2)

    def test_destination_identity_failure(self):
        with patch.object(
            rs, "command",
            return_value=rs.canonical(dict(
                id=1,
                private=False
            ))
        ):
            with self.assertRaises(rs.Reject):
                di.poll(self.s)

        self.assertEqual(self.s.report(), [])


if __name__ == "__main__":
    unittest.main()
