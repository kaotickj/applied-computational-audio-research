"""Offline synthetic qualification of additive Music Studio registry support."""
import json
import unittest
from unittest.mock import patch

import research_sync as rs
import distributed_intake as di
import test_research_sync as legacy
import test_distributed_intake as distributed


class MusicRegistryTests(unittest.TestCase):
    setUp = legacy.Tests.setUp
    git = legacy.Tests.git
    save = legacy.Tests.save
    runok = legacy.Tests.runok
    producer = distributed.DistributedTests.producer
    intake = distributed.DistributedTests.intake
    main_head = distributed.DistributedTests.main_head

    # Independent fixture identity map, not derived from candidate registry.
    sources = {
        "voice-studio": (1421759542, "kaotickj/plagues-voice-studio", False),
        "broadcast-station": (1471026644, "kaotickj/plagues-broadcast-station-handy", True),
        "music-studio": (1427842480, "kaotickj/plagues-blues-singer-genie", False),
    }

    def fake(self, args, cwd=None):
        if args[0] == "gh":
            route = args[-1]
            if route.startswith("repos/") and "/commits/" not in route:
                name = route.removeprefix("repos/")
                if name != rs.DEST:
                    for ident, full_name, private in self.sources.values():
                        if name == full_name:
                            return rs.canonical(dict(id=ident, full_name=full_name,
                                                     private=private, default_branch="main"))
                    raise AssertionError("Unexpected source lookup: " + name)
        return legacy.Tests.fake(self, args, cwd)

    def project(self, project):
        self.m["project"] = project
        self.m["source"]["repository_id"] = self.sources[project][0]
        self.save()

    def test_all_three_namespaces_and_legacy_duplicate(self):
        self.project("voice-studio")
        self.s.submit(self.pkg)
        self.runok()
        original = self.s.report()[0]
        receipt_path = self.state / "receipts" / "voice-studio--TEST--1.json"
        original_receipt = receipt_path.read_bytes()
        for project in ("broadcast-station", "music-studio"):
            self.project(project)
            self.s.submit(self.pkg)
            results = self.runok()
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["key"], project + "--TEST--1")
            self.assertTrue((self.repo / project / "experiments/TEST/revisions/0001/result.json").is_file())
        self.assertEqual({row["key"]:row["state"] for row in self.s.report()},
                         {p + "--TEST--1":"verified" for p in self.sources})
        self.project("voice-studio")
        self.assertTrue(self.s.submit(self.pkg)["duplicate"])
        self.assertEqual(self.runok(), [])
        self.assertEqual(receipt_path.read_bytes(), original_receipt)
        self.assertEqual(next(row for row in self.s.report() if row["key"] == original["key"]), original)

    def test_music_local_pending_application(self):
        self.project("music-studio")
        self.m["application_update"] = dict(status="pending", reason="local-only reconstruction")
        self.save()
        key = self.s.submit(self.pkg)["key"]
        self.assertEqual(key, "music-studio--TEST--1")
        self.runok()
        row = self.s.report()[0]
        self.assertEqual(row["state"], "verified")
        self.assertEqual(row["application_update"]["status"], "pending")
        index = json.loads((self.repo / "research-sync-index" / (key + ".json")).read_text())
        self.assertEqual(index["manifest"]["source"]["repository_id"], 1427842480)

    def test_music_distributed_intake(self):
        self.project("music-studio")
        self.producer("1" * 32)
        before = self.main_head()
        result = self.intake()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["key"], "music-studio--TEST--1")
        self.assertEqual(before, self.main_head())
        self.runok()
        self.assertEqual(self.s.report()[0]["state"], "verified")
        self.assertEqual(self.intake(), [])

    def test_cross_project_ids_rejected(self):
        for project, (ident, _, _) in self.sources.items():
            for wrong in self.sources:
                if wrong != project:
                    with self.subTest(project=project, wrong=wrong):
                        self.project(project)
                        self.m["source"]["repository_id"] = self.sources[wrong][0]
                        self.save()
                        with self.assertRaises(rs.Reject):
                            self.s.submit(self.pkg)
        self.assertEqual(self.s.report(), [])

    def test_unknown_project_rejected(self):
        self.project("music-studio")
        self.m["project"] = "local-chat"
        self.save()
        with self.assertRaises(rs.Reject):
            self.s.submit(self.pkg)

    def test_remote_identity_rejected(self):
        for project, (ident, name, private) in self.sources.items():
            self.project(project)
            for replacement in (dict(id=1), dict(full_name="wrong/repo")):
                with self.subTest(project=project, replacement=replacement):
                    def fake(args, cwd=None):
                        if args == ["gh", "api", "repos/" + name]:
                            d = dict(id=ident, full_name=name, private=private)
                            d.update(replacement)
                            return rs.canonical(d)
                        return self.fake(args, cwd)
                    with patch.object(rs, "command", side_effect=fake):
                        with self.assertRaises(rs.Reject):
                            self.s.source_identity(self.m)

    def test_source_visibility_independent(self):
        for project, (ident, name, private) in self.sources.items():
            self.project(project)
            for visibility in (True, False):
                def fake(args, cwd=None):
                    if args == ["gh", "api", "repos/" + name]:
                        return rs.canonical(dict(id=ident, full_name=name, private=visibility))
                    return self.fake(args, cwd)
                with patch.object(rs, "command", side_effect=fake):
                    self.s.source_identity(self.m)

    def test_unavailable_source_commit_blocked(self):
        self.project("music-studio")
        def fake(args, cwd=None):
            if args[0] == "gh" and "/commits/" in args[-1]:
                raise rs.Blocked("synthetic source commit unavailable")
            return self.fake(args, cwd)
        self.s.submit(self.pkg)
        with patch.object(rs, "command", side_effect=fake):
            result = self.s.run()
        self.assertEqual(result[0]["state"], "blocked")
        self.assertFalse((self.repo / "music-studio").exists())

    def test_unavailable_verified_application_commit_blocked(self):
        self.project("music-studio")
        self.m["application_update"] = dict(status="verified", reason="synthetic", commit="b"*40)
        self.save()
        def fake(args, cwd=None):
            if args[0] == "gh" and args[-1].endswith("/commits/" + "b"*40):
                raise rs.Blocked("synthetic application commit unavailable")
            return self.fake(args, cwd)
        self.s.submit(self.pkg)
        with patch.object(rs, "command", side_effect=fake):
            result = self.s.run()
        self.assertEqual(result[0]["state"], "blocked")
        self.assertFalse((self.repo / "music-studio").exists())

    def test_music_verified_application_commit(self):
        self.project("music-studio")
        self.m["application_update"] = dict(status="verified", reason="synthetic", commit="b"*40)
        self.save()
        self.s.submit(self.pkg)
        self.runok()
        self.assertEqual(self.s.report()[0]["state"], "verified")
        self.assertEqual(self.s.report()[0]["application_update"]["commit"], "b"*40)


if __name__ == "__main__":
    unittest.main()
