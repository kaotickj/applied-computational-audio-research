import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import publish

class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.data = b"# Approved documentation\n"
        self.manifest = {"schema": 1, "release_id": "test", "destination_repository": publish.DEST,
                         "destination_id": publish.DEST_ID, "destination_visibility": "private",
                         "files": [{"path": "README.md", "sha256": publish.sha256(self.data)}]}

    def validate(self, data=None, digest=None):
        raw = json.dumps(self.manifest).encode()
        return publish.validate_manifest(raw, digest or publish.sha256(raw), "test",
                                         lambda p: self.data if data is None else data)

    def test_valid(self):
        _, files = self.validate()
        self.assertEqual(files, {"README.md": self.data.decode()})

    def test_changed_file(self):
        with self.assertRaises(publish.Rejected): self.validate(b"changed")

    def test_wrong_manifest_digest(self):
        with self.assertRaises(publish.Rejected): self.validate(digest="0"*64)

    def test_destination_identity(self):
        self.manifest["destination_id"] = 1
        with self.assertRaises(publish.Rejected): self.validate()

    def test_unapproved_paths(self):
        for path in ("../README.md", "/README.md", ".github/workflows/publish.yml",
                     "handoff.md", "results.json", "publications/../README.md",
                     "methodology\\evil.md", "methodology/.hidden.md", "publications/song.wav"):
            with self.subTest(path=path):
                self.manifest["files"][0]["path"] = path
                with self.assertRaises(publish.Rejected): self.validate()

    def test_duplicate_path(self):
        self.manifest["files"].append(dict(self.manifest["files"][0]))
        with self.assertRaises(publish.Rejected): self.validate()

    def test_case_collision(self):
        self.manifest["files"] = [{"path": p, "sha256": publish.sha256(self.data)}
                                  for p in ("methodology/Test.md", "methodology/test.md")]
        with self.assertRaises(publish.Rejected): self.validate()

    def test_secret_like_content(self):
        data = b"-----BEGIN PRIVATE KEY-----\n"
        self.manifest["files"][0]["sha256"] = publish.sha256(data)
        with self.assertRaises(publish.Rejected): self.validate(data)

    def test_binary(self):
        data = b"abc\0"
        self.manifest["files"][0]["sha256"] = publish.sha256(data)
        with self.assertRaises(publish.Rejected): self.validate(data)

    def test_duplicate_json(self):
        with self.assertRaises(publish.Rejected): publish.strict_json(b'{"a":1,"a":2}')

    def test_exact_source_blob_and_symlink(self):
        import os
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                subprocess.run(["git","init","-q"],check=True)
                Path("public-release").mkdir()
                Path("public-release/README.md").write_bytes(self.data)
                Path("public-release/link.md").symlink_to("README.md")
                subprocess.run(["git","add","."],check=True)
                subprocess.run(["git","-c","user.name=Test","-c","user.email=test@example.invalid",
                                "commit","-qm","fixture"],check=True)
                self.assertEqual(publish.object_bytes("HEAD","public-release/README.md"),self.data)
                with self.assertRaises(publish.Rejected):
                    publish.object_bytes("HEAD","public-release/link.md")
            finally:
                os.chdir(previous)

    def test_noop_verification(self):
        text = self.data.decode()
        commit, tree = "a"*40, "b"*40
        calls = []
        def mock_api(token, method, path, body=None):
            calls.append(method)
            if path.endswith(publish.DEST):
                return {"id":publish.DEST_ID,"full_name":publish.DEST,
                        "default_branch":"main","visibility":"private"}
            if "/git/ref/" in path: return {"object":{"sha":commit}}
            if "/git/commits/" in path: return {"tree":{"sha":tree}}
            if "/git/trees/" in path: return {"truncated":False,"tree":[
                {"path":"README.md","mode":"100644","type":"blob","sha":publish.blob_sha(text)}]}
            self.fail("unexpected request")
        with patch.object(publish, "api", mock_api):
            self.assertEqual(publish.publish(self.manifest,{"README.md":text},commit,"fixture"),(commit,0))
        self.assertTrue(all(x == "GET" for x in calls))

    def test_stale_destination_no_write(self):
        calls=[]
        def mock_api(token, method, path, body=None):
            calls.append(method)
            if path.endswith(publish.DEST):
                return {"id":publish.DEST_ID,"full_name":publish.DEST,
                        "default_branch":"main","visibility":"private"}
            return {"object":{"sha":"b"*40}}
        with patch.object(publish, "api", mock_api):
            with self.assertRaises(publish.Rejected):
                publish.publish(self.manifest,{"README.md":self.data.decode()},"a"*40,"fixture")
        self.assertTrue(all(x == "GET" for x in calls))

if __name__ == "__main__":
    unittest.main()
