import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import publish

class AuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.source = "a" * 40
        self.auth_commit = "b" * 40
        self.destination = "c" * 40
        self.data = publish.SYNTHETIC_TEXT.encode("utf-8")
        self.m = {"schema": 1, "release_id": "synthetic-test", "destination_repository": publish.DEST,
                  "destination_id": publish.DEST_ID, "destination_visibility": "private",
                  "files": [{"path": publish.SYNTHETIC_PATH, "sha256": publish.sha256(self.data)}]}
        self.raw_manifest = json.dumps(self.m).encode()
        self.digest = publish.sha256(self.raw_manifest)
        self.a = {
            "schema": 1, "release_id": self.m["release_id"], "source_commit": self.source,
            "manifest_sha256": self.digest,
            "destination": {"repository": publish.DEST, "id": publish.DEST_ID,
                            "visibility": "private", "expected_head": self.destination, "branch": "main"},
            "purpose": "synthetic_test",
            "approval": {"owner": publish.OWNER, "owner_id": publish.OWNER_ID,
                         "date": "2026-01-01", "decision": "approved",
                         "evidence_ref": "Synthetic test fixture only; no real authorization"},
            "license": {"framework": "SRRL", "version": "1.0", "scope": "private_transfer_no_public_grant",
                        "terms_ref": "Synthetic fixture terms"},
            "file_rights": [{"path": publish.SYNTHETIC_PATH, "sha256": self.m["files"][0]["sha256"],
                             "copyright_holders": ["Fixture author"],
                             "distribution_permission_ref": "Synthetic test fixture rights",
                             "third_party_terms": "No third-party content in fixture",
                             "data_restrictions": "Private synthetic fixture only"}],
            "evidence_revisions": ["Synthetic test fixture revision"],
            "data_availability": "No real research data in fixture",
            "limitations": "Tests validation only, not scientific evidence",
            "outstanding_restrictions": "No public release or license grant",
            "audit": {k: {"status": "reviewed", "evidence_ref": "Synthetic audit fixture only"}
                      for k in publish.AUDIT_FIELDS},
            "visibility_change_authorized": False,
        }

    def validate(self, digest=None):
        raw = json.dumps(self.a).encode()
        return publish.validate_authorization(raw, digest or publish.sha256(raw),
                                              self.source, self.digest, self.m, self.destination)

    def reject(self):
        with self.assertRaises(publish.Rejected):
            self.validate()

    def test_valid(self):
        self.assertEqual(self.validate()["purpose"], "synthetic_test")

    def test_wrong_record_digest(self):
        with self.assertRaises(publish.Rejected): self.validate("0"*64)

    def test_missing_fields(self):
        original = copy.deepcopy(self.a)
        for field in original:
            with self.subTest(field=field):
                self.a = copy.deepcopy(original)
                del self.a[field]
                self.reject()

    def test_wrong_binding(self):
        original = copy.deepcopy(self.a)
        for field, value in (("source_commit", "d"*40), ("manifest_sha256", "0"*64),
                             ("release_id", "other"), ("schema", True)):
            with self.subTest(field=field):
                self.a = copy.deepcopy(original)
                self.a[field] = value
                self.reject()

    def test_destination_bindings(self):
        original = copy.deepcopy(self.a)
        for field, value in (("expected_head", "d"*40), ("id", 1), ("branch", "dev"),
                             ("repository", "other/repo"), ("visibility", "public")):
            with self.subTest(field=field):
                self.a = copy.deepcopy(original)
                self.a["destination"][field] = value
                self.reject()

    def test_wrong_owner_or_decision(self):
        original = copy.deepcopy(self.a)
        for field, value in (("owner_id", "1"), ("owner", "other"), ("decision", "pending"),
                             ("date", "2026-02-30"), ("date", "2999-01-01"), ("evidence_ref", "TBD")):
            with self.subTest(field=field):
                self.a = copy.deepcopy(original)
                self.a["approval"][field] = value
                self.reject()

    def test_rights_coverage(self):
        original = copy.deepcopy(self.a)
        for field, value in (("path", "other.md"), ("sha256", "0"*64), ("copyright_holders", []),
                             ("distribution_permission_ref", "pending"), ("third_party_terms", "")):
            with self.subTest(field=field):
                self.a = copy.deepcopy(original)
                self.a["file_rights"][0][field] = value
                self.reject()

    def test_missing_rights_entry(self):
        self.a["file_rights"] = []
        self.reject()

    def test_incomplete_audit(self):
        del self.a["audit"]["primary_evidence"]
        self.reject()

    def test_mandatory_audit_cannot_be_waived(self):
        self.a["audit"]["disclosure_review"]["status"] = "not_applicable_documented"
        self.reject()

    def test_audit_pending(self):
        self.a["audit"]["primary_evidence"]["status"] = "pending"
        self.reject()

    def test_license_scope(self):
        self.a["license"]["scope"] = "expressly_authorized_release"
        self.reject()

    def test_public_purpose_requires_public_destination(self):
        self.a["purpose"] = "public_release"
        self.reject()

    def test_public_record_structural_validation(self):
        self.m["destination_visibility"] = "public"
        self.raw_manifest = json.dumps(self.m).encode()
        self.digest = publish.sha256(self.raw_manifest)
        self.a["manifest_sha256"] = self.digest
        self.a["destination"]["visibility"] = "public"
        self.a["purpose"] = "public_release"
        self.a["license"]["scope"] = "expressly_authorized_release"
        self.assertEqual(self.validate()["purpose"], "public_release")

    def test_no_visibility_change(self):
        self.a["visibility_change_authorized"] = True
        self.reject()

    def test_duplicate_and_nonfinite_json(self):
        for raw in (b'{"schema":1,"schema":1}', b'{"schema":NaN}'):
            with self.assertRaises(publish.Rejected):
                publish.validate_authorization(raw, publish.sha256(raw), self.source, self.digest,
                                               self.m, self.destination)

    def invoke(self, temp, transfer=False, missing=False, wrong_digest=False, public_source=False,
               nonowner=False):
        event = Path(temp) / "event.json"
        event.write_text(json.dumps({"repository": {"id": publish.SOURCE_ID, "full_name": publish.SOURCE,
                                                    "private": not public_source}}))
        receipt = Path(temp) / "receipt.json"
        raw_auth = json.dumps(self.a).encode()
        args = ["publish.py", "--source", self.source, "--release", self.m["release_id"],
                "--manifest-sha256", self.digest, "--authorization-commit", self.auth_commit,
                "--authorization-sha256", "0"*64 if wrong_digest else publish.sha256(raw_auth),
                "--expected-destination", self.destination, "--receipt", str(receipt)]
        if transfer: args.append("--publish")
        env = {"GITHUB_REPOSITORY": publish.SOURCE, "GITHUB_REPOSITORY_ID": str(publish.SOURCE_ID),
               "GITHUB_REF": "refs/heads/main", "GITHUB_EVENT_NAME": "workflow_dispatch",
               "GITHUB_ACTOR_ID": publish.OWNER_ID, "GITHUB_ACTOR": publish.OWNER,
               "GITHUB_TRIGGERING_ACTOR": "not-owner" if nonowner else publish.OWNER,
               "GITHUB_EVENT_PATH": str(event), "PUBLICATION_TOKEN": "fixture"}
        def read(rev, path):
            if path.startswith("publication-manifests/"):
                self.assertEqual(rev, self.source)
                return self.raw_manifest
            if path.startswith("publication-authorizations/"):
                self.assertEqual(rev, self.auth_commit)
                if missing: raise publish.Rejected("missing source entry")
                return raw_auth
            return self.data
        with patch.dict(os.environ, env, clear=True), patch("sys.argv", args), \
             patch.object(publish, "check_ancestor") as ancestry, \
             patch.object(publish, "object_bytes", side_effect=read), \
             patch.object(publish, "publish", return_value=("e"*40, 1)) as remote:
            try:
                publish.main()
            except publish.Rejected:
                remote.assert_not_called()
                self.assertFalse(receipt.exists())
                raise
            ancestry.assert_any_call(self.source, self.auth_commit, "source not in authorization history")
            ancestry.assert_any_call(self.auth_commit, "HEAD", "authorization not in checked-out main history")
            if transfer: remote.assert_called_once()
            else: remote.assert_not_called()
        return json.loads(receipt.read_text())

    def test_dry_run_bound_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.invoke(tmp)
            self.assertEqual(r["schema"], 2)
            self.assertEqual(r["status"], "validated_dry_run")
            self.assertEqual(r["authorization_commit"], self.auth_commit)
            self.assertEqual(r["authorization_sha256"], publish.sha256(json.dumps(self.a).encode()))

    def test_synthetic_transfer_receipt_not_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.invoke(tmp, transfer=True)["status"], "synthetic_transfer_verified")

    def test_missing_or_changed_record_no_transfer(self):
        for flags in ({"missing": True}, {"wrong_digest": True}, {"public_source": True},
                      {"nonowner": True}):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(publish.Rejected): self.invoke(tmp, transfer=True, **flags)

    def test_mislabeled_synthetic_content_blocked(self):
        self.data = b"Not the fixed harmless fixture"
        digest = publish.sha256(self.data)
        self.m["files"][0]["sha256"] = digest
        self.a["file_rights"][0]["sha256"] = digest
        self.raw_manifest = json.dumps(self.m).encode()
        self.digest = publish.sha256(self.raw_manifest)
        self.a["manifest_sha256"] = self.digest
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(publish.Rejected): self.invoke(tmp, transfer=True)

    def test_synthetic_wrong_path_blocked(self):
        self.m["files"][0]["path"] = "README.md"
        self.a["file_rights"][0]["path"] = "README.md"
        self.raw_manifest = json.dumps(self.m).encode()
        self.digest = publish.sha256(self.raw_manifest)
        self.a["manifest_sha256"] = self.digest
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(publish.Rejected): self.invoke(tmp, transfer=True)

    def test_synthetic_cannot_replace_existing_content(self):
        calls = []
        def mock_api(token, method, path, body=None):
            calls.append(method)
            if path.endswith(publish.DEST):
                return {"id": publish.DEST_ID, "full_name": publish.DEST,
                        "default_branch": "main", "visibility": "private"}
            if "/git/ref/" in path: return {"object": {"sha": self.destination}}
            if "/git/commits/" in path: return {"tree": {"sha": "f"*40}}
            if "/git/trees/" in path:
                return {"truncated": False, "tree": [
                    {"path": publish.SYNTHETIC_PATH, "mode": "100644",
                     "type": "blob", "sha": publish.blob_sha("Existing content")}]}
            self.fail("unexpected request")
        with patch.object(publish, "api", mock_api):
            with self.assertRaises(publish.Rejected):
                publish.publish(self.m, {publish.SYNTHETIC_PATH: publish.SYNTHETIC_TEXT},
                                self.destination, "fixture")
        self.assertTrue(all(x == "GET" for x in calls))

    def test_real_private_transfer_blocked(self):
        self.a["purpose"] = "private_staging"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(publish.Rejected): self.invoke(tmp, transfer=True)

    def test_real_public_transfer_blocked(self):
        self.m["destination_visibility"] = "public"
        self.raw_manifest = json.dumps(self.m).encode()
        self.digest = publish.sha256(self.raw_manifest)
        self.a["manifest_sha256"] = self.digest
        self.a["destination"]["visibility"] = "public"
        self.a["purpose"] = "public_release"
        self.a["license"]["scope"] = "expressly_authorized_release"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(publish.Rejected): self.invoke(tmp, transfer=True)

if __name__ == "__main__":
    unittest.main()
