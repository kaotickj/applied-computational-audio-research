import hashlib
import json
import subprocess

from pathlib import Path

report = json.loads(
    Path("results.json").read_text()
)

commit = report["application_commit"]

handoff = subprocess.check_output([
    "gh", "api",
    "-H", "Accept: application/vnd.github.raw+json",
    "repos/kaotickj/plagues-broadcast-station-handy"
    f"/contents/handoff.md?ref={commit}"
])

assert hashlib.sha256(
    handoff
).hexdigest() == report["handoff_sha256"]

assert report["application_remote_verified"]
assert report["reconciled_records"] == 31
assert len(report["records"]) == 31
assert report["local_dossier_supplement_updated"]
assert not report["historical_manifests_modified"]

Path("status.json").write_text(
    json.dumps({"scientific_status": "executed"})
)

print("APPLICATION REPORTING RECONCILIATION VERIFIED")
print("APPLICATION COMMIT:", commit)
print("RECONCILED RECORDS:", len(report["records"]))
