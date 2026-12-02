import hashlib
import json
import subprocess
from pathlib import Path

r = json.loads(Path("results.json").read_text())

raw = subprocess.check_output([
    "gh", "api",
    "-H", "Accept: application/vnd.github.raw+json",
    "repos/kaotickj/plagues-broadcast-station-handy"
    "/contents/handoff.md?ref=" + r["application_commit"]
])

assert hashlib.sha256(raw).hexdigest() == r["handoff_sha256"]
assert r["application_remote_verified"]
assert r["private_dossier_updated"]

Path("status.json").write_text(
    json.dumps({"scientific_status": "executed"})
)

print("APPLICATION REPORTING VERIFIED")
