import datetime
import fcntl
import hashlib
import json
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parent

PREP = HOME / "instrumental-validation-exp33/stage-33a1"
INDEX = PREP / "local-fingerprint-index.json"
FINGERPRINTS = PREP / "local-fingerprints"
KEYFILE = HOME / ".config/plague-research/acoustid.key"
RESPONSES = ROOT / "local-responses"
PACKAGE = ROOT / "lookup-package"

RESPONSES.mkdir(exist_ok=True)

lock = (ROOT / ".lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

print("=== VERIFY 33A1 PREREQUISITES ===", flush=True)

assert KEYFILE.is_file(), "Missing AcoustID key file"
assert sha(KEYFILE)

assert INDEX.is_file(), "Missing 33A1 local-fingerprint-index.json"
index = read(INDEX)

assert "successful" in index
assert "failed" in index

success = index["successful"]
failures = index["failed"]

assert len(success) >= 1
assert len(failures) == 0, (
    "33A1 had failures. Resolve them before lookup."
)

records = {}

for row in success:
    rid = row["id"]
    path = FINGERPRINTS / f"{rid}.json"
    assert path.is_file(), f"Missing fingerprint receipt: {rid}"
    receipt = read(path)
    assert receipt["id"] == rid
    records[rid] = receipt

eligible = sorted(
    rid for rid, row in records.items()
    if row["external_lookup_eligible"]
)

assert eligible, "No externally eligible fingerprints"

key = KEYFILE.read_text().strip()
assert key, "Empty AcoustID key"

config = {
    "experiment": "33A2",
    "input_index_sha256": sha(INDEX),
    "keyfile_present": True,
    "lookup_endpoint": "https://api.acoustid.org/v2/lookup",
    "request_method": "POST",
    "minimum_request_interval_seconds": 1.0,
    "meta": "recordings releasegroups compress",
    "automatic_identity_acceptance": False,
    "raw_audio_upload_permitted": False,
    "private_material_lookup_permitted": False,
    "classifier_predictions_consulted": False,
    "transcription_results_consulted": False
}

config_path = ROOT / "configuration.json"

if config_path.exists():
    assert read(config_path) == config
else:
    save(config_path, config)

if PACKAGE.exists():
    print("Existing completed package preserved.")
    raise SystemExit(0)

print("Eligible recordings:", len(eligible), flush=True)

def classify(response):
    if response.get("status") != "ok":
        return "lookup_failure"

    results = response.get("results", [])

    if not results:
        return "no_match"

    with_mbids = []
    scored = []

    for result in results:
        score = result.get("score")
        recordings = result.get("recordings", [])

        mbids = [
            rec.get("id")
            for rec in recordings
            if rec.get("id")
        ]

        if score is not None:
            scored.append(score)

        if mbids:
            with_mbids.append({
                "score": score,
                "recording_ids": mbids
            })

    if not with_mbids:
        return "unmapped_fingerprint"

    top = max(
        with_mbids,
        key=lambda x: (
            x["score"] if x["score"] is not None else -1,
            len(x["recording_ids"])
        )
    )

    top_score = top["score"] if top["score"] is not None else 0
    unique_recording_ids = {
        mbid
        for entry in with_mbids
        for mbid in entry["recording_ids"]
    }

    if len(unique_recording_ids) == 1 and top_score >= 0.90:
        return "single_strong_match"

    if top_score >= 0.90:
        return "ambiguous_identity"

    return "weak_match"

session_gap = config["minimum_request_interval_seconds"]
last_request = 0.0
results = []
errors = []

print("\n=== ACOUSTID LOOKUP ===", flush=True)

for index_num, rid in enumerate(eligible, 1):
    receipt = records[rid]
    destination = RESPONSES / f"{rid}.json"

    if destination.exists():
        cached = read(destination)
        results.append(cached)
        print(f"[{index_num}/{len(eligible)}] {rid}: cached",
              flush=True)
        continue

    elapsed = time.monotonic() - last_request

    if elapsed < session_gap:
        time.sleep(session_gap - elapsed)

    data = urllib.parse.urlencode({
        "client": key,
        "duration": str(receipt["lookup_duration_seconds"]),
        "fingerprint": receipt["fingerprint"],
        "meta": config["meta"]
    }).encode("utf-8")

    request = urllib.request.Request(
        config["lookup_endpoint"],
        data=data,
        headers={
            "Content-Type":
                "application/x-www-form-urlencoded",
            "User-Agent":
                "AppliedComputationalAudioResearch/0.1"
        },
        method="POST"
    )

    started = time.monotonic()

    try:
        with urllib.request.urlopen(
            request, timeout=60
        ) as response:
            payload = response.read()
            status_code = response.status

        last_request = time.monotonic()

        parsed = json.loads(payload.decode("utf-8"))

        record = {
            "id": rid,
            "recorded_at": now(),
            "http_status": status_code,
            "response_sha256":
                hashlib.sha256(payload).hexdigest(),
            "classification": classify(parsed),
            "response": parsed,
            "wall_seconds":
                round(time.monotonic() - started, 3),
            "duration_seconds":
                receipt["lookup_duration_seconds"],
            "fingerprint_sha256":
                receipt["fingerprint_sha256"]
        }

        save(destination, record)
        results.append(record)

        print(
            f"[{index_num}/{len(eligible)}] {rid}: "
            f"{record['classification']}",
            flush=True
        )

    except Exception as exc:
        last_request = time.monotonic()

        record = {
            "id": rid,
            "recorded_at": now(),
            "classification": "lookup_failure",
            "error_type": type(exc).__name__,
            "duration_seconds":
                receipt["lookup_duration_seconds"],
            "fingerprint_sha256":
                receipt["fingerprint_sha256"]
        }

        save(destination, record)
        results.append(record)
        errors.append(record)

        print(
            f"[{index_num}/{len(eligible)}] {rid}: "
            f"lookup_failure ({type(exc).__name__})",
            flush=True
        )

local_index = ROOT / "local-response-index.json"

save(local_index, [
    {
        "id": r["id"],
        "classification": r["classification"],
        "receipt_sha256": sha(RESPONSES / f"{r['id']}.json")
    }
    for r in sorted(results, key=lambda x: x["id"])
])

counts = Counter(r["classification"] for r in results)

report = {
    "experiment": "33A2",
    "recorded_at": now(),
    "configuration": config,
    "eligible_recordings": len(eligible),
    "completed_lookups": len(results),
    "classification_counts": dict(counts),
    "lookup_failures": counts.get("lookup_failure", 0),
    "single_strong_matches":
        counts.get("single_strong_match", 0),
    "ambiguous_identities":
        counts.get("ambiguous_identity", 0),
    "no_matches":
        counts.get("no_match", 0),
    "unmapped_fingerprints":
        counts.get("unmapped_fingerprint", 0),
    "weak_matches":
        counts.get("weak_match", 0),
    "local_response_index_sha256": sha(local_index),
    "raw_audio_uploaded": False,
    "private_recordings_excluded": True,
    "automatic_identity_acceptance": False,
    "reference_labels_established": False,
    "gpu_used": False,
    "production_certified": False
}

PACKAGE.mkdir()

report_path = PACKAGE / "report.json"
script_path = PACKAGE / "acoustid-lookup.py"
config_copy = PACKAGE / "configuration.json"

save(report_path, report)
script_path.write_bytes(Path(__file__).read_bytes())
config_copy.write_bytes(config_path.read_bytes())

save(PACKAGE / "manifest.json", {
    "schema_version": 1,
    "project": "broadcast-station",
    "experiment_id": "33A2-ACOUSTID-LOOKUP",
    "revision": 1,
    "scientific_status":
        "executed" if counts.get("lookup_failure", 0) == 0
        else "incomplete",
    "evidence_class": "exploratory",
    "source": {
        "repository_id": 1471026644,
        "commit":
            "0bec6fd22994d4a6727a4714e7308a97d87006e1",
        "commit_context":
            "Verified historical application baseline only."
    },
    "privacy": "private-research",
    "original_date": now()[:10],
    "sync_status": "pending",
    "application_update": {
        "status": "pending",
        "reason":
            "Research only; application handoff pending."
    },
    "files": [{
        "path": path.name,
        "sha256": sha(path),
        "source_path": str(path),
        "source_mtime_ns": path.stat().st_mtime_ns
    } for path in (
        report_path,
        script_path,
        config_copy
    )]
})

print("\n=== EXPERIMENT 33A2 RESULTS ===")
print(json.dumps(report, indent=2))
