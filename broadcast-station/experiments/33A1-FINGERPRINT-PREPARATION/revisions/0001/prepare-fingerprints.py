import datetime
import fcntl
import hashlib
import json
import re
import subprocess
import wave
from collections import Counter
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parent

PILOT = (
    HOME / "instrumental-validation-exp32h"
    / "stage-32h3"
)

INPUTS = PILOT / "blind/inputs.json"
SELECTION = PILOT / "selection.json"
CACHE = ROOT / "local-fingerprints"
PACKAGE = ROOT / "preparation-package"

CACHE.mkdir(exist_ok=True)

lock = (ROOT / ".lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, data):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False)
        + "\n"
    )

    temporary.replace(path)

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

print("=== VERIFY FROZEN PILOT ===", flush=True)

assert sha(INPUTS) == (
    "b922953f8b1c9506badf7fb03e0db9030"
    "5e9d74a53ff980d40cdb26bb9bb0eb6"
)

assert sha(SELECTION) == (
    "4a9a609258db5cda37ac7ae45035365c1"
    "06214040b9600b15363861fc30aa039"
)

inputs = read(INPUTS)
selection = read(SELECTION)

assert len(inputs) == len(selection) == 48

expected_ids = {
    f"G{i:03d}" for i in range(1, 49)
}

assert {r["id"] for r in inputs} == expected_ids

by_id = {
    r["pilot_id"]: r for r in selection
}

assert set(by_id) == expected_ids

print("Frozen selection integrity: PASS")

version = subprocess.check_output(
    ["ffmpeg", "-version"],
    text=True,
    timeout=10
).splitlines()[0]

muxer = subprocess.check_output([
    "ffmpeg", "-hide_banner",
    "-h", "muxer=chromaprint"
], text=True, timeout=10)

assert "base64" in muxer
assert "algorithm" in muxer

print("Chromaprint encoded output: PASS")
print(version)

private_collections = {
    "Goodneigbor Blues",
    "Mister The Plague"
}

config = {
    "experiment": "33A1",
    "inputs_sha256": sha(INPUTS),
    "selection_sha256": sha(SELECTION),
    "runner_sha256": sha(__file__),
    "ffmpeg_version": version,
    "fingerprint_algorithm": 1,
    "fingerprint_format": "base64",
    "maximum_fingerprint_seconds": 120,
    "sample_rate": 44100,
    "channels": 2,
    "lookup_endpoint":
        "https://api.acoustid.org/v2/lookup",
    "minimum_request_interval_seconds": 1.0,
    "private_collections_excluded_from_lookup":
        sorted(private_collections),
    "automatic_identity_acceptance": False,
    "fingerprint_submission_permitted": False,
    "raw_audio_upload_permitted": False,
    "classifier_predictions_consulted": False
}

config_path = ROOT / "configuration.json"

if config_path.exists():
    assert read(config_path) == config
else:
    save(config_path, config)

if PACKAGE.exists():
    print("Existing completed package preserved.")
    raise SystemExit(0)

print("\n=== GENERATE LOOKUP FINGERPRINTS ===",
      flush=True)

results = []
failures = []

for index, item in enumerate(inputs, 1):
    rid = item["id"]

    source = Path(item["stereo_audio"])
    selected = by_id[rid]

    target = CACHE / f"{rid}.json"

    try:
        assert sha(source) == item["stereo_sha256"]

        with wave.open(str(source), "rb") as w:
            assert w.getframerate() == 44100
            assert w.getnchannels() == 2
            assert w.getsampwidth() == 2

            duration = (
                w.getnframes() / w.getframerate()
            )

        assert duration > 0

        eligible = (
            selected["collection"]
            not in private_collections
        )

        if target.exists():
            record = read(target)

            assert record["id"] == rid
            assert record["audio_sha256"] == (
                item["stereo_sha256"]
            )
            assert record["external_lookup_eligible"] == eligible
            assert record["configuration_sha256"] == sha(
                config_path
            )

            assert hashlib.sha256(
                record["fingerprint"].encode("ascii")
            ).hexdigest() == record["fingerprint_sha256"]

        else:
            proc = subprocess.run([
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel", "error",
                "-threads", "1",
                "-filter_threads", "1",
                "-i", str(source),
                "-map", "0:a:0",
                "-t", "120",
                "-ac", "2",
                "-ar", "44100",
                "-c:a", "pcm_s16le",
                "-f", "chromaprint",
                "-algorithm", "1",
                "-fp_format", "base64",
                "pipe:1"
            ], capture_output=True, timeout=120)

            assert proc.returncode == 0

            fingerprint = proc.stdout.decode(
                "ascii"
            ).strip()

            assert len(fingerprint) > 20

            assert re.fullmatch(
                r"[A-Za-z0-9_+/\-]+={0,2}",
                fingerprint
            )

            assert sha(source) == item[
                "stereo_sha256"
            ]

            record = {
                "id": rid,
                "recorded_at": now(),
                "audio_sha256":
                    item["stereo_sha256"],
                "configuration_sha256":
                    sha(config_path),
                "duration_seconds": duration,
                "lookup_duration_seconds":
                    round(duration),
                "fingerprint_duration_seconds":
                    min(duration, 120),
                "fingerprint": fingerprint,
                "fingerprint_sha256":
                    hashlib.sha256(
                        fingerprint.encode("ascii")
                    ).hexdigest(),
                "external_lookup_eligible":
                    eligible
            }

            save(target, record)

        results.append({
            "id": rid,
            "receipt_sha256": sha(target),
            "external_lookup_eligible":
                record["external_lookup_eligible"]
        })

        route = (
            "lookup eligible"
            if eligible else "local only"
        )

        print(
            f"[{index}/48] {rid}: {route}",
            flush=True
        )

    except Exception as exc:
        failures.append({
            "id": rid,
            "error_type": type(exc).__name__
        })

        print(
            f"[{index}/48] {rid}: failed "
            f"({type(exc).__name__})",
            flush=True
        )

index_path = ROOT / "local-fingerprint-index.json"

save(index_path, {
    "successful": results,
    "failed": failures
})

eligible_count = sum(
    r["external_lookup_eligible"]
    for r in results
)

report = {
    "experiment": "33A1",
    "recorded_at": now(),
    "configuration": config,
    "expected_recordings": 48,
    "successful_fingerprints": len(results),
    "failed_fingerprints": len(failures),
    "failure_types": dict(Counter(
        r["error_type"] for r in failures
    )),
    "external_lookup_eligible": eligible_count,
    "local_only": len(results) - eligible_count,
    "local_fingerprint_index_sha256": sha(
        index_path
    ),
    "network_requests": 0,
    "recordings_identified": 0,
    "reference_labels_established": False,
    "fingerprints_exported": False,
    "raw_audio_exported": False,
    "source_audio_modified": False,
    "gpu_used": False,
    "production_certified": False
}

PACKAGE.mkdir()

report_path = PACKAGE / "report.json"
script_path = PACKAGE / "prepare-fingerprints.py"
config_copy = PACKAGE / "configuration.json"

save(report_path, report)

script_path.write_bytes(
    Path(__file__).read_bytes()
)

config_copy.write_bytes(
    config_path.read_bytes()
)

save(PACKAGE / "manifest.json", {
    "schema_version": 1,
    "project": "broadcast-station",
    "experiment_id": "33A1-FINGERPRINT-PREPARATION",
    "revision": 1,
    "scientific_status":
        "executed" if not failures else "incomplete",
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

print("\n=== EXPERIMENT 33A1 RESULTS ===")
print(json.dumps(report, indent=2))
