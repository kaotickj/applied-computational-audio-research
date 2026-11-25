import datetime
import hashlib
import json
import math
import re
import subprocess
import os
import fcntl
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path.home()
MUSIC = Path("/media/kaotickj/New Volume/Music")
ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "stage-32h1"
INVENTORY = PREVIOUS / "local-inventory.json"
CHECKPOINT = ROOT / "checkpoint.jsonl"
PACKAGE = ROOT / "identity-package"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2) + "\n"
    )
    temporary.replace(path)

lock = (ROOT / ".lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

assert MUSIC.is_dir()
assert not PACKAGE.exists(), "Evidence package already exists"

previous_report = json.loads(
    (PREVIOUS / "inventory-package/report.json").read_text()
)

inventory_hash = sha(INVENTORY)

assert inventory_hash == previous_report[
    "local_inventory_sha256"
]

rows = json.loads(INVENTORY.read_text())

assert len(rows) == 624

print("=== FROZEN INVENTORY ===", flush=True)
print("Recordings:", len(rows), flush=True)
print("SHA-256:", inventory_hash, flush=True)

version = subprocess.check_output(
    ["ffmpeg", "-version"],
    text=True, timeout=10
).splitlines()[0]

print(version, flush=True)

config = {
    "inventory_sha256": inventory_hash,
    "ffmpeg_version": version,
    "sample_rate": 16000,
    "channels": 1,
    "sample_format": "pcm_s16le"
}

config_path = ROOT / "configuration.json"

if config_path.exists():
    assert json.loads(config_path.read_text()) == config
else:
    save(config_path, config)

def inspect(item):
    index, row = item

    result = {
        "id": f"M{index+1:04d}",
        "relative_path": row["relative_path"],
        "collection": row["collection"],
        "metadata_category": row["metadata"]["category"]
    }

    path = MUSIC / row["relative_path"]

    try:
        assert path.resolve().is_relative_to(
            MUSIC.resolve()
        )

        before = path.stat()

        assert before.st_size == row["bytes"]
        assert before.st_mtime_ns == row["mtime_ns"]

        result["file_sha256"] = sha(path)

        proc = subprocess.run([
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-threads", "1",
            "-filter_threads", "1",
            "-i", str(path),
            "-map", "0:a:0",
            "-vn", "-sn", "-dn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            "-f", "hash",
            "-hash", "sha256",
            "-"
        ], capture_output=True, text=True, timeout=120)

        assert proc.returncode == 0

        match = re.fullmatch(
            r"SHA256=([a-f0-9]{64})",
            proc.stdout.strip()
        )

        assert match, "Invalid decoded hash"

        result["decoded_sha256"] = match.group(1)

        after = path.stat()

        assert (
            before.st_size,
            before.st_mtime_ns
        ) == (
            after.st_size,
            after.st_mtime_ns
        )

        duration = row["metadata"].get(
            "duration_seconds"
        )

        if (
            isinstance(duration, (float, int))
            and math.isfinite(duration)
            and duration > 0
        ):
            result["duration_seconds"] = duration

        result["status"] = "complete"

    except Exception as exc:
        result["status"] = "failed"
        result["error_type"] = type(exc).__name__

    return result

done = {}

if CHECKPOINT.exists():
    with CHECKPOINT.open() as f:
        for line in f:
            record = json.loads(line)
            done[record["id"]] = record

    for index, row in enumerate(rows):
        record = done.get(f"M{index+1:04d}")

        if record:
            assert record["relative_path"] == row[
                "relative_path"
            ]

pending = [
    (index, row)
    for index, row in enumerate(rows)
    if f"M{index+1:04d}" not in done
]

print("\n=== RECORDING IDENTITY ANALYSIS ===", flush=True)
print("Previously processed:", len(done), flush=True)

with CHECKPOINT.open("a") as checkpoint:
    with ThreadPoolExecutor(max_workers=2) as executor:

        for result in executor.map(inspect, pending):
            checkpoint.write(
                json.dumps(result) + "\n"
            )
            checkpoint.flush()
            os.fsync(checkpoint.fileno())

            done[result["id"]] = result

            if len(done) % 25 == 0:
                print(
                    f"Processed {len(done)}/{len(rows)}",
                    flush=True
                )

assert len(done) == len(rows)

records = list(done.values())

successful = [
    r for r in records
    if r["status"] == "complete"
]

failed = [
    r for r in records
    if r["status"] != "complete"
]

def groups(field):
    grouped = defaultdict(list)

    for row in successful:
        grouped[row[field]].append(row)

    return [
        members for members in grouped.values()
        if len(members) > 1
    ]

exact = groups("file_sha256")
decoded = groups("decoded_sha256")

def summarize_groups(grouped):
    return {
        "duplicate_groups": len(grouped),
        "files_in_groups": sum(
            len(group) for group in grouped
        ),
        "redundant_files": sum(
            len(group)-1 for group in grouped
        ),
        "metadata_conflict_groups": sum(
            len({
                r["metadata_category"] for r in group
            }) > 1 for group in grouped
        )
    }

# One representative per identical decoded signal.
# Prefer WAV/FLAC containers where available.
priority = {
    ".wav": 0,
    ".flac": 0,
    ".aiff": 0,
    ".mp3": 1
}

by_audio = defaultdict(list)

for row in successful:
    by_audio[row["decoded_sha256"]].append(row)

representatives = []

for members in by_audio.values():
    members.sort(key=lambda r: (
        priority.get(
            Path(r["relative_path"]).suffix.lower(), 2
        ),
        r["relative_path"]
    ))

    representatives.append(members[0])

def normalized_title(row):
    name = Path(row["relative_path"]).stem

    name = unicodedata.normalize(
        "NFKC", name
    ).casefold()

    name = re.sub(
        r"^\s*\d{1,3}[\s._-]+", "", name
    )

    return re.sub(r"[\W_]+", " ", name).strip()

# Identify candidates only. Never merge based on
# similar titles or durations.
by_title = defaultdict(list)

for row in representatives:
    if "duration_seconds" in row:
        by_title[normalized_title(row)].append(row)

candidates = []

for title, members in by_title.items():
    if not title:
        continue

    for i, a in enumerate(members):
        for b in members[i+1:]:
            delta = abs(
                a["duration_seconds"] -
                b["duration_seconds"]
            )

            if delta <= 2:
                candidates.append({
                    "a": a["id"],
                    "b": b["id"],
                    "duration_difference_seconds": delta
                })

save(ROOT / "local-identity-results.json", records)
save(ROOT / "local-representatives.json", representatives)
save(ROOT / "local-near-duplicate-candidates.json", candidates)

report = {
    "experiment": "32H2",
    "recorded_at": now(),
    "configuration": config,
    "input_files": len(rows),
    "successful_decodes": len(successful),
    "failed_decodes": len(failed),
    "failure_types": dict(Counter(
        r["error_type"] for r in failed
    )),
    "exact_file_duplicates": summarize_groups(exact),
    "identical_decoded_audio": summarize_groups(decoded),
    "unique_decoded_signals": len(representatives),
    "possible_alternate_encoding_pairs": len(candidates),
    "near_duplicates_confirmed": False,
    "near_duplicates_excluded": False,
    "representative_selection":
        "Prefer WAV/FLAC/AIFF, then MP3, then other formats",
    "representatives_sha256": sha(
        ROOT / "local-representatives.json"
    ),
    "identity_results_sha256": sha(
        ROOT / "local-identity-results.json"
    ),
    "reference_labels_established": False,
    "source_files_modified": False,
    "audio_exported": False,
    "gpu_used": False
}

PACKAGE.mkdir()

report_path = PACKAGE / "report.json"
save(report_path, report)

script_path = PACKAGE / "deduplicate.py"
script_path.write_bytes(Path(__file__).read_bytes())

manifest = {
    "schema_version": 1,
    "project": "broadcast-station",
    "experiment_id": "32H2-RECORDING-IDENTITY",
    "revision": 1,
    "scientific_status":
        "executed" if not failed else "incomplete",
    "evidence_class": "exploratory",
    "source": {
        "repository_id": 1471026644,
        "commit": "0bec6fd22994d4a6727a4714e7308a97d87006e1",
        "commit_context":
            "Verified historical application baseline only."
    },
    "privacy": "private-research",
    "sync_status": "pending",
    "original_date": now()[:10],
    "application_update": {
        "status": "pending",
        "reason": "Research only; application handoff pending."
    },
    "files": [
        {
            "path": path.name,
            "sha256": sha(path),
            "source_path": str(path),
            "source_mtime_ns": path.stat().st_mtime_ns
        }
        for path in (report_path, script_path)
    ]
}

save(PACKAGE / "manifest.json", manifest)

print("\n=== EXPERIMENT 32H2 RESULTS ===", flush=True)
print(json.dumps(report, indent=2), flush=True)
