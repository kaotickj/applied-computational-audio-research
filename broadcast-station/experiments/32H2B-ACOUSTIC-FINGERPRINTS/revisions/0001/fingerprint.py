import datetime
import hashlib
import json
import os
import fcntl
import random
import struct
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "stage-32h2"
MUSIC = Path("/media/kaotickj/New Volume/Music")
PACKAGE = ROOT / "fingerprint-package"
CACHE = ROOT / "fingerprints"

CACHE.mkdir(exist_ok=True)

lock = (ROOT / ".lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2) + "\n"
    )
    temporary.replace(path)

def command(args, timeout=120):
    return subprocess.run(
        args, capture_output=True, timeout=timeout
    )

def finish(report, status):
    PACKAGE.mkdir(exist_ok=False)

    report_path = PACKAGE / "report.json"
    script_path = PACKAGE / "fingerprint.py"

    save(report_path, report)
    script_path.write_bytes(Path(__file__).read_bytes())

    save(PACKAGE / "manifest.json", {
        "schema_version": 1,
        "project": "broadcast-station",
        "experiment_id": "32H2B-ACOUSTIC-FINGERPRINTS",
        "revision": 1,
        "scientific_status": status,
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
        "files": [{
            "path": path.name,
            "sha256": sha(path),
            "source_path": str(path),
            "source_mtime_ns": path.stat().st_mtime_ns
        } for path in (report_path, script_path)]
    })

    print(json.dumps(report, indent=2), flush=True)

if PACKAGE.exists():
    print("Existing evidence preserved.")
    raise SystemExit(0)

identity_path = PREV / "local-identity-results.json"
representatives_path = PREV / "local-representatives.json"
pairs_path = PREV / "local-near-duplicate-candidates.json"

assert sha(identity_path) == (
    "4e18265a83b2489c7f11c257ec80c616"
    "cc65942af2c2897e37db90bbe5a82666"
)

assert sha(representatives_path) == (
    "1e06e201c513f3a4cd903191e52bbc90e"
    "1a07fa660559add7856f394b070ca29"
)

records = json.loads(identity_path.read_text())
representatives = json.loads(
    representatives_path.read_text()
)

pairs = json.loads(pairs_path.read_text())

assert len(records) == 624
assert len(representatives) == 600
assert len(pairs) == 236

by_id = {r["id"]: r for r in records}

config = {
    "identity_sha256": sha(identity_path),
    "candidate_pairs_sha256": sha(pairs_path),
    "script_sha256": sha(Path(__file__)),
    "algorithm": 1,
    "sample_rate": 16000,
    "channels": 1,
    "maximum_offset_frames": 24,
    "minimum_overlap": 0.95,
    "minimum_similarity": 0.95,
    "classification": "candidate_only"
}

config_path = ROOT / "configuration.json"

if config_path.exists():
    assert json.loads(config_path.read_text()) == config
else:
    save(config_path, config)

print("=== CHROMAPRINT AVAILABILITY ===", flush=True)

muxers = command(["ffmpeg", "-hide_banner", "-muxers"])

if b"chromaprint" not in muxers.stdout:
    finish({
        "experiment": "32H2B",
        "recorded_at": now(),
        "configuration": config,
        "status": "blocked",
        "reason": "FFmpeg Chromaprint muxer unavailable",
        "source_files_modified": False,
        "gpu_used": False
    }, "blocked")
    raise SystemExit(0)

print("Chromaprint available", flush=True)

# Positive controls: pairs already known to have
# identical standardized decoded audio.
groups = defaultdict(list)

for row in records:
    if row["status"] == "complete":
        groups[row["decoded_sha256"]].append(row["id"])

controls = []

for group in groups.values():
    if len(group) > 1:
        controls.append((group[0], group[1]))

candidate_pairs = [
    (pair["a"], pair["b"]) for pair in pairs
]

needed = sorted({
    rid for pair in candidate_pairs + controls
    for rid in pair
})

assert all(
    by_id[rid]["status"] == "complete"
    for rid in needed
)

def fingerprint(rid):
    row = by_id[rid]
    path = MUSIC / row["relative_path"]
    target = CACHE / (rid + ".bin")

    try:
        assert path.resolve().is_relative_to(MUSIC.resolve())

        before = path.stat()

        assert sha(path) == row["file_sha256"], (
            "Source hash changed"
        )

        if target.exists():
            raw = target.read_bytes()
        else:
            result = command([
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
                "-f", "chromaprint",
                "-algorithm", "1",
                "-fp_format", "raw",
                "pipe:1"
            ], 180)

            assert result.returncode == 0, "Fingerprint failed"
            raw = result.stdout

        assert 128 <= len(raw) <= 4_000_000
        assert len(raw) % 4 == 0

        after = path.stat()

        assert (
            before.st_size, before.st_mtime_ns
        ) == (
            after.st_size, after.st_mtime_ns
        )

        if not target.exists():
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(raw)
            temporary.replace(target)

        return rid, struct.unpack(
            "<" + "I" * (len(raw) // 4), raw
        ), None

    except Exception as exc:
        return rid, None, type(exc).__name__

print("\n=== TARGETED FINGERPRINT EXTRACTION ===",
      flush=True)

print("Required recordings:", len(needed), flush=True)

fingerprints = {}
failures = {}

with ThreadPoolExecutor(max_workers=2) as pool:
    for n, (rid, fp, error) in enumerate(
        pool.map(fingerprint, needed), 1
    ):
        if fp is None:
            failures[rid] = error
        else:
            fingerprints[rid] = fp

        if n % 20 == 0 or n == len(needed):
            print(
                f"Fingerprinted {n}/{len(needed)}",
                flush=True
            )

def compare(a, b):
    if a not in fingerprints or b not in fingerprints:
        return None

    x = fingerprints[a]
    y = fingerprints[b]
    best = None

    for offset in range(-24, 25):
        start_x = max(0, offset)
        start_y = max(0, -offset)

        length = min(
            len(x) - start_x,
            len(y) - start_y
        )

        if length < 32:
            continue

        coverage = length / max(len(x), len(y))

        if coverage < 0.95:
            continue

        errors = sum(
            (u ^ v).bit_count()
            for u, v in zip(
                x[start_x:start_x + length],
                y[start_y:start_y + length]
            )
        )

        score = 1.0 - errors / (32 * length)

        result = {
            "a": a,
            "b": b,
            "similarity": score,
            "coverage": coverage,
            "offset_frames": offset
        }

        if best is None or score > best["similarity"]:
            best = result

    return best

print("\n=== PAIRWISE COMPARISON ===", flush=True)

positive_results = [
    compare(a, b) for a, b in controls
]

candidate_results = [
    compare(a, b) for a, b in candidate_pairs
]

# Random cross-collection controls, not certified
# distinct recordings.
rng = random.Random(320802)

negative_pairs = set()

available = sorted(fingerprints)

if len(available) >= 2:
    for _ in range(2000):
        a, b = sorted(rng.sample(available, 2))

        if (
            by_id[a]["collection"] != by_id[b]["collection"]
            and by_id[a]["decoded_sha256"] !=
                by_id[b]["decoded_sha256"]
        ):
            negative_pairs.add((a, b))

        if len(negative_pairs) >= 50:
            break

negative_results = [
    compare(a, b)
    for a, b in sorted(negative_pairs)
]

def summarize(results):
    valid = [
        r for r in results if r is not None
    ]

    scores = sorted(
        r["similarity"] for r in valid
    )

    return {
        "total_pairs": len(results),
        "comparable_pairs": len(valid),
        "noncomparable_pairs": len(results) - len(valid),
        "high_similarity_pairs": sum(
            s >= 0.95 for s in scores
        ),
        "minimum_similarity":
            min(scores) if scores else None,
        "median_similarity":
            scores[len(scores)//2] if scores else None,
        "maximum_similarity":
            max(scores) if scores else None
    }

# Diagnose the four original failed decodes.
decode_failures = []

for row in records:
    if row["status"] == "complete":
        continue

    path = MUSIC / row["relative_path"]

    try:
        probe = command([
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_name",
            "-of", "json", str(path)
        ], 20)

        details = json.loads(probe.stdout or b"{}")

        decode_failures.append({
            "id": row["id"],
            "probe_success": probe.returncode == 0,
            "audio_stream_present": bool(
                details.get("streams")
            ),
            "metadata_category": row["metadata_category"]
        })

    except Exception as exc:
        decode_failures.append({
            "id": row["id"],
            "error_type": type(exc).__name__
        })

local_results = ROOT / "local-pair-results.json"

save(local_results, {
    "positive_controls": positive_results,
    "random_controls": negative_results,
    "candidate_pairs": candidate_results,
    "fingerprint_failures": failures,
    "original_decode_failures": decode_failures
})

report = {
    "experiment": "32H2B",
    "recorded_at": now(),
    "configuration": config,
    "required_fingerprints": len(needed),
    "successful_fingerprints": len(fingerprints),
    "failed_fingerprints": len(failures),
    "failure_types": dict(Counter(failures.values())),
    "identical_audio_controls":
        summarize(positive_results),
    "random_cross_collection_controls":
        summarize(negative_results),
    "alternate_encoding_candidates":
        summarize(candidate_results),
    "original_decode_failure_diagnostics":
        decode_failures,
    "local_pair_results_sha256": sha(local_results),
    "automatic_near_duplicate_exclusions": 0,
    "remaining_representatives": 600,
    "source_files_modified": False,
    "raw_audio_exported": False,
    "fingerprints_exported": False,
    "gpu_used": False,
    "production_certified": False
}

print("\n=== EXPERIMENT 32H2B RESULTS ===", flush=True)

finish(
    report,
    "incomplete" if failures else "executed"
)
