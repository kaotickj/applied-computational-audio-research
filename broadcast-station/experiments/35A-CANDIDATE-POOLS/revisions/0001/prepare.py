import datetime
import hashlib
import json
import os
import random
import re
import signal
import subprocess
import time
import unicodedata
from collections import Counter
from pathlib import Path

HOME = Path.home()
WORK = Path(os.environ["WORK"])
PACKAGE = WORK / "package"
PACKAGE.mkdir()

EXPERIMENT = "35A-CANDIDATE-POOLS"
REVISION = 1
KEY = f"broadcast-station--{EXPERIMENT}--{REVISION}"
SOURCE = "e0ad490f08aeec6a4c94f03312ec42e677f18a11"
START = time.monotonic()

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")

def normalize(value):
    value = unicodedata.normalize("NFKD", str(value))
    return re.sub(r"[^a-z0-9]", "", value.lower())

def item_key(value):
    return str(value).replace(
        "https://", "http://"
    ).rstrip("/")

def records(data):
    if isinstance(data, list):
        return data
    if "rows" in data:
        columns = data.get("cols", data.get("columns"))
        rows = data["rows"]
        if columns and rows and isinstance(rows[0], list):
            return [dict(zip(columns, row)) for row in rows]
        return rows
    for key in ("items", "records", "metadata", "data"):
        if key in data:
            return records(data[key])
    raise ValueError("Unrecognized metadata format")

def interrupted(signum, frame):
    raise KeyboardInterrupt("Interrupted")

signal.signal(signal.SIGTERM, interrupted)

report = {
    "experiment": EXPERIMENT,
    "revision": REVISION,
    "recorded_at": now(),
    "source_commit": SOURCE,
    "academic_baseline": "8c43b876e22a58bc3d8cef2ce2697cca7b6a271b",
    "objective": "Construct fresh documentary-reference candidate pools",
    "selection_seed": 350101,
    "proposed_target_per_class_per_era": 150,
    "new_inference_performed": False,
    "audio_downloaded": False,
    "threshold_changed": False,
    "production_certified": False,
    "reference_labels_frozen": False,
    "publication_disposition": "withheld_pending_authorization",
    "input_hashes": {},
    "completed": False,
    "ai_assistance": "AI-assisted protocol and script; owner execution"
}

def verified(path, expected=None):
    actual = sha(path)
    if expected is not None and actual != expected:
        raise ValueError("Input checksum mismatch")
    report["input_hashes"][
        str(path.relative_to(HOME))
    ] = actual
    return read(path)

status = "incomplete"
stage = "historical_pool"

try:
    old = HOME / "instrumental-validation-exp32"
    external = HOME / "instrumental-validation-exp32e"
    holdout = HOME / "instrumental-validation-exp32g4"

    lock = verified(
        holdout / "provenance/selection-lock.json"
    )

    prior = []

    for directory, expected_count, expected_hash in (
        (old, 80, lock["original_acquisition_sha256"]),
        (external, 100, lock["external_acquisition_sha256"]),
        (holdout, 200, None)
    ):
        rows = verified(
            directory / "provenance/acquisition-report.json",
            expected_hash
        )
        assert len(rows) == expected_count
        prior.extend(rows)

    assert len(prior) == 380

    excluded_ids = {
        item_key(r["item_id"]) for r in prior
    }
    excluded_titles = {
        normalize(r["title"]) for r in prior
    }
    excluded_matrices = {
        normalize(r["matrix"]) for r in prior
    }

    metadata = records(verified(
        old / "provenance/loc-metadata.json",
        lock["metadata_sha256"]
    ))

    archive = {
        item_key(r["item_id"]): r
        for r in records(verified(
            old / "provenance/loc-manifest.json",
            lock["manifest_sha256"]
        ))
    }

    pools = {"instrumental": [], "vocal": []}
    exclusions = Counter()

    ambiguous = (
        "whistl", "recitation", "spoken",
        "monologue", "dialogue", "animal imitation",
        "sound effect", "medicine song"
    )

    for row in metadata:
        key = item_key(row.get("Id", ""))
        title = normalize(row.get("Title", ""))
        matrix = normalize(
            row.get("Recording_matrix_number", "")
        )

        if not title or not matrix or key not in archive:
            exclusions["missing_identity_or_archive"] += 1
            continue

        if (key in excluded_ids
                or title in excluded_titles
                or matrix in excluded_matrices):
            exclusions["previous_recording_or_group"] += 1
            continue

        label = str(row.get("Audio_type", "")).lower()

        if label not in pools:
            exclusions["unsupported_catalog_class"] += 1
            continue

        searchable = json.dumps({
            "title": row.get("Title"),
            "description": row.get("Description"),
            "genre": row.get("Genre"),
            "contributors": row.get("Contributors")
        }).lower()

        if any(term in searchable for term in ambiguous):
            exclusions["ambiguous_content"] += 1
            continue

        if label == "instrumental":
            roles = " ".join(
                str(x.get("Role", ""))
                for x in row.get("Contributors", [])
                if isinstance(x, dict)
            ).lower()

            if "vocal" in roles or "singer" in roles:
                exclusions["conflicting_vocal_evidence"] += 1
                continue

        pools[label].append({
            "item_id": key,
            "title": row["Title"],
            "matrix": row["Recording_matrix_number"],
            "catalog_label": label,
            "metadata": row,
            "archive": archive[key]
        })

    # Deterministic candidate ordering. Not a frozen holdout.
    rng = random.Random(report["selection_seed"])
    seen_ids = set()
    seen_titles = set()
    seen_matrices = set()
    unique = {"instrumental": [], "vocal": []}

    for label, rows in pools.items():
        rows.sort(key=lambda r: r["item_id"])
        rng.shuffle(rows)

        for row in rows:
            title = normalize(row["title"])
            matrix = normalize(row["matrix"])

            if (row["item_id"] in seen_ids
                    or title in seen_titles
                    or matrix in seen_matrices):
                continue

            unique[label].append(row)
            seen_ids.add(row["item_id"])
            seen_titles.add(title)
            seen_matrices.add(matrix)

    historical = WORK / "historical-candidates.json"
    save(historical, unique)

    report["historical"] = {
        "previous_acquisition_rows": len(prior),
        "metadata_records": len(metadata),
        "eligible_before_group_filtering": {
            k: len(v) for k, v in pools.items()
        },
        "candidate_counts": {
            k: len(v) for k, v in unique.items()
        },
        "exclusions": dict(exclusions),
        "private_candidate_file_sha256": sha(historical),
        "documentary_validation_pending": True
    }

    stage = "modern_pool"

    modern = HOME / "instrumental-validation-exp32h"

    reps = verified(
        modern / "stage-32h2/local-representatives.json",
        "1e06e201c513f3a4cd903191e52bbc90e1a07fa660559add7856f394b070ca29"
    )

    pairs = verified(
        modern / "stage-32h2b/local-pair-results.json",
        "c8e9f422bd2a62daa9e9ac172c808fba9d7403445f2dccab36fc5c27e2dd71d4"
    )["candidate_pairs"]

    pilot = verified(
        modern / "stage-32h3/selection.json",
        "4a9a609258db5cda37ac7ae45035365c106214040b9600b15363861fc30aa039"
    )

    assert len(reps) == 600
    assert len(pilot) == 48

    parent = {r["id"]: r["id"] for r in reps}

    def find(rid):
        while parent[rid] != rid:
            parent[rid] = parent[parent[rid]]
            rid = parent[rid]
        return rid

    for pair in pairs:
        if pair and pair["similarity"] >= 0.95:
            assert pair["coverage"] >= 0.95
            parent[find(pair["b"])] = find(pair["a"])

    used = {find(r["id"]) for r in pilot}
    private_collections = {
        "Goodneigbor Blues",
        "Goodneighbor Blues",
        "Mister The Plague",
        "George Carlin"
    }

    candidates = []

    for row in sorted(reps, key=lambda r: r["id"]):
        group = find(row["id"])

        if group in used:
            continue
        if row["collection"] in private_collections:
            continue

        candidates.append({
            **row,
            "sampling_group": group
        })
        used.add(group)

    modern_path = WORK / "modern-candidates.json"
    save(modern_path, candidates)

    report["modern"] = {
        "previous_inventory": len(reps),
        "excluded_pilot_recordings": len(pilot),
        "remaining_candidate_groups": len(candidates),
        "private_candidate_file_sha256": sha(modern_path),
        "public_recording_identity_verified": False,
        "vocal_instrumental_references_established": False
    }

    report["completed"] = True
    status = "executed"

except BaseException as exc:
    status = (
        "incomplete" if isinstance(exc, KeyboardInterrupt)
        else "failed"
    )
    report["failure"] = {
        "stage": stage,
        "error_type": type(exc).__name__
    }

finally:
    report["scientific_status"] = status
    report["wall_seconds"] = time.monotonic() - START
    report["limitations"] = [
        "Candidate pools only, not a frozen holdout.",
        "Further recording and composition deduplication required.",
        "Catalog labels require documentary corroboration.",
        "Modern candidate identities and classes remain unresolved."
    ]

    report["next"] = (
        "Resolve documentary identities and reference classes; "
        "expand deficient pools; freeze eligible cohort."
    )

    report_path = PACKAGE / "report.json"
    save(report_path, report)

    script_path = PACKAGE / "prepare.py"
    script_path.write_bytes(Path(__file__).read_bytes())

    manifest = {
        "schema_version": 1,
        "project": "broadcast-station",
        "experiment_id": EXPERIMENT,
        "revision": REVISION,
        "scientific_status": status,
        "evidence_class": "exploratory",
        "source": {
            "repository_id": 1471026644,
            "commit": SOURCE,
            "commit_context": "Verified MusicNN prototype baseline"
        },
        "privacy": "private-research",
        "sync_status": "pending",
        "original_date": now()[:10],
        "application_update": {
            "status": "pending",
            "reason": (
                "Research candidate selection; "
                "application handoff reconciliation required"
            )
        },
        "files": [
            {
                "path": p.name,
                "sha256": sha(p),
                "source_path": f"35A/{p.name}",
                "source_mtime_ns": p.stat().st_mtime_ns
            }
            for p in (report_path, script_path)
        ]
    }

    save(PACKAGE / "manifest.json", manifest)

    print(json.dumps(report, indent=2), flush=True)
    print("\nEvidence directory:", WORK, flush=True)

    # Reporting is part of execution, even after failure.
    sync_ok = False

    try:
        for args in (
            ["submit", str(PACKAGE)],
            ["run", "--remote"],
            ["report"]
        ):
            result = subprocess.run(
                ["research-sync", *args],
                capture_output=True,
                text=True,
                timeout=600
            )

            with (WORK / f"sync-{args[0]}.txt").open("x") as f:
                f.write(result.stdout)
                f.write(result.stderr)

            if args[0] == "report":
                rows = json.loads(result.stdout)
                job = next(
                    (r for r in rows if r.get("key") == KEY),
                    None
                )
                print("\n=== ACADEMIC SYNC STATUS ===")
                print(json.dumps(job, indent=2))
                sync_ok = bool(
                    job and job.get("state") == "verified"
                )
            elif result.returncode != 0:
                print("Research Sync warning:", args[0])

    except Exception as exc:
        print("Reporting blocked:", type(exc).__name__)

    if not sync_ok:
        print("Academic verification pending.")
        print("Preserved package:", PACKAGE)

    raise SystemExit(
        0 if report["completed"] and sync_ok else 1
    )
