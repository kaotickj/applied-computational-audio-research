import datetime
import hashlib
import json
import os
import re
import signal
import subprocess
import time
from collections import Counter
from pathlib import Path

HOME = Path.home()
MUSIC = Path(os.environ["MUSIC"])
WORK = Path(os.environ["WORK"])
PACKAGE = WORK / "package"
PACKAGE.mkdir()

EXP = "35C-FULL-MODERN-INVENTORY"
REV = 1
KEY = f"broadcast-station--{EXP}--{REV}"
SOURCE = "7b664ffbee7d794eb5da63056552b6128988ff21"

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")

def interrupt(signum, frame):
    raise KeyboardInterrupt

signal.signal(signal.SIGTERM, interrupt)

start = time.monotonic()
counts = Counter()
formats = Counter()
collections = Counter()
status = "incomplete"

report = {
    "experiment": EXP,
    "revision": REV,
    "recorded_at": now(),
    "objective": "Expand modern candidate pool to full local collection",
    "application_source": SOURCE,
    "academic_baseline":
        "caaf570b02dfd22bfe12e52182a7c462a3329731",
    "methodological_correction": (
        "35A evaluated a limited prior sample, not the "
        "complete local modern collection. Its 159 remaining "
        "groups do not establish a collection-wide shortage."
    ),
    "previous_application_leg_reconciled": {
        "experiment": "35A-CANDIDATE-POOLS",
        "commit": SOURCE
    },
    "publication_disposition": "withheld_pending_authorization",
    "audio_decoded": False,
    "audio_downloaded": False,
    "inference_performed": False,
    "source_files_modified": False,
    "production_certified": False,
    "ai_assistance": "AI-assisted script and experimental methodology",
    "completed": False
}

extensions = {
    ".mp3", ".flac", ".wav", ".ogg", ".opus",
    ".m4a", ".aac", ".wma", ".aiff", ".aif",
    ".ape", ".mpc", ".wv", ".alac", ".m4b"
}

excluded_collections = {
    "goodneigbor blues",
    "goodneighbor blues",
    "mister the plague",
    "george carlin",
    "dj_bits"
}

stage = "preflight"
inventory = WORK / "local-full-inventory.jsonl"

try:
    assert MUSIC.is_dir(), "Music collection unavailable"

    prior = (
        HOME / "instrumental-validation-exp32h"
        / "stage-32h1/local-inventory.json"
    )

    expected = (
        "b9f3a864512afaa7552a4a2c0915bc07"
        "ea926fc5b438a2719075e31c0eaab197"
    )

    assert sha(prior) == expected

    previous = json.loads(prior.read_text())
    assert len(previous) == 624

    excluded_paths = {
        r["relative_path"] for r in previous
    }

    report["previous_inventory_sha256"] = expected
    report["previous_sample_size"] = len(previous)

    try:
        import mutagen
        report["metadata_engine"] = "mutagen"
        report["metadata_engine_version"] = getattr(
            mutagen, "version_string", "unknown"
        )
    except ImportError:
        mutagen = None
        report["metadata_engine"] = "unavailable"

    stage = "inventory"

    def walk_error(exc):
        raise exc

    with inventory.open("x") as out:
        for directory, dirs, files in os.walk(
            MUSIC, followlinks=False, onerror=walk_error
        ):
            dirs.sort()
            files.sort()

            for filename in files:
                path = Path(directory) / filename
                ext = path.suffix.lower()

                if ext not in extensions or path.is_symlink():
                    continue

                relative = path.relative_to(MUSIC)
                collection = (
                    relative.parts[0]
                    if len(relative.parts) > 1
                    else "_root"
                )

                counts["audio_files"] += 1
                formats[ext] += 1
                collections[collection] += 1

                if str(relative) in excluded_paths:
                    counts["previous_sample_excluded"] += 1
                    continue

                if collection.casefold() in excluded_collections:
                    counts["private_or_nonmusic_excluded"] += 1
                    continue

                stat = path.stat()

                row = {
                    "relative_path": str(relative),
                    "collection": collection,
                    "bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "format": ext,
                    "reference_class": "unresolved"
                }

                if mutagen is not None:
                    try:
                        audio = mutagen.File(path, easy=True)
                        if audio is None:
                            raise ValueError("Unsupported metadata")

                        tags = audio.tags or {}

                        for field in (
                            "artist", "title", "album",
                            "albumartist", "date", "genre",
                            "isrc", "musicbrainz_trackid"
                        ):
                            value = tags.get(field)
                            if value:
                                row[field] = str(value[0])

                        duration = getattr(
                            audio.info, "length", None
                        )

                        if duration is not None:
                            row["duration_seconds"] = float(duration)

                        counts["metadata_read"] += 1

                        if row.get("artist") and row.get("title"):
                            counts["artist_title_available"] += 1

                    except Exception:
                        counts["metadata_read_failed"] += 1

                hint = " ".join((
                    filename,
                    row.get("title", ""),
                    row.get("genre", "")
                ))

                if re.search(
                    r"\binstrumental\b|\bkaraoke\b",
                    hint, re.I
                ):
                    row["instrumental_search_hint"] = True
                    counts["instrumental_search_hints"] += 1

                out.write(json.dumps(
                    row, ensure_ascii=False
                ) + "\n")

                counts["candidate_files"] += 1

                if counts["candidate_files"] % 500 == 0:
                    out.flush()
                    print(
                        "Inventoried:",
                        counts["candidate_files"],
                        flush=True
                    )

    assert counts["candidate_files"] > 0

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
    report["counts"] = dict(counts)
    report["formats"] = dict(formats)
    report["collection_count"] = len(collections)
    report["wall_seconds"] = time.monotonic() - start

    if inventory.exists():
        report["private_inventory_sha256"] = sha(inventory)

    report["limitations"] = [
        "File inventory is not a unique-recording count.",
        "Prior path exclusion does not prove group disjointness.",
        "Instrumental search hints are not reference labels.",
        "Public recording identities require verification.",
        "Individual filenames and metadata remain local."
    ]

    report["next"] = (
        "Resolve public recording identities and independent "
        "documentary references using the expanded inventory. "
        "Perform selective duplicate and fingerprint checks."
    )

    rp = PACKAGE / "report.json"
    save(rp, report)

    sp = PACKAGE / "inventory.py"
    sp.write_bytes(Path(__file__).read_bytes())

    manifest = {
        "schema_version": 1,
        "project": "broadcast-station",
        "experiment_id": EXP,
        "revision": REV,
        "scientific_status": status,
        "evidence_class": "exploratory",
        "source": {
            "repository_id": 1471026644,
            "commit": SOURCE,
            "commit_context": "Verified prototype handoff baseline"
        },
        "privacy": "private-research",
        "sync_status": "pending",
        "original_date": now()[:10],
        "application_update": {
            "status": "pending",
            "reason": "Inventory milestone; handoff reconciliation pending"
        },
        "files": [
            {
                "path": p.name,
                "sha256": sha(p),
                "source_path": f"35C/{p.name}",
                "source_mtime_ns": p.stat().st_mtime_ns
            }
            for p in (rp, sp)
        ]
    }

    save(PACKAGE / "manifest.json", manifest)

    print("\n=== INVENTORY REPORT ===")
    print(json.dumps(report, indent=2), flush=True)

    verified = False

    try:
        for args in (
            ["submit", str(PACKAGE)],
            ["run", "--remote"],
            ["report"]
        ):
            proc = subprocess.run(
                ["research-sync", *args],
                capture_output=True,
                text=True,
                timeout=600
            )

            (WORK / f"sync-{args[0]}.txt").write_text(
                proc.stdout + proc.stderr
            )

            if args[0] == "report":
                job = next(
                    (r for r in json.loads(proc.stdout)
                     if r.get("key") == KEY),
                    None
                )

                print("\n=== ACADEMIC SYNC STATUS ===")
                print(json.dumps(job, indent=2))

                verified = bool(
                    job and job.get("state") == "verified"
                )

            elif proc.returncode:
                print("Sync warning:", args[0])

    except Exception as exc:
        print("Reporting blocked:", type(exc).__name__)

    print("Evidence directory:", WORK)

    if not verified:
        print("Preserved pending package:", PACKAGE)

    raise SystemExit(
        0 if report["completed"] and verified else 1
    )
