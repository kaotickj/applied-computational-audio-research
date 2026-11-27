#!/usr/bin/env python3
"""Reconcile existing documentary evidence with the 35C music inventory.

This metadata-only continuation never consults classifier output, decodes audio,
or makes network requests. The per-record queue stays outside Research Sync.
"""

import collections
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import unicodedata


HOME = Path.home()
WORK = Path(__file__).resolve().parent
MUSIC = Path(os.environ["PBS_MUSIC_ROOT"]).expanduser()
EXP34 = HOME / "audio-research-exp34"
EXP32H = HOME / "instrumental-validation-exp32h"
EXP33 = HOME / "instrumental-validation-exp33"
EXP = "35D-CACHE-REUSE-AUDIT"
REV = 1
APP_COMMIT = "55a8b75aff3df9676a16f5e4c2f5582e5dc47002"
ACADEMIC_BASELINE = "b242b8629a10e98eafc07fa02b9f935a8f05560d"
EXPECTED = {
    "inventory": "c8705c2a2245ea03b42a09a68ed8a10e6697c6dc3ca6d212e2845a8d40adcd6a",
    "historical_pool": "db363fc5ae5171aa9dcac7c416aa828be9e8861c62061b4c6a8d44a7dcca4d32",
    "modern_pool": "7ee26c180ad67f31971661c62d503346d2b397c9f35e3c196352545bcb2c7bfb",
    "prior_inventory": "b9f3a864512afaa7552a4a2c0915bc07ea926fc5b438a2719075e31c0eaab197",
    "fingerprint_index": "8c1814cab5992c797b7a3d20524e4266e00495266a4138fa00dbfd1f98455cc4",
    "acoustid_index": "fd9ae1fbe9fc82b276be17474fbaae44bc0651a085332b48d48610672b1ef729",
    "identity_results": "05089e5e62231b616bf386baa680e7ad0c70a4f4decb8417b06f00bf5658b67d",
    "reference_ledger": "d2fe88442453b3edc4de38bdc42f93bc29cb62f479fee75e63fd0817fa22dbb4",
}
INPUTS = {
    "inventory": EXP34 / "35C-inventory.cPRj98/local-full-inventory.jsonl",
    "historical_pool": EXP34 / "35A-pools.ZmWZwP/historical-candidates.json",
    "modern_pool": EXP34 / "35A-pools.ZmWZwP/modern-candidates.json",
    "prior_inventory": EXP32H / "stage-32h1/local-inventory.json",
    "fingerprint_index": EXP33 / "stage-33a1/local-fingerprint-index.json",
    "acoustid_index": EXP33 / "stage-33a2/local-response-index.json",
    "identity_results": EXP33 / "stage-33a3/local-identity-results.json",
    "reference_ledger": EXP33 / "stage-33b/frozen-reference-ledger.json",
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_verified(key):
    path = INPUTS[key]
    digest = sha(path)
    if digest != EXPECTED[key]:
        raise ValueError("Input checksum mismatch: " + key)
    if key == "inventory":
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]
    return json.loads(path.read_text(encoding="utf-8"))


def normalized(value):
    value = unicodedata.normalize("NFKD", str(value or "")).casefold()
    return re.sub(r"[^a-z0-9]+", "", value)


def identity(row):
    artist, title = normalized(row.get("artist")), normalized(row.get("title"))
    return (artist, title) if artist and title else None


def save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def verify_cached_receipts(index, folder):
    count = 0
    for row in index:
        rid = row["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", rid):
            raise ValueError("Unusable cached receipt identifier")
        path = folder / (rid + ".json")
        if sha(path) != row["receipt_sha256"]:
            raise ValueError("Cached receipt checksum mismatch")
        count += 1
    return count


def previous_metadata(prior):
    import mutagen

    pairs = set()
    titles = set()
    missing = 0
    unreadable = 0
    for row in prior:
        path = MUSIC / row["relative_path"]
        if not path.is_file():
            missing += 1
            continue
        try:
            audio = mutagen.File(path, easy=True)
            tags = (audio.tags or {}) if audio else {}
            artist = tags.get("artist", [""])[0]
            title = tags.get("title", [""])[0]
            key = identity({"artist": artist, "title": title})
            if key:
                pairs.add(key)
                titles.add(key[1])
        except Exception:
            unreadable += 1
    return pairs, titles, missing, unreadable, mutagen.version_string


def main(report):
    if not MUSIC.is_dir():
        raise ValueError("Local music collection unavailable")
    if shutil.disk_usage(WORK).free < 305 * 2**30:
        raise ValueError("300 GiB reserve plus 5 GiB work allowance unmet")
    inventory = load_verified("inventory")
    historical = load_verified("historical_pool")
    modern = load_verified("modern_pool")
    prior = load_verified("prior_inventory")
    fingerprint_index = load_verified("fingerprint_index")
    acoustid_index = load_verified("acoustid_index")
    identity_results = load_verified("identity_results")
    ledger = load_verified("reference_ledger")
    if len(inventory) != 15309 or len(prior) != 624 or len(modern) != 159:
        raise ValueError("Unexpected inventory or pilot size")
    if len(historical["instrumental"]) != 1326 or len(historical["vocal"]) != 2809:
        raise ValueError("Historical pool changed")
    if len(fingerprint_index["successful"]) != 48 or len(acoustid_index) != 20:
        raise ValueError("Pilot cache index changed")
    if len(identity_results) != 20 or len(ledger["references"]) != 20:
        raise ValueError("Pilot identity/reference count changed")
    if ledger["identity_results_sha256"] != EXPECTED["identity_results"]:
        raise ValueError("Ledger identity provenance changed")
    refs = collections.Counter(r["reference_label"] for r in ledger["references"])
    if refs != {"vocal": 11, "instrumental": 1, "unresolved": 8}:
        raise ValueError("Pilot documentary labels changed")
    if {r["relative_path"] for r in prior} & {r["relative_path"] for r in inventory}:
        raise ValueError("35C contains previously evaluated path")

    cache = {
        "fingerprints_verified": verify_cached_receipts(
            fingerprint_index["successful"], EXP33 / "stage-33a1/local-fingerprints"),
        "acoustid_responses_verified": verify_cached_receipts(
            acoustid_index, EXP33 / "stage-33a2/local-responses"),
        "identity_results": len(identity_results),
        "pilot_reference_labels": dict(refs),
        "direct_35C_path_reuse": 0,
        "prior_musicbrainz_cache_files": len(list(
            (EXP33 / "stage-33a3/local-musicbrainz-cache").glob("*.json"))),
    }
    old_pairs, old_titles, missing, unreadable, mutagen_version = previous_metadata(prior)
    if missing or unreadable:
        report["prior_metadata_incomplete"] = {"missing": missing, "unreadable": unreadable}

    groups = collections.defaultdict(list)
    no_identity = 0
    for row in inventory:
        key = identity(row)
        if key:
            groups[key].append(row)
        else:
            no_identity += 1
    old_mbid = {normalized(r.get("source_metadata", {}).get("title"))
                for r in identity_results if r.get("source_metadata", {}).get("title")}
    candidate_queue = []
    duplicate_rows = 0
    prior_pair_groups = 0
    title_review_groups = 0
    hints = 0
    mbid_groups = 0
    isrc_groups = 0
    pilot_title_groups = 0
    for (artist, title), rows in groups.items():
        duplicate_rows += len(rows) - 1
        prior_pair = (artist, title) in old_pairs
        potential_title = title in old_titles and not prior_pair
        if prior_pair:
            prior_pair_groups += 1
        if potential_title:
            title_review_groups += 1
        if title in old_mbid:
            pilot_title_groups += 1
        hinted = any(r.get("instrumental_search_hint") for r in rows)
        has_mbid = any(r.get("musicbrainz_trackid") for r in rows)
        has_isrc = any(r.get("isrc") for r in rows)
        hints += bool(hinted)
        mbid_groups += bool(has_mbid)
        isrc_groups += bool(has_isrc)
        # This is a discovery ordering, not an identity or reference decision.
        rows.sort(key=lambda r: (not bool(r.get("musicbrainz_trackid")),
                                 not bool(r.get("isrc")), not bool(r.get("album")),
                                 not bool(r.get("duration_seconds")), r["relative_path"]))
        representative = rows[0]
        priority = (0 if hinted else 1 if has_mbid else 2 if has_isrc else 3)
        candidate_queue.append({
            "priority": priority,
            "relative_path": representative["relative_path"],
            "alternate_paths": [r["relative_path"] for r in rows[1:]],
            "artist": representative.get("artist"),
            "title": representative.get("title"),
            "album": representative.get("album"),
            "duration_seconds": representative.get("duration_seconds"),
            "genre": representative.get("genre"),
            "isrc": representative.get("isrc"),
            "musicbrainz_trackid": representative.get("musicbrainz_trackid"),
            "instrumental_search_hint": bool(hinted),
            "prior_artist_title_overlap": prior_pair,
            "potential_prior_title_overlap": potential_title,
            "pilot_title_overlap": title in old_mbid,
            "reference_label": "unresolved",
            "identity_verified": False,
        })
    candidate_queue.sort(key=lambda x: (x["prior_artist_title_overlap"],
                                        x["potential_prior_title_overlap"],
                                        x["priority"],
                                        normalized(x["artist"]), normalized(x["title"])))
    queue_path = WORK / "private-discovery-queue.json"
    save_json(queue_path, candidate_queue)
    status = collections.Counter(row["priority"] for row in candidate_queue
                                 if not row["prior_artist_title_overlap"])
    report.update({
        "verified_input_sha256": EXPECTED,
        "cache_reuse": cache,
        "historical_candidate_pool": {k: len(v) for k, v in historical.items()},
        "modern_inventory": {
            "files": len(inventory), "old_paths_excluded": len(prior),
            "metadata_identity_groups": len(groups), "identity_missing_files": no_identity,
            "same_artist_title_extra_files": duplicate_rows,
            "prior_artist_title_overlap_groups": prior_pair_groups,
            "potential_prior_title_overlap_groups": title_review_groups,
            "pilot_title_overlap_groups": pilot_title_groups,
            "instrumental_hint_groups": hints,
            "musicbrainz_tag_groups": mbid_groups,
            "isrc_tag_groups": isrc_groups,
            "discovery_priority_groups_without_prior_pair": dict(status),
        },
        "mutagen_version": mutagen_version,
        "private_discovery_queue_sha256": sha(queue_path),
        "private_discovery_queue_rows": len(candidate_queue),
        "reference_cohort_frozen": False,
        "reference_labels_new": 0,
        "audio_decoded": False,
        "network_requests": 0,
        "inference_performed": False,
        "source_files_modified": False,
        "limitations": [
            "Artist/title groups are conservative metadata candidates, not confirmed recording or composition identities.",
            "Pilot cache references belong to exposed development material and cannot become holdout labels.",
            "Title-only overlaps are review flags, not automatic exclusions; other compositions and alternate recordings remain possible.",
            "Instrumental hints and identity tags are discovery cues, not labels.",
            "Historical catalog pools lack a newly corroborated reference ledger and new local audio for this evaluation.",
            "No independent documentary-reference cohort or production approval established.",
        ],
        "next": "Corroborate group-disjoint recording identities and reference sources from the queued local collection and historical pool; record rights and training overlap, freeze labels and protocol, then run CPU inference.",
    })


def finalize(report, start):
    report["wall_seconds"] = time.monotonic() - start
    report["recorded_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    report_path = WORK / "package/report.json"
    code_path = WORK / "package/reconcile.py"
    code_path.write_bytes(Path(__file__).read_bytes())
    save_json(report_path, report)
    manifest = {
        "schema_version": 1, "project": "broadcast-station", "experiment_id": EXP,
        "revision": REV, "scientific_status": report["scientific_status"],
        "evidence_class": "exploratory",
        "source": {"repository_id": 1471026644, "commit": APP_COMMIT,
                   "commit_context": "Verified private prototype branch at initialization"},
        "privacy": "private-research", "sync_status": "pending",
        "original_date": report["recorded_at"][:10],
        "application_update": {"status": "not-required",
                               "reason": "Metadata-only research audit; application code and behavior unchanged"},
        "files": [{"path": p.name, "sha256": sha(p),
                   "source_path": EXP + "/" + p.name,
                   "source_mtime_ns": p.stat().st_mtime_ns}
                  for p in (report_path, code_path)],
    }
    save_json(WORK / "package/manifest.json", manifest)
    # The installed coordinator may be unavailable in a scoped workspace.
    # Preserve the exact failure; an immutable distributed submission follows.
    try:
        result = subprocess.run([str(HOME / ".local/bin/research-sync"),
                                 "submit", str(WORK / "package")],
                                capture_output=True, text=True, timeout=20)
        sync = {"attempted": True, "returncode": result.returncode,
                "stdout": result.stdout[-1500:], "stderr": result.stderr[-1500:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        sync = {"attempted": True, "error_type": type(exc).__name__}
    save_json(WORK / "sync-attempt.json", sync)
    return manifest, sync


if __name__ == "__main__":
    os.umask(0o077)
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    (WORK / "package").mkdir(mode=0o700, exist_ok=True)
    started = time.monotonic()
    result = {"experiment": EXP, "revision": REV,
              "academic_baseline": ACADEMIC_BASELINE,
              "application_source_commit": APP_COMMIT,
              "operator": "Owner-authorized ChatGPT worker, human review pending",
              "ai_assistance": "AI-assisted design, implementation, analysis and reporting",
              "publication_disposition": "withheld_pending_authorization",
              "scientific_status": "incomplete"}
    stage = "preflight"
    exit_code = 0
    try:
        stage = "metadata_reconciliation"
        main(result)
        result["scientific_status"] = "executed"
    except BaseException as exc:
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        result["scientific_status"] = "incomplete" if exit_code == 130 else "failed"
        result["failure"] = {"stage": stage, "error_type": type(exc).__name__,
                             "message": str(exc)[:250]}
    finally:
        try:
            manifest, sync = finalize(result, started)
            print(json.dumps({"status": result["scientific_status"],
                              "report_sha256": manifest["files"][0]["sha256"],
                              "package": str(WORK / "package"),
                              "sync_attempt": sync}, indent=2))
        except BaseException as exc:
            print("Reporting failed: " + type(exc).__name__ + ": " + str(exc), file=sys.stderr)
            exit_code = exit_code or 2
    sys.exit(exit_code)
