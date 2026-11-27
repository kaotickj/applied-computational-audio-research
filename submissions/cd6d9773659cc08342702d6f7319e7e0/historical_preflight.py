#!/usr/bin/env python3
"""Prequalify historical catalog candidates without acquiring or classifying audio.

This source uses the established 35A pool. It is a documentary discovery
shortlist, not a frozen independent validation ledger.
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


HOME = Path.home()
WORK = Path(__file__).resolve().parent
SOURCE = HOME / "audio-research-exp34/35A-pools.ZmWZwP/historical-candidates.json"
SOURCE_SHA = "db363fc5ae5171aa9dcac7c416aa828be9e8861c62061b4c6a8d44a7dcca4d32"
EXP = "35E-HISTORICAL-CATALOG-PREFLIGHT"
REV = 1
APP_COMMIT = "55a8b75aff3df9676a16f5e4c2f5582e5dc47002"
SEED = "35E-catalog-v1"
STRATA = (1900, 1910, 1920)
PER_STRATUM = 50
PERFORMER_CAP = 2
GENRE_CAP = 18


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def first_year(value):
    m = re.search(r"\b(18\d\d|19\d\d|20\d\d)\b", str(value))
    return int(m.group(1)) if m else None


def roles(row):
    return [(str(c.get("Role", "")).casefold(), str(c.get("Name", "")))
            for c in row.get("Contributors", []) if isinstance(c, dict)]


def classify_candidate(entry, label):
    row, archive = entry["metadata"], entry["archive"]
    if str(row.get("Audio_type", "")).casefold() != label:
        return "catalog_class_conflict"
    performer_roles = roles(row)
    if label == "instrumental":
        if any("vocal" in role or "singer" in role for role, _ in performer_roles):
            return "vocal_role_conflict"
        if not any("instrumentalist" in role or "musical group" in role
                   or "conductor" in role for role, _ in performer_roles):
            return "performer_role_missing"
    elif not any("vocal" in role or "singer" in role for role, _ in performer_roles):
        return "vocal_role_missing"
    year = first_year(row.get("Date"))
    if year is None or not 1900 <= year < 1930:
        return "era_unconfirmed"
    if not all((entry.get("item_id"), entry.get("matrix"), entry.get("title"),
                row.get("Recording_take_id"), row.get("Rights"),
                row.get("IIIF_manifest"), row.get("Preview_url"))):
        return "incomplete_catalog_or_preview"
    if not re.fullmatch(r"[0-9a-fA-F]{32}", str(archive.get("md5", ""))):
        return "archive_checksum_missing"
    if not isinstance(archive.get("size"), int) or archive["size"] <= 0:
        return "archive_size_missing"
    return None


def primary_genre(row):
    values = row.get("Genre") or []
    return str(values[0]) if isinstance(values, list) and values else str(values or "unclassified")


def primary_performer(row, label):
    for role, name in roles(row):
        if name and ((label == "vocal" and ("vocal" in role or "singer" in role))
                     or (label == "instrumental" and ("musical group" in role
                         or "instrumentalist" in role or "conductor" in role))):
            return name.casefold().strip()
    return ""


def main(report):
    if shutil.disk_usage(WORK).free < 305 * 2**30:
        raise ValueError("300 GiB reserve plus 5 GiB work allowance unmet")
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError("35A pool checksum mismatch")
    pools = json.loads(SOURCE.read_text(encoding="utf-8"))
    if {k: len(v) for k, v in pools.items()} != {"instrumental": 1326, "vocal": 2809}:
        raise ValueError("35A candidate counts changed")
    selected = []
    eligibility = {}
    distribution = {}
    for label in ("instrumental", "vocal"):
        candidates = collections.defaultdict(list)
        exclusions = collections.Counter()
        for entry in pools[label]:
            why = classify_candidate(entry, label)
            if why:
                exclusions[why] += 1
            else:
                year = first_year(entry["metadata"]["Date"])
                candidates[year // 10 * 10].append(entry)
        eligibility[label] = {"considered": len(pools[label]),
                              "eligible_by_decade": {str(k): len(v) for k, v in candidates.items()},
                              "excluded_by_reason": dict(exclusions)}
        distribution[label] = {}
        for decade in STRATA:
            rows = sorted(candidates[decade], key=lambda e:
                          hashlib.sha256((SEED + e["item_id"]).encode()).digest())
            chosen, deferred = [], []
            performer_count, genre_count = collections.Counter(), collections.Counter()
            for entry in rows:
                genre = primary_genre(entry["metadata"])
                performer = primary_performer(entry["metadata"], label)
                if performer_count[performer] >= PERFORMER_CAP or genre_count[genre] >= GENRE_CAP:
                    deferred.append(entry)
                    continue
                chosen.append(entry)
                performer_count[performer] += 1
                genre_count[genre] += 1
                if len(chosen) == PER_STRATUM:
                    break
            if len(chosen) < PER_STRATUM:
                # Declared fallback permits the caps to relax, but records it.
                chosen_ids = {e["item_id"] for e in chosen}
                chosen += [e for e in rows if e["item_id"] not in chosen_ids][:
                    PER_STRATUM - len(chosen)]
            if len(chosen) != PER_STRATUM:
                raise ValueError("Historical stratum lacks 50 catalog candidates")
            caps_relaxed = any(primary_performer(e["metadata"], label) in performer_count
                               and performer_count[primary_performer(e["metadata"], label)] >= PERFORMER_CAP
                               for e in chosen if e in deferred)
            distribution[label][str(decade)] = {
                "selected": len(chosen), "cap_relaxation_possible": caps_relaxed,
                "genres": dict(collections.Counter(primary_genre(e["metadata"]) for e in chosen)),
                "unique_primary_performers": len(set(primary_performer(e["metadata"], label)
                                                     for e in chosen)),
            }
            selected.extend({
                "catalog_candidate_class": label,
                "proposed_era": "historical",
                "decade": decade,
                "item_id": e["item_id"], "title": e["title"], "matrix": e["matrix"],
                "take_id": e["metadata"]["Recording_take_id"],
                "date_text": e["metadata"]["Date"],
                "performer_roles": roles(e["metadata"]),
                "genre": primary_genre(e["metadata"]),
                "catalog_url": e["metadata"]["Url"],
                "iiif_manifest": e["metadata"]["IIIF_manifest"],
                "preview_url": e["metadata"]["Preview_url"],
                "rights_statement": e["metadata"]["Rights"],
                "archive_md5": e["archive"]["md5"],
                "archive_size": e["archive"]["size"],
                "documentary_corroboration_status": "catalog_only",
                "audio_identity_verified": False,
                "independent_reference_label_frozen": False,
            } for e in chosen)
    item_ids = [x["item_id"] for x in selected]
    matrix = [str(x["matrix"]).casefold() for x in selected]
    titles = [re.sub(r"[^a-z0-9]", "", x["title"].casefold()) for x in selected]
    if len(selected) != 300 or len(set(item_ids)) != 300 or len(set(matrix)) != 300 or len(set(titles)) != 300:
        raise ValueError("Historical shortlist contains a duplicate identity/group")
    shortlist = WORK / "private-historical-shortlist.json"
    save(shortlist, selected)
    report.update({
        "input_pool_sha256": SOURCE_SHA,
        "method": {"deterministic_seed": SEED, "decades": list(STRATA),
                   "target_per_decade_per_class": PER_STRATUM,
                   "performer_cap": PERFORMER_CAP, "genre_cap": GENRE_CAP,
                   "selection_uses_classifier_outputs": False},
        "catalog_eligibility": eligibility,
        "catalog_shortlist": distribution,
        "private_shortlist_rows": len(selected),
        "private_shortlist_sha256": digest(shortlist),
        "audio_acquired": False, "network_requests": 0,
        "inference_performed": False, "reference_ledger_frozen": False,
        "limitations": [
            "A National Jukebox Audio_type plus contributor role is one catalog's documentary evidence; another recording-specific source or adjudication is still required.",
            "An archive checksum and catalog take ID have not been matched to a newly acquired local audio file.",
            "The rights text credits catalog inclusion; it is not redistribution permission for audio.",
            "Composition or recording groups across alternate catalog titles and model training overlap remain unresolved.",
            "The 300 selected entries are a candidate shortlist, not the frozen historical half of a holdout.",
        ],
        "next": "Corroborate the selected catalog records independently, verify acquisition rights and exact audio identities, resolve group overlap and freeze references before any classification.",
    })


def finalize(report, start):
    report["wall_seconds"] = time.monotonic() - start
    report["recorded_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    pkg = WORK / "package"
    script = pkg / "historical_preflight.py"
    script.write_bytes(Path(__file__).read_bytes())
    report_path = pkg / "report.json"
    save(report_path, report)
    manifest = {
        "schema_version": 1, "project": "broadcast-station", "experiment_id": EXP,
        "revision": REV, "scientific_status": report["scientific_status"],
        "evidence_class": "exploratory",
        "source": {"repository_id": 1471026644, "commit": APP_COMMIT,
                   "commit_context": "Verified private prototype branch at initialization"},
        "privacy": "private-research", "sync_status": "pending",
        "original_date": report["recorded_at"][:10],
        "application_update": {"status": "not-required",
                               "reason": "Catalog preflight only; application code and behavior unchanged"},
        "files": [{"path": p.name, "sha256": digest(p), "source_path": EXP + "/" + p.name,
                   "source_mtime_ns": p.stat().st_mtime_ns}
                  for p in (report_path, script)],
    }
    save(pkg / "manifest.json", manifest)
    try:
        run = subprocess.run([str(HOME / ".local/bin/research-sync"),
                              "submit", str(pkg)], capture_output=True, text=True, timeout=20)
        sync = {"attempted": True, "returncode": run.returncode,
                "stdout": run.stdout[-1500:], "stderr": run.stderr[-1500:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        sync = {"attempted": True, "error_type": type(exc).__name__}
    save(WORK / "sync-attempt.json", sync)
    return manifest, sync


if __name__ == "__main__":
    os.umask(0o077)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    (WORK / "package").mkdir(exist_ok=True, mode=0o700)
    started = time.monotonic()
    report = {"experiment": EXP, "revision": REV, "scientific_status": "incomplete",
              "application_source_commit": APP_COMMIT,
              "operator": "Owner-authorized ChatGPT worker, human review pending",
              "ai_assistance": "AI-assisted design, implementation, analysis and reporting",
              "publication_disposition": "withheld_pending_authorization"}
    code = 0
    try:
        main(report)
        report["scientific_status"] = "executed"
    except BaseException as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        report["scientific_status"] = "incomplete" if code == 130 else "failed"
        report["failure"] = {"error_type": type(exc).__name__, "message": str(exc)[:250]}
    finally:
        try:
            manifest, sync = finalize(report, started)
            print(json.dumps({"status": report["scientific_status"],
                              "report_sha256": manifest["files"][0]["sha256"],
                              "package": str(WORK / "package"), "sync_attempt": sync}, indent=2))
        except BaseException as exc:
            print("Reporting failed: " + type(exc).__name__ + ": " + str(exc), file=sys.stderr)
            code = code or 2
    sys.exit(code)
