#!/usr/bin/env python3
"""Bounded modern documentary discovery, reusing 33A3 cache conventions.

This workflow never assigns frozen reference labels. LRCLIB and MusicBrainz
metadata are independently collected clues; acoustic identity remains open.
Raw responses and per-record decisions stay in private local files.
"""

import argparse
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
import urllib.error
import urllib.parse
import urllib.request


HOME = Path.home()
WORK = Path(__file__).resolve().parent
QUEUE = Path(__file__).resolve().parent.parent / "audio-validation-35d/private-discovery-queue.json"
QUEUE_SHA = "d9fd2ec66f93680cc5bc56c2e38a27f68f101beea76f37e5fd3840f10dd16cd4"
OLD_MB_CACHE = HOME / "instrumental-validation-exp33/stage-33a3/local-musicbrainz-cache"
CACHE_ROOT = Path(__file__).resolve().parent / "private-response-cache"
APP_COMMIT = "55a8b75aff3df9676a16f5e4c2f5582e5dc47002"
RUN_ID = "35F-DOCUMENTARY-LOOKUP-TOOL"
REV = 1
USER_AGENT = "AppliedComputationalAudioResearch/0.2 (https://github.com/kaotickj)"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalized(value):
    value = unicodedata.normalize("NFKD", str(value or "")).casefold()
    return re.sub(r"[^a-z0-9]+", "", value)


def save(path, data):
    with Path(path).open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def exact_lrclib(local, remote):
    """Accept only a signature match; return a clue, never a reference label."""
    if not isinstance(remote, dict):
        return "invalid_response"
    if normalized(remote.get("trackName")) != normalized(local["title"]):
        return "title_conflict"
    if normalized(remote.get("artistName")) != normalized(local["artist"]):
        return "artist_conflict"
    if local.get("album") and normalized(remote.get("albumName")) != normalized(local["album"]):
        return "album_conflict"
    duration = remote.get("duration")
    if (not isinstance(duration, (int, float)) or isinstance(duration, bool)
            or abs(duration - local["duration_seconds"]) > 2):
        return "duration_conflict"
    flag = remote.get("instrumental")
    if type(flag) is not bool:
        return "flag_missing"
    if flag and (remote.get("plainLyrics") or remote.get("syncedLyrics")):
        return "flag_lyrics_conflict"
    if not flag and not (remote.get("plainLyrics") or remote.get("syncedLyrics")):
        return "vocal_lyrics_missing"
    return "explicit_instrumental_clue" if flag else "published_lyrics_clue"


def exact_musicbrainz(local, response):
    """A matching catalog row narrows identity, but cannot prove an audio match."""
    rows = response.get("recordings", []) if isinstance(response, dict) else []
    matches = []
    for row in rows:
        credit = row.get("artist-credit", [])
        artist = "".join(x if isinstance(x, str) else x.get("name", "")
                         for x in credit)
        if normalized(row.get("title")) != normalized(local["title"]):
            continue
        if normalized(artist) != normalized(local["artist"]):
            continue
        length = row.get("length")
        if not isinstance(length, (int, float)) or abs(length / 1000 - local["duration_seconds"]) > 3:
            continue
        if isinstance(row.get("id"), str) and re.fullmatch(
                r"[0-9a-fA-F-]{36}", row["id"]):
            matches.append(row["id"])
    return matches


def self_test():
    local = {"artist": "Example Artist", "title": "Sample Song",
             "album": "Sample Album", "duration_seconds": 201.3}
    base = {"artistName": "Example Artist", "trackName": "Sample Song",
            "albumName": "Sample Album", "duration": 201,
            "instrumental": True, "plainLyrics": None, "syncedLyrics": None}
    assert exact_lrclib(local, base) == "explicit_instrumental_clue"
    assert exact_lrclib(local, {**base, "plainLyrics": "words"}) == "flag_lyrics_conflict"
    assert exact_lrclib(local, {**base, "artistName": "Other"}) == "artist_conflict"
    assert exact_lrclib(local, {**base, "duration": 230}) == "duration_conflict"
    assert exact_lrclib(local, {**base, "instrumental": False}) == "vocal_lyrics_missing"
    assert exact_lrclib(local, {**base, "instrumental": False,
                                "plainLyrics": "words"}) == "published_lyrics_clue"
    match = {"recordings": [{"id": "00000000-0000-0000-0000-000000000001",
                             "title": "Sample Song", "length": 201000,
                             "artist-credit": [{"name": "Example Artist"}]}]}
    assert len(exact_musicbrainz(local, match)) == 1
    assert exact_musicbrainz(local, {"recordings": [{**match["recordings"][0],
                                                     "length": 260000}]}) == []
    return 8


class Transport:
    def __init__(self, root, network):
        self.root = root
        self.network = network
        self.last = collections.defaultdict(float)
        self.calls = collections.Counter()
        self.hits = collections.Counter()

    def get(self, url, origin):
        key = hashlib.sha256(url.encode()).hexdigest()
        previous = [OLD_MB_CACHE / (key + ".json")] if origin == "musicbrainz" else []
        for path in [*previous, self.root / origin / (key + ".json")]:
            if path.is_file():
                cache = json.loads(path.read_text(encoding="utf-8"))
                if cache.get("url") != url:
                    raise ValueError("Cached URL mismatch")
                self.hits[origin] += 1
                return cache.get("status", 200), cache.get("response")
        if not self.network:
            return "offline", None
        gap = 1.2 if origin == "musicbrainz" else 0.5
        remaining = gap - (time.monotonic() - self.last[origin])
        if remaining > 0:
            time.sleep(remaining)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Accept": "application/json"})
        self.calls[origin] += 1
        self.last[origin] = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=25) as stream:
                raw = stream.read(2_000_001)
                status = stream.status
            if len(raw) > 2_000_000:
                raise ValueError("Oversized reference response")
            parsed = json.loads(raw)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                status, parsed = 404, None
            elif exc.code in (429, 503):
                raise RuntimeError("Public source throttled or unavailable (HTTP %d), stop batch" % exc.code)
            else:
                raise RuntimeError("Public source returned HTTP %d, stop batch" % exc.code)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError("Public source network unavailable: " + type(exc).__name__)
        dest = self.root / origin
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        save(dest / (key + ".json"),
             {"url": url, "status": status, "response": parsed,
              "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat()})
        return status, parsed


def query_lrclib(row):
    params = {"artist_name": row["artist"], "track_name": row["title"],
              "duration": round(row["duration_seconds"])}
    if row.get("album"):
        params["album_name"] = row["album"]
    return "https://lrclib.net/api/get?" + urllib.parse.urlencode(params)


def query_musicbrainz(row):
    isrc = row.get("isrc")
    if isrc and re.fullmatch(r"[A-Za-z0-9]{12}", isrc):
        query = "isrc:" + isrc
    else:
        # Reuse 33A3's bounded MusicBrainz recording-search approach.
        title = re.sub(r'([+\-!(){}\[\]^"~*?:\\/])', r'\\\1', row["title"])
        artist = re.sub(r'([+\-!(){}\[\]^"~*?:\\/])', r'\\\1', row["artist"])
        query = 'recording:"' + title + '" AND artist:"' + artist + '"'
    return "https://musicbrainz.org/ws/2/recording/?" + urllib.parse.urlencode(
        {"query": query, "fmt": "json", "limit": 10})


def selected_rows(limit, offset):
    if sha(QUEUE) != QUEUE_SHA:
        raise ValueError("35D private queue checksum mismatch")
    rows = json.loads(QUEUE.read_text(encoding="utf-8"))
    eligible = [r for r in rows if r["priority"] <= 2
                and not r["prior_artist_title_overlap"]
                and not r["potential_prior_title_overlap"]
                and r.get("artist") and r.get("title")
                and isinstance(r.get("duration_seconds"), (int, float))
                and 1 <= r["duration_seconds"] <= 3600]
    return eligible[offset:offset + limit], len(eligible)


def execute(args, report):
    if shutil.disk_usage(WORK).free < 305 * 2**30:
        raise ValueError("Storage reserve unmet")
    report["self_tests_passed"] = self_test()
    rows, total = selected_rows(args.limit, args.offset)
    report["metadata_eligible_priority_0_to_2"] = total
    report["bounded_batch_size"] = len(rows)
    report["batch_offset"] = args.offset
    report["network_enabled"] = args.network
    transport = Transport(CACHE_ROOT, args.network)
    outcomes = []
    counters = collections.Counter()
    for row in rows:
        # Never send individual names, query URLs, lyrics, or matches in a report.
        outcome = {"relative_path": row["relative_path"],
                   "lrclib": "not_queried", "musicbrainz": "not_queried",
                   "reference_label": "unresolved", "identity_verified": False}
        try:
            status, data = transport.get(query_lrclib(row), "lrclib")
            outcome["lrclib"] = (exact_lrclib(row, data) if status == 200
                                 else "not_found" if status == 404 else "offline")
            if outcome["lrclib"] in ("explicit_instrumental_clue", "published_lyrics_clue"):
                mb_status, mb_data = transport.get(query_musicbrainz(row), "musicbrainz")
                matches = exact_musicbrainz(row, mb_data) if mb_status == 200 else []
                outcome["musicbrainz"] = ("single_metadata_candidate" if len(matches) == 1
                                          else "ambiguous" if len(matches) > 1
                                          else "none_or_offline")
                outcome["recording_candidates"] = matches
        except RuntimeError as exc:
            report["stopped"] = {"reason": str(exc), "after_rows": len(outcomes)}
            outcomes.append(outcome)
            counters.update({"interrupted_by_source": 1})
            break
        counters.update({outcome["lrclib"]: 1})
        outcomes.append(outcome)
    save(WORK / "private-outcomes.json", outcomes)
    report.update({"outcome_counts": dict(counters), "completed_rows": len(outcomes),
                   "network_requests": dict(transport.calls), "cache_hits": dict(transport.hits),
                   "private_outcomes_sha256": sha(WORK / "private-outcomes.json"),
                   "reference_labels_new": 0, "reference_ledger_frozen": False,
                   "inference_performed": False, "source_audio_modified": False,
                   "limitations": [
                       "LRCLIB flags and published text are provisional documentary clues, not verified acoustic truth.",
                       "MusicBrainz artist/title/duration matching does not prove exact local audio identity.",
                       "Missing lyrics and 404 responses do not imply instrumental content.",
                       "Public references need corroboration, group exclusion and independent adjudication before freeze.",
                   ]})


def finalize(report, start):
    report["recorded_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    report["wall_seconds"] = time.monotonic() - start
    pkg = WORK / "package"
    code = pkg / "reference_lookup.py"
    code.write_bytes(Path(__file__).read_bytes())
    result = pkg / "report.json"
    save(result, report)
    manifest = {"schema_version": 1, "project": "broadcast-station",
                "experiment_id": RUN_ID, "revision": REV,
                "scientific_status": report["scientific_status"],
                "evidence_class": "engineering",
                "source": {"repository_id": 1471026644, "commit": APP_COMMIT,
                           "commit_context": "Verified private prototype branch"},
                "privacy": "private-research", "sync_status": "pending",
                "original_date": report["recorded_at"][:10],
                "application_update": {"status": "not-required",
                                       "reason": "Local research lookup adapter only; app behavior unchanged"},
                "files": [{"path": p.name, "sha256": sha(p),
                           "source_path": RUN_ID + "/" + p.name,
                           "source_mtime_ns": p.stat().st_mtime_ns}
                          for p in (result, code)]}
    save(pkg / "manifest.json", manifest)
    sync = {"job_key": "broadcast-station--" + RUN_ID + "--" + str(REV)}
    try:
        for command, timeout in ((["submit", str(pkg)], 20),
                                 (["run", "--remote"], 600),
                                 (["report"], 30)):
            call = subprocess.run([str(HOME / ".local/bin/research-sync"), *command],
                                  capture_output=True, text=True, timeout=timeout)
            sync[command[0]] = {"returncode": call.returncode,
                                "stderr": call.stderr[-1000:]}
            if command[0] == "report" and call.returncode == 0:
                rows = json.loads(call.stdout)
                job = next((r for r in rows if r.get("key") == sync["job_key"]), None)
                sync["job"] = job
            if call.returncode != 0:
                break
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        sync["error_type"] = type(exc).__name__
    save(WORK / "sync-attempt.json", sync)
    return manifest, sync


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=WORK)
    parser.add_argument("--experiment-id", default=RUN_ID)
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument("--network", action="store_true", help="opt in to bounded public metadata requests")
    args = parser.parse_args()
    if not 1 <= args.limit <= 40:
        parser.error("limit must be 1..40")
    if args.offset < 0 or args.revision < 1 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.experiment_id):
        parser.error("invalid offset, revision, or experiment ID")
    WORK = args.output_dir.resolve()
    RUN_ID = args.experiment_id
    REV = args.revision
    os.umask(0o077)
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    (WORK / "package").mkdir(mode=0o700, exist_ok=True)
    started = time.monotonic()
    report = {"experiment": RUN_ID, "revision": REV, "scientific_status": "incomplete",
              "application_source_commit": APP_COMMIT,
              "operator": "Owner-authorized ChatGPT worker, human review pending",
              "ai_assistance": "AI-assisted adapter design, code, tests and reporting",
              "publication_disposition": "withheld_pending_authorization"}
    if REV == 2:
        report["revision_correction"] = (
            "The runner now executes submit, run --remote and report in the same "
            "finalization path and records the exact job status or sync failure. "
            "Offline qualification only; no new public reference or inference."
        )
    code = 0
    try:
        execute(args, report)
        report["scientific_status"] = "executed" if not report.get("stopped") else "incomplete"
    except BaseException as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        report["scientific_status"] = "incomplete" if code == 130 else "failed"
        report["failure"] = {"error_type": type(exc).__name__, "message": str(exc)[:220]}
    finally:
        try:
            manifest, sync = finalize(report, started)
            print(json.dumps({"scientific_status": report["scientific_status"],
                              "report_sha256": manifest["files"][0]["sha256"],
                              "sync_attempt": sync}, indent=2))
        except BaseException as exc:
            print("Reporting failure: " + type(exc).__name__ + ": " + str(exc), file=sys.stderr)
            code = code or 2
    sys.exit(code)
