import datetime
import fcntl
import hashlib
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import urllib.error
from collections import Counter
from pathlib import Path

import mutagen

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "stage-33a2"
PILOT = HOME / "instrumental-validation-exp32h/stage-32h3"
MUSIC = Path("/media/kaotickj/New Volume/Music")
CACHE = ROOT / "local-musicbrainz-cache"
CACHE.mkdir(exist_ok=True)

lock = (ROOT / ".lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

index_path = PREV / "local-response-index.json"
selection_path = PILOT / "selection.json"

assert sha(index_path) == (
    "fd9ae1fbe9fc82b276be17474fbaae44b"
    "c0651a085332b48d48610672b1ef729"
)

assert sha(selection_path) == (
    "4a9a609258db5cda37ac7ae45035365c1"
    "06214040b9600b15363861fc30aa039"
)

index = read(index_path)
selection = {
    r["pilot_id"]: r for r in read(selection_path)
}

assert len(index) == 20
assert len({r["id"] for r in index}) == 20

private = {
    "Goodneigbor Blues",
    "Mister The Plague"
}

assert all(
    selection[r["id"]]["collection"] not in private
    for r in index
)

print("=== FROZEN INPUT INTEGRITY: PASS ===")

configuration = {
    "experiment": "33A3",
    "response_index_sha256": sha(index_path),
    "selection_sha256": sha(selection_path),
    "runner_sha256": sha(__file__),
    "request_interval_seconds": 1.2,
    "maximum_acoustic_candidates_per_recording": 12,
    "metadata_search_limit": 10,
    "strong_acoustic_score": 0.90,
    "duration_tolerance_seconds": 3,
    "automatic_identity_acceptance": False,
    "private_recordings_excluded": True,
    "classifier_predictions_consulted": False,
    "transcriptions_consulted": False
}

config_path = ROOT / "configuration.json"

if config_path.exists():
    assert read(config_path) == configuration
else:
    save(config_path, configuration)

last_request = 0.0
requests = 0
cache_hits = 0
errors = []

def request(entity, params):
    global last_request, requests, cache_hits

    url = (
        "https://musicbrainz.org/ws/2/" + entity
        + "?" + urllib.parse.urlencode(params)
    )

    key = hashlib.sha256(url.encode()).hexdigest()
    target = CACHE / (key + ".json")

    if target.exists():
        record = read(target)
        assert record["url"] == url
        cache_hits += 1
        return record["response"]

    for attempt in range(3):
        elapsed = time.monotonic() - last_request

        if elapsed < 1.2:
            time.sleep(1.2 - elapsed)

        req = urllib.request.Request(url, headers={
            "User-Agent":
                "AppliedComputationalAudioResearch/0.1 "
                "(https://github.com/kaotickj)",
            "Accept": "application/json"
        })

        try:
            requests += 1

            with urllib.request.urlopen(
                req, timeout=45
            ) as response:
                payload = response.read(10_000_001)

            assert len(payload) <= 10_000_000

            parsed = json.loads(payload)

            save(target, {
                "url": url,
                "recorded_at": now(),
                "response_sha256":
                    hashlib.sha256(payload).hexdigest(),
                "response": parsed
            })

            return parsed

        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504):
                errors.append({
                    "request_id": key,
                    "http_status": exc.code
                })
                return None

            retry = exc.headers.get("Retry-After", "")

            delay = max(
                5 * (attempt + 1),
                int(retry) if retry.isdigit() else 0
            )

            if delay > 120:
                break

            time.sleep(delay)

        except (OSError, ValueError, AssertionError):
            time.sleep(5 * (attempt + 1))

        finally:
            last_request = time.monotonic()

    errors.append({
        "request_id": key,
        "status": "retry_exhausted"
    })

    return None

def normalize(value):
    value = unicodedata.normalize(
        "NFKC", str(value or "")
    ).casefold()

    return re.sub(r"[\W_]+", " ", value).strip()

def valid_mbid(value):
    return isinstance(value, str) and bool(re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
        r"[0-9a-f]{4}-[0-9a-f]{12}", value
    ))

def metadata(row):
    path = MUSIC / row["relative_path"]

    assert path.resolve().is_relative_to(MUSIC.resolve())
    assert sha(path) == row["file_sha256"]

    audio = mutagen.File(path, easy=True)

    def first(key):
        values = audio.get(key, []) if audio else []
        return str(values[0]) if values else ""

    return {
        "artist": first("artist"),
        "title": first("title"),
        "album": first("album"),
        "isrc": first("isrc")
    }

def artist_name(record):
    return "".join(
        part.get("name")
        or part.get("artist", {}).get("name", "")
        for part in record.get("artist-credit", [])
        if isinstance(part, dict)
    )

def lucene(value):
    return '"' + str(value).replace(
        "\\", "\\\\"
    ).replace('"', '\\"') + '"'

results = []

print("\n=== RESOLVE RECORDING CANDIDATES ===",
      flush=True)

for number, entry in enumerate(index, 1):
    rid = entry["id"]
    path = PREV / "local-responses" / f"{rid}.json"

    assert sha(path) == entry["receipt_sha256"]

    acoustic = read(path)
    source = metadata(selection[rid])

    candidates = {}

    for match in acoustic.get(
        "response", {}
    ).get("results", []):
        score = float(match.get("score", 0))

        for rec in match.get("recordings", []):
            mbid = rec.get("id")

            if valid_mbid(mbid):
                candidates[mbid] = max(
                    candidates.get(mbid, 0), score
                )

    ordered = sorted(
        candidates,
        key=lambda m: (-candidates[m], m)
    )

    truncated = len(ordered) > 12
    ordered = ordered[:12]

    # Metadata is an independent discovery route,
    # not proof of an exact acoustic match.
    search_ids = []

    if source["artist"] and source["title"]:
        query = (
            "recording:" + lucene(source["title"])
            + " AND artist:" + lucene(source["artist"])
        )

        search = request("recording", {
            "query": query,
            "limit": 10,
            "fmt": "json"
        })

        if search:
            search_ids = [
                r["id"]
                for r in search.get("recordings", [])
                if valid_mbid(r.get("id"))
            ]

    evidence = []

    for mbid in dict.fromkeys(ordered + search_ids):
        record = request("recording/" + mbid, {
            "inc": "artist-credits+releases+work-rels+isrcs",
            "fmt": "json"
        })

        if record is None:
            continue

        length = record.get("length")
        duration = acoustic["duration_seconds"]

        delta = (
            abs(length / 1000 - duration)
            if isinstance(length, (int, float))
            else None
        )

        title = record.get("title", "")
        artist = artist_name(record)

        title_matches = bool(source["title"]) and (
            normalize(title) == normalize(source["title"])
        )

        artist_matches = bool(source["artist"]) and (
            normalize(artist) == normalize(source["artist"])
        )

        works = [
            {
                "id": r["work"]["id"],
                "title": r["work"].get("title"),
                "relationship": r.get("type"),
                "attributes": r.get("attributes", [])
            }
            for r in record.get("relations", [])
            if isinstance(r.get("work"), dict)
            and valid_mbid(r["work"].get("id"))
        ]

        score = candidates.get(mbid)

        corroborated_candidate = (
            score is not None
            and score >= 0.90
            and title_matches
            and artist_matches
            and delta is not None
            and delta <= 3
        )

        evidence.append({
            "recording_id": mbid,
            "recording_url":
                "https://musicbrainz.org/recording/" + mbid,
            "title": title,
            "artist": artist,
            "disambiguation": record.get("disambiguation"),
            "acoustic_score": score,
            "metadata_search_match": mbid in search_ids,
            "title_matches": title_matches,
            "artist_matches": artist_matches,
            "duration_difference_seconds": delta,
            "corroborated_candidate": corroborated_candidate,
            "works": works
        })

    supported = [
        r for r in evidence
        if r["corroborated_candidate"]
    ]

    if truncated:
        status = "candidate_list_truncated"
    elif len(supported) == 1:
        status = "single_corroborated_candidate"
    elif len(supported) > 1:
        status = "multiple_corroborated_candidates"
    elif evidence:
        status = "unresolved_candidates"
    else:
        status = "no_resolved_candidates"

    result = {
        "id": rid,
        "source_metadata": source,
        "acoustid_classification":
            acoustic["classification"],
        "status": status,
        "acoustic_candidate_count": len(candidates),
        "acoustic_candidate_list_truncated": truncated,
        "candidates": evidence,
        "accepted_recording_id": None,
        "reference_label": None
    }

    results.append(result)

    print(
        f"[{number}/20] {rid}: {status} "
        f"({len(evidence)} candidates)",
        flush=True
    )

    save(ROOT / "local-identity-results.json", results)

assert len(results) == 20

counts = Counter(r["status"] for r in results)

revision = 1

while (ROOT / f"package-{revision:03d}").exists():
    revision += 1

package = ROOT / f"package-{revision:03d}"
package.mkdir()

report = {
    "experiment": "33A3",
    "revision": revision,
    "recorded_at": now(),
    "configuration": configuration,
    "recordings_examined": len(results),
    "identity_candidate_status": dict(counts),
    "recordings_with_candidates": sum(
        bool(r["candidates"]) for r in results
    ),
    "recordings_with_work_relationships": sum(
        any(c["works"] for c in r["candidates"])
        for r in results
    ),
    "musicbrainz_network_requests": requests,
    "cache_hits": cache_hits,
    "unresolved_request_errors": len(errors),
    "local_results_sha256": sha(
        ROOT / "local-identity-results.json"
    ),
    "identities_automatically_accepted": 0,
    "reference_labels_established": False,
    "private_recordings_queried": False,
    "raw_audio_uploaded": False,
    "lyrics_exported": False,
    "gpu_used": False,
    "production_certified": False
}

save(package / "report.json", report)
save(package / "request-errors.json", errors)

script = package / "resolve.py"
script.write_bytes(Path(__file__).read_bytes())

save(package / "manifest.json", {
    "schema_version": 1,
    "project": "broadcast-station",
    "experiment_id": "33A3-IDENTITY-RESOLUTION",
    "revision": revision,
    "scientific_status":
        "incomplete" if errors else "executed",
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
        "reason": "Research only; application handoff pending."
    },
    "files": [{
        "path": p.name,
        "sha256": sha(p),
        "source_path": str(p),
        "source_mtime_ns": p.stat().st_mtime_ns
    } for p in (
        package / "report.json",
        package / "request-errors.json",
        script
    )]
})

print("\n=== EXPERIMENT 33A3 RESULTS ===")
print(json.dumps(report, indent=2))

(ROOT / "latest-package.txt").write_text(str(package))
