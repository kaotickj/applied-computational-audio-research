import hashlib
import importlib.util
import json
import os
import re
import time
import traceback
import urllib.request
import wave

from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlencode, urlparse

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

PREVIOUS = Path(os.environ["PREVIOUS"])
METADATA = Path(os.environ["METADATA"])

SINGERS = ("JLEE", "JTAN", "KENN", "MCUR")

MAX_WAV_BYTES = 128*1024*1024
MAX_TXT_BYTES = 1024*1024
MAX_HTML_BYTES = 8*1024*1024

RESULT = {
    "experiment": "GNB-SING-17C-R3",
    "revision": 1,
    "corrects": "GNB-SING-17C-R2 filename identity failure",
    "complete": False,
    "official_rights_verified": False,
    "research_only_corpus": True,
    "commercial_license_required": False,
    "noncommercial_operational_compatibility_required": True,
    "raw_corpus_publication": False,
    "new_inference": False,
    "production_changes": False,
    "models_deleted": 0,
    "packages_installed": False,
    "wav_downloads": 0,
    "annotation_downloads": 0,
    "pilot_frozen": False,
    "benchmark_class":
        "Previously exposed natural development corpus",
    "ai_assistance": "ChatGPT"
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(
            handle, "sha256"
        ).hexdigest()

def save(name, value):
    path = OUT/name
    tmp = path.with_suffix(path.suffix+".tmp")

    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )+"\n"
    )

    tmp.replace(path)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module

def valid_id(identifier):
    return bool(re.fullmatch(
        r"[A-Za-z0-9_-]{15,100}",
        identifier or ""
    ))

def approved_host(url):
    host = urlparse(url).hostname or ""

    return (
        host in {
            "drive.google.com",
            "drive.usercontent.google.com"
        }
        or host.endswith(".googleusercontent.com")
    )

def verify_parent_runner(experiment, path):
    package = (
        ROOT/"experiment-journals"
        /f"broadcast-station--{experiment}--1"
        /"package"
    )

    manifest = read(package/"manifest.json")

    records = [
        entry for entry in manifest["files"]
        if entry["path"] == "reproduce.py"
    ]

    require(
        len(records) == 1,
        "Parent runner missing from manifest"
    )

    require(
        sha(path) == records[0]["sha256"],
        "Parent runner checksum mismatch"
    )

def folder_listing(identifier, tag, parser_module):
    require(
        valid_id(identifier),
        "Invalid folder identity"
    )

    urls = [
        (
            "https://drive.google.com/embeddedfolderview?id="
            +identifier
        ),
        (
            "https://drive.google.com/drive/folders/"
            +identifier
        )
    ]

    rows = []
    attempts = []

    for index, url in enumerate(urls):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0"
                }
            )

            with urllib.request.urlopen(
                request, timeout=45
            ) as response:

                require(
                    approved_host(response.geturl()),
                    "Unexpected metadata host"
                )

                require(
                    response.headers.get_content_type()
                    == "text/html",
                    "Unexpected folder content type"
                )

                raw = response.read(MAX_HTML_BYTES+1)

                require(
                    len(raw) <= MAX_HTML_BYTES,
                    "Folder metadata exceeded limit"
                )

            destination = (
                OUT/f"private-folder-{tag}-{index}.html"
            )

            destination.write_bytes(raw)

            extracted = parser_module.extract_metadata(raw)

            for item in extracted:
                if item["id"] != identifier:
                    rows.append(item)

            attempts.append({
                "retrieved": True,
                "sha256": sha(destination),
                "extracted_rows": len(extracted)
            })

        except Exception as exc:
            attempts.append({
                "retrieved": False,
                "error_type": type(exc).__name__,
                "reason": str(exc)[:160]
            })

    grouped = defaultdict(list)

    for row in rows:
        grouped[row["id"]].append(row)

    entries = []
    ambiguous = []

    for identifier, candidates in grouped.items():
        names = sorted({
            row["name"].strip()
            for row in candidates
        })

        if len(names) != 1:
            ambiguous.append({
                "id": identifier,
                "names": names
            })
            continue

        entries.append({
            "id": identifier,
            "name": names[0],
            "types": sorted({
                row["href_type"]
                for row in candidates
            })
        })

    save(f"private-folder-{tag}.json", {
        "entries": entries,
        "ambiguous": ambiguous,
        "attempts": attempts
    })

    return entries

def download_file(identifier, destination, limit, kind):
    require(
        valid_id(identifier),
        "Invalid official file identity"
    )

    require(
        not destination.exists(),
        "Refusing to overwrite original resource"
    )

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    partial = destination.with_suffix(
        destination.suffix+".partial"
    )

    require(
        not partial.exists(),
        "Existing partial download preserved"
    )

    url = (
        "https://drive.usercontent.google.com/download?"
        +urlencode({
            "id": identifier,
            "export": "download"
        })
    )

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    with urllib.request.urlopen(
        request, timeout=120
    ) as response:

        require(
            approved_host(response.geturl()),
            "Unexpected download host"
        )

        mime = response.headers.get_content_type()

        allowed = {
            "wav": {
                "audio/wav",
                "audio/x-wav",
                "audio/wave",
                "audio/vnd.wave",
                "application/octet-stream"
            },
            "txt": {
                "text/plain",
                "application/octet-stream"
            }
        }[kind]

        require(
            mime in allowed,
            "Unexpected response type; download refused"
        )

        size = response.headers.get("Content-Length")

        if size:
            require(
                int(size) <= limit,
                "Download exceeds size limit"
            )

        count = 0

        with partial.open("xb") as output:
            while True:
                chunk = response.read(1024*1024)

                if not chunk:
                    break

                count += len(chunk)

                require(
                    count <= limit,
                    "Download exceeds size limit"
                )

                output.write(chunk)

        require(count > 0, "Empty download")

        if size:
            require(
                count == int(size),
                "Incomplete download"
            )

    if kind == "wav":
        with partial.open("rb") as handle:
            header = handle.read(12)

        require(
            header[:4] == b"RIFF"
            and header[8:12] == b"WAVE",
            "Downloaded object is not a WAV"
        )

        with wave.open(str(partial), "rb") as audio:
            require(
                audio.getnframes() > 0,
                "Empty WAV recording"
            )

    else:
        raw = partial.read_bytes()
        text = raw.decode("utf-8-sig")

        require(
            b"\x00" not in raw,
            "Binary annotation refused"
        )

        require(
            not text.lstrip().lower().startswith(
                ("<!doctype", "<html")
            ),
            "HTML response is not an annotation"
        )

    partial.rename(destination)

    return {
        "bytes": count,
        "sha256": sha(destination),
        "official_file_id": identifier
    }


_original_folder_listing = folder_listing

def folder_listing(identifier, tag, parser_module):
    if tag not in ("JLEE", "JLEE-sing"):
        return _original_folder_listing(
            identifier, tag, parser_module
        )

    failed = Path(os.environ["FAILED"])

    cached = read(
        failed/f"private-folder-{tag}.json"
    )

    require(
        not cached["ambiguous"],
        "Cached identities are ambiguous"
    )

    grouped = defaultdict(list)

    for index, attempt in enumerate(cached["attempts"]):
        path = failed/f"private-folder-{tag}-{index}.html"

        require(
            attempt["retrieved"]
            and sha(path) == attempt["sha256"],
            "Cached metadata checksum mismatch"
        )

        raw = path.read_bytes()

        for row in parser_module.extract_metadata(raw):
            if row["id"] != identifier:
                grouped[row["id"]].append(row)

        (
            OUT/f"private-folder-{tag}-{index}.html"
        ).write_bytes(raw)

    rebuilt = []

    for file_id, rows in grouped.items():
        names = {row["name"].strip() for row in rows}

        require(
            len(names) == 1,
            "Reparsed cached identity ambiguous"
        )

        rebuilt.append({
            "id": file_id,
            "name": next(iter(names)),
            "types": sorted({
                row["href_type"] for row in rows
            })
        })

    def signature(entries):
        return sorted(
            (row["id"], row["name"], tuple(row["types"]))
            for row in entries
        )

    require(
        signature(rebuilt) == signature(cached["entries"]),
        "Cached metadata reproduction mismatch"
    )

    save(f"private-folder-{tag}.json", cached)

    print(tag, "verified cache reused", flush=True)

    return rebuilt


def main():
    started = time.monotonic()

    save("results.json", RESULT)

    verify_parent_runner(
        "GNB-SING-17B",
        METADATA/"reproduce.py"
    )

    verify_parent_runner(
        "GNB-SING-17C",
        PREVIOUS/"reproduce.py"
    )

    parser_module = load_module(
        "qualified_metadata_parser",
        METADATA/"reproduce.py"
    )

    previous = load_module(
        "previous_acquisition",
        PREVIOUS/"reproduce.py"
    )

    # Reuse the exact original terms qualification.
    entries, terms = previous.qualify_source()

    require(
        tuple(entry["singer"] for entry in entries)
        == SINGERS,
        "Prospective singer selection changed"
    )

    require(
        previous.RESULT["official_rights_verified"],
        "Original research terms not verified"
    )

    RESULT["official_rights_verified"] = True
    RESULT["citation"] = previous.CITATION

    save("rights-review.json", {
        "official_readme_sha256": sha(terms),
        "citation": previous.CITATION,
        "scope": "Local noncommercial scientific evaluation",
        "research_only_data": True,
        "production_training": False,
        "raw_redistribution": False,
        "owner_authorized_research_test": True,
        "commercial_license_required": False,
        "noncommercial_operational_compatibility_required": True,
        "strict_research_only_models":
            "Temporary explicitly authorized comparative evaluation only",
        "general_model_retention_policy_preserved": True,
        "model_deletion_executed": False
    })

    save("results.json", RESULT)

    # Extend only the accepted metadata names.
    # Reuse the existing file-ID association parser.
    original_candidate_name = parser_module.candidate_name

    def extended_candidate_name(name):
        return (
            name.lower() in {"sing", "read"}
            or original_candidate_name(name)
        )

    parser_module.candidate_name = extended_candidate_name

    all_candidates = []

    for entry in entries:
        singer = entry["singer"]

        require(
            "folder" in entry["observed_types"],
            "Expected official singer directory"
        )

        child_entries = folder_listing(
            entry["id"],
            singer,
            parser_module
        )

        sing = [
            row for row in child_entries
            if row["name"].lower() == "sing"
            and "file" not in row["types"]
        ]

        require(
            len(sing) == 1,
            f"{singer}: sing directory missing or ambiguous"
        )

        files = folder_listing(
            sing[0]["id"],
            singer+"-sing",
            parser_module
        )

        by_name = defaultdict(list)

        for item in files:
            if "folder" not in item["types"]:
                by_name[item["name"]].append(item)

        pairs = []

        for name in sorted(by_name):
            if not name.lower().endswith(".wav"):
                continue

            stem = Path(name).stem

            if not re.fullmatch(r"[0-9]{2}", stem):
                continue

            matching = [
                candidate
                for candidate in by_name
                if candidate.lower() == (
                    stem+".txt"
                ).lower()
            ]

            require(
                len(matching) == 1,
                f"{singer}: missing or ambiguous annotation name"
            )

            wav_rows = by_name[name]
            txt_rows = by_name[matching[0]]

            require(
                len(wav_rows) == len(txt_rows) == 1,
                f"{singer}: duplicate official file identity"
            )

            pairs.append({
                "singer": singer,
                "recording": singer+"_"+stem,
                "wav_id": wav_rows[0]["id"],
                "annotation_id": txt_rows[0]["id"],
                "wav_name": name,
                "annotation_name": matching[0]
            })

        require(
            len(pairs) == 4,
            f"{singer}: expected four sung WAV/TXT pairs; found {len(pairs)}"
        )

        all_candidates.extend(pairs)

        save(
            "private-official-recording-inventory.json",
            all_candidates
        )

        print(
            singer,
            "four official WAV/TXT identities verified",
            flush=True
        )

    require(
        len(all_candidates) == 16,
        "Incomplete official recording inventory"
    )

    require(
        len({
            item["recording"]
            for item in all_candidates
        }) == 16,
        "Duplicate recording identity"
    )

    selected = []
    used_suffixes = set()

    for singer in SINGERS:
        eligible = sorted(
            (
                item for item in all_candidates
                if item["singer"] == singer
                and item["recording"] != "ADIZ_09"
            ),
            key=lambda item: item["recording"]
        )

        distinct = [
            item for item in eligible
            if item["recording"].split("_", 1)[1]
                not in used_suffixes
        ]

        require(
            bool(eligible),
            "No eligible singer recording"
        )

        choice = distinct[0] if distinct else eligible[0]

        selected.append(choice)

        used_suffixes.add(
            choice["recording"].split("_", 1)[1]
        )

    save("private-selection-freeze.json", {
        "recordings": selected,
        "selection_basis":
            "Deterministic official metadata identities",
        "reference_timestamps_accessed": False,
        "acoustic_inference_executed": False,
        "adiz_09_quarantined": True
    })

    selection_sha = sha(
        OUT/"private-selection-freeze.json"
    )

    RESULT["selected_recordings"] = [
        item["recording"] for item in selected
    ]

    RESULT["sung_recording_candidates"] = len(
        all_candidates
    )

    save("results.json", RESULT)

    print("\n=== PILOT SELECTION FROZEN ===")

    for item in selected:
        print(item["recording"])

    audio_dir = OUT/"private-pilot-audio"
    reference_dir = OUT/"private-pilot-references"

    qualified = []
    failures = []
    download_receipts = []

    for item in selected:
        recording = item["recording"]

        wav = audio_dir/(recording+".wav")
        txt = reference_dir/(recording+".txt")

        print(
            "Acquiring", recording,
            flush=True
        )

        wav_receipt = download_file(
            item["wav_id"],
            wav,
            MAX_WAV_BYTES,
            "wav"
        )

        RESULT["wav_downloads"] += 1

        download_receipts.append({
            "recording": recording,
            "kind": "wav",
            **wav_receipt
        })

        save(
            "private-download-receipts.json",
            download_receipts
        )

        save("results.json", RESULT)

        annotation_receipt = download_file(
            item["annotation_id"],
            txt,
            MAX_TXT_BYTES,
            "txt"
        )

        RESULT["annotation_downloads"] += 1

        download_receipts.append({
            "recording": recording,
            "kind": "annotation",
            **annotation_receipt
        })

        save(
            "private-download-receipts.json",
            download_receipts
        )

        save("results.json", RESULT)

        try:
            properties = previous.qualify_recording(
                wav, txt
            )

            qualified.append({
                "recording": recording,
                "singer": item["singer"],
                **properties
            })

            print(recording, "QUALIFIED")

        except Exception as exc:
            failures.append({
                "recording": recording,
                "error_type": type(exc).__name__,
                "reason": str(exc)
            })

            print(
                recording,
                "QUARANTINED:",
                str(exc)
            )

        save(
            "private-qualified-recordings.json",
            qualified
        )

        save(
            "private-qualification-failures.json",
            failures
        )

    require(
        sha(OUT/"private-selection-freeze.json")
        == selection_sha,
        "Prospective selection changed"
    )

    public_records = [
        {
            key: row[key]
            for key in (
                "recording",
                "singer",
                "wav_sha256",
                "annotation_sha256",
                "sample_rate",
                "channels",
                "sample_width_bytes",
                "samples",
                "duration_seconds",
                "annotation_intervals",
                "clock_integrity_checks_passed"
            )
        }
        for row in qualified
    ]

    labels = Counter()

    for item in qualified:
        labels.update(
            item["raw_label_counts"]
        )

    save("acquisition-summary.json", {
        "official_singer_directories": 4,
        "official_sung_candidates": 16,
        "selected_recordings":
            RESULT["selected_recordings"],
        "wav_downloads":
            RESULT["wav_downloads"],
        "annotation_downloads":
            RESULT["annotation_downloads"],
        "qualified_recordings": public_records,
        "qualification_failure_count": len(failures),
        "citation": previous.CITATION
    })

    save("phonetic-inventory-summary.json", {
        "unique_original_labels": sorted(labels),
        "aggregate_label_counts": dict(labels),
        "original_labels_preserved": True,
        "natural_mapping_qualified": False
    })

    ready = len(qualified) == 4 and not failures

    if ready:
        save("private-pilot-freeze.json", {
            "selection_sha256": selection_sha,
            "recordings": public_records,
            "acoustic_input_directory":
                str(audio_dir),
            "reference_directory":
                str(reference_dir),
            "references_are_not_inference_inputs": True,
            "benchmark_class":
                RESULT["benchmark_class"]
        })

    RESULT.update({
        "complete": True,
        "official_singer_directories": 4,
        "qualified_pilot_recordings": len(qualified),
        "quarantined_pilot_recordings": len(failures),
        "qualification_failures": failures,
        "total_qualified_annotation_intervals": sum(
            row["annotation_intervals"]
            for row in qualified
        ),
        "total_qualified_audio_seconds": sum(
            row["duration_seconds"]
            for row in qualified
        ),
        "unique_original_phonetic_labels": len(labels),
        "pilot_frozen": ready,
        "adiz_09_scoring_quarantined": True,
        "natural_phonetic_mapping_qualified": False,
        "elapsed_seconds": time.monotonic()-started
    })

    save("results.json", RESULT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== DIRECT ACQUISITION QUALIFICATION ===")
    print(json.dumps(RESULT, indent=2))

if __name__ == "__main__":
    try:
        main()

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT/"private-error.log").write_text(
            traceback.format_exc()
        )

        raise
