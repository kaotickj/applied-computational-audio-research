import hashlib
import html
import json
import math
import re
import shutil
import stat
import time
import traceback
import urllib.request
import wave
import zipfile

from collections import Counter
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode, urlparse

HOME = Path.home()
ROOT = HOME/"AgentShared/research"
OUT = Path.cwd()

STORE = ROOT/"natural-reference-corpora"/"NUS-48E"

SINGERS = ("JLEE", "JTAN", "KENN", "MCUR")

README_SHA = (
    "c68197cbd40532347b71bc28c62de8fdd"
    "feac58e0385cfaf1de8e2faab1f2cf5"
)

MAX_ARCHIVE_BYTES = 512*1024*1024
MAX_EXPANDED_BYTES = 1024*1024*1024

CITATION = (
    "Duan, Z., Fang, H., Li, B., Sim, K. C., "
    "and Wang, Y. (2013). The NUS Sung and Spoken "
    "Lyrics Corpus: A Quantitative Comparison of "
    "Singing and Speech. APSIPA ASC 2013."
)

RESULT = {
    "experiment": "GNB-SING-17C",
    "revision": 1,
    "complete": False,
    "official_source_only": True,
    "official_rights_verified": False,
    "research_only": True,
    "raw_audio_publication": False,
    "raw_annotations_publication": False,
    "mirror_used_for_acquisition": False,
    "new_inference": False,
    "production_changes": False,
    "packages_installed": False,
    "archives_acquired": 0,
    "archives_reused": 0,
    "pilot_frozen": False,
    "adiz_09_scoring_quarantined": True,
    "benchmark_class":
        "Previously exposed natural development corpus",
    "citation": CITATION,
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

def journal(experiment):
    return (
        ROOT/"experiment-journals"
        /f"broadcast-station--{experiment}--1"
    )

def package(experiment):
    path = journal(experiment)/"package"

    manifest = read(path/"manifest.json")

    for entry in manifest["files"]:
        require(
            sha(path/entry["path"]) == entry["sha256"],
            "Parent evidence checksum mismatch"
        )

    return path

def private(experiment):
    return Path(
        read(
            journal(experiment)/"registration.json"
        )["evidence_root"]
    )

def qualify_source():
    p = package("GNB-SING-17B")
    local = private("GNB-SING-17B")

    previous = read(p/"results.json")
    summary = read(p/"source-identity-summary.json")

    require(
        previous["complete"]
        and previous["official_readme_matches_mirror"]
        and previous["unique_singer_identities"] == 12,
        "Incomplete official source qualification"
    )

    require(
        tuple(previous["pilot_candidate_singers"])
        == SINGERS,
        "Prospective singer selection changed"
    )

    terms = read(
        local/"private-terms-retrieval.json"
    )

    matches = [
        item for item in terms
        if item["retrieved"]
        and item["sha256"] == README_SHA
    ]

    require(len(matches) == 1, "Official README ambiguity")

    document = (
        local/matches[0]["private_filename"]
    )

    require(
        sha(document) == README_SHA,
        "Official README checksum mismatch"
    )

    text = document.read_text()

    require(
        "solely for research purposes" in text
        and "On use of this dataset, please cite" in text,
        "Original terms differ from reviewed terms"
    )

    require(
        any(
            row["sha256"] == README_SHA
            for row in summary["terms_documents_retrieved"]
        ),
        "Terms document absent from immutable summary"
    )

    inventory = read(
        local/"private-official-inventory.json"
    )

    candidates = read(
        local/"private-pilot-candidates.json"
    )

    require(
        tuple(candidates["selected_singers"]) == SINGERS,
        "Frozen candidate selection mismatch"
    )

    entries = []

    for singer in SINGERS:
        found = [
            item for item in inventory["entries"]
            if item["singer"] == singer
        ]

        require(
            len(found) == 1,
            "Missing or ambiguous singer identity"
        )

        entry = found[0]

        require(
            any(
                item["id"] == entry["id"]
                and item["singer"] == singer
                for item in candidates["candidate_entries"]
            ),
            "Singer identity differs from frozen selection"
        )

        require(
            re.fullmatch(
                r"[A-Za-z0-9_-]{15,100}",
                entry["id"]
            ) is not None,
            "Invalid official file identifier"
        )

        entries.append(entry)

    RESULT["official_rights_verified"] = True

    save("rights-review.json", {
        "official_readme_sha256": README_SHA,
        "scope": "Local scientific research only",
        "citation": CITATION,
        "owner_directed_research_acquisition": True,
        "no_raw_redistribution": True,
        "no_production_training": True,
        "mirror_redistribution_authority_unverified": True,
        "terms_review_disposition":
            "Proposed local benchmark consistent with original terms"
    })

    save("results.json", RESULT)

    return entries, document

def official_url(identifier, confirm=None):
    values = {
        "id": identifier,
        "export": "download"
    }

    if confirm is not None:
        values["confirm"] = confirm

    return (
        "https://drive.usercontent.google.com/download?"
        +urlencode(values)
    )

def approved_host(url):
    host = urlparse(url).hostname or ""

    return (
        host in {
            "drive.google.com",
            "drive.usercontent.google.com"
        }
        or host.endswith(".googleusercontent.com")
    )

def fetch_archive(entry, destination):
    identifier = entry["id"]

    require(
        "folder" not in entry["observed_types"],
        "Singer entry is a folder; archive retrieval not qualified"
    )

    require(
        not destination.exists(),
        "Unverified archive already exists"
    )

    partial = destination.with_suffix(".zip.partial")

    require(
        not partial.exists(),
        "Existing partial transfer requires recovery"
    )

    request = urllib.request.Request(
        official_url(identifier),
        headers={
            "User-Agent":
                "AppliedComputationalAudioResearch/1.0"
        }
    )

    with urllib.request.urlopen(
        request, timeout=120
    ) as response:

        require(
            approved_host(response.geturl()),
            "Unexpected archive host"
        )

        mime = response.headers.get_content_type()

        # Do not bypass access restrictions or
        # confirmation pages by guessing tokens.
        require(
            mime in {
                "application/zip",
                "application/x-zip-compressed",
                "application/octet-stream"
            },
            "Official endpoint did not return an archive"
        )

        size = response.headers.get("Content-Length")

        if size:
            require(
                int(size) <= MAX_ARCHIVE_BYTES,
                "Archive exceeds transfer bound"
            )

        count = 0
        last = 0

        with partial.open("xb") as output:
            while True:
                chunk = response.read(1024*1024)

                if not chunk:
                    break

                count += len(chunk)

                require(
                    count <= MAX_ARCHIVE_BYTES,
                    "Archive transfer exceeds bound"
                )

                output.write(chunk)

                if count-last >= 16*1024*1024:
                    print(
                        entry["singer"],
                        f"{count/1024/1024:.1f} MiB",
                        flush=True
                    )

                    last = count

        if size:
            require(
                count == int(size),
                "Incomplete archive transfer"
            )

    require(
        zipfile.is_zipfile(partial),
        "Downloaded object is not a ZIP archive"
    )

    with zipfile.ZipFile(partial) as archive:
        require(
            archive.testzip() is None,
            "Archive CRC verification failed"
        )

    partial.rename(destination)

    return count

def acquire(entry):
    singer = entry["singer"]

    archive_dir = STORE/"original-archives"
    archive_dir.mkdir(parents=True, exist_ok=True)

    destination = archive_dir/(singer+".zip")
    provenance = archive_dir/(singer+".json")

    if destination.exists():
        require(
            provenance.is_file(),
            "Existing archive has no provenance receipt"
        )

        receipt = read(provenance)

        require(
            receipt["official_file_id"] == entry["id"]
            and receipt["sha256"] == sha(destination),
            "Existing archive provenance mismatch"
        )

        RESULT["archives_reused"] += 1

        return destination, receipt

    require(
        not provenance.exists(),
        "Orphaned archive provenance receipt"
    )

    require(
        shutil.disk_usage(archive_dir).free
        >= MAX_ARCHIVE_BYTES,
        "Insufficient archive storage capacity"
    )

    print(
        "Acquiring official singer collection:",
        singer,
        flush=True
    )

    size = fetch_archive(entry, destination)

    receipt = {
        "singer": singer,
        "official_file_id": entry["id"],
        "sha256": sha(destination),
        "bytes": size,
        "source": "Official NUS Google Drive distribution",
        "research_only": True
    }

    with provenance.open("x") as output:
        json.dump(receipt, output, indent=2)

    RESULT["archives_acquired"] += 1

    return destination, receipt

def safe_members(archive):
    entries = archive.infolist()

    require(
        len(entries) <= 10000,
        "Unexpected archive member count"
    )

    require(
        sum(entry.file_size for entry in entries)
        <= MAX_EXPANDED_BYTES,
        "Archive expanded size exceeds bound"
    )

    seen = set()

    for entry in entries:
        name = entry.filename

        path = PurePosixPath(name)

        require(
            not path.is_absolute()
            and ".." not in path.parts
            and "\\" not in name
            and not re.match(r"^[A-Za-z]:", name),
            "Unsafe archive path"
        )

        require(
            not stat.S_ISLNK(entry.external_attr >> 16),
            "Archive symbolic link refused"
        )

        normalized = str(path)

        require(
            normalized not in seen,
            "Duplicate archive member"
        )

        seen.add(normalized)

    return entries

def inspect_collection(path, singer):
    recordings = []

    with zipfile.ZipFile(path) as archive:
        members = safe_members(archive)

        files = {
            entry.filename: entry
            for entry in members
            if not entry.is_dir()
        }

        sung = [
            name for name in files
            if PurePosixPath(name).suffix.lower() == ".wav"
            and "sing" in {
                part.lower()
                for part in PurePosixPath(name).parts
            }
        ]

        require(
            len(sung) == 4,
            "Unexpected sung recording count"
        )

        for name in sorted(sung):
            wav_path = PurePosixPath(name)

            annotation = str(
                wav_path.with_suffix(".txt")
            )

            require(
                annotation in files,
                "Missing paired annotation"
            )

            require(
                files[annotation].file_size <= 1024*1024,
                "Unexpected annotation size"
            )

            recording = wav_path.stem

            require(
                recording.startswith(singer+"_"),
                "Recording singer identity mismatch"
            )

            recordings.append({
                "singer": singer,
                "recording": recording,
                "wav_member": name,
                "annotation_member": annotation,
                "wav_bytes": files[name].file_size,
                "annotation_bytes":
                    files[annotation].file_size
            })

    return recordings

def extract_member(archive, member, destination):
    require(
        not destination.exists(),
        "Refusing to overwrite original resource"
    )

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    with archive.open(member) as source:
        with destination.open("xb") as output:
            shutil.copyfileobj(
                source, output, 1024*1024
            )

def annotation_rows(path):
    raw = path.read_bytes()

    text = raw.decode("utf-8-sig")

    rows = []

    for line_number, line in enumerate(
        text.splitlines(), 1
    ):
        line = line.strip()

        if not line:
            continue

        fields = line.split()

        require(
            len(fields) == 3,
            f"Unexpected annotation field count at line {line_number}"
        )

        try:
            start = float(fields[0])
            end = float(fields[1])
        except ValueError:
            raise RuntimeError(
                "Annotation is not qualified as "
                "start-seconds/end-seconds/label format"
            )

        label = fields[2]

        require(
            math.isfinite(start)
            and math.isfinite(end)
            and 0 <= start < end,
            "Invalid annotation interval"
        )

        require(
            0 < len(label) <= 32,
            "Unexpected phonetic label"
        )

        rows.append({
            "start_seconds": start,
            "end_seconds": end,
            "label": label
        })

    require(bool(rows), "Empty phoneme annotation")

    return rows

def qualify_recording(wav_path, annotation_path):
    with wave.open(str(wav_path), "rb") as audio:
        sr = audio.getframerate()
        channels = audio.getnchannels()
        width = audio.getsampwidth()
        frames = audio.getnframes()

        require(
            sr == 44100,
            "Unexpected original recording sample rate"
        )

        require(
            channels >= 1
            and width in (1, 2, 3, 4)
            and frames > 0
            and audio.getcomptype() == "NONE",
            "Unsupported WAV format"
        )

    duration = frames/sr

    rows = annotation_rows(annotation_path)

    maximum_overlap = 0.0
    maximum_gap = 0.0
    previous_end = 0.0

    for row in rows:
        start = row["start_seconds"]
        end = row["end_seconds"]

        maximum_overlap = max(
            maximum_overlap,
            previous_end-start
        )

        maximum_gap = max(
            maximum_gap,
            start-previous_end
        )

        previous_end = end

    annotation_end = max(
        row["end_seconds"] for row in rows
    )

    # Two milliseconds is a conservative audit
    # tolerance for timestamp rounding, not a
    # model performance acceptance threshold.
    tolerance = .002

    require(
        maximum_overlap <= tolerance,
        "Overlapping or nonmonotonic annotations"
    )

    require(
        annotation_end <= duration+tolerance,
        "Annotation extends beyond waveform clock"
    )

    return {
        "wav_sha256": sha(wav_path),
        "annotation_sha256": sha(annotation_path),
        "sample_rate": sr,
        "channels": channels,
        "sample_width_bytes": width,
        "samples": frames,
        "duration_seconds": duration,
        "annotation_intervals": len(rows),
        "annotation_end_seconds": annotation_end,
        "annotation_end_minus_audio_seconds":
            annotation_end-duration,
        "maximum_overlap_seconds": maximum_overlap,
        "maximum_gap_seconds": maximum_gap,
        "raw_label_counts": dict(Counter(
            row["label"] for row in rows
        )),
        "timestamp_format":
            "start_seconds end_seconds label",
        "clock_integrity_checks_passed": True,
        "physical_annotation_accuracy_independently_verified":
            False
    }

def main():
    started = time.monotonic()

    save("results.json", RESULT)

    entries, terms = qualify_source()

    # Do not store research corpus data in Git.
    STORE.mkdir(parents=True, exist_ok=True)

    require(
        STORE.resolve().is_relative_to(ROOT.resolve()),
        "Corpus destination escaped research storage"
    )

    require(
        not (STORE/".git").exists(),
        "Corpus destination must not be a Git repository"
    )

    readme = STORE/"official-README.txt"

    if readme.exists():
        require(
            sha(readme) == README_SHA,
            "Existing original README differs"
        )
    else:
        with readme.open("xb") as output:
            output.write(terms.read_bytes())

    collections = {}
    archive_receipts = []
    candidates = []

    for entry in entries:
        path, receipt = acquire(entry)

        collections[entry["singer"]] = path

        archive_receipts.append(receipt)

        save(
            "private-archive-receipts.json",
            archive_receipts
        )

        candidates.extend(
            inspect_collection(
                path, entry["singer"]
            )
        )

        save(
            "private-recording-inventory.json",
            candidates
        )

        save("results.json", RESULT)

    require(
        len(candidates) == 16,
        "Expected sixteen original sung recordings"
    )

    require(
        len({
            item["recording"]
            for item in candidates
        }) == 16,
        "Duplicate recording identities"
    )

    # Select using identifiers only.
    # Prefer distinct song identifiers where available.
    # No reference timestamps or acoustic predictions
    # have been accessed for this selection.

    selected = []
    used_song_ids = set()

    for singer in SINGERS:
        choices = sorted(
            (
                item for item in candidates
                if item["singer"] == singer
            ),
            key=lambda item: item["recording"]
        )

        eligible = [
            item for item in choices
            if item["recording"] != "ADIZ_09"
        ]

        distinct = [
            item for item in eligible
            if item["recording"].split("_", 1)[1]
                not in used_song_ids
        ]

        require(
            bool(eligible),
            "No eligible recording for selected singer"
        )

        choice = (
            distinct[0]
            if distinct else eligible[0]
        )

        selected.append(choice)

        used_song_ids.add(
            choice["recording"].split("_", 1)[1]
        )

    save("private-selection-freeze.json", {
        "recordings": selected,
        "selection_basis": "Frozen metadata identifiers",
        "references_opened_before_selection": False,
        "acoustic_inference_before_selection": False,
        "song_id_distinctness":
            "Distinct identifier suffixes, not independently verified song titles"
    })

    selection_sha = sha(
        OUT/"private-selection-freeze.json"
    )

    acoustic_dir = OUT/"private-pilot-audio"
    reference_dir = OUT/"private-pilot-references"

    qualified = []
    failures = []

    for item in selected:
        recording = item["recording"]

        wav_path = acoustic_dir/(recording+".wav")
        annotation_path = reference_dir/(recording+".txt")

        with zipfile.ZipFile(
            collections[item["singer"]]
        ) as archive:

            extract_member(
                archive,
                item["wav_member"],
                wav_path
            )

            extract_member(
                archive,
                item["annotation_member"],
                annotation_path
            )

        try:
            properties = qualify_recording(
                wav_path, annotation_path
            )

            qualified.append({
                "recording": recording,
                "singer": item["singer"],
                **properties
            })

        except Exception as exc:
            failures.append({
                "recording": recording,
                "error_type": type(exc).__name__,
                "reason": str(exc)
            })

        print(
            recording,
            "QUALIFIED" if not failures
            or failures[-1]["recording"] != recording
            else "QUARANTINED",
            flush=True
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

    # Public evidence contains hashes, engineering
    # properties and aggregate counts, not raw labels
    # ordered as transcripts or annotation timestamps.

    public_records = [
        {
            "recording": item["recording"],
            "singer": item["singer"],
            "wav_sha256": item["wav_sha256"],
            "annotation_sha256":
                item["annotation_sha256"],
            "sample_rate": item["sample_rate"],
            "channels": item["channels"],
            "sample_width_bytes":
                item["sample_width_bytes"],
            "samples": item["samples"],
            "duration_seconds":
                item["duration_seconds"],
            "annotation_intervals":
                item["annotation_intervals"],
            "clock_integrity_checks_passed": True
        }
        for item in qualified
    ]

    save("acquisition-summary.json", {
        "archive_count": len(archive_receipts),
        "archives": [
            {
                "singer": item["singer"],
                "sha256": item["sha256"],
                "bytes": item["bytes"]
            }
            for item in archive_receipts
        ],
        "sung_recording_candidates": len(candidates),
        "selected_recordings": [
            item["recording"] for item in selected
        ],
        "qualified_recordings": public_records,
        "qualification_failure_count": len(failures),
        "official_readme_sha256": README_SHA,
        "citation": CITATION
    })

    labels = Counter()

    for item in qualified:
        labels.update(item["raw_label_counts"])

    save("phonetic-inventory-summary.json", {
        "unique_original_labels": sorted(labels),
        "aggregate_label_counts": dict(labels),
        "mapping_qualified": False,
        "original_labels_preserved": True,
        "silence_and_inhalation_not_collapsed": True
    })

    pilot_ready = (
        len(qualified) == 4
        and not failures
    )

    if pilot_ready:
        save("private-pilot-freeze.json", {
            "selection_sha256": selection_sha,
            "recordings": public_records,
            "acoustic_input_directory":
                str(acoustic_dir),
            "reference_directory":
                str(reference_dir),
            "benchmark_class": RESULT["benchmark_class"],
            "references_are_not_inference_inputs": True
        })

    RESULT.update({
        "complete": True,
        "official_archives_verified":
            len(archive_receipts),
        "sung_recording_candidates":
            len(candidates),
        "selected_recordings": [
            item["recording"]
            for item in selected
        ],
        "qualified_pilot_recordings":
            len(qualified),
        "quarantined_pilot_recordings":
            len(failures),
        "qualification_failures": failures,
        "total_qualified_annotation_intervals": sum(
            item["annotation_intervals"]
            for item in qualified
        ),
        "total_qualified_audio_seconds": sum(
            item["duration_seconds"]
            for item in qualified
        ),
        "unique_original_phonetic_labels":
            len(labels),
        "pilot_frozen": pilot_ready,
        "natural_phonetic_mapping_qualified": False,
        "raw_corpus_publication": False,
        "elapsed_seconds":
            time.monotonic()-started,
        "next_step": (
            "Qualify natural phonetic label mapping "
            "and freeze acoustic inference protocol"
            if pilot_ready else
            "Resolve annotation or acquisition qualification failures"
        )
    })

    save("results.json", RESULT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== NATURAL PILOT QUALIFICATION ===")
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
