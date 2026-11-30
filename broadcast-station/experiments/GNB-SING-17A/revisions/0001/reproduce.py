import hashlib
import importlib.util
import json
import re
import time
import traceback
import urllib.request

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

LAB = "https://smcnus.comp.nus.edu.sg/"

FOLDER_ID = "12pP9uUl0HTVANU3IPLnumTJiRjPtVUMx"

DRIVE = (
    "https://drive.google.com/drive/folders/"
    + FOLDER_ID
)

EMBEDDED = (
    "https://drive.google.com/embeddedfolderview?id="
    + FOLDER_ID
)

DOI = "10.1109/apsipa.2013.6694316"

RESULT = {
    "experiment": "GNB-SING-17A",
    "revision": 1,
    "complete": False,
    "metadata_only": True,
    "official_lab_link_verified": False,
    "official_folder_accessible": False,
    "official_inventory_complete": False,
    "official_rights_verified": False,
    "mirror_authorized": False,
    "audio_acquisition_authorized": False,
    "audio_files_downloaded": 0,
    "annotation_files_downloaded": 0,
    "license_accepted": False,
    "packages_installed": False,
    "new_inference": False,
    "production_changes": False,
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

def fetch_metadata(url, name):
    """
    Bounded HTML retrieval only.
    Never follow audio or archive download links.
    """

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent":
                "Mozilla/5.0 AppliedComputationalAudioResearch/1.0"
        }
    )

    try:
        with urllib.request.urlopen(
            request, timeout=45
        ) as response:

            mime = response.headers.get_content_type()

            if mime not in (
                "text/html",
                "text/plain"
            ):
                raise RuntimeError(
                    "Unexpected metadata content type"
                )

            raw = response.read(8_000_001)

            require(
                len(raw) <= 8_000_000,
                "Metadata response exceeded limit"
            )

            destination = OUT/("private-"+name+".html")
            destination.write_bytes(raw)

            text = raw.decode("utf-8", errors="replace")

            hostname = urlparse(
                response.geturl()
            ).hostname

            return text, {
                "name": name,
                "retrieved": True,
                "status": response.status,
                "host": hostname,
                "content_type": mime,
                "bytes": len(raw),
                "sha256": sha(destination)
            }

    except Exception as exc:
        return "", {
            "name": name,
            "retrieved": False,
            "error_type": type(exc).__name__
        }

class MetadataParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.titles = []
        self.visible_text = []
        self.ignored = 0

    def handle_starttag(self, tag, attributes):
        values = dict(attributes)

        if tag in ("script", "style"):
            self.ignored += 1

        if tag == "a" and values.get("href"):
            self.links.append(values["href"])

        for field in (
            "data-title",
            "title",
            "aria-label"
        ):
            value = values.get(field)

            if value:
                self.titles.append(value)

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.ignored:
            self.ignored -= 1

    def handle_data(self, data):
        if not self.ignored and data.strip():
            self.visible_text.append(data.strip())

def parse(text):
    parser = MetadataParser()
    parser.feed(text)
    return parser

def verified_parent():
    journal = (
        ROOT/"experiment-journals"
        /"broadcast-station--GNB-SING-16A--1"
    )

    package = journal/"package"

    receipt = read(journal/"finalization.json")

    require(
        receipt["commit"] ==
        "ceb16b7f22eace17588129d6946456d7c74f9083"
        and receipt["academic"] == "verified",
        "Unexpected 16A scientific source"
    )

    manifest = read(package/"manifest.json")

    for entry in manifest["files"]:
        require(
            sha(package/entry["path"])
            == entry["sha256"],
            "Parent evidence checksum mismatch"
        )

    results = read(package/"results.json")

    require(results["complete"], "Incomplete parent result")

    dataset = results["dataset"]

    require(
        dataset["revision"] ==
        "4bed1dc4e0dd77808edb3f3be87cb144a5ec3a06",
        "Unexpected mirror revision"
    )

    require(
        dataset["sung_audio_candidates"] == 48,
        "Unexpected natural candidate count"
    )

    return dataset

def main():
    started = time.monotonic()

    save("results.json", RESULT)

    dataset = verified_parent()

    RESULT["prior_metadata_reused"] = True

    RESULT["previously_indexed_sung_candidates"] = (
        dataset["sung_audio_candidates"]
    )

    RESULT["prior_mirror_revision"] = dataset["revision"]

    # Verify the official laboratory's distribution link.
    lab, lab_record = fetch_metadata(
        LAB, "official-lab"
    )

    if lab:
        parsed = parse(lab)

        matching = [
            href for href in parsed.links
            if FOLDER_ID in href
            and urlparse(href).hostname == "drive.google.com"
        ]

        RESULT["official_lab_link_verified"] = (
            bool(matching)
        )

    standard, standard_record = fetch_metadata(
        DRIVE, "official-folder"
    )

    embedded, embedded_record = fetch_metadata(
        EMBEDDED, "official-folder-embedded"
    )

    attempts = [
        lab_record,
        standard_record,
        embedded_record
    ]

    candidate_names = set()

    for content in (standard, embedded):
        if not content:
            continue

        parsed = parse(content)

        values = (
            parsed.titles
            +parsed.visible_text
        )

        for value in values:
            for match in re.finditer(
                r"\b[A-Z]{4}(?:\.zip)?\b",
                value
            ):
                candidate_names.add(match.group(0))

    # Known corpus identifiers used only to identify
    # metadata entries, not to select by model performance.
    known_singers = {
        "ADIZ", "JLEE", "JTAN", "KENN",
        "MCUR", "MPOL", "MPUR", "NJAT",
        "PMAR", "SAMF", "VKOW", "ZHIY"
    }

    recognized = sorted({
        item.removesuffix(".zip")
        for item in candidate_names
        if item.removesuffix(".zip") in known_singers
    })

    # Do not interpret a generic HTTP 200 Google page
    # as proof that corpus contents are accessible.
    RESULT["official_folder_accessible"] = (
        bool(recognized)
    )

    RESULT["recognized_official_singer_entries"] = len(
        recognized
    )

    save("private-official-folder-candidates.json", {
        "recognized_singers": recognized,
        "unclassified_candidates": sorted(candidate_names),
        "inventory_is_complete": False
    })

    # Detect the existing optional acquisition utility
    # without installing or invoking a downloader.
    RESULT["existing_gdown_available"] = (
        importlib.util.find_spec("gdown") is not None
    )

    save("source-qualification.json", {
        "official_lab": LAB,
        "official_distribution": DRIVE,
        "original_publication_doi": DOI,
        "retrieval_attempts": attempts,
        "prior_mirror_revision": dataset["revision"],
        "mirror_authorization_unresolved": True,
        "official_inventory_complete": False,
        "official_rights_verified": False
    })

    # Freeze prospective selection policy without
    # accessing model results or natural annotations.
    save("natural-pilot-policy.json", {
        "classification":
            "Benchmark-exposed natural development cohort",
        "source":
            "Official NUS distribution only unless separately authorized",
        "maximum_initial_recordings": 4,
        "distinct_singers_required": 4,
        "distinct_song_ids_preferred": True,
        "selection_method":
            "Deterministic metadata-only selection after official inventory",
        "exclude": [
            {
                "recording": "ADIZ_09",
                "reason":
                    "Previously reported annotation/audio clock discrepancy",
                "automatic_clock_repair": False
            }
        ],
        "references": {
            "sung": "Human phoneme annotations",
            "spoken":
                "Not accepted as independent manual singing references",
            "retain_original_labels": True,
            "validate_sample_clock": True,
            "preserve_silence_and_inhalation": True
        },
        "reference_access_policy":
            "Qualification and scoring separated from acoustic inference",
        "raw_audio_publication": False,
        "raw_annotation_publication": False,
        "production_training": False,
        "fit_offsets": False,
        "fit_fusion_weights": False
    })

    RESULT.update({
        "complete": True,
        "eligibility_decision":
            "blocked_pending_official_rights_and_inventory",
        "natural_pilot_selected": False,
        "adiz_09_scoring_quarantined": True,
        "adiz_09_anomaly_locally_measured": False,
        "official_audio_acquisition":
            "Not executed",
        "elapsed_seconds":
            time.monotonic()-started,
        "next_step":
            "Resolve official terms and enumerate original file identities"
    })

    save("results.json", RESULT)

    # The metadata experiment completed successfully.
    # Audio acquisition remains explicitly blocked.
    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== NATURAL SOURCE ELIGIBILITY ===")

    print(json.dumps(
        RESULT, indent=2
    ))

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
