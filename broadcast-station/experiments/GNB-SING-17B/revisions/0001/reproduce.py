import hashlib
import html
import json
import re
import time
import traceback
import urllib.request

from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

FOLDER_ID = "12pP9uUl0HTVANU3IPLnumTJiRjPtVUMx"

EXPECTED_SINGERS = {
    "ADIZ", "JLEE", "JTAN", "KENN",
    "MCUR", "MPOL", "MPUR", "NJAT",
    "PMAR", "SAMF", "VKOW", "ZHIY"
}

MIRROR_README_SHA = (
    "c68197cbd40532347b71bc28c62de8fdd"
    "feac58e0385cfaf1de8e2faab1f2cf5"
)

RESULT = {
    "experiment": "GNB-SING-17B",
    "revision": 1,
    "complete": False,
    "metadata_only": True,
    "cached_official_metadata_reused": False,
    "official_inventory_complete": False,
    "official_rights_verified": False,
    "mirror_authorized": False,
    "audio_acquisition_authorized": False,
    "audio_files_downloaded": 0,
    "annotation_files_downloaded": 0,
    "archives_downloaded": 0,
    "license_accepted": False,
    "packages_installed": False,
    "new_inference": False,
    "production_changes": False,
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
    p = journal(experiment)/"package"

    manifest = read(p/"manifest.json")

    for entry in manifest["files"]:
        require(
            sha(p/entry["path"]) == entry["sha256"],
            "Parent evidence checksum mismatch"
        )

    return p

def private(experiment):
    return Path(
        read(
            journal(experiment)/"registration.json"
        )["evidence_root"]
    )

def normalize_name(name):
    return html.unescape(name).strip()

def valid_id(value):
    return bool(
        re.fullmatch(
            r"[A-Za-z0-9_-]{15,100}",
            value or ""
        )
    )

def is_terms_name(name):
    return bool(re.fullmatch(
        r"(?:readme|licen[cs]e|copying|copyright|"
        r"terms(?:[-_ ]of[-_ ]use)?|"
        r"usage(?:[-_ ]terms)?)"
        r"(?:\.(?:txt|md|pdf))?",
        name,
        flags=re.IGNORECASE
    ))

def candidate_name(name):
    return (
        is_terms_name(name)
        or bool(re.fullmatch(
            r"[A-Z]{4}(?:\.zip)?",
            name
        ))
        or bool(re.search(
            r"\.(?:zip|tar|gz|rar|7z|wav|txt)$",
            name,
            flags=re.IGNORECASE
        ))
    )

class FolderParser(HTMLParser):
    def __init__(self):
        super().__init__(
            convert_charrefs=True
        )

        self.stack = []
        self.rows = []
        self.visible = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)

        entry = {
            "tag": tag,
            "attrs": attrs,
            "text": []
        }

        if tag not in {
            "meta", "link", "input", "img",
            "br", "hr", "source", "wbr"
        }:
            self.stack.append(entry)
        else:
            self.process(entry)

    def handle_data(self, data):
        if data.strip():
            self.visible.append(data.strip())

        for entry in self.stack[-8:]:
            entry["text"].append(data)

    def handle_endtag(self, tag):
        index = None

        for i in range(len(self.stack)-1, -1, -1):
            if self.stack[i]["tag"] == tag:
                index = i
                break

        if index is None:
            return

        entries = self.stack[index:]
        del self.stack[index:]

        for entry in reversed(entries):
            self.process(entry)

    def process(self, entry):
        attrs = entry["attrs"]

        ids = set()

        for field in (
            "data-id",
            "data-item-id",
            "data-file-id",
            "data-entry-id"
        ):
            value = attrs.get(field)

            if valid_id(value):
                ids.add(value)

        href = attrs.get("href", "")

        for pattern in (
            r"/file/d/([A-Za-z0-9_-]{15,100})",
            r"/folders/([A-Za-z0-9_-]{15,100})"
        ):
            match = re.search(pattern, href)

            if match:
                ids.add(match.group(1))

        if not ids:
            return

        names = set()

        for field in (
            "data-title",
            "title",
            "aria-label"
        ):
            value = normalize_name(
                attrs.get(field, "")
            )

            if candidate_name(value):
                names.add(value)

            for match in re.finditer(
                r"\b[A-Z]{4}(?:\.zip)?\b",
                value
            ):
                singer = match.group(0)

                if singer.removesuffix(".zip") in EXPECTED_SINGERS:
                    names.add(singer)

        text = normalize_name(
            "".join(entry["text"])
        )

        if candidate_name(text):
            names.add(text)

        for identifier in ids:
            for name in names:
                self.rows.append({
                    "id": identifier,
                    "name": name,
                    "method": "associated_html_element",
                    "href_type": (
                        "folder"
                        if "/folders/" in href
                        else "file"
                        if "/file/d/" in href
                        else "unspecified"
                    ),
                    "mime_type":
                        attrs.get("data-mime-type")
                })

def extract_metadata(raw):
    parser = FolderParser()
    parser.feed(
        raw.decode("utf-8", errors="replace")
    )
    parser.close()

    return parser.rows

def terms_download(identifier, name):
    require(
        valid_id(identifier),
        "Invalid official file identity"
    )

    require(
        is_terms_name(name),
        "Non-terms acquisition refused"
    )

    if name.lower().endswith(".pdf"):
        return {
            "name": name,
            "retrieved": False,
            "reason":
                "PDF terms require separate document inspection"
        }

    url = (
        "https://drive.usercontent.google.com/download"
        f"?id={identifier}&export=download"
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent":
                "AppliedComputationalAudioResearch/1.0"
        }
    )

    try:
        with urllib.request.urlopen(
            request, timeout=45
        ) as response:

            host = urlparse(
                response.geturl()
            ).hostname or ""

            require(
                host == "drive.google.com"
                or host == "drive.usercontent.google.com"
                or host.endswith(".googleusercontent.com"),
                "Unexpected official document host"
            )

            mime = response.headers.get_content_type()

            require(
                mime in {
                    "text/plain",
                    "application/octet-stream",
                    "text/markdown"
                },
                "Unexpected terms document content type"
            )

            raw = response.read(65537)

            require(
                len(raw) <= 65536,
                "Terms document exceeds bounded limit"
            )

            require(bool(raw), "Empty terms document")

            require(
                b"\x00" not in raw,
                "Binary document refused"
            )

            text = raw.decode("utf-8")

            require(
                not text.lstrip().lower().startswith(
                    ("<!doctype", "<html")
                ),
                "HTML response is not a terms document"
            )

            destination = (
                OUT/
                ("private-official-terms-"+identifier+".txt")
            )

            destination.write_bytes(raw)

            return {
                "name": name,
                "id": identifier,
                "retrieved": True,
                "bytes": len(raw),
                "sha256": sha(destination),
                "matches_mirror_original_readme":
                    sha(destination) == MIRROR_README_SHA,
                "private_filename": destination.name
            }

    except Exception as exc:
        return {
            "name": name,
            "id": identifier,
            "retrieved": False,
            "error_type": type(exc).__name__,
            "reason": str(exc)[:200]
        }

def main():
    started = time.monotonic()

    save("results.json", RESULT)

    p16 = package("GNB-SING-16A")
    p17 = package("GNB-SING-17A")

    old = private("GNB-SING-17A")

    earlier = read(p16/"results.json")
    qualification = read(p17/"results.json")

    require(
        earlier["complete"]
        and qualification["complete"]
        and qualification["official_lab_link_verified"]
        and qualification["official_folder_accessible"],
        "Parent source qualification incomplete"
    )

    require(
        qualification["recognized_official_singer_entries"]
        == 12,
        "Unexpected official singer inventory"
    )

    source = read(
        p17/"source-qualification.json"
    )

    attempts = {
        entry["name"]: entry
        for entry in source["retrieval_attempts"]
    }

    rows = []

    reused = 0

    for name in (
        "official-folder",
        "official-folder-embedded"
    ):
        record = attempts[name]

        if not record["retrieved"]:
            continue

        path = old/("private-"+name+".html")

        require(
            sha(path) == record["sha256"],
            "Cached official metadata changed"
        )

        raw = path.read_bytes()

        extracted = extract_metadata(raw)

        for row in extracted:
            row["source"] = name
            rows.append(row)

        reused += 1

    require(reused > 0, "No verified official HTML")

    RESULT["cached_official_metadata_reused"] = True
    RESULT["cached_metadata_documents"] = reused

    by_id = defaultdict(list)

    for row in rows:
        if row["id"] != FOLDER_ID:
            by_id[row["id"]].append(row)

    inventory = []
    ambiguous = []

    for identifier, entries in sorted(by_id.items()):
        names = sorted({
            row["name"]
            for row in entries
        })

        normalized = {
            name.removesuffix(".zip")
            for name in names
        }

        if len(normalized) != 1:
            ambiguous.append({
                "id": identifier,
                "candidate_names": names
            })
            continue

        name = max(
            names,
            key=lambda value: (
                len(value), value
            )
        )

        inventory.append({
            "id": identifier,
            "name": name,
            "singer":
                name.removesuffix(".zip")
                if name.removesuffix(".zip")
                    in EXPECTED_SINGERS
                else None,
            "terms_candidate":
                is_terms_name(name),
            "archive_candidate":
                name.lower().endswith(".zip"),
            "observed_types": sorted({
                row["href_type"]
                for row in entries
            }),
            "observed_mime_types": sorted({
                row["mime_type"]
                for row in entries
                if row["mime_type"]
            }),
            "sources": sorted({
                row["source"]
                for row in entries
            })
        })

    save("private-official-inventory.json", {
        "entries": inventory,
        "ambiguous_entries": ambiguous,
        "raw_extraction_count": len(rows)
    })

    singers = defaultdict(list)

    for entry in inventory:
        if entry["singer"]:
            singers[entry["singer"]].append(entry)

    unique_singers = sorted(
        singer for singer, entries in singers.items()
        if len(entries) == 1
    )

    terms_candidates = [
        entry for entry in inventory
        if entry["terms_candidate"]
    ]

    terms = []

    # Only unambiguous, named terms files.
    # No archive or audio retrieval.
    for entry in terms_candidates:
        if entry["archive_candidate"]:
            continue

        if "folder" in entry["observed_types"]:
            continue

        terms.append(terms_download(
            entry["id"],
            entry["name"]
        ))

    save("private-terms-retrieval.json", terms)

    retrieved = [
        row for row in terms
        if row["retrieved"]
    ]

    matches = [
        row for row in retrieved
        if row["matches_mirror_original_readme"]
    ]

    for row in retrieved:
        print("\n=== OFFICIAL TERMS DOCUMENT ===")
        print("Filename:", row["name"])
        print("SHA-256:", row["sha256"])
        print(
            "Matches mirror original README:",
            row["matches_mirror_original_readme"]
        )
        print(
            (OUT/row["private_filename"]).read_text()
        )

    # Freeze a deterministic archive-level pilot proposal.
    # Recording identities are not available until
    # authorized archive inspection.
    pilot_singers = [
        singer for singer in unique_singers
        if singer != "ADIZ"
    ][:4]

    save("private-pilot-candidates.json", {
        "selected_singers": pilot_singers,
        "selection_rule":
            "Lexical order among uniquely identified singer entries",
        "selection_is_metadata_only": True,
        "recording_selection_complete": False,
        "candidate_entries": [
            singers[singer][0]
            for singer in pilot_singers
        ],
        "adiz_09_quarantined": True,
        "acquisition_executed": False
    })

    decision = (
        "official_terms_retrieved_pending_review"
        if retrieved
        else
        "blocked_official_terms_document_not_retrieved"
    )

    RESULT.update({
        "complete": True,
        "official_identified_entries": len(inventory),
        "ambiguous_identity_entries": len(ambiguous),
        "unique_singer_identities": len(unique_singers),
        "identified_singer_names": unique_singers,
        "missing_unique_singer_names": sorted(
            EXPECTED_SINGERS-set(unique_singers)
        ),
        "terms_document_candidates": len(terms_candidates),
        "official_terms_documents_retrieved": len(retrieved),
        "official_readme_matches_mirror": bool(matches),
        "pilot_candidate_singers": pilot_singers,
        "pilot_recordings_selected": False,
        "eligibility_decision": decision,
        "adiz_09_scoring_quarantined": True,
        "benchmark_class":
            "Previously exposed natural development corpus",
        "elapsed_seconds": time.monotonic()-started,
        "next_step": (
            "Review retrieved original terms and authorize "
            "only applicable local research acquisition"
            if retrieved else
            "Resolve original terms through official distribution"
        )
    })

    save("source-identity-summary.json", {
        "official_identified_entries": len(inventory),
        "unique_singer_identities": len(unique_singers),
        "terms_documents_retrieved": [
            {
                "name": row["name"],
                "bytes": row["bytes"],
                "sha256": row["sha256"],
                "matches_mirror_original_readme":
                    row["matches_mirror_original_readme"]
            }
            for row in retrieved
        ],
        "official_inventory_complete": False,
        "official_rights_verified": False,
        "audio_acquisition_authorized": False
    })

    save("results.json", RESULT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== OFFICIAL SOURCE IDENTITY QUALIFICATION ===")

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
