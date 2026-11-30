import hashlib
import json
import re
import sys

from collections import Counter
from pathlib import Path

source = Path(sys.argv[1])

EXPECTED = (
    "f9f286550a9a0137f391c0b935976825dbe9847153feba7d2aea24782bc8e530"
)

assert hashlib.sha256(
    source.read_bytes()
).hexdigest() == EXPECTED

inventory = json.loads(
    source.read_text()
)

records = inventory["recordings"]

assert len(records) == 16426

patterns = {
    "NUS-48E": r"nus[\s_-]*48",
    "NHSS": r"\bnhss\b",
    "GTSinger": r"gt[\s_-]*singer",
    "SynthGT": r"synth[\s_-]*gt",
    "MUSDB18": r"musdb",
    "Jamendo": r"jamendo",
    "Other_annotation_clue":
        r"textgrid|phoneme[\s_-]*annotation|phonetic[\s_-]*reference"
}

counts = Counter()
candidates = []

for record in records:
    path = Path(record["path"])

    searchable = " ".join([
        str(path),
        str(record.get("collection", "")),
        str(record.get("reference_policy", ""))
    ])

    matches = [
        name
        for name, pattern in patterns.items()
        if re.search(
            pattern,
            searchable,
            re.IGNORECASE
        )
    ]

    if not matches:
        continue

    counts.update(matches)

    # Direct adjacent sidecar checks only.
    # No directory traversal or recursive scan.

    sidecars = []

    for extension in (
        ".TextGrid",
        ".textgrid",
        ".lab",
        ".phonemes.json"
    ):
        candidate = path.with_suffix(
            extension
        )

        if candidate.is_file():
            sidecars.append(
                str(candidate)
            )

    candidates.append({
        "path": str(path),
        "resource_matches": matches,
        "indexed_audio_sha256":
            record.get("sha256"),
        "indexed_verified":
            record.get("verified"),
        "adjacent_annotation_candidates":
            sidecars,
        "eligible_for_independent_validation":
            False
    })

Path("private-candidates.json").write_text(
    json.dumps(candidates, indent=2)
)

report = {
    "experiment": "GNB-SING-15B-PREP02",
    "revision": 1,
    "complete": True,
    "existing_inventory_verified": True,
    "inventory_sha256": EXPECTED,
    "indexed_paths": len(records),
    "matching_records": len(candidates),
    "resource_matches": {
        name: counts[name]
        for name in patterns
    },
    "records_with_adjacent_annotations": sum(
        bool(row["adjacent_annotation_candidates"])
        for row in candidates
    ),
    "independently_qualified_natural_references": 0,
    "disk_inventory_repeated": False,
    "audio_rehashed": False,
    "audio_decoded": False,
    "new_inference": False,
    "new_acquisition": False,
    "manual_alignment": False,
    "limitations": [
        "Search restricted to existing inventory metadata.",
        "Direct adjacent annotation checks only.",
        "Filename matches do not establish provenance.",
        "Rights, model exposure and clock alignment require verification.",
        "Absence of matches does not prove global absence."
    ],
    "next_step": (
        "Review identified annotation candidates"
        if any(
            row["adjacent_annotation_candidates"]
            for row in candidates
        )
        else
        "Expanded structural synthetic acoustic benchmark"
    ),
    "ai_assistance": "ChatGPT"
}

Path("results.json").write_text(
    json.dumps(report, indent=2)
)

Path("status.json").write_text(
    json.dumps({
        "scientific_status": "executed"
    })
)

print("=== TARGETED REFERENCE CHECK ===")
print(json.dumps(report, indent=2))
