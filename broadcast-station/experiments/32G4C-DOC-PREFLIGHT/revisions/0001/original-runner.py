import base64
import datetime
import fcntl
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
HOLDOUT = ROOT.parent
OLD = HOME / "instrumental-validation-exp32"

lockfile = (ROOT / ".lock").open("a")
fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)

def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, algorithm
        ).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2) + "\n"
    )
    temporary.replace(path)

def item_key(value):
    return str(value).replace(
        "https://", "http://"
    ).rstrip("/")

def records(data):
    if isinstance(data, list):
        return data

    if "rows" in data:
        columns = data.get(
            "cols", data.get("columns")
        )

        if columns and data["rows"]:
            if isinstance(data["rows"][0], list):
                return [
                    dict(zip(columns, row))
                    for row in data["rows"]
                ]

        return data["rows"]

    for key in (
        "items", "records", "metadata", "data"
    ):
        if key in data:
            return records(data[key])

    raise ValueError("Unrecognized metadata schema")

def archive_md5(value):
    value = str(value).strip()

    if re.fullmatch(r"[a-fA-F0-9]{32}", value):
        return value.lower()

    decoded = base64.b64decode(
        value, validate=True
    )

    assert len(decoded) == 16
    return decoded.hex()

ledger = ROOT / "frozen-documentary-references.json"
package = ROOT / "documentary-package"

if ledger.exists() or package.exists():
    raise SystemExit(
        "Existing documentary evidence preserved."
    )

provenance = HOLDOUT / "provenance"

plan_path = provenance / "selection-plan.json"
lock_path = provenance / "selection-lock.json"
acquisition_path = provenance / "acquisition-report.json"

inputs_path = HOLDOUT / "blind/inputs.json"

metadata_path = (
    OLD / "provenance/loc-metadata.json"
)

manifest_path = (
    OLD / "provenance/loc-manifest.json"
)

protocol_path = (
    OLD / "experiment-32g/protocol-32g4.json"
)

selection_lock = read(lock_path)

print("=== VERIFY FROZEN SOURCE EVIDENCE ===",
      flush=True)

assert digest(protocol_path) == (
    "5bf6d9fc297ba33aadc2259f4f0abacb5"
    "f9ddb735e5472c12a392254587dc18b"
)

assert digest(inputs_path) == (
    "6bcf918eab170c639ae1295a9ae4a5592"
    "4247585f6b488fe0b16ef0de0"
)

assert digest(plan_path) == (
    selection_lock["selection_plan_sha256"]
)

assert digest(metadata_path) == (
    selection_lock["metadata_sha256"]
)

assert digest(manifest_path) == (
    selection_lock["manifest_sha256"]
)

assert digest(protocol_path) == (
    selection_lock["protocol_sha256"]
)

selected = read(plan_path)
acquired = read(acquisition_path)
inputs = read(inputs_path)

assert len(selected) == len(acquired) == len(inputs) == 200

expected = {
    f"G{i:03d}" for i in range(1, 201)
}

plans = {r["id"]: r for r in selected}
audio = {r["id"]: r for r in inputs}
acquisition = {r["id"]: r for r in acquired}

assert set(plans) == set(audio) == set(acquisition) == expected

metadata = {
    item_key(r["Id"]): r
    for r in records(read(metadata_path))
    if r.get("Id")
}

archives = {
    item_key(r["item_id"]): r
    for r in records(read(manifest_path))
}

assert len({
    item_key(r["item_id"])
    for r in selected
}) == 200

assert len({
    r["matrix"] for r in selected
}) == 200

assert len({
    r["original_sha256"] for r in acquired
}) == 200

assert len({
    r["pcm_sha256"] for r in acquired
}) == 200

print("Frozen provenance integrity: PASS")
print("Recordings:", len(selected))

vocal_role = re.compile(
    r"\b(vocal(?:ist|s| group)?|singer|"
    r"soprano|mezzo-soprano|contralto|"
    r"tenor|baritone|bass vocalist|"
    r"narrator|reciter|speaker|"
    r"chorus|choir)\b",
    re.IGNORECASE
)

instrument_role = re.compile(
    r"\b(instrumentalist|piano|pianist|"
    r"violin|violinist|cello|cellist|"
    r"orchestra|band|cornet|trumpet|"
    r"clarinet|flute|trombone|"
    r"saxophone|guitar|banjo|"
    r"accordion|organ|mandolin)\b",
    re.IGNORECASE
)

vocal_description = re.compile(
    r"\b(vocal solo|vocal duet|vocal group|"
    r"vocal quartet|vocal trio|"
    r"spoken word|recitation|"
    r"singing|sung by|with vocals)\b",
    re.IGNORECASE
)

rows = []
failures = []

print("\n=== DOCUMENTARY RECORDING AUDIT ===",
      flush=True)

for count, rid in enumerate(sorted(expected), 1):
    p = plans[rid]
    a = acquisition[rid]
    b = audio[rid]

    row = {
        "id": rid,
        "reference_label": "uncertain",
        "original_sha256": a["original_sha256"],
        "mono_sha256": b["mono_sha256"],
        "stereo_sha256": b["stereo_sha256"],
        "item_id": p["item_id"],
        "matrix": p["matrix"],
        "source_url": p["source_url"],
        "source": "LOC National Jukebox archived metadata",
        "evidence_status": "unverified"
    }

    try:
        key = item_key(p["item_id"])

        m = metadata[key]
        archive = archives[key]

        assert item_key(a["item_id"]) == key

        assert p["title"] == m["Title"]
        assert p["matrix"] == m[
            "Recording_matrix_number"
        ]

        assert a["matrix"] == p["matrix"]

        assert p["archive"] == archive
        assert a["archive"] == archive

        assert a["archive_md5_verified"]
        assert a["archive_size_verified"]

        original = (
            HOLDOUT / "originals" / f"{rid}.mp3"
        )

        mono = Path(b["mono_audio"])
        stereo = Path(b["stereo_audio"])

        assert original.stat().st_size == int(
            archive["size"]
        )

        assert digest(original, "md5") == (
            archive_md5(archive["md5"])
        )

        assert digest(original) == (
            a["original_sha256"]
        )

        assert a["mono_sha256"] == b["mono_sha256"]
        assert a["stereo_sha256"] == b["stereo_sha256"]

        assert digest(mono) == b["mono_sha256"]
        assert digest(stereo) == b["stereo_sha256"]

        source_type = str(
            m.get("Audio_type", "")
        ).strip().lower()

        contributors = m.get("Contributors", [])

        roles = [
            str(c.get("Role", ""))
            for c in contributors
            if isinstance(c, dict)
        ]

        description = m.get("Description", [])

        role_text = " ".join(roles)
        description_text = json.dumps(description)

        vocal_support = bool(
            vocal_role.search(role_text)
            or vocal_description.search(
                description_text
            )
        )

        instrument_support = bool(
            instrument_role.search(role_text)
        )

        conflict = (
            source_type == "instrumental"
            and vocal_support
        )

        row.update({
            "catalog_audio_type": source_type,
            "contributor_roles": roles,
            "description": description,
            "vocal_role_or_description_support":
                vocal_support,
            "instrument_role_support":
                instrument_support,
            "conflicting_vocal_evidence": conflict,
            "archive_identity_verified": True,
            "audio_hashes_verified": True,
            "catalog_source_consistent":
                source_type == p["label"]
        })

        if source_type != p["label"]:
            row["evidence_status"] = (
                "catalog_disagreement"
            )

        elif conflict:
            row["evidence_status"] = (
                "conflicting_documentary_evidence"
            )

        elif source_type in (
            "instrumental", "vocal"
        ):
            row["reference_label"] = source_type

            if (
                source_type == "vocal"
                and vocal_support
            ):
                row["evidence_status"] = (
                    "catalog_plus_vocal_details"
                )

            elif (
                source_type == "instrumental"
                and instrument_support
            ):
                row["evidence_status"] = (
                    "catalog_plus_instrument_details"
                )

            else:
                row["evidence_status"] = (
                    "catalog_type_only"
                )

        else:
            row["evidence_status"] = (
                "missing_explicit_audio_type"
            )

    except Exception as exc:
        row["reference_label"] = "uncertain"
        row["evidence_status"] = (
            "provenance_verification_failure"
        )

        failures.append({
            "id": rid,
            "error_type": type(exc).__name__
        })

    rows.append(row)

    print(
        f"[{count}/200] {rid}: "
        f'{row["reference_label"]} '
        f'({row["evidence_status"]})',
        flush=True
    )

assert len(rows) == 200

now = datetime.datetime.now(
    datetime.timezone.utc
).isoformat()

save(ledger, {
    "experiment": "32G4C-DOC",
    "revision": 1,
    "frozen_at": now,
    "reference_method":
        "Automated archived LOC documentary audit",
    "reference_independent_of_classifier": True,
    "selection_catalog_reused": True,
    "independent_second_catalog_consulted": False,
    "blind_predictions_read": False,
    "human_labels_read_or_modified": False,
    "references": rows
})

counts = Counter(
    r["reference_label"] for r in rows
)

statuses = Counter(
    r["evidence_status"] for r in rows
)

package.mkdir()

report = package / "report.json"

save(report, {
    "experiment": "32G4C-DOC",
    "revision": 1,
    "recorded_at": now,
    "recordings_examined": 200,
    "reference_counts": dict(counts),
    "evidence_status_counts": dict(statuses),
    "provenance_failures": len(failures),
    "frozen_ledger_sha256": digest(ledger),
    "metadata_sha256": digest(metadata_path),
    "archive_manifest_sha256": digest(manifest_path),
    "selection_plan_sha256": digest(plan_path),
    "acquisition_report_sha256": digest(
        acquisition_path
    ),
    "blind_inputs_sha256": digest(inputs_path),
    "classifier_protocol_sha256": digest(
        protocol_path
    ),
    "runner_sha256": digest(__file__),
    "blind_predictions_read": False,
    "original_listening_protocol_modified": False,
    "existing_human_labels_modified": False,
    "independent_second_catalog_consulted": False,
    "network_requests": 0,
    "gpu_used": False,
    "reference_independent_of_classifier": True,
    "selection_catalog_reused": True,
    "classifier_scored": False,
    "production_certified": False
})

save(package / "failures.json", failures)

script = package / "verify-documentary.py"

script.write_bytes(
    Path(__file__).read_bytes()
)

save(package / "manifest.json", {
    "schema_version": 1,
    "project": "broadcast-station",
    "experiment_id": "32G4C-DOC",
    "revision": 1,
    "scientific_status":
        "incomplete" if counts.get("uncertain", 0)
        else "executed",
    "evidence_class": "retrospective",
    "source": {
        "repository_id": 1471026644,
        "commit":
            "0bec6fd22994d4a6727a4714e7308a97d87006e1",
        "commit_context":
            "Verified historical application baseline only."
    },
    "privacy": "private-research",
    "original_date": now[:10],
    "sync_status": "pending",
    "application_update": {
        "status": "pending",
        "reason":
            "Documentary holdout audit; scoring pending."
    },
    "files": [{
        "path": p.name,
        "sha256": digest(p),
        "source_path": str(p),
        "source_mtime_ns": p.stat().st_mtime_ns
    } for p in (
        report,
        package / "failures.json",
        script
    )]
})

print("\n=== DOCUMENTARY VERIFICATION RESULTS ===")
print(report.read_text())
