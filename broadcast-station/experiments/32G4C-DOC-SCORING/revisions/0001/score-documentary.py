import datetime
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOLDOUT = ROOT.parent

REFERENCES = ROOT / "frozen-documentary-references.json"
PREDICTIONS = HOLDOUT / "experiment-32g4b/blind-results.json"
PACKAGE = ROOT / "scoring-package"

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )

assert sha(REFERENCES) == (
    "9c1353d47f59b754f0af52236df1a30a392a069dc50c330cea18d4a1e3155b96"
)

assert sha(PREDICTIONS) == (
    "8d52f2c957f00a58fe4ae62d929147ae904cd3fadff56bb08facf0dbc2999a9f"
)

print("Frozen reference integrity: PASS")
print("Sealed prediction integrity: PASS")

if PACKAGE.exists():
    print("Existing scoring package preserved.")
    raise SystemExit(0)

reference = read(REFERENCES)
predictions = read(PREDICTIONS)

assert reference["blind_predictions_read"] is False
assert predictions["ground_truth_consulted"] is False
assert predictions["status"] == "completed"

refs = {
    r["id"]: r for r in reference["references"]
}

preds = {
    r["id"]: r for r in predictions["results"]
}

assert len(reference["references"]) == 200
assert len(predictions["results"]) == 200
assert len(refs) == len(preds) == 200
assert set(refs) == set(preds)

assert Counter(
    r["reference_label"] for r in refs.values()
) == {"instrumental": 100, "vocal": 100}

for rid, ref in refs.items():
    p = preds[rid]

    assert p["original_sha256"] == ref["mono_sha256"]
    assert ref["archive_identity_verified"] is True
    assert ref["audio_hashes_verified"] is True

    assert type(p["baseline32f"]) is bool
    assert type(p["prediction32g3"]) is bool
    assert type(p["abstained"]) is bool

    assert p["prediction32g3"] == (
        p["prediction"] == "instrumental_candidate"
    )

    if p["abstained"]:
        assert not p["prediction32g3"]
        assert not p["baseline32f"]

print("Recording identity linkage: PASS")

def ratio(n, d):
    return n / d if d else None

def wilson(n, d):
    if not d:
        return None

    z = 1.959963984540054
    p = n / d
    denominator = 1 + z*z/d

    center = (p + z*z/(2*d)) / denominator

    radius = (
        z * math.sqrt(
            p*(1-p)/d + z*z/(4*d*d)
        ) / denominator
    )

    return [
        max(0, center-radius),
        min(1, center+radius)
    ]

def score(ids, field):
    tp = tn = fp = fn = abstained = 0

    for rid in ids:
        expected = (
            refs[rid]["reference_label"] == "instrumental"
        )

        predicted = preds[rid][field]

        abstained += int(preds[rid]["abstained"])

        if expected and predicted:
            tp += 1
        elif expected:
            fn += 1
        elif predicted:
            fp += 1
        else:
            tn += 1

    total = tp + tn + fp + fn

    return {
        "recordings": total,
        "instrumentals_detected": tp,
        "instrumentals_retained": fn,
        "vocals_preserved": tn,
        "vocals_incorrectly_suppressed": fp,
        "abstentions": abstained,
        "accuracy": ratio(tp+tn, total),
        "instrumental_recall": ratio(tp, tp+fn),
        "instrumental_precision": ratio(tp, tp+fp),
        "vocal_preservation_rate": ratio(tn, tn+fp),
        "vocal_suppression_rate": ratio(fp, tn+fp),
        "instrumental_recall_95pct_ci":
            wilson(tp, tp+fn),
        "vocal_suppression_95pct_ci":
            wilson(fp, tn+fp)
    }

all_ids = sorted(refs)

supported_ids = [
    rid for rid in all_ids
    if refs[rid]["evidence_status"] in (
        "catalog_plus_vocal_details",
        "catalog_plus_instrument_details"
    )
]

assert len(supported_ids) == 136

baseline = score(all_ids, "baseline32f")
candidate = score(all_ids, "prediction32g3")

supported_baseline = score(
    supported_ids, "baseline32f"
)

supported_candidate = score(
    supported_ids, "prediction32g3"
)

transitions = Counter()

for rid in all_ids:
    truth = refs[rid]["reference_label"] == "instrumental"

    old_correct = preds[rid]["baseline32f"] == truth
    new_correct = preds[rid]["prediction32g3"] == truth

    if old_correct and new_correct:
        transitions["both_correct"] += 1
    elif old_correct:
        transitions["regressed"] += 1
    elif new_correct:
        transitions["improved"] += 1
    else:
        transitions["both_incorrect"] += 1

gate_passed = (
    candidate["instrumentals_detected"] >= 98
    and candidate["vocals_incorrectly_suppressed"] == 0
)

now = datetime.datetime.now(
    datetime.timezone.utc
).isoformat()

report_data = {
    "experiment": "32G4C-DOC-SCORING",
    "revision": 1,
    "recorded_at": now,
    "reference_method": "Frozen LOC documentary reference",
    "reference_ledger_sha256": sha(REFERENCES),
    "blind_predictions_sha256": sha(PREDICTIONS),
    "runner_sha256": sha(__file__),
    "recordings": 200,
    "baseline_32f": baseline,
    "candidate_32g3": candidate,
    "paired_classifier_transitions": dict(transitions),
    "supporting_documentary_details_subset": {
        "recordings": len(supported_ids),
        "baseline_32f": supported_baseline,
        "candidate_32g3": supported_candidate
    },
    "qualification_targets": {
        "minimum_instrumentals_detected": 98,
        "maximum_vocals_suppressed": 0
    },
    "catalog_based_gate_passed": gate_passed,
    "thresholds_changed": False,
    "reference_independent_of_classifier": True,
    "selection_catalog_reused": True,
    "independent_second_catalog_consulted": False,
    "original_listening_protocol_completed": False,
    "existing_human_labels_modified": False,
    "individual_predictions_exported": False,
    "reference_labels_exported": False,
    "additional_gpu_inference": False,
    "modern_music_validation_completed": False,
    "production_certified": False
}

PACKAGE.mkdir()

report = PACKAGE / "report.json"
save(report, report_data)

script = PACKAGE / "score-documentary.py"
script.write_bytes(Path(__file__).read_bytes())

save(PACKAGE / "manifest.json", {
    "schema_version": 1,
    "project": "broadcast-station",
    "experiment_id": "32G4C-DOC-SCORING",
    "revision": 1,
    "scientific_status": "executed",
    "evidence_class": "retrospective",
    "source": {
        "repository_id": 1471026644,
        "commit":
            "0bec6fd22994d4a6727a4714e7308a97d87006e1",
        "commit_context":
            "Verified historical application baseline only."
    },
    "original_date": now[:10],
    "privacy": "private-research",
    "application_update": {
        "status": "pending",
        "reason":
            "Historical documentary evaluation; production qualification and application integration pending."
    },
    "sync_status": "pending",
    "files": [{
        "path": p.name,
        "sha256": sha(p),
        "source_path": str(p),
        "source_mtime_ns": p.stat().st_mtime_ns
    } for p in (report, script)]
})

print("\n=== HISTORICAL HOLDOUT RESULTS ===")
print(report.read_text())
