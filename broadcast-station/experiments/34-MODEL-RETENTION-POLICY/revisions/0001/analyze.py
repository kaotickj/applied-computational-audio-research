import datetime
import hashlib
import json
import math
import statistics
import shutil
from pathlib import Path
from collections import Counter

HOME = Path.home()
ROOT = Path(__file__).resolve().parent

MODERN = HOME / "instrumental-validation-exp32h"
EXP33 = HOME / "instrumental-validation-exp33"
HIST = HOME / "instrumental-validation-exp32g4"

NOW = datetime.datetime.now(
    datetime.timezone.utc
).isoformat()

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )

def verified(path, expected):
    actual = sha(path)

    assert actual == expected, (
        f"Integrity failure: {path.name}\n"
        f"Expected: {expected}\nActual: {actual}"
    )

    return read(path)

def indexed(rows):
    result = {r["id"]: r for r in rows}
    assert len(result) == len(rows)
    return result

def package(experiment, report, evidence_class, files=()):
    dest = ROOT / experiment

    if dest.exists():
        assert (dest / "manifest.json").is_file()
        print("Existing package preserved:", experiment)
        return

    dest.mkdir()

    report_path = dest / "report.json"
    save(report_path, report)

    script = dest / "analyze.py"
    script.write_bytes(Path(__file__).read_bytes())

    evidence = [report_path, script]

    for source in files:
        target = dest / source.name
        target.write_bytes(source.read_bytes())
        evidence.append(target)

    save(dest / "manifest.json", {
        "schema_version": 1,
        "project": "broadcast-station",
        "experiment_id": experiment,
        "revision": 1,
        "scientific_status": "executed",
        "evidence_class": evidence_class,
        "source": {
            "repository_id": 1471026644,
            "commit":
                "0bec6fd22994d4a6727a4714e7308a97d87006e1",
            "commit_context":
                "Verified historical application baseline only."
        },
        "privacy": "private-research",
        "original_date": NOW[:10],
        "sync_status": "pending",
        "application_update": {
            "status": "pending",
            "reason":
                "Research evidence; application integration pending."
        },
        "files": [{
            "path": p.name,
            "sha256": sha(p),
            "source_path": str(p),
            "source_mtime_ns": p.stat().st_mtime_ns
        } for p in evidence]
    })

    print(json.dumps(report, indent=2))

def validate_prediction(p, ref):
    assert p["original_sha256"] == ref["mono_sha256"]

    for key in (
        "baseline32f", "prediction32g3", "abstained"
    ):
        assert type(p[key]) is bool

    assert p["prediction32g3"] == (
        p["prediction"] == "instrumental_candidate"
    )

    if p["abstained"]:
        assert not p["prediction32g3"]
        assert not p["baseline32f"]

def score(ids, refs, preds, field):
    counts = Counter({
        "instrumentals_detected": 0,
        "instrumentals_retained": 0,
        "vocals_preserved": 0,
        "vocals_suppressed": 0,
        "abstentions": 0
    })

    for rid in ids:
        truth = refs[rid]["reference_label"]
        pred = preds[rid][field]

        assert truth in ("vocal", "instrumental")

        counts["abstentions"] += int(
            preds[rid]["abstained"]
        )

        if truth == "instrumental":
            key = (
                "instrumentals_detected" if pred
                else "instrumentals_retained"
            )
        else:
            key = (
                "vocals_suppressed" if pred
                else "vocals_preserved"
            )

        counts[key] += 1

    tp = counts["instrumentals_detected"]
    fn = counts["instrumentals_retained"]
    tn = counts["vocals_preserved"]
    fp = counts["vocals_suppressed"]

    def ratio(a, b):
        return a / b if b else None

    return {
        "recordings": len(ids),
        **dict(counts),
        "accuracy": ratio(tp + tn, len(ids)),
        "instrumental_recall": ratio(tp, tp + fn),
        "vocal_suppression_rate": ratio(fp, fp + tn),
        "instrumental_precision": ratio(tp, tp + fp)
    }

print("=== 33C: MODERN COMPARATIVE EVALUATION ===")

modern_refs_path = (
    EXP33 / "stage-33b/frozen-reference-ledger.json"
)

modern_preds_path = (
    MODERN / "stage-32h3/experiment-32h3a/blind-results.json"
)

modern_refs_doc = verified(
    modern_refs_path,
    "d2fe88442453b3edc4de38bdc42f93bc29cb62f479fee75e63fd0817fa22dbb4"
)

modern_preds_doc = verified(
    modern_preds_path,
    "54f97a6b92e5003e16cac877bd559718114fb0264584e56648dbfd1fd965a2bd"
)

assert modern_refs_doc[
    "individual_classifier_predictions_consulted"
] is False

assert modern_refs_doc[
    "individual_asr_results_consulted"
] is False

assert modern_preds_doc["ground_truth_consulted"] is False
assert modern_preds_doc["status"] == "completed"

refs = indexed(modern_refs_doc["references"])
preds = indexed(modern_preds_doc["results"])

assert len(refs) == 20
assert len(preds) == 48
assert set(refs).issubset(preds)

for rid, ref in refs.items():
    validate_prediction(preds[rid], ref)

primary = sorted(
    rid for rid, r in refs.items()
    if r["reference_tier"] ==
       "single_corroborated_documentary"
)

extended = sorted(
    rid for rid, r in refs.items()
    if r["reference_label"] in ("vocal", "instrumental")
)

assert len(primary) == 9
assert len(extended) == 12

# Read only recognition availability, not lyric text
# beyond checking whether it is empty.

asr_root = MODERN / "stage-32h4a-r2/local-results"

inputs = verified(
    MODERN / "stage-32h3/blind/inputs.json",
    "b922953f8b1c9506badf7fb03e0db90305e9d74a53ff980d40cdb26bb9bb0eb6"
)

inputs = indexed(inputs)

assert set(inputs) == set(preds)

models = {
    "qwen":
        "handy-computer/Qwen3-ASR-1.7B-gguf/"
        "Qwen3-ASR-1.7B-Q8_0.gguf",
    "cohere":
        "handy-computer/cohere-transcribe-03-2026-gguf/"
        "cohere-transcribe-03-2026-Q8_0.gguf"
}

asr = {}
receipt_index = []
all_counts = Counter()

for rid in sorted(inputs):
    asr[rid] = {}

    for engine, model in models.items():
        directory = asr_root / rid / engine

        success = directory / "result.json"
        failure = directory / "failure.json"

        assert success.is_file() != failure.is_file()

        path = success if success.is_file() else failure
        record = read(path)

        assert record["id"] == rid
        assert record["engine"] == engine
        assert record["requested_model"] == model
        assert record["audio_sha256"] == (
            inputs[rid]["mono_sha256"]
        )

        if path == failure:
            assert record["decoder_status"] == 19
            status = "repetition_failure"
        else:
            text = record["recognition"]["text"]
            assert isinstance(text, str)

            status = (
                "nonempty" if text.strip() else "empty"
            )

        asr[rid][engine] = status
        all_counts[f"{engine}:{status}"] += 1

        receipt_index.append({
            "id": rid,
            "engine": engine,
            "sha256": sha(path)
        })

assert dict(all_counts) == {
    "qwen:nonempty": 23,
    "qwen:empty": 7,
    "qwen:repetition_failure": 18,
    "cohere:nonempty": 16,
    "cohere:repetition_failure": 32
}

receipt_path = ROOT / "local-asr-audit-index.json"

if receipt_path.exists():
    assert read(receipt_path) == receipt_index
else:
    save(receipt_path, receipt_index)

asr_comparison = {}

for tier, ids in (
    ("primary", primary),
    ("extended", extended)
):
    counts = Counter()

    for rid in ids:
        label = refs[rid]["reference_label"]

        for engine, status in asr[rid].items():
            counts[f"{label}:{engine}:{status}"] += 1

    asr_comparison[tier] = dict(counts)

package("33C-MODERN-COMPARATIVE-EVALUATION", {
    "experiment": "33C",
    "recorded_at": NOW,
    "reference_ledger_sha256": sha(modern_refs_path),
    "prediction_sha256": sha(modern_preds_path),
    "local_asr_audit_index_sha256": sha(receipt_path),
    "asr_receipts_checked": 96,
    "asr_aggregate_counts_match_committed_report": True,
    "primary_reference_results": {
        "baseline32f": score(
            primary, refs, preds, "baseline32f"
        ),
        "candidate32g3": score(
            primary, refs, preds, "prediction32g3"
        )
    },
    "extended_reference_results": {
        "baseline32f": score(
            extended, refs, preds, "baseline32f"
        ),
        "candidate32g3": score(
            extended, refs, preds, "prediction32g3"
        )
    },
    "asr_availability_by_reference": asr_comparison,
    "unresolved_commercial_recordings": 8,
    "private_recordings_without_references": 28,
    "asr_lexical_accuracy_measured": False,
    "individual_predictions_exported": False,
    "lyrics_exported": False,
    "thresholds_changed": False,
    "gpu_used": False,
    "production_certified": False
}, "retrospective")

print("\n=== 34A: HISTORICAL ERROR ANALYSIS ===")

hist_refs_path = (
    HIST / "experiment-32g4c-doc/"
    "frozen-documentary-references.json"
)

hist_preds_path = (
    HIST / "experiment-32g4b/blind-results.json"
)

refs = indexed(verified(
    hist_refs_path,
    "9c1353d47f59b754f0af52236df1a30a392a069dc50c330cea18d4a1e3155b96"
)["references"])

preds = indexed(verified(
    hist_preds_path,
    "8d52f2c957f00a58fe4ae62d929147ae904cd3fadff56bb08facf0dbc2999a9f"
)["results"])

assert len(refs) == len(preds) == 200
assert set(refs) == set(preds)

def finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )

groups = {}
reasons = Counter()
errors = []
abstentions = Counter()

for rid in sorted(refs):
    r = refs[rid]
    p = preds[rid]

    validate_prediction(p, r)

    label = r["reference_label"]
    predicted = p["prediction32g3"]

    group = (
        "instrumental_detected" if predicted
        else "instrumental_missed"
    ) if label == "instrumental" else (
        "vocal_suppressed" if predicted
        else "vocal_preserved"
    )

    groups.setdefault(group, []).append(p)

    energy = p["energy_db"]
    activity = p["activity_fraction"]
    pitch = p["pitch_change_median_semitones"]
    coverage = p["yamnet_positive_fraction"]

    flags = {
        "missing_or_invalid_pitch": not finite(pitch),
        "invalid_energy": not finite(energy),
        "invalid_activity": (
            not finite(activity) or not 0 <= activity <= 1
        ),
        "energy_below_minus6":
            finite(energy) and energy < -6,
        "activity_below_075":
            finite(activity) and activity < 0.75,
        "yamnet_vocal_positive": p["yamnet_vocal"],
        "coverage_below_002":
            finite(coverage) and coverage < 0.02,
        "pitch_change_below_010":
            finite(pitch) and pitch < 0.10,
        "energy_below_minus2":
            finite(energy) and energy < -2,
        "baseline_triggered": p["baseline32f"],
        "additional_branch_triggered":
            p["additional_branch"],
        "abstained": p["abstained"]
    }

    if p["abstained"]:
        abstentions[group] += 1

    if group in (
        "instrumental_missed", "vocal_suppressed"
    ):
        for key, value in flags.items():
            if value:
                reasons[f"{group}:{key}"] += 1

        errors.append({
            "id": rid,
            "reference_label": label,
            "error_group": group,
            "evidence_status": r["evidence_status"],
            "energy_db": energy,
            "activity_fraction": activity,
            "pitch_change_median": pitch,
            "yamnet_positive_fraction": coverage,
            "flags": flags
        })

assert {k: len(v) for k, v in groups.items()} == {
    "instrumental_detected": 88,
    "instrumental_missed": 12,
    "vocal_preserved": 99,
    "vocal_suppressed": 1
}

assert len(errors) == 13
assert sum(abstentions.values()) == 7

# Preserve individual errors locally.
# Only aggregated diagnostics enter the repository.

error_path = ROOT / "local-historical-error-analysis.json"

if error_path.exists():
    assert read(error_path) == errors
else:
    save(error_path, errors)

def summarize(values):
    values = [v for v in values if finite(v)]

    if not values:
        return {"valid_values": 0}

    return {
        "valid_values": len(values),
        "minimum": min(values),
        "median": statistics.median(values),
        "maximum": max(values)
    }

feature_summary = {}

for group, rows in groups.items():
    feature_summary[group] = {
        key: summarize([r[key] for r in rows])
        for key in (
            "energy_db",
            "activity_fraction",
            "pitch_change_median_semitones",
            "yamnet_positive_fraction"
        )
    }

    feature_summary[group]["yamnet_positive_count"] = sum(
        bool(r["yamnet_vocal"]) for r in rows
    )

package("34A-HISTORICAL-ERROR-ANALYSIS", {
    "experiment": "34A",
    "recorded_at": NOW,
    "reference_sha256": sha(hist_refs_path),
    "prediction_sha256": sha(hist_preds_path),
    "local_error_details_sha256": sha(error_path),
    "classification_groups": {
        k: len(v) for k, v in groups.items()
    },
    "abstentions_by_outcome": dict(abstentions),
    "error_feature_flags": dict(reasons),
    "feature_distributions": feature_summary,
    "error_flags_may_overlap": True,
    "error_flags_prove_causation": False,
    "historical_holdout_used_for_error_analysis": True,
    "fresh_holdout_required_for_revised_classifier": True,
    "thresholds_changed": False,
    "individual_errors_exported": False,
    "human_labels_modified": False,
    "gpu_used": False,
    "production_certified": False
}, "retrospective")

print("\n=== LAND OF MISFIT MODELS POLICY ===")

policy = ROOT / "model-retention-policy.md"

policy_text = """# Land of Misfit Models

Owner-approved research policy, 2026-11-25.

- Permanent retention of every downloaded model.
- Preserve failed models and alternative variants.
- Preserve weights, configurations, documentation,
  licenses, provenance and checksums.
- Failed qualification is task-specific, not grounds
  for deleting a model.
- No automated eviction or model cache cleanup.
- Internal Debian ext4 storage only for new acquisitions.
- All external drives are read-only; never remount writable.
- Maintain at least 300 GiB available on the destination
  filesystem after download and temporary working storage.
- Determine model sizes, dependencies, temporary space
  and existing copies before downloading.
- Unknown size or insufficient storage blocks acquisition.
- Never delete existing models to accommodate new models.
- Relocation requires owner approval and integrity checks.
- Record both positive and negative benchmark findings.
- Production deployment requires separate qualification.
"""

if policy.exists():
    assert policy.read_text() == policy_text
else:
    policy.write_text(policy_text)

space = shutil.disk_usage(HOME)

package("34-MODEL-RETENTION-POLICY", {
    "experiment": "34-MODEL-RETENTION-POLICY",
    "recorded_at": NOW,
    "owner_approved": True,
    "permanent_retention": True,
    "external_drives_read_only": True,
    "protected_reserve_gib": 300,
    "available_internal_gib":
        round(space.free / 2**30, 2),
    "model_download_preflight_required": True,
    "models_downloaded": 0,
    "models_deleted": 0,
    "application_enforcement_implemented": False,
    "production_certified": False
}, "protocol", [policy])
