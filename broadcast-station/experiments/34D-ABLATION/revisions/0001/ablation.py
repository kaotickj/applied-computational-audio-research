import datetime
import hashlib
import itertools
import json
import math
import shutil
import statistics
from collections import Counter
from pathlib import Path

HOME = Path.home()
PACKAGE = Path(__file__).resolve().parent
RESEARCH = PACKAGE.parent
BENCH = RESEARCH / "34B-benchmark"
FUSION = RESEARCH / "34C-fusion"

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def verify(path, digest):
    assert sha(path) == digest, str(path)
    return read(path)

def locate(directory, pattern, digest):
    matches = [
        p for p in directory.glob(pattern)
        if sha(p) == digest
    ]
    assert matches, (directory, pattern)
    return matches[0]

def save(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")

now = datetime.datetime.now(
    datetime.timezone.utc
).isoformat()

report = {
    "experiment": "34D-ABLATION",
    "revision": int(PACKAGE.name.rsplit("-", 1)[1]),
    "recorded_at": now,
    "development_data_only": True,
    "threshold_selection_finalized": False,
    "new_inference_performed": False,
    "gpu_requested": False,
    "models_deleted": 0,
    "external_drives_modified": False,
    "individual_predictions_exported": False,
    "production_certified": False,
    "completed": False
}

try:
    assert shutil.disk_usage(PACKAGE).free >= 305 * 2**30

    index_hash = (
        "28fd1592cbb2bc3237c0c5c1c2f54f342"
        "f888fe68e7e4043e577a899cfffac60"
    )

    sweep_hash = (
        "58e60e47c60cee71512ee8746b903ea343"
        "c9ebba1dc867b8dd1223b395a9a7cd"
    )

    index = read(locate(
        BENCH, "local-index-*.json", index_hash
    ))

    sweep = read(locate(
        FUSION, "local-sweep-*.json", sweep_hash
    ))

    assert len(index) == 992
    assert len(sweep) == 8405

    features = {}

    for entry in index:
        path = (
            BENCH / "local-results"
            / entry["model"] / entry["cohort"]
            / entry["id"] / entry["route"]
            / "result.json"
        )

        r = verify(path, entry["result_sha256"])

        for field in (
            "model", "cohort", "id", "route",
            "audio_sha256", "model_sha256",
            "configuration_sha256"
        ):
            assert r[field] == entry[field]

        w = r["window_scores"]

        assert len(w) == r["windows"] and w
        assert all(
            len(x) == 2 and all(
                math.isfinite(v) and 0 <= v <= 1
                for v in x
            )
            for x in w
        )

        key = (
            r["cohort"], r["id"],
            r["model"], r["route"]
        )
        assert key not in features

        features[key] = {
            "margin":
                statistics.fmean(x[0] for x in w)
                - statistics.fmean(x[1] for x in w),
            "coverage":
                sum(x[1] >= 0.5 for x in w) / len(w),
            "audio_sha256": r["audio_sha256"]
        }

    assert len(features) == 992

    historical = verify(
        HOME / "instrumental-validation-exp32g4"
        / "experiment-32g4c-doc"
        / "frozen-documentary-references.json",
        "9c1353d47f59b754f0af52236df1a30a392a069dc50c330cea18d4a1e3155b96"
    )["references"]

    modern = verify(
        HOME / "instrumental-validation-exp33"
        / "stage-33b/frozen-reference-ledger.json",
        "d2fe88442453b3edc4de38bdc42f93bc29cb62f479fee75e63fd0817fa22dbb4"
    )["references"]

    rows = []

    for cohort, refs in (
        ("historical", historical),
        ("modern", modern)
    ):
        for ref in refs:
            label = ref["reference_label"]

            if label not in ("instrumental", "vocal"):
                continue

            key = (cohort, ref["id"])

            m = features[key + ("musicnn", "original")]
            v = features[key + ("vggish", "vocal_stem")]

            assert m["audio_sha256"] == ref["mono_sha256"]

            rows.append({
                "cohort": cohort,
                "id": ref["id"],
                "label": label,
                "m": m["margin"],
                "v": v["margin"],
                "coverage": m["coverage"]
            })

    assert Counter(
        (r["cohort"], r["label"]) for r in rows
    ) == {
        ("historical", "instrumental"): 100,
        ("historical", "vocal"): 100,
        ("modern", "instrumental"): 1,
        ("modern", "vocal"): 11
    }

    def evaluate(decisions):
        counts = Counter()

        for r, detected in zip(rows, decisions):
            counts[
                r["cohort"], r["label"], bool(detected)
            ] += 1

        return {
            "historical_detected":
                counts["historical", "instrumental", True],
            "historical_suppressed":
                counts["historical", "vocal", True],
            "modern_detected":
                counts["modern", "instrumental", True],
            "modern_suppressed":
                counts["modern", "vocal", True]
        }

    def safe(result):
        return (
            result["historical_suppressed"] == 0
            and result["modern_suppressed"] == 0
        )

    def target(result):
        return (
            safe(result)
            and result["historical_detected"] >= 98
            and result["modern_detected"] == 1
        )

    print("=== SINGLE-DETECTOR ABLATION ===")

    single = []

    for field in ("m", "v"):
        for i in range(-20, 21):
            threshold = i / 100

            result = evaluate([
                r[field] > threshold for r in rows
            ])

            single.append({
                "detector": field,
                "threshold": threshold,
                **result
            })

    for field in ("m", "v"):
        candidates = [
            r for r in single
            if r["detector"] == field
            and safe(r)
            and r["modern_detected"] == 1
        ]

        candidates.sort(key=lambda r: (
            -r["historical_detected"],
            abs(r["threshold"])
        ))

        print(field, json.dumps(candidates[:3]))

    print("\n=== FUSION CONTRIBUTION ===")

    grid = {}
    successful = []
    signatures = set()
    contributions = Counter()

    for s in sweep:
        mt = s["musicnn_margin_threshold"]
        vt = s["vggish_margin_threshold"]
        ct = s["musicnn_voice_coverage_veto"]

        m = [r["m"] > mt for r in rows]

        decisions = [
            md or (
                r["v"] > vt
                and r["coverage"] < ct
            )
            for r, md in zip(rows, m)
        ]

        result = evaluate(decisions)

        assert result == {
            "historical_detected":
                s["historical"]["instrumentals_detected"],
            "historical_suppressed":
                s["historical"]["vocals_suppressed"],
            "modern_detected":
                s["modern_extended"]["instrumentals_detected"],
            "modern_suppressed":
                s["modern_extended"]["vocals_suppressed"]
        }

        key = (round(mt*100), round(vt*100), ct)

        assert key not in grid
        grid[key] = target(result)

        if not target(result):
            continue

        rescued = sum(
            d and not md
            for d, md in zip(decisions, m)
        )

        contributions[str(rescued)] += 1
        signatures.add(bytes(decisions))

        successful.append({
            "key": key,
            "musicnn_alone": evaluate(m),
            "vggish_additional_detections": rescued,
            **result
        })

    assert len(successful) == 708

    print("Successful configurations:", len(successful))
    print("Distinct decision patterns:", len(signatures))
    print("VGGish contribution distribution:",
          dict(contributions))

    print("\n=== THRESHOLD STABILITY ===")

    # A complete 3x3 margin neighborhood must meet
    # the target at the same coverage threshold.

    for s in successful:
        mi, vi, ct = s["key"]

        neighbors = [
            (mi+di, vi+dj, ct)
            for di, dj in itertools.product(
                (-1, 0, 1), repeat=2
            )
        ]

        s["stable_3x3_margin_region"] = all(
            grid.get(k, False) for k in neighbors
        )

    stable = [
        s for s in successful
        if s["stable_3x3_margin_region"]
    ]

    stable.sort(key=lambda s: (
        -s["historical_detected"],
        s["vggish_additional_detections"],
        abs(s["key"][0]) + abs(s["key"][1])
    ))

    print("Stable configurations:", len(stable))

    report.update({
        "verified_cached_results": len(features),
        "benchmark_index_sha256": index_hash,
        "fusion_sweep_sha256": sweep_hash,
        "single_detector_results": single,
        "single_detector_target_configurations": {
            field: sum(
                r["detector"] == field and target(r)
                for r in single
            )
            for field in ("m", "v")
        },
        "fusion_target_configurations": len(successful),
        "distinct_successful_decision_patterns":
            len(signatures),
        "vggish_contribution_distribution":
            dict(contributions),
        "stable_margin_configurations": len(stable),
        "representative_stable_candidates": stable[:10],
        "modern_processing_path_audit_completed": False,
        "fresh_holdout_required": True,
        "completed": True
    })

except Exception as exc:
    report["error"] = {
        "type": type(exc).__name__,
        "message": str(exc)
    }

evidence = PACKAGE / "report.json"
save(evidence, report)

save(PACKAGE / "manifest.json", {
    "schema_version": 1,
    "project": "broadcast-station",
    "experiment_id": "34D-ABLATION",
    "revision": report["revision"],
    "scientific_status":
        "executed" if report["completed"] else "incomplete",
    "evidence_class": "exploratory",
    "source": {
        "repository_id": 1471026644,
        "commit": "0bec6fd22994d4a6727a4714e7308a97d87006e1",
        "commit_context": "Historical application baseline only."
    },
    "original_date": now[:10],
    "privacy": "private-research",
    "sync_status": "pending",
    "application_update": {
        "status": "pending",
        "reason": "Development ablation; independent validation required."
    },
    "files": [{
        "path": p.name,
        "sha256": sha(p),
        "source_path": str(p),
        "source_mtime_ns": p.stat().st_mtime_ns
    } for p in (evidence, Path(__file__))]
})

print("\nAblation complete:", report["completed"])
if not report["completed"]:
    print(report.get("error"))
