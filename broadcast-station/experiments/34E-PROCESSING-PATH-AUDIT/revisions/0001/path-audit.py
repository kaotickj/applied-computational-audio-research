import ast
import datetime
import difflib
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path.home()
PACKAGE = Path(__file__).resolve().parent
RESEARCH = PACKAGE.parent
BENCH = RESEARCH / "34B-benchmark"

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def verify(path, digest):
    assert sha(path) == digest, str(path)
    return read(path)

def save(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")

def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)

def summarize(values):
    vals = sorted(x for x in values if finite(x))
    result = {
        "total": len(values),
        "valid": len(vals),
        "missing_or_invalid": len(values)-len(vals)
    }

    if vals:
        result.update({
            "minimum": vals[0],
            "median": statistics.median(vals),
            "maximum": vals[-1]
        })

    return result

now = datetime.datetime.now(
    datetime.timezone.utc
).isoformat()

report = {
    "experiment": "34E-PROCESSING-PATH-AUDIT",
    "revision": int(PACKAGE.name.rsplit("-",1)[1]),
    "recorded_at": now,
    "development_data_only": True,
    "new_inference_performed": False,
    "models_deleted": 0,
    "external_drives_modified": False,
    "individual_predictions_exported": False,
    "production_certified": False,
    "completed": False
}

try:
    datasets = {
        "historical": {
            "root": HOME / "instrumental-validation-exp32g4",
            "out": "experiment-32g4b",
            "count": 200,
            "inputs_sha256":
                "6bcf918eab170c639ae1295a9ae4a5592427f197125485f6b488fe0b16ef0de0",
            "predictions_sha256":
                "8d52f2c957f00a58fe4ae62d929147ae904cd3fadff56bb08facf0dbc2999a9f"
        },
        "modern": {
            "root": HOME /
                "instrumental-validation-exp32h/stage-32h3",
            "out": "experiment-32h3a",
            "count": 48,
            "inputs_sha256":
                "b922953f8b1c9506badf7fb03e0db90305e9d74a53ff980d40cdb26bb9bb0eb6",
            "predictions_sha256":
                "54f97a6b92e5003e16cac877bd559718114fb0264584e56648dbfd1fd965a2bd"
        }
    }

    index_hash = (
        "28fd1592cbb2bc3237c0c5c1c2f54f342"
        "f888fe68e7e4043e577a899cfffac60"
    )

    matches = [
        p for p in BENCH.glob("local-index-*.json")
        if sha(p) == index_hash
    ]

    assert matches

    index = read(matches[0])
    assert len(index) == 992

    cached = {}

    for entry in index:
        if entry["model"] != "musicnn":
            continue

        path = (
            BENCH / "local-results"
            / "musicnn" / entry["cohort"]
            / entry["id"] / entry["route"]
            / "result.json"
        )

        result = verify(path, entry["result_sha256"])

        key = (
            entry["cohort"], entry["id"], entry["route"]
        )

        assert key not in cached

        for field in (
            "cohort", "id", "route", "model",
            "audio_sha256", "configuration_sha256"
        ):
            assert result[field] == entry[field]

        cached[key] = result

    assert len(cached) == 496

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

    refs = {
        (cohort, r["id"]): r
        for cohort, records in (
            ("historical", historical),
            ("modern", modern)
        )
        for r in records
    }

    configurations = {}
    protocols = {}
    source_code = {}
    groups = defaultdict(list)
    provenance = Counter()

    for cohort, spec in datasets.items():
        root = spec["root"]
        out = root / spec["out"]

        inputs = {
            r["id"]: r for r in verify(
                root / "blind/inputs.json",
                spec["inputs_sha256"]
            )
        }

        predictions = verify(
            out / "blind-results.json",
            spec["predictions_sha256"]
        )

        separation = read(
            root / "experiment-32a-gpu/blind-results.json"
        )

        configurations[cohort] = separation["config"]
        protocols[cohort] = read(out / "protocol.json")

        clone = out / "separation-runner.py"

        assert sha(clone) == protocols[cohort][
            "adapted_gpu_runner_sha256"
        ]

        source_code[cohort] = clone.read_text()

        preds = {
            r["id"]: r for r in predictions["results"]
        }

        stems = {
            r["id"]: r for r in separation["results"]
        }

        assert len(inputs) == spec["count"]
        assert set(inputs) == set(preds) == set(stems)

        for rid, item in inputs.items():
            p = preds[rid]
            s = stems[rid]

            assert s["status"] == "completed"
            assert s["source_sha256"] == item["stereo_sha256"]
            assert p["original_sha256"] == item["mono_sha256"]
            assert p["stem_sha256"] == s["stem_16k_sha256"]

            # Verify the actual prepared audio files.
            assert sha(item["mono_audio"]) == item["mono_sha256"]
            assert sha(item["stereo_audio"]) == item["stereo_sha256"]
            assert sha(s["stem_16k_path"]) == p["stem_sha256"]

            original = cached[(cohort, rid, "original")]
            stem = cached[(cohort, rid, "vocal_stem")]

            assert original["audio_sha256"] == item["mono_sha256"]
            assert stem["audio_sha256"] == p["stem_sha256"]

            provenance[cohort] += 1

            reference = refs.get((cohort, rid), {})
            label = reference.get("reference_label", "unresolved")

            if reference:
                assert reference["mono_sha256"] == item["mono_sha256"]

            original_rms = original["audio_rms"]
            stem_rms = stem["audio_rms"]

            rms_ratio_db = None

            if original_rms > 0 and stem_rms > 0:
                rms_ratio_db = 20 * math.log10(
                    stem_rms / original_rms
                )

            margin = (
                original["mean_scores"][0]
                - original["mean_scores"][1]
            )

            groups[(cohort, label)].append({
                "energy_db": p["energy_db"],
                "activity_fraction": p["activity_fraction"],
                "pitch_change":
                    p["pitch_change_median_semitones"],
                "yamnet_coverage":
                    p["yamnet_positive_fraction"],
                "yamnet_positive":
                    bool(p["yamnet_vocal"]),
                "original_rms": original_rms,
                "stem_rms": stem_rms,
                "independent_rms_ratio_db": rms_ratio_db,
                "duration_ratio":
                    stem["audio_seconds"]
                    / original["audio_seconds"],
                "musicnn_original_margin": margin,
                "baseline_candidate":
                    bool(p["prediction32g3"]),
                "musicnn_candidate":
                    margin > -0.18
            })

        print(cohort, "provenance verified:",
              provenance[cohort])

    # Compare configuration values without exporting local paths.
    def compare_keys(a, b):
        keys = sorted(set(a) | set(b))
        return {
            "equal_keys": [
                k for k in keys
                if k in a and k in b and a[k] == b[k]
            ],
            "different_keys": [
                k for k in keys
                if k in a and k in b and a[k] != b[k]
            ],
            "historical_only": sorted(set(a)-set(b)),
            "modern_only": sorted(set(b)-set(a))
        }

    config_comparison = compare_keys(
        configurations["historical"],
        configurations["modern"]
    )

    protocol_comparison = compare_keys(
        protocols["historical"],
        protocols["modern"]
    )

    # Canonicalize only the known corpus root differences.
    # Retain numeric differences for inspection.
    hist_code = source_code["historical"].replace(
        "instrumental-validation-exp32g4", "CORPUS_ROOT"
    )

    modern_code = source_code["modern"].replace(
        "instrumental-validation-exp32h/stage-32h3",
        "CORPUS_ROOT"
    )

    hist_ast = ast.unparse(ast.parse(hist_code))
    modern_ast = ast.unparse(ast.parse(modern_code))

    diff = "\n".join(difflib.unified_diff(
        hist_ast.splitlines(),
        modern_ast.splitlines(),
        fromfile="historical",
        tofile="modern",
        lineterm=""
    ))

    local_diff = PACKAGE / "local-runner-diff.txt"

    with local_diff.open("x") as f:
        f.write(diff + "\n")

    fields = (
        "energy_db",
        "activity_fraction",
        "pitch_change",
        "yamnet_coverage",
        "original_rms",
        "stem_rms",
        "independent_rms_ratio_db",
        "duration_ratio",
        "musicnn_original_margin"
    )

    distributions = {}

    for (cohort, label), rows in sorted(groups.items()):
        key = f"{cohort}:{label}"

        distributions[key] = {
            "recordings": len(rows),
            **{
                field: summarize([
                    r[field] for r in rows
                ])
                for field in fields
            },
            "yamnet_positive_count": sum(
                r["yamnet_positive"] for r in rows
            ),
            "baseline_candidates": sum(
                r["baseline_candidate"] for r in rows
            ),
            "musicnn_candidates": sum(
                r["musicnn_candidate"] for r in rows
            )
        }

    report.update({
        "provenance_verified": dict(provenance),
        "verified_cached_audio_statistics": len(cached),
        "separation_configuration_comparison":
            config_comparison,
        "protocol_comparison":
            protocol_comparison,
        "local_normalized_runner_diff_sha256":
            sha(local_diff),
        "normalized_runner_sources_identical":
            hist_ast == modern_ast,
        "feature_distributions": distributions,
        "independent_rms_comparison_is_diagnostic_only": True,
        "causal_explanation_established": False,
        "completed": True
    })

    print("\n=== CONFIGURATION DIFFERENCES ===")
    print(json.dumps(config_comparison, indent=2))

    print("\n=== PROTOCOL DIFFERENCES ===")
    print(json.dumps(protocol_comparison, indent=2))

    print("\n=== NORMALIZED RUNNER DIFF ===")
    print(diff or "No differences")

    print("\n=== FEATURE DISTRIBUTIONS ===")
    print(json.dumps(distributions, indent=2))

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
    "experiment_id": report["experiment"],
    "revision": report["revision"],
    "scientific_status":
        "executed" if report["completed"] else "incomplete",
    "evidence_class": "retrospective",
    "source": {
        "repository_id": 1471026644,
        "commit":
            "0bec6fd22994d4a6727a4714e7308a97d87006e1",
        "commit_context":
            "Historical application baseline only."
    },
    "original_date": now[:10],
    "privacy": "private-research",
    "sync_status": "pending",
    "application_update": {
        "status": "pending",
        "reason":
            "Processing-path audit; causal analysis pending."
    },
    "files": [{
        "path": p.name,
        "sha256": sha(p),
        "source_path": str(p),
        "source_mtime_ns": p.stat().st_mtime_ns
    } for p in (evidence, Path(__file__))]
})

print("\nAudit completed:", report["completed"])

if not report["completed"]:
    print(report.get("error"))
