import datetime
import hashlib
import json
import os
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(
        0, sorted(os.sched_getaffinity(0))[:4]
    )

import numpy as np
import essentia.standard as es

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
MODELS = HOME / "Land of Misfit Models/essentia"

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def verify(path, expected):
    assert sha(path) == expected, (
        f"Checksum mismatch: {path.name}"
    )
    return read(path)

def save(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")

def package(experiment, report, status):
    revision = 1

    while (
        RESEARCH / f"{experiment}-{revision:03d}"
    ).exists():
        revision += 1

    dest = RESEARCH / f"{experiment}-{revision:03d}"
    dest.mkdir()

    report.update({
        "experiment": experiment,
        "revision": revision,
        "recorded_at": now(),
        "gpu_requested": False,
        "models_deleted": 0,
        "external_drives_modified": False,
        "production_certified": False
    })

    evidence = dest / "report.json"
    save(evidence, report)

    script = dest / "verify-and-score.py"
    script.write_bytes(Path(__file__).read_bytes())

    save(dest / "manifest.json", {
        "schema_version": 1,
        "project": "broadcast-station",
        "experiment_id": experiment,
        "revision": revision,
        "scientific_status": status,
        "evidence_class": "retrospective",
        "source": {
            "repository_id": 1471026644,
            "commit":
                "0bec6fd22994d4a6727a4714e7308a97d87006e1",
            "commit_context":
                "Historical application baseline only."
        },
        "original_date": now()[:10],
        "privacy": "private-research",
        "sync_status": "pending",
        "application_update": {
            "status": "pending",
            "reason":
                "Research verification and development evaluation."
        },
        "files": [{
            "path": p.name,
            "sha256": sha(p),
            "source_path": str(p),
            "source_mtime_ns": p.stat().st_mtime_ns
        } for p in (evidence, script)]
    })

    print("\n", evidence.read_text())
    return dest

assert shutil.disk_usage(ROOT).free >= 305 * 2**30

audit = {
    "benchmark_commit":
        "c88dada2f069d57195657af7e30e106c7447324e",
    "expected_results": 992,
    "verified_results": 0,
    "expected_reproduction_checks": 32,
    "completed_reproduction_checks": 0,
    "reproduction_mismatches": 0,
    "absolute_tolerance": 0.00001,
    "relative_tolerance": 0.0001,
    "reference_labels_consulted": False,
    "audit_passed": False
}

packages = []
features = {}
groups = defaultdict(list)

try:
    print("=== VERIFY BENCHMARK EVIDENCE ===")

    config_hash = (
        "0ccec6ae11c219e3250819ea2a95ee9bf"
        "34b3d6dd470b185ed7136a31890b407"
    )

    config = verify(
        ROOT / "configuration.json", config_hash
    )

    expected_index = (
        "28fd1592cbb2bc3237c0c5c1c2f54f342"
        "f888fe68e7e4043e577a899cfffac60"
    )

    matches = [
        p for p in ROOT.glob("local-index-*.json")
        if sha(p) == expected_index
    ]

    assert matches, "Committed result index not found"

    index = read(matches[0])
    assert len(index) == 992

    audit["result_index_sha256"] = expected_index

    datasets = {
        "historical": (
            HOME / "instrumental-validation-exp32g4",
            "experiment-32g4b",
            "6bcf918eab170c639ae1295a9ae4a5592427f197125485f6b488fe0b16ef0de0",
            "8d52f2c957f00a58fe4ae62d929147ae904cd3fadff56bb08facf0dbc2999a9f"
        ),
        "modern": (
            HOME / "instrumental-validation-exp32h/stage-32h3",
            "experiment-32h3a",
            "b922953f8b1c9506badf7fb03e0db90305e9d74a53ff980d40cdb26bb9bb0eb6",
            "54f97a6b92e5003e16cac877bd559718114fb0264584e56648dbfd1fd965a2bd"
        )
    }

    audio_paths = {}

    for cohort, (
        directory, classifier, inputs_hash, pred_hash
    ) in datasets.items():

        inputs = verify(
            directory / "blind/inputs.json",
            inputs_hash
        )

        predictions = {
            r["id"]: r for r in verify(
                directory / classifier / "blind-results.json",
                pred_hash
            )["results"]
        }

        separation = {
            r["id"]: r for r in read(
                directory / "experiment-32a-gpu/blind-results.json"
            )["results"]
        }

        for item in inputs:
            rid = item["id"]
            pred = predictions[rid]
            sep = separation[rid]

            assert pred["original_sha256"] == item["mono_sha256"]
            assert pred["stem_sha256"] == sep["stem_16k_sha256"]
            assert sep["source_sha256"] == item["stereo_sha256"]

            audio_paths[(cohort, rid, "original")] = (
                Path(item["mono_audio"]),
                item["mono_sha256"]
            )

            audio_paths[(cohort, rid, "vocal_stem")] = (
                Path(sep["stem_16k_path"]),
                pred["stem_sha256"]
            )

    assert len(audio_paths) == 496

    specs = config["models"]

    for spec in specs.values():
        name = spec["name"]

        assert sha(MODELS / (name + ".pb")) == spec["sha256"]

        metadata = verify(
            MODELS / (name + ".json"),
            spec["metadata_sha256"]
        )

        assert metadata["classes"] == ["instrumental", "voice"]

    for entry in index:
        model = entry["model"]
        cohort = entry["cohort"]
        rid = entry["id"]
        route = entry["route"]

        key = (model, cohort, rid, route)
        assert key not in features

        path = (
            ROOT / "local-results"
            / model / cohort / rid / route / "result.json"
        )

        result = verify(path, entry["result_sha256"])

        for field in (
            "model", "cohort", "id", "route",
            "audio_sha256", "model_sha256",
            "configuration_sha256"
        ):
            assert result[field] == entry[field]

        assert result["configuration_sha256"] == config_hash
        assert result["model_sha256"] == specs[model]["sha256"]

        assert result["audio_sha256"] == (
            audio_paths[(cohort, rid, route)][1]
        )

        scores = np.asarray(
            result["window_scores"], dtype=np.float32
        )

        assert scores.ndim == 2
        assert scores.shape == (result["windows"], 2)
        assert len(scores) > 0
        assert np.isfinite(scores).all()
        assert ((scores >= 0) & (scores <= 1)).all()

        assert np.allclose(
            scores.mean(axis=0), result["mean_scores"]
        )

        voice = scores[:, 1]

        features[key] = {
            "mean_instrumental": float(scores[:, 0].mean()),
            "mean_voice": float(voice.mean()),
            "maximum_voice": float(voice.max()),
            "voice_coverage_050":
                float(np.mean(voice >= 0.5))
        }

        groups[(model, cohort, route)].append(entry)

        audit["verified_results"] += 1

    assert len(features) == 992
    assert len(groups) == 8

    for (model, cohort, route), entries in groups.items():
        assert len(entries) == (
            200 if cohort == "historical" else 48
        )

    print("All 992 cached results verified.")

    print("\n=== FRESH MODEL REPRODUCIBILITY ===")

    comparisons = []

    for group, entries in sorted(groups.items()):
        entries.sort(key=lambda e: e["id"])

        n = len(entries)

        # Four evenly spaced recording IDs per group.
        # Selection does not consult reference labels.
        positions = [0, n // 3, 2*n // 3, n-1]

        for position in positions:
            entry = entries[position]

            model_key = entry["model"]
            cohort = entry["cohort"]
            rid = entry["id"]
            route = entry["route"]

            spec = specs[model_key]

            audio_path, expected = audio_paths[
                (cohort, rid, route)
            ]

            assert sha(audio_path) == expected

            cached = read(
                ROOT / "local-results"
                / model_key / cohort / rid
                / route / "result.json"
            )

            previous = np.asarray(
                cached["window_scores"],
                dtype=np.float32
            )

            audio = es.MonoLoader(
                filename=str(audio_path),
                sampleRate=16000
            )()

            algorithm = getattr(es, spec["algorithm"])

            # New instance for every comparison.
            # No model.reset() call.
            detector = algorithm(
                graphFilename=str(
                    MODELS / (spec["name"] + ".pb")
                ),
                input=config["input_tensor"],
                output=config["output_tensor"]
            )

            fresh = np.asarray(
                detector(audio), dtype=np.float32
            )

            same_shape = fresh.shape == previous.shape

            finite = bool(np.isfinite(fresh).all())
            in_range = bool(
                ((fresh >= 0) & (fresh <= 1)).all()
            )

            matched = (
                same_shape and finite and in_range
                and bool(np.allclose(
                    fresh, previous,
                    atol=0.00001, rtol=0.0001
                ))
            )

            difference = (
                float(np.max(np.abs(fresh-previous)))
                if same_shape and finite else None
            )

            comparisons.append({
                "model": model_key,
                "cohort": cohort,
                "route": route,
                "id": rid,
                "matched": matched,
                "maximum_absolute_difference": difference
            })

            audit["completed_reproduction_checks"] += 1

            if not matched:
                audit["reproduction_mismatches"] += 1

            print(
                model_key, cohort, rid, route,
                "PASS" if matched else "MISMATCH",
                difference,
                flush=True
            )

            del detector

    local_audit = ROOT / (
        "reproduction-details-"
        + datetime.datetime.now(
            datetime.timezone.utc
        ).strftime("%Y%m%dT%H%M%S%f")
        + ".json"
    )

    save(local_audit, comparisons)

    audit["local_reproduction_sha256"] = sha(local_audit)

    audit["maximum_absolute_difference"] = max(
        (
            c["maximum_absolute_difference"]
            for c in comparisons
            if c["maximum_absolute_difference"] is not None
        ),
        default=None
    )

    audit["audit_passed"] = (
        audit["verified_results"] == 992
        and audit["completed_reproduction_checks"] == 32
        and audit["reproduction_mismatches"] == 0
    )

except Exception as exc:
    audit["error"] = str(exc)

packages.append(package(
    "34B-REPRODUCIBILITY",
    audit,
    "executed" if audit["audit_passed"] else "incomplete"
))

if audit["audit_passed"]:
    print("\n=== INITIAL DOCUMENTARY SCORING ===")

    scoring = {
        "reproducibility_gate_passed": True,
        "rules_frozen_before_label_join": True,
        "rules": {
            "mean_dominance":
                "mean_instrumental > mean_voice",
            "voice_coverage":
                "voice_coverage_050 < 0.05",
            "strict_vocal_veto":
                "maximum_voice < 0.50"
        },
        "threshold_optimization_performed": False,
        "development_evidence_only": True,
        "results": []
    }

    try:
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

        primary = [
            r for r in modern
            if r["reference_tier"] ==
               "single_corroborated_documentary"
        ]

        extended = [
            r for r in modern
            if r["reference_label"] in (
                "instrumental", "vocal"
            )
        ]

        assert len(historical) == 200
        assert len(primary) == 9
        assert len(extended) == 12

        for cohort, tier, refs in (
            ("historical", "catalog", historical),
            ("modern", "primary", primary),
            ("modern", "extended", extended)
        ):
            for ref in refs:
                assert audio_paths[
                    (cohort, ref["id"], "original")
                ][1] == ref["mono_sha256"]

            for model in ("musicnn", "vggish"):
                for route in ("original", "vocal_stem"):
                    for rule in scoring["rules"]:
                        counts = Counter({
                            "instrumentals_detected": 0,
                            "instrumentals_retained": 0,
                            "vocals_preserved": 0,
                            "vocals_suppressed": 0
                        })

                        for ref in refs:
                            f = features[(
                                model, cohort, ref["id"], route
                            )]

                            if rule == "mean_dominance":
                                predicted = (
                                    f["mean_instrumental"]
                                    > f["mean_voice"]
                                )
                            elif rule == "voice_coverage":
                                predicted = (
                                    f["voice_coverage_050"] < 0.05
                                )
                            else:
                                predicted = (
                                    f["maximum_voice"] < 0.50
                                )

                            if ref["reference_label"] == "instrumental":
                                key = (
                                    "instrumentals_detected"
                                    if predicted else
                                    "instrumentals_retained"
                                )
                            else:
                                key = (
                                    "vocals_suppressed"
                                    if predicted else
                                    "vocals_preserved"
                                )

                            counts[key] += 1

                        tp = counts["instrumentals_detected"]
                        fn = counts["instrumentals_retained"]
                        tn = counts["vocals_preserved"]
                        fp = counts["vocals_suppressed"]

                        scoring["results"].append({
                            "cohort": cohort,
                            "reference_tier": tier,
                            "model": model,
                            "route": route,
                            "rule": rule,
                            "recordings": len(refs),
                            **dict(counts),
                            "accuracy":
                                (tp+tn)/len(refs),
                            "instrumental_recall":
                                tp/(tp+fn) if tp+fn else None,
                            "vocal_suppression_rate":
                                fp/(fp+tn) if fp+tn else None
                        })

        assert len(scoring["results"]) == 36

        scoring["scoring_complete"] = True

    except Exception as exc:
        scoring["scoring_complete"] = False
        scoring["error"] = str(exc)

    packages.append(package(
        "34B-INITIAL-SCORING",
        scoring,
        "executed" if scoring["scoring_complete"]
        else "incomplete"
    ))

(RESEARCH / "latest-34b-verification-packages.txt").write_text(
    "\n".join(map(str, packages)) + "\n"
)
