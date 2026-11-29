"""Exploratory noise-aware activity correction.

AI-assisted research. Exposed synthetic development cohort.
No new inference, parameter search or production changes.
"""

import ast
import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np
import yaml

root, model, out = map(Path, sys.argv[1:4])

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def verified(path, expected):
    require(
        sha(path) == expected,
        "Checksum mismatch: " + path.name
    )
    return path

def read(path):
    return json.loads(path.read_text())

def save(name, data):
    (out / name).write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

def journal(number, revision, commit):
    path = (
        root / "experiment-journals"
        / f"broadcast-station--GNB-SING-{number}--{revision}"
    )

    receipt = read(path / "finalization.json")

    require(
        receipt["commit"] == commit
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        "Parent receipt mismatch: " + number
    )

    return path, Path(
        read(path / "registration.json")["evidence_root"]
    )

def extract(path, names):
    tree = ast.parse(path.read_text())

    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]

    require(
        len(functions) == len(names)
        and {n.name for n in functions} == set(names),
        "Frozen function structure mismatch"
    )

    namespace = {
        "np": np,
        "wave": wave,
        "require": require
    }

    exec(
        compile(
            ast.Module(
                body=functions,
                type_ignores=[]
            ),
            str(path),
            "exec"
        ),
        namespace
    )

    return namespace

VARIANTS = (
    "baseline",
    "original_activity",
    "floor_subtraction",
    "reliability_weighted"
)

MIDPOINT = 0.05
SLOPE = 2.0
CLIP_LOW = 0.01
CLIP_HIGH = 0.99

PROTOCOL = {
    "variants": list(VARIANTS),
    "floor_percentile": 10,
    "normalization_percentile": 95,
    "activity_midpoint": MIDPOINT,
    "activity_slope": SLOPE,
    "activity_clip": [CLIP_LOW, CLIP_HIGH],
    "floor_subtraction":
        "sqrt(max(rms**2-p10(rms)**2,0))",
    "reliability_weight":
        "clip(1-(p10(rms)/p95(rms))/0.05,0,1)",
    "degenerate_corrected_scale":
        "frame-only fallback",
    "parameter_search": False,
    "condition_labels_used_for_decoding": False,
    "reference_boundaries_used_for_decoding": False
}

def activity_from_rms(rms):
    scale = float(np.percentile(rms, 95))

    if not np.isfinite(scale) or scale <= 1e-12:
        return np.zeros((len(rms), 3)), {
            "scale": scale,
            "fallback": True
        }

    relative = rms / scale

    p = 1 / (
        1 + np.exp(
            -SLOPE * np.log(
                np.maximum(relative, 1e-8)
                / MIDPOINT
            )
        )
    )

    p = np.clip(p, CLIP_LOW, CLIP_HIGH)

    scores = np.column_stack([
        np.log1p(-p),
        np.log(p),
        np.log(p)
    ])

    return scores, {
        "scale": scale,
        "fallback": False,
        "activity_p10": float(np.percentile(p, 10)),
        "activity_p50": float(np.percentile(p, 50)),
        "activity_p95": float(np.percentile(p, 95)),
        "lower_clipped_fraction":
            float((p == CLIP_LOW).mean()),
        "upper_clipped_fraction":
            float((p == CLIP_HIGH).mean())
    }

def corrections(rms, original_activity):
    floor = float(np.percentile(rms, 10))
    scale = float(np.percentile(rms, 95))

    require(
        np.isfinite(floor)
        and np.isfinite(scale)
        and scale > 0,
        "Invalid RMS distribution"
    )

    ratio = floor / scale

    corrected = np.sqrt(
        np.maximum(
            rms * rms - floor * floor,
            0
        )
    )

    floor_scores, floor_info = activity_from_rms(
        corrected
    )

    weight = float(np.clip(
        1 - ratio / MIDPOINT,
        0, 1
    ))

    weighted_scores = original_activity * weight

    require(
        np.isfinite(floor_scores).all()
        and np.isfinite(weighted_scores).all(),
        "Nonfinite corrected activity"
    )

    return floor_scores, weighted_scores, {
        "floor": floor,
        "original_scale": scale,
        "floor_ratio": ratio,
        "reliability_weight": weight,
        "reliability_fallback": weight == 0,
        "corrected_activity": floor_info
    }

def geometry(intervals, T, dt):
    b = np.rint(
        np.asarray(intervals) / dt
    ).astype(int)

    require(
        b.shape == (2, 2)
        and np.allclose(
            b * dt,
            intervals,
            atol=1e-8,
            rtol=0
        ),
        "Invalid predicted frame geometry"
    )

    a, x = b[0]
    y, d = b[1]

    require(
        0 <= a < x <= y < d <= T,
        "Invalid lexical interval structure"
    )

    return {
        "leading_sp_frames": int(a),
        "internal_sp_frames": int(y - x),
        "trailing_sp_frames": int(T - d),
        "total_sp_frames": int(a + y - x + T - d),
        "complete_collapse":
            bool(a == 0 and x == y and d == T)
    }

report = {
    "experiment": "GNB-SING-10D",
    "revision": 1,
    "new_inference": False,
    "gpu_used": False,
    "parameter_search": False,
    "independent_validation": False,
    "production_changes": False,
    "natural_singing": False,
    "numpy_version": np.__version__,
    "development_cohort_exposed": True,
    "protocol": PROTOCOL
}

predictions = []
metrics = []
diagnostics = []

save("protocol.json", PROTOCOL)
save("results.json", report)
save("predictions.json", predictions)
save("metrics.json", metrics)
save("diagnostics.json", diagnostics)

try:
    j10a, e10a = journal(
        "10A", 2,
        "1fb383de653ada117a29a3f0e3cc0303d3b3ce5b"
    )

    j10b, e10b = journal(
        "10B", 1,
        "ba240bab4b4ef7e62add2102fac473b29159afaa"
    )

    j10c, _ = journal(
        "10C", 1,
        "ff325626bd13400946fc7ee16705e3d96f520a57"
    )

    j08, _ = journal(
        "08", 1,
        "8575890bb4e358eba2f5c77618ec8d585fbbb6cb"
    )

    j09, _ = journal(
        "09", 1,
        "a14d44d45e07deb68edb6692faf4b96c24d17741"
    )

    inputs = read(verified(
        j10a / "package/inputs.json",
        "667ac926590f70f916425c1341c7f7f3158970384f221fc59faa718ab8ec6db0"
    ))

    old = read(verified(
        j10b / "package/predictions.json",
        "da308ef89a0aad17ed9866efafefe042d62164d5339d80ff8d30911c8f5b59b7"
    ))

    emissions = read(verified(
        j10b / "package/emission-inventory.json",
        "46bfa9047608150579d92dc9690340a12285d9f2b937fd8c71a7d3f0511c18a0"
    ))

    prior_diagnostics = read(verified(
        j10c / "package/diagnostics.json",
        "cddb25be0dcb6e2019ae2dfb5957938dddd2a12aa0490fab0a25111b80717212"
    ))

    source08 = verified(
        j08 / "package/reproduce.py",
        "98e6fb0c97886e15f1527d2a73b00b0866a3858ee837648e409cf8e3c9bce774"
    )

    source09 = verified(
        j09 / "package/reproduce.py",
        "4764ef6235116e64785a0ea6f95b5a79348d8715fb110ee80f8ec69ea959f6de"
    )

    source10c = verified(
        j10c / "package/reproduce.py",
        "9904550ead81468d5996eedcfbc98a790505b759a5dc5a13e78c81a125a7015b"
    )

    decoder = extract(
        source08,
        {"baseline_decode"}
    )["baseline_decode"]

    original_activity = extract(
        source09,
        {"activity_contribution"}
    )["activity_contribution"]

    rms_profile = extract(
        source10c,
        {"rms_profile"}
    )["rms_profile"]

    vocab = yaml.safe_load(verified(
        model / "vocab.yaml",
        "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
    ).read_text())

    require(
        vocab["SP"] == 0,
        "Silence index mismatch"
    )

    ids = [vocab[x] for x in ("SP", "aa", "iy")]

    input_index = {
        r["fixture"]: r for r in inputs
    }

    old_index = {
        r["fixture"]: r for r in old
    }

    emission_index = {
        r["fixture"]: r for r in emissions
    }

    prior_index = {
        r["fixture"]: r for r in prior_diagnostics
    }

    require(
        len(inputs) == len(old)
        == len(emissions)
        == len(prior_diagnostics) == 94
        and len(input_index) == 94
        and set(input_index)
            == set(old_index)
            == set(emission_index)
            == set(prior_index),
        "Parent cohort mismatch"
    )

    report["protocol_sha256"] = sha(
        out / "protocol.json"
    )

    # No condition labels or reference boundaries
    # are opened during candidate decoding.
    for index, name in enumerate(
        sorted(input_index),
        start=1
    ):
        item = input_index[name]
        parent = old_index[name]
        emission = emission_index[name]
        prior = prior_index[name]

        require(
            item["audio_sha256"]
                == emission["audio_sha256"],
            "Emission provenance mismatch"
        )

        audio_path = verified(
            e10a / "fixtures" / (name + ".wav"),
            item["audio_sha256"]
        )

        emission_path = verified(
            e10b / "private-emissions"
            / (name + ".npz"),
            emission["sha256"]
        )

        T = emission["frames"]
        dt = emission["frame_period_seconds"]

        with np.load(
            emission_path,
            allow_pickle=False
        ) as frozen:
            frame = frozen["frame_logits"]

        require(
            frame.ndim == 2
            and len(frame) == T
            and np.isfinite(frame).all(),
            "Invalid frame emissions"
        )

        selected = frame[:, ids].astype(np.float64)

        selected -= selected.max(
            axis=1,
            keepdims=True
        )

        logp = selected - np.log(
            np.exp(selected).sum(
                axis=1,
                keepdims=True
            )
        )

        activity, scale = original_activity(
            audio_path, T, dt
        )

        rms, relative, unclipped, rms_scale = (
            rms_profile(audio_path, T, dt)
        )

        require(
            abs(scale - rms_scale) < 1e-10
            and abs(scale - parent["rms_scale"])
                < 1e-10,
            "RMS parity mismatch"
        )

        original_rebuilt, _ = activity_from_rms(
            rms
        )

        require(
            np.allclose(
                activity,
                original_rebuilt,
                atol=1e-10,
                rtol=0
            ),
            "Original activity reconstruction failed"
        )

        floor_scores, weighted_scores, details = (
            corrections(rms, activity)
        )

        require(
            abs(
                details["floor_ratio"]
                - prior["rms_floor_proxies"]["p10_over_p95"]
            ) < 1e-10,
            "Prior floor diagnostic mismatch"
        )

        candidates = {
            "baseline":
                decoder(logp, dt),

            "original_activity":
                decoder(logp + activity, dt),

            "floor_subtraction":
                decoder(logp + floor_scores, dt),

            "reliability_weighted":
                decoder(logp + weighted_scores, dt)
        }

        require(
            np.allclose(
                candidates["baseline"],
                parent["baseline"],
                atol=1e-8,
                rtol=0
            )
            and np.allclose(
                candidates["original_activity"],
                parent["activity_candidate"],
                atol=1e-8,
                rtol=0
            ),
            "Frozen control parity failed: " + name
        )

        if details["floor"] == 0:
            require(
                np.allclose(
                    candidates["floor_subtraction"],
                    candidates["original_activity"],
                    atol=1e-8,
                    rtol=0
                )
                and np.allclose(
                    candidates["reliability_weighted"],
                    candidates["original_activity"],
                    atol=1e-8,
                    rtol=0
                ),
                "Zero-floor parity failed"
            )

        if details["reliability_fallback"]:
            require(
                np.allclose(
                    candidates["reliability_weighted"],
                    candidates["baseline"],
                    atol=1e-8,
                    rtol=0
                ),
                "Frame-only fallback parity failed"
            )

        geometries = {
            variant: geometry(intervals, T, dt)
            for variant, intervals in candidates.items()
        }

        predictions.append({
            "fixture": name,
            "variants": {
                variant: np.asarray(intervals).tolist()
                for variant, intervals in candidates.items()
            }
        })

        diagnostics.append({
            "fixture": name,
            "frames": T,
            "frame_period_seconds": dt,
            "control_parity": True,
            "correction": details,
            "geometry": geometries
        })

        save("predictions.json", predictions)
        save("diagnostics.json", diagnostics)

        print(
            f"[{index}/94] {name}: "
            f"floor={details['floor_ratio']:.5f} "
            f"weight={details['reliability_weight']:.5f}",
            flush=True
        )

    require(
        len(predictions) == 94,
        "Incomplete prediction cohort"
    )

    report["predictions_sha256"] = sha(
        out / "predictions.json"
    )

    report["diagnostics_sha256"] = sha(
        out / "diagnostics.json"
    )

    report["prediction_freeze_completed"] = True
    save("results.json", report)

    # Reference-relative evaluation begins here.
    refs = read(verified(
        j10a / "package/references.json",
        "20d310bb063fa00b8b74f76abc9703bb5ed44b89b9cd703adb29d934b844971c"
    ))

    old_metrics = read(verified(
        j10b / "package/metrics.json",
        "d9a3d2d703097ca1b683d593b45a62e80a0e83fe3e2ce4ec66dad1846246c666"
    ))

    ref_index = {
        r["fixture"]: r for r in refs
    }

    diag_index = {
        r["fixture"]: r for r in diagnostics
    }

    old_metric_index = {
        (
            r["fixture"],
            r["variant"],
            r["occurrence"]
        ): r
        for r in old_metrics
    }

    require(
        len(refs) == 94
        and set(ref_index) == set(input_index)
        and len(old_metric_index) == 376,
        "Reference or metric inventory mismatch"
    )

    keys = (
        "onset_error_ms",
        "offset_error_ms",
        "duration_error_ms"
    )

    for prediction in predictions:
        name = prediction["fixture"]
        entry = ref_index[name]

        ref = read(verified(
            e10a / "references" / (name + ".json"),
            entry["reference_sha256"]
        ))

        require(
            ref["audio_sha256"]
                == input_index[name]["audio_sha256"]
            and len(ref["segments"]) == 2,
            "Reference provenance mismatch"
        )

        for variant in VARIANTS:
            intervals = prediction["variants"][variant]

            for occurrence, (segment, interval) in enumerate(
                zip(ref["segments"], intervals),
                start=1
            ):
                a, b = interval

                onset = 1000 * (
                    a - segment["start_sample"] / 44100
                )

                offset = 1000 * (
                    b - segment["end_sample"] / 44100
                )

                row = {
                    "fixture": name,
                    "variant": variant,
                    "condition": entry["condition"],
                    "base_configuration":
                        entry["base_configuration"],
                    "occurrence": occurrence,
                    "onset_error_ms": onset,
                    "offset_error_ms": offset,
                    "duration_error_ms": offset - onset
                }

                if variant in (
                    "baseline",
                    "original_activity"
                ):
                    parent_variant = (
                        "baseline"
                        if variant == "baseline"
                        else "activity_candidate"
                    )

                    previous = old_metric_index[
                        (
                            name,
                            parent_variant,
                            occurrence
                        )
                    ]

                    require(
                        all(
                            abs(row[k] - previous[k]) < 1e-6
                            for k in keys
                        ),
                        "Frozen scoring parity failed"
                    )

                metrics.append(row)

        save("metrics.json", metrics)

    require(
        len(metrics) == 752,
        "Incomplete scoring coverage"
    )

    conditions = sorted({
        r["condition"] for r in refs
    })

    require(
        len(conditions) == 24,
        "Condition inventory mismatch"
    )

    def summarize(rows):
        result = {"n": len(rows)}

        for key in keys:
            v = np.array([
                r[key] for r in rows
            ])

            a = np.abs(v)

            result[key] = {
                "bias_ms": float(v.mean()),
                "mae_ms": float(a.mean()),
                "median_absolute_ms":
                    float(np.median(a)),
                "p95_absolute_ms":
                    float(np.percentile(a, 95)),
                "maximum_absolute_ms":
                    float(a.max()),
                "within_20ms":
                    int((a <= 20).sum()),
                "within_50ms":
                    int((a <= 50).sum()),
                "within_100ms":
                    int((a <= 100).sum())
            }

        return result

    def paired(rows, candidate, control):
        a = {
            (r["fixture"], r["occurrence"]): r
            for r in rows
            if r["variant"] == candidate
        }

        b = {
            (r["fixture"], r["occurrence"]): r
            for r in rows
            if r["variant"] == control
        }

        require(
            set(a) == set(b),
            "Unmatched comparison pairs"
        )

        result = {"n": len(a)}

        for key in keys:
            delta = np.array([
                abs(a[k][key]) - abs(b[k][key])
                for k in sorted(a)
            ])

            result[key] = {
                "mae_change_ms":
                    float(delta.mean()),
                "improved":
                    int((delta < -0.001).sum()),
                "unchanged":
                    int((np.abs(delta) <= 0.001).sum()),
                "worsened":
                    int((delta > 0.001).sum()),
                "regressions_over_20ms":
                    int((delta > 20).sum()),
                "regressions_over_80ms":
                    int((delta > 80).sum()),
                "maximum_regression_ms":
                    float(max(0, delta.max()))
            }

        return result

    groups = {}
    comparisons = {}

    for variant in VARIANTS:
        rows = [
            r for r in metrics
            if r["variant"] == variant
        ]

        groups[variant] = {
            "all": summarize(rows),
            "complete_collapse_count": sum(
                d["geometry"][variant]["complete_collapse"]
                for d in diagnostics
            ),
            "by_condition": {}
        }

        for condition in conditions:
            condition_rows = [
                r for r in rows
                if r["condition"] == condition
            ]

            names = {
                r["fixture"]
                for r in condition_rows
            }

            summary = summarize(condition_rows)

            summary["complete_collapse_count"] = sum(
                diag_index[name]["geometry"][variant]
                    ["complete_collapse"]
                for name in names
            )

            groups[variant]["by_condition"][
                condition
            ] = summary

    for candidate in (
        "floor_subtraction",
        "reliability_weighted"
    ):
        comparisons[candidate] = {}

        for control in (
            "baseline",
            "original_activity"
        ):
            comparisons[candidate][control] = {
                "all": paired(
                    metrics,
                    candidate,
                    control
                ),
                "by_condition": {
                    condition: paired(
                        [
                            r for r in metrics
                            if r["condition"] == condition
                        ],
                        candidate,
                        control
                    )
                    for condition in conditions
                }
            }

    report.update({
        "result": "cohort_evaluated",
        "fixtures": 94,
        "conditions": 24,
        "occurrences_per_variant": 188,
        "total_scored_intervals": len(metrics),
        "frozen_controls_verified": True,
        "groups": groups,
        "comparisons": comparisons,
        "fallback_counts": {
            "floor_subtraction": sum(
                d["correction"]["corrected_activity"]["fallback"]
                for d in diagnostics
            ),
            "reliability_weighted": sum(
                d["correction"]["reliability_fallback"]
                for d in diagnostics
            )
        },
        "metrics_sha256": sha(out / "metrics.json"),
        "limitations": [
            "Previously exposed synthetic cohort",
            "Exploratory algorithms informed by prior diagnostics",
            "Not independent validation",
            "RMS floor is not necessarily background-only energy",
            "Floor subtraction assumes approximately additive power",
            "Continuous vocals may invalidate the floor estimate",
            "Reliability fallback inherits baseline errors",
            "No production promotion"
        ]
    })

    save("results.json", report)

    save("status.json", {
        "scientific_status": "executed"
    })

except Exception as exc:
    report["result"] = "incomplete"
    report["exception_type"] = type(exc).__name__

    report["diagnostic"] = str(exc).replace(
        str(Path.home()), "$HOME"
    )

    save("results.json", report)

    save("status.json", {
        "scientific_status": "incomplete"
    })

    raise

print(json.dumps(report, indent=2), flush=True)
