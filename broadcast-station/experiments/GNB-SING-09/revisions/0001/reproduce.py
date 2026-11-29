"""Frozen factorial decoder comparison. AI-assisted research."""

import ast
import hashlib
import itertools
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

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(p):
    return json.loads(p.read_text())

def verified(p, digest):
    require(sha(p) == digest, "Hash mismatch: " + p.name)
    return p

def save(name, data):
    (out / name).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

def journal(number, commit):
    j = (
        root / "experiment-journals"
        / f"broadcast-station--GNB-SING-{number}--1"
    )

    receipt = read(j / "finalization.json")

    require(
        receipt["commit"] == commit
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        "Parent receipt mismatch: " + number
    )

    return j, Path(
        read(j / "registration.json")["evidence_root"]
    )

def parity(actual, expected, label):
    require(
        np.allclose(
            actual, expected,
            atol=1e-8, rtol=0
        ),
        "Frozen prediction parity failed: " + label
    )

def load_frozen_decoder(source):
    # Extract only the verified decoder functions.
    # Do not execute the parent's experiment body.
    tree = ast.parse(source.read_text())

    names = {
        "baseline_decode",
        "legal_sequences",
        "edge_decode",
        "self_test",
        "lexical_intervals",
        "path_score"
    }

    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]

    require(
        len(functions) == len(names)
        and {f.name for f in functions} == names,
        "Unexpected parent decoder structure"
    )

    module = ast.Module(
        body=functions,
        type_ignores=[]
    )

    namespace = {
        "np": np,
        "itertools": itertools,
        "require": require
    }

    exec(
        compile(module, "verified_parent_decoder", "exec"),
        namespace
    )

    return namespace

def activity_contribution(audio_path, T, dt):
    with wave.open(str(audio_path), "rb") as w:
        require(
            w.getframerate() == 44100
            and w.getnchannels() == 1
            and w.getsampwidth() == 2,
            "Unexpected waveform format"
        )

        audio = np.frombuffer(
            w.readframes(w.getnframes()),
            dtype="<i2"
        ).astype(float) / 32768

    centers = np.rint(
        np.arange(T) * dt * 44100
    ).astype(int)

    lo = np.clip(centers - 441, 0, len(audio))
    hi = np.clip(centers + 441, 0, len(audio))

    integral = np.r_[0, np.cumsum(audio * audio)]

    rms = np.sqrt(np.maximum(
        0,
        (integral[hi] - integral[lo])
        / np.maximum(1, hi - lo)
    ))

    scale = float(np.percentile(rms, 95))
    require(scale > 0, "No measurable acoustic energy")

    relative = rms / scale

    # Exact frozen GNB-SING-07 activity configuration.
    activity = 1 / (
        1 + np.exp(
            -2 * np.log(
                np.maximum(relative, 1e-8) / 0.05
            )
        )
    )

    activity = np.clip(activity, 0.01, 0.99)

    return np.column_stack([
        np.log1p(-activity),
        np.log(activity),
        np.log(activity)
    ]), scale

def edge_probability(edge):
    # Exact GNB-SING-08 edge transformation.
    probability = np.clip(
        (
            1 / (
                1 + np.exp(-np.clip(edge, -700, 700))
            ) - 0.1
        ) / 0.8,
        0, 1
    )

    return np.clip(
        probability + np.r_[0, probability[:-1]],
        0, 1
    )

report = {
    "experiment": "GNB-SING-09",
    "revision": 1,
    "protocol": "Complete fixed 2x2 factorial comparison",
    "activity_weight": 1.0,
    "activity_relative_rms_center": 0.05,
    "activity_logistic_slope": 2.0,
    "activity_clip": [0.01, 0.99],
    "rms_window_ms": 20,
    "edge_weight": 1.0,
    "edge_clip": [0.01, 0.99],
    "duration_penalty": False,
    "parameter_sweep": False,
    "new_inference": False,
    "gpu_used": False,
    "independent_validation": False,
    "production_changes": False,
    "numpy_version": np.__version__
}

predictions = []
metrics = []

save("results.json", report)
save("predictions.json", predictions)
save("metrics.json", metrics)

try:
    j2, e2 = journal(
        "02",
        "8991d4ebf0e1a76d43bc7d159322054bcc38da56"
    )

    j5, e5 = journal(
        "05",
        "f163b9f37f86edaa1e2e25bab0b56146bc35c249"
    )

    j7, e7 = journal(
        "07",
        "48e2995f29fbf7d85c744cceb68691226d875e2b"
    )

    j8, e8 = journal(
        "08",
        "8575890bb4e358eba2f5c77618ec8d585fbbb6cb"
    )

    source = verified(
        j8 / "package/reproduce.py",
        "98e6fb0c97886e15f1527d2a73b00b0866a3858ee837648e409cf8e3c9bce774"
    )

    decoder = load_frozen_decoder(source)

    baseline_decode = decoder["baseline_decode"]
    edge_decode = decoder["edge_decode"]
    lexical_intervals = decoder["lexical_intervals"]

    report["decoder_source_sha256"] = sha(source)
    report["exhaustive_tests_passed"] = (
        decoder["self_test"]()
    )

    inventory = read(verified(
        j5 / "package/emission-inventory.json",
        "090e430d1845a62e16f719b9809496282fcdccd4397d6ea20dcbc016a5b48773"
    ))

    old7 = read(verified(
        j7 / "package/predictions.json",
        "329f5dd8a22c09b41a7a5ca75e66c756ac9245bbcb200ff5f3c453fb07a31323"
    ))

    old8 = read(verified(
        j8 / "package/predictions.json",
        "f22c648343ffdd327477ba69e55bf43df5d069b9f0541e764cd4c17bf6f9b244"
    ))

    vocab = yaml.safe_load(
        verified(
            model / "vocab.yaml",
            "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
        ).read_text()
    )

    require(vocab["SP"] == 0, "SP index mismatch")

    ids = [vocab[x] for x in ("SP", "aa", "iy")]

    prior7 = {r["fixture"]: r for r in old7}
    prior8 = {r["fixture"]: r for r in old8}

    # Parent manifest is already exposed development data.
    # Pass only input identity and audio hash into decoding.
    parent_manifest = verified(
        j2 / "package/results.json",
        "058d7e19c5ae6a4f6b3f9218421fb369ff7184c3c6845554a3e35ce89df89513"
    )

    inputs = {
        r["fixture"]: {
            "audio_sha256": r["audio_sha256"]
        }
        for r in read(parent_manifest)["fixtures"]
    }

    require(
        len(inventory) == len(prior7)
        == len(prior8) == len(inputs) == 20,
        "Incomplete cohort"
    )

    require(
        {r["fixture"] for r in inventory}
        == set(prior7) == set(prior8) == set(inputs),
        "Fixture identity mismatch"
    )

    for item in inventory:
        name = item["fixture"]
        dt = item["frame_period_seconds"]

        path = verified(
            e5 / "private-emissions" / (name + ".npz"),
            item["sha256"]
        )

        with np.load(path, allow_pickle=False) as z:
            frame = z["frame_logits"]
            edge = z["edge_logits"].astype(float)

        require(
            frame.ndim == 2
            and len(frame) == item["frames"]
            and edge.shape == (len(frame),)
            and np.isfinite(frame).all()
            and np.isfinite(edge).all()
            and dt > 0,
            "Invalid frozen emissions"
        )

        selected = frame[:, ids].astype(np.float64)
        selected -= selected.max(axis=1, keepdims=True)

        logp = selected - np.log(
            np.exp(selected).sum(axis=1, keepdims=True)
        )

        audio_path = verified(
            e2 / "fixtures" / (name + ".wav"),
            inputs[name]["audio_sha256"]
        )

        activity, scale = activity_contribution(
            audio_path, len(logp), dt
        )

        ep = edge_probability(edge)

        # Factorial control 00: frame only.
        baseline = baseline_decode(logp, dt)

        parity(
            baseline,
            prior8[name]["baseline"],
            name + "/baseline"
        )

        # Factorial control 10: activity only.
        activity_only = baseline_decode(
            logp + activity, dt
        )

        parity(
            activity_only,
            prior7[name]["activity_candidate"],
            name + "/activity"
        )

        require(
            abs(scale - prior7[name]["rms_scale"]) < 1e-10,
            "RMS normalization parity failed"
        )

        # Check alternate graph equivalence with activity.
        _, zero_path = edge_decode(
            logp + activity, ep, 0.0
        )

        parity(
            lexical_intervals(zero_path, dt),
            activity_only,
            name + "/activity_graph"
        )

        # Factorial control 01: edge only.
        _, edge_path = edge_decode(logp, ep, 1.0)
        edge_only = lexical_intervals(edge_path, dt)

        parity(
            edge_only,
            prior8[name]["edge_candidate"],
            name + "/edge"
        )

        # Factorial candidate 11: activity plus edge.
        combined_score, combined_path = edge_decode(
            logp + activity, ep, 1.0
        )

        combined = lexical_intervals(combined_path, dt)

        predictions.append({
            "fixture": name,
            "baseline": baseline,
            "activity_only": activity_only,
            "edge_only": edge_only,
            "combined": combined,
            "combined_objective": combined_score,
            "combined_state_count": len(combined_path),
            "all_control_parity": True
        })

        save("predictions.json", predictions)

        print(
            name,
            "all controls verified; combined frozen",
            flush=True
        )

    require(len(predictions) == 20, "Incomplete predictions")

    report["predictions_sha256"] = sha(
        out / "predictions.json"
    )

    report["all_control_parity"] = True
    save("results.json", report)

    # Load reference intervals only after prediction freeze.
    refs = {
        r["fixture"]: r
        for r in read(parent_manifest)["fixtures"]
    }

    variants = (
        "baseline",
        "activity_only",
        "edge_only",
        "combined"
    )

    for prediction in predictions:
        name = prediction["fixture"]
        fixture = refs[name]

        ref = read(verified(
            e2 / "fixtures" / (name + ".json"),
            fixture["reference_sha256"]
        ))

        require(
            len(ref["segments"]) == 2,
            "Unexpected reference occurrence count"
        )

        for variant in variants:
            intervals = prediction[variant]

            require(
                len(intervals) == 2
                and intervals[0][1] <= intervals[1][0],
                "Invalid interval ordering"
            )

            for i, (segment, interval) in enumerate(
                zip(ref["segments"], intervals)
            ):
                a, b = interval

                require(
                    0 <= a < b
                    <= ref["duration_samples"] / 44100 + 0.003,
                    "Invalid predicted interval"
                )

                onset = 1000 * (
                    a - segment["start_sample"] / 44100
                )

                offset = 1000 * (
                    b - segment["end_sample"] / 44100
                )

                metrics.append({
                    "fixture": name,
                    "variant": variant,
                    "occurrence": i + 1,
                    "gap_seconds": fixture["gap_seconds"],
                    "pitch": fixture["pitch_condition"],
                    "sustain_seconds":
                        fixture["sustain_seconds"],
                    "onset_error_ms": onset,
                    "offset_error_ms": offset,
                    "duration_error_ms": offset - onset
                })

        save("metrics.json", metrics)

    keys = (
        "onset_error_ms",
        "offset_error_ms",
        "duration_error_ms"
    )

    def summarize(rows):
        require(len(rows) > 0, "Empty metric group")

        result = {"n": len(rows)}

        for key in keys:
            v = np.array([r[key] for r in rows])
            a = np.abs(v)

            result[key] = {
                "bias": float(v.mean()),
                "mae": float(a.mean()),
                "median_absolute": float(np.median(a)),
                "p95_absolute": float(np.percentile(a, 95)),
                "max_absolute": float(a.max()),
                "within_20ms": int((a <= 20).sum()),
                "within_50ms": int((a <= 50).sum()),
                "within_100ms": int((a <= 100).sum())
            }

        return result

    groups = {}

    for variant in variants:
        rows = [
            r for r in metrics
            if r["variant"] == variant
        ]

        require(len(rows) == 40, "Incomplete coverage")

        groups[variant] = {
            "all": summarize(rows),
            "sustained": summarize([
                r for r in rows
                if r["occurrence"] == 1
            ]),
            "following": summarize([
                r for r in rows
                if r["occurrence"] == 2
            ]),
            "sustained_by_gap": {
                str(g): summarize([
                    r for r in rows
                    if r["occurrence"] == 1
                    and r["gap_seconds"] == g
                ])
                for g in (0, 0.25)
            }
        }

    def indexed(variant):
        return {
            (r["fixture"], r["occurrence"]): r
            for r in metrics
            if r["variant"] == variant
        }

    def paired(reference, candidate):
        old = indexed(reference)
        new = indexed(candidate)

        require(
            set(old) == set(new) and len(old) == 40,
            "Unmatched paired observations"
        )

        result = {}

        for key in keys:
            delta = np.array([
                abs(new[k][key]) - abs(old[k][key])
                for k in sorted(old)
            ])

            result[key] = {
                "mean_absolute_error_change_ms":
                    float(delta.mean()),
                "improved": int((delta < -0.001).sum()),
                "worsened": int((delta > 0.001).sum()),
                "unchanged": int(
                    (abs(delta) <= 0.001).sum()
                ),
                "regressions_over_20ms":
                    int((delta > 20).sum()),
                "regressions_over_80ms":
                    int((delta > 80).sum()),
                "maximum_regression_ms":
                    float(max(0, delta.max()))
            }

        return result

    factorial = {}

    for key in keys:
        means = {
            v: groups[v]["all"][key]["mae"]
            for v in variants
        }

        factorial[key] = {
            "activity_effect_without_edge":
                means["activity_only"] - means["baseline"],
            "activity_effect_with_edge":
                means["combined"] - means["edge_only"],
            "edge_effect_without_activity":
                means["edge_only"] - means["baseline"],
            "edge_effect_with_activity":
                means["combined"] - means["activity_only"],
            "interaction_contrast":
                means["combined"]
                - means["activity_only"]
                - means["edge_only"]
                + means["baseline"]
        }

    report.update({
        "result": "factorial_cohort_evaluated",
        "fixtures": 20,
        "occurrences_per_variant": 40,
        "groups": groups,
        "factorial_mae_contrasts_ms": factorial,
        "combined_vs_activity":
            paired("activity_only", "combined"),
        "combined_vs_baseline":
            paired("baseline", "combined"),
        "metrics_sha256": sha(out / "metrics.json"),
        "limitations": [
            "Previously exposed synthetic development cohort",
            "Parent manifest parsed for input hashes before decoding",
            "No reference interval used by decoder",
            "No parameter tuning or new inference",
            "Descriptive factorial contrasts, not statistical significance",
            "No independent natural singing validation",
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
    report["diagnostic"] = (
        str(exc).replace(str(Path.home()), "$HOME")
    )

    save("results.json", report)
    save("status.json", {
        "scientific_status": "incomplete"
    })

    raise

print(json.dumps(report, indent=2), flush=True)
