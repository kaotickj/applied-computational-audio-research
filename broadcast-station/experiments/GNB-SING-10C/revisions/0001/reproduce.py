"""Frozen silence-collapse diagnostics. AI-assisted research."""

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
        json.dumps(data, indent=2, allow_nan=False) + "\n"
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

def extract(path, name):
    tree = ast.parse(path.read_text())

    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == name
    ]

    require(
        len(functions) == 1,
        "Unexpected frozen function structure"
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

    return namespace[name]

def quantiles(values):
    values = np.asarray(values, dtype=float)

    if not len(values):
        return None

    return {
        str(p): float(np.percentile(values, p))
        for p in (0, 5, 10, 25, 50, 75, 90, 95, 100)
    }

def path_labels(intervals, T, dt):
    require(
        len(intervals) == 2,
        "Unexpected occurrence count"
    )

    bounds = np.rint(
        np.asarray(intervals) / dt
    ).astype(int)

    require(
        np.allclose(
            bounds * dt,
            intervals,
            atol=1e-8,
            rtol=0
        ),
        "Prediction does not match frame grid"
    )

    a, b = bounds[0]
    c, d = bounds[1]

    require(
        0 <= a < b <= c < d <= T,
        "Invalid frozen path"
    )

    labels = np.zeros(T, dtype=np.int32)
    labels[a:b] = 1
    labels[c:d] = 2

    geometry = {
        "leading_sp_frames": int(a),
        "internal_sp_frames": int(c - b),
        "trailing_sp_frames": int(T - d),
        "total_sp_frames": int(a + c - b + T - d),
        "lexical_frames": int(b - a + d - c),
        "complete_silence_collapse":
            bool(a == 0 and b == c and d == T),
        "internal_gap_collapse": bool(b == c),
        "first_interval_frames": [int(a), int(b)],
        "second_interval_frames": [int(c), int(d)]
    }

    return labels, geometry

def score(logp, activity, labels):
    frames = np.arange(len(labels))

    acoustic = float(logp[frames, labels].sum())
    activity_score = float(
        activity[frames, labels].sum()
    )

    return {
        "frame_score": acoustic,
        "activity_score": activity_score,
        "combined_score": acoustic + activity_score
    }

def rms_profile(audio_path, T, dt):
    with wave.open(str(audio_path), "rb") as w:
        require(
            w.getframerate() == 44100
            and w.getnchannels() == 1
            and w.getsampwidth() == 2,
            "Unexpected audio format"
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

    require(scale > 0, "Invalid RMS normalization")

    relative = rms / scale

    unclipped = 1 / (
        1 + np.exp(
            -2 * np.log(
                np.maximum(relative, 1e-8) / 0.05
            )
        )
    )

    return rms, relative, unclipped, scale

report = {
    "experiment": "GNB-SING-10C",
    "revision": 1,
    "protocol": "Frozen path and score decomposition",
    "new_inference": False,
    "gpu_used": False,
    "parameter_tuning": False,
    "decoder_modified": False,
    "production_changes": False,
    "independent_validation": False,
    "numpy_version": np.__version__
}

diagnostics = []
condition_rows = []

save("results.json", report)
save("diagnostics.json", diagnostics)
save("condition-diagnostics.json", condition_rows)

try:
    j10a, e10a = journal(
        "10A", 2,
        "1fb383de653ada117a29a3f0e3cc0303d3b3ce5b"
    )

    j10b, e10b = journal(
        "10B", 1,
        "ba240bab4b4ef7e62add2102fac473b29159afaa"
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

    predictions = read(verified(
        j10b / "package/predictions.json",
        "da308ef89a0aad17ed9866efafefe042d62164d5339d80ff8d30911c8f5b59b7"
    ))

    emissions = read(verified(
        j10b / "package/emission-inventory.json",
        "46bfa9047608150579d92dc9690340a12285d9f2b937fd8c71a7d3f0511c18a0"
    ))

    source08 = verified(
        j08 / "package/reproduce.py",
        "98e6fb0c97886e15f1527d2a73b00b0866a3858ee837648e409cf8e3c9bce774"
    )

    source09 = verified(
        j09 / "package/reproduce.py",
        "4764ef6235116e64785a0ea6f95b5a79348d8715fb110ee80f8ec69ea959f6de"
    )

    decoder = extract(source08, "baseline_decode")

    activity_function = extract(
        source09,
        "activity_contribution"
    )

    vocab = yaml.safe_load(verified(
        model / "vocab.yaml",
        "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
    ).read_text())

    require(vocab["SP"] == 0, "SP index mismatch")

    ids = [vocab[x] for x in ("SP", "aa", "iy")]

    input_index = {r["fixture"]: r for r in inputs}
    prediction_index = {
        r["fixture"]: r for r in predictions
    }
    emission_index = {
        r["fixture"]: r for r in emissions
    }

    require(
        len(inputs) == len(predictions)
        == len(emissions) == 94
        and len(input_index) == 94
        and set(input_index)
            == set(prediction_index)
            == set(emission_index),
        "Incomplete or mismatched cohort"
    )

    # No condition labels or reference boundaries are
    # loaded during this diagnostic stage.
    for index, name in enumerate(
        sorted(input_index),
        start=1
    ):
        item = input_index[name]
        prediction = prediction_index[name]
        emission = emission_index[name]

        require(
            emission["audio_sha256"]
                == item["audio_sha256"],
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
            "Invalid frozen frame emissions"
        )

        selected = frame[:, ids].astype(np.float64)

        selected -= selected.max(
            axis=1, keepdims=True
        )

        logp = selected - np.log(
            np.exp(selected).sum(
                axis=1, keepdims=True
            )
        )

        activity, scale = activity_function(
            audio_path, T, dt
        )

        rms, relative, unclipped, rms_scale = (
            rms_profile(audio_path, T, dt)
        )

        require(
            abs(scale - rms_scale) < 1e-10
            and abs(scale - prediction["rms_scale"])
                < 1e-10,
            "Frozen RMS normalization mismatch"
        )

        clipped = np.clip(
            unclipped, 0.01, 0.99
        )

        require(
            np.allclose(
                activity[:, 0],
                np.log1p(-clipped),
                atol=1e-10,
                rtol=0
            )
            and np.allclose(
                activity[:, 1],
                np.log(clipped),
                atol=1e-10,
                rtol=0
            ),
            "Activity reproduction mismatch"
        )

        baseline = decoder(logp, dt)

        candidate = decoder(
            logp + activity, dt
        )

        require(
            np.allclose(
                baseline,
                prediction["baseline"],
                atol=1e-8,
                rtol=0
            )
            and np.allclose(
                candidate,
                prediction["activity_candidate"],
                atol=1e-8,
                rtol=0
            ),
            "Frozen prediction parity failure: " + name
        )

        labels_b, geometry_b = path_labels(
            baseline, T, dt
        )

        labels_a, geometry_a = path_labels(
            candidate, T, dt
        )

        scores_b = score(
            logp, activity, labels_b
        )

        scores_a = score(
            logp, activity, labels_a
        )

        delta = {
            key: scores_a[key] - scores_b[key]
            for key in scores_b
        }

        require(
            delta["frame_score"] <= 1e-6,
            "Baseline objective optimality mismatch"
        )

        require(
            delta["combined_score"] >= -1e-6,
            "Combined objective optimality mismatch"
        )

        require(
            abs(
                delta["combined_score"]
                - delta["frame_score"]
                - delta["activity_score"]
            ) < 1e-6,
            "Score decomposition mismatch"
        )

        absorbed = (
            (labels_b == 0)
            & (labels_a != 0)
        )

        restored = (
            (labels_b != 0)
            & (labels_a == 0)
        )

        changed = labels_b != labels_a
        frame_indices = np.arange(T)

        frame_delta = (
            logp[frame_indices, labels_a]
            - logp[frame_indices, labels_b]
        )

        activity_delta = (
            activity[frame_indices, labels_a]
            - activity[frame_indices, labels_b]
        )

        def subset(mask):
            count = int(mask.sum())

            return {
                "frames": count,
                "frame_score_change": float(
                    frame_delta[mask].sum()
                ),
                "activity_score_change": float(
                    activity_delta[mask].sum()
                ),
                "combined_score_change": float(
                    (
                        frame_delta[mask]
                        + activity_delta[mask]
                    ).sum()
                ),
                "activity_probability_quantiles":
                    quantiles(clipped[mask]),
                "relative_rms_quantiles":
                    quantiles(relative[mask])
            }

        # Descriptive, reference-independent floor proxies.
        # No threshold or gating decision is applied.
        floor_p10 = float(np.percentile(rms, 10))
        floor_p25 = float(np.percentile(rms, 25))

        diagnostics.append({
            "fixture": name,
            "frames": T,
            "frame_period_seconds": dt,
            "frozen_prediction_parity": True,
            "baseline_geometry": geometry_b,
            "activity_geometry": geometry_a,
            "baseline_path_scores": scores_b,
            "activity_path_scores": scores_a,
            "candidate_minus_baseline": delta,
            "changed_frames": subset(changed),
            "absorbed_baseline_silence": subset(absorbed),
            "restored_silence": subset(restored),
            "relative_rms_quantiles":
                quantiles(relative),
            "activity_probability_quantiles":
                quantiles(clipped),
            "lower_clipped_frames":
                int((unclipped < 0.01).sum()),
            "upper_clipped_frames":
                int((unclipped > 0.99).sum()),
            "upper_clipped_fraction":
                float((unclipped > 0.99).mean()),
            "lower_clipped_fraction":
                float((unclipped < 0.01).mean()),
            "rms_floor_proxies": {
                "p10": floor_p10,
                "p25": floor_p25,
                "p95": scale,
                "p10_over_p95": floor_p10 / scale,
                "p25_over_p95": floor_p25 / scale
            }
        })

        save("diagnostics.json", diagnostics)

        print(
            f"[{index}/94] {name}: "
            "path parity and scores verified",
            flush=True
        )

    require(
        len(diagnostics) == 94,
        "Incomplete diagnostic cohort"
    )

    report["reference_free_diagnostics_sha256"] = sha(
        out / "diagnostics.json"
    )

    report["diagnostic_freeze_completed"] = True
    save("results.json", report)

    # Only now associate acoustic condition labels
    # and reference-relative errors.
    refs = read(verified(
        j10a / "package/references.json",
        "20d310bb063fa00b8b74f76abc9703bb5ed44b89b9cd703adb29d934b844971c"
    ))

    metrics = read(verified(
        j10b / "package/metrics.json",
        "d9a3d2d703097ca1b683d593b45a62e80a0e83fe3e2ce4ec66dad1846246c666"
    ))

    reference_index = {
        r["fixture"]: r for r in refs
    }

    diagnostic_index = {
        r["fixture"]: r for r in diagnostics
    }

    require(
        len(refs) == 94
        and set(reference_index) == set(diagnostic_index)
        and len(metrics) == 376,
        "Reference or metric inventory mismatch"
    )

    conditions = sorted({
        row["condition"] for row in refs
    })

    require(
        len(conditions) == 24,
        "Incomplete condition inventory"
    )

    def summarize(rows):
        result = {"fixtures": len(rows)}

        for variant, geometry_key in (
            ("baseline", "baseline_geometry"),
            ("activity", "activity_geometry")
        ):
            geometry = [
                r[geometry_key] for r in rows
            ]

            result[variant] = {
                "complete_collapse_count": sum(
                    g["complete_silence_collapse"]
                    for g in geometry
                ),
                "internal_gap_collapse_count": sum(
                    g["internal_gap_collapse"]
                    for g in geometry
                ),
                "zero_leading_sp_count": sum(
                    g["leading_sp_frames"] == 0
                    for g in geometry
                ),
                "zero_trailing_sp_count": sum(
                    g["trailing_sp_frames"] == 0
                    for g in geometry
                ),
                "mean_total_sp_frames": float(np.mean([
                    g["total_sp_frames"]
                    for g in geometry
                ]))
            }

        result["mean_upper_clipped_fraction"] = float(
            np.mean([
                r["upper_clipped_fraction"]
                for r in rows
            ])
        )

        result["mean_lower_clipped_fraction"] = float(
            np.mean([
                r["lower_clipped_fraction"]
                for r in rows
            ])
        )

        result["score_delta_quantiles"] = {
            key: quantiles([
                r["candidate_minus_baseline"][key]
                for r in rows
            ])
            for key in (
                "frame_score",
                "activity_score",
                "combined_score"
            )
        }

        result["floor_ratio_quantiles"] = quantiles([
            r["rms_floor_proxies"]["p10_over_p95"]
            for r in rows
        ])

        result["absorbed_silence_frames"] = sum(
            r["absorbed_baseline_silence"]["frames"]
            for r in rows
        )

        return result

    for condition in conditions:
        rows = [
            diagnostic_index[r["fixture"]]
            for r in refs
            if r["condition"] == condition
        ]

        result = summarize(rows)
        result["condition"] = condition

        condition_rows.append(result)

    save(
        "condition-diagnostics.json",
        condition_rows
    )

    failed_conditions = {
        "noise_15db",
        "noise_5db",
        "tone_20db",
        "tone_10db",
        "tone_0db"
    }

    failed_names = {
        r["fixture"]
        for r in refs
        if r["condition"] in failed_conditions
    }

    failed_rows = [
        diagnostic_index[name]
        for name in sorted(failed_names)
    ]

    require(
        len(failed_rows) == 20,
        "Unexpected failure-stratum size"
    )

    collapse_count = sum(
        r["activity_geometry"]["complete_silence_collapse"]
        for r in failed_rows
    )

    failed_metrics = [
        r for r in metrics
        if r["fixture"] in failed_names
        and r["variant"] == "activity_candidate"
    ]

    require(
        len(failed_metrics) == 40,
        "Incomplete failure-stratum metrics"
    )

    positive_duration_errors = sum(
        r["duration_error_ms"] > 0
        for r in failed_metrics
    )

    # Independently check the error identity.
    geometry_mae = []

    for name in sorted(failed_names):
        row = diagnostic_index[name]

        reference_entry = reference_index[name]

        ref = read(verified(
            e10a / "references" / (name + ".json"),
            reference_entry["reference_sha256"]
        ))

        require(
            ref["audio_sha256"]
                == input_index[name]["audio_sha256"],
            "Reference audio provenance mismatch"
        )

        true_duration = sum(
            s["end_sample"] - s["start_sample"]
            for s in ref["segments"]
        ) / 44100

        predicted_duration = (
            row["activity_geometry"]["lexical_frames"]
            * row["frame_period_seconds"]
        )

        errors = [
            r["duration_error_ms"]
            for r in failed_metrics
            if r["fixture"] == name
        ]

        require(
            len(errors) == 2,
            "Unexpected duration metric count"
        )

        observed_mae = float(
            np.mean(np.abs(errors))
        )

        implied_mae = (
            1000
            * (predicted_duration - true_duration)
            / 2
        )

        geometry_mae.append({
            "fixture": name,
            "observed_duration_mae_ms": observed_mae,
            "geometry_implied_mae_ms": implied_mae,
            "identity_verified": bool(
                abs(observed_mae - implied_mae) < 1e-6
            )
        })

    save("geometry-identity.json", geometry_mae)

    report.update({
        "result": "diagnostics_completed",
        "fixtures": 94,
        "conditions": 24,
        "all_frozen_predictions_reproduced": True,
        "all": summarize(diagnostics),
        "failure_stratum": summarize(failed_rows),
        "issue_46_reaggregation": {
            "expected_collapsed_fixtures": 20,
            "observed_collapsed_fixtures":
                collapse_count,
            "expected_positive_duration_errors": 40,
            "observed_positive_duration_errors":
                positive_duration_errors,
            "minimum_duration_error_ms": float(min(
                r["duration_error_ms"]
                for r in failed_metrics
            )),
            "geometry_identity_verified_count": sum(
                r["identity_verified"]
                for r in geometry_mae
            )
        },
        "condition_diagnostics_sha256": sha(
            out / "condition-diagnostics.json"
        ),
        "geometry_identity_sha256": sha(
            out / "geometry-identity.json"
        ),
        "limitations": [
            "Previously exposed synthetic cohort",
            "No fresh inference or decoder optimization",
            "Path comparison is not constrained-path optimization",
            "Score decomposition explains objective ranking",
            "Acoustic floor proxies are not vocal classifiers",
            "No reference-derived production gating",
            "No independent natural singing validation"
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
