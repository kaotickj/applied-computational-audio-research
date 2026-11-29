"""Controlled acoustic activity ablation. AI-assisted research."""
import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np
import yaml

root, model, out = map(Path, sys.argv[1:4])

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(p):
    return json.loads(p.read_text())

def save(name, data):
    (out / name).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def verified(p, digest):
    require(sha(p) == digest, "Hash mismatch: " + p.name)
    return p

def journal(number, commit):
    j = (
        root / "experiment-journals"
        / f"broadcast-station--GNB-SING-{number}--1"
    )

    receipt = read(j / "finalization.json")

    require(
        receipt["commit"] == commit
        and receipt["academic"] == "verified",
        "Parent receipt mismatch: " + number
    )

    return j, Path(
        read(j / "registration.json")["evidence_root"]
    )

def decode(scores, dt):
    """Same segmental state graph and additive objective as 05."""
    T = len(scores)

    prefix = np.vstack([
        np.zeros(3),
        np.cumsum(scores, axis=0)
    ])

    dp = np.full(T + 1, -np.inf)
    dp[0] = 0

    back = []
    states = [0, 1, 0, 2, 0]

    for state in states:
        next_dp = np.full(T + 1, -np.inf)
        previous = np.full(T + 1, -1, dtype=np.int32)

        minimum = 0 if state == 0 else 1

        for stop in range(minimum, T + 1):
            starts = np.arange(stop - minimum + 1)

            values = (
                dp[starts]
                + prefix[stop, state]
                - prefix[starts, state]
            )

            best = int(np.argmax(values))

            if np.isfinite(values[best]):
                next_dp[stop] = values[best]
                previous[stop] = starts[best]

        dp = next_dp
        back.append(previous)

    require(np.isfinite(dp[T]), "No valid path")

    intervals = []
    stop = T

    for state, previous in reversed(
        list(zip(states, back))
    ):
        begin = int(previous[stop])

        require(begin >= 0, "Invalid backtrack")

        intervals.append([begin * dt, stop * dt])
        stop = begin

    require(stop == 0, "Incomplete backtrack")

    intervals.reverse()

    return [intervals[1], intervals[3]]

report = {
    "experiment": "GNB-SING-07",
    "revision": 1,
    "new_inference": False,
    "gpu_used": False,
    "independent_validation": False,
    "production_changes": False,
    "activity_weight": 1.0,
    "activity_floor": 0.01,
    "activity_ceiling": 0.99,
    "relative_rms_center": 0.05,
    "activity_logistic_slope": 2.0,
    "rms_window_ms": 20,
    "duration_penalty": False,
    "edge_term": False,
    "numpy_version": np.__version__
}

predictions = []
save("results.json", report)
save("predictions.json", predictions)
save("metrics.json", [])

try:
    j2, e2 = journal(
        "02",
        "8991d4ebf0e1a76d43bc7d159322054bcc38da56"
    )

    j5, e5 = journal(
        "05",
        "f163b9f37f86edaa1e2e25bab0b56146bc35c249"
    )

    journal(
        "06",
        "9c0092915fff15d51795539d2422edf8746d3ebb"
    )

    fixtures = read(verified(
        j2 / "package/results.json",
        "058d7e19c5ae6a4f6b3f9218421fb369ff7184c3c6845554a3e35ce89df89513"
    ))["fixtures"]

    inventory = read(verified(
        j5 / "package/emission-inventory.json",
        "090e430d1845a62e16f719b9809496282fcdccd4397d6ea20dcbc016a5b48773"
    ))

    old = read(verified(
        j5 / "package/predictions.json",
        "a1e08c7b977327ca9bfff170ed15a8f1acb2c58c827b3412e03331119e994c43"
    ))

    vocab_path = verified(
        model / "vocab.yaml",
        "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
    )

    vocab = yaml.safe_load(vocab_path.read_text())

    require(vocab["SP"] == 0, "SP index mismatch")

    ids = [vocab[x] for x in ("SP", "aa", "iy")]

    inv = {r["fixture"]: r for r in inventory}
    prior = {r["fixture"]: r for r in old}

    require(
        len(fixtures) == len(inv) == len(prior) == 20,
        "Incomplete cohort"
    )

    require(
        set(inv) == set(prior)
        == {r["fixture"] for r in fixtures},
        "Fixture identity mismatch"
    )

    # Decode and freeze all candidates before reference scoring.
    for fixture in fixtures:
        name = fixture["fixture"]
        item = inv[name]
        dt = item["frame_period_seconds"]

        path = verified(
            e5 / "private-emissions" / (name + ".npz"),
            item["sha256"]
        )

        with np.load(path, allow_pickle=False) as frozen:
            logits = frozen["frame_logits"]

        require(
            logits.ndim == 2
            and len(logits) == item["frames"]
            and np.isfinite(logits).all(),
            "Invalid frozen emissions"
        )

        selected = logits[:, ids].astype(np.float64)
        selected -= selected.max(axis=1, keepdims=True)

        logp = selected - np.log(
            np.exp(selected).sum(axis=1, keepdims=True)
        )

        baseline = decode(logp, dt)

        require(
            np.allclose(
                baseline,
                prior[name]["segmental"],
                atol=1e-8,
                rtol=0
            ),
            "Frozen baseline parity failed: " + name
        )

        audio_path = verified(
            e2 / "fixtures" / (name + ".wav"),
            fixture["audio_sha256"]
        )

        with wave.open(str(audio_path), "rb") as w:
            require(
                w.getframerate() == 44100
                and w.getnchannels() == 1
                and w.getsampwidth() == 2
                and w.getnframes()
                    == fixture["duration_samples"],
                "Unexpected waveform format"
            )

            audio = np.frombuffer(
                w.readframes(w.getnframes()),
                dtype="<i2"
            ).astype(float) / 32768

        centers = np.rint(
            np.arange(len(logp)) * dt * 44100
        ).astype(int)

        lo = np.clip(centers - 441, 0, len(audio))
        hi = np.clip(centers + 441, 0, len(audio))

        integral = np.r_[0, np.cumsum(audio * audio)]

        rms = np.sqrt(np.maximum(
            0,
            (integral[hi] - integral[lo])
            / np.maximum(1, hi - lo)
        ))

        # Reference-independent, per-recording normalization.
        scale = float(np.percentile(rms, 95))
        require(scale > 0, "No measurable acoustic energy")

        relative = rms / scale

        # Soft activity probability; never a hard gate.
        activity = 1 / (
            1 + np.exp(
                -2 * np.log(
                    np.maximum(relative, 1e-8) / 0.05
                )
            )
        )

        activity = np.clip(activity, 0.01, 0.99)

        contribution = np.column_stack([
            np.log1p(-activity),
            np.log(activity),
            np.log(activity)
        ])

        candidate = decode(logp + contribution, dt)

        predictions.append({
            "fixture": name,
            "baseline": baseline,
            "activity_candidate": candidate,
            "baseline_parity": True,
            "rms_scale": scale
        })

        save("predictions.json", predictions)

        print(name, "baseline verified; candidate frozen",
              flush=True)

    require(len(predictions) == 20, "Incomplete predictions")

    report["predictions_sha256"] = sha(
        out / "predictions.json"
    )

    report["baseline_parity"] = True
    save("results.json", report)

    # Reference scoring starts only after predictions are frozen.
    metrics = []

    for fixture, prediction in zip(fixtures, predictions):
        ref = read(verified(
            e2 / "fixtures"
                / (fixture["fixture"] + ".json"),
            fixture["reference_sha256"]
        ))

        for variant in ("baseline", "activity_candidate"):
            intervals = prediction[variant]

            require(
                len(intervals) == 2
                and intervals[0][1] <= intervals[1][0],
                "Invalid temporal ordering"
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
                    "fixture": fixture["fixture"],
                    "variant": variant,
                    "occurrence": i + 1,
                    "gap_seconds": fixture["gap_seconds"],
                    "pitch": fixture["pitch_condition"],
                    "sustain_seconds": fixture[
                        "sustain_seconds"
                    ],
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
        result = {"n": len(rows)}

        for key in keys:
            v = np.array([r[key] for r in rows])
            a = np.abs(v)

            result[key] = {
                "bias": float(v.mean()),
                "mae": float(a.mean()),
                "median_absolute": float(np.median(a)),
                "p95_absolute": float(np.percentile(a, 95)),
                "max_absolute": float(a.max())
            }

        return result

    groups = {}

    for variant in ("baseline", "activity_candidate"):
        rows = [
            m for m in metrics
            if m["variant"] == variant
        ]

        groups[variant] = {
            "all": summarize(rows),
            "sustained": summarize([
                m for m in rows if m["occurrence"] == 1
            ]),
            "following": summarize([
                m for m in rows if m["occurrence"] == 2
            ]),
            "sustained_by_gap": {
                str(g): summarize([
                    m for m in rows
                    if m["occurrence"] == 1
                    and m["gap_seconds"] == g
                ])
                for g in (0, 0.25)
            }
        }

    baseline_rows = [
        m for m in metrics if m["variant"] == "baseline"
    ]

    candidate_rows = [
        m for m in metrics
        if m["variant"] == "activity_candidate"
    ]

    require(
        len(baseline_rows) == len(candidate_rows) == 40,
        "Incomplete occurrence coverage"
    )

    paired = {}

    for key in keys:
        delta = np.array([
            abs(b[key]) - abs(a[key])
            for a, b in zip(baseline_rows, candidate_rows)
        ])

        paired[key] = {
            "improved": int((delta < -0.001).sum()),
            "worsened": int((delta > 0.001).sum()),
            "unchanged": int((abs(delta) <= 0.001).sum()),
            "regressions_over_80ms":
                int((delta > 80).sum()),
            "maximum_regression_ms":
                float(max(0, delta.max()))
        }

    report.update({
        "result": "cohort_evaluated",
        "fixtures": 20,
        "occurrences_per_variant": 40,
        "groups": groups,
        "paired_comparison": paired,
        "metrics_sha256": sha(out / "metrics.json"),
        "limitations": [
            "Exposed synthetic development cohort",
            "Exploratory fixed activity parameters",
            "Energy is not a universal vocal detector",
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
        str(exc)
        .replace(str(Path.home()), "$HOME")
    )

    save("results.json", report)
    save("status.json", {
        "scientific_status": "incomplete"
    })

    raise

print(json.dumps(report, indent=2), flush=True)
