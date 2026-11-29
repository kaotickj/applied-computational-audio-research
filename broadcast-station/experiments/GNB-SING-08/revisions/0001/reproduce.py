"""Controlled edge-score ablation. AI-assisted research."""
import hashlib
import itertools
import json
import sys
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
        and receipt["academic"] == "verified",
        "Parent receipt mismatch: " + number
    )

    return j, Path(
        read(j / "registration.json")["evidence_root"]
    )

def baseline_decode(scores, dt):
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

    require(np.isfinite(dp[T]), "No baseline path")

    intervals = []
    stop = T

    for previous in reversed(back):
        begin = int(previous[stop])
        require(begin >= 0, "Invalid baseline backtrack")

        intervals.append([begin * dt, stop * dt])
        stop = begin

    require(stop == 0, "Incomplete baseline path")

    intervals.reverse()

    return [intervals[1], intervals[3]]

def legal_sequences():
    # Leading, inter-phone and trailing SP are optional.
    for leading, middle, trailing in itertools.product(
        (False, True), repeat=3
    ):
        states = (
            ([0] if leading else [])
            + [1]
            + ([0] if middle else [])
            + [2]
            + ([0] if trailing else [])
        )

        yield states

def edge_decode(scores, edge, weight):
    """Exact additive DP over legal nonempty-state paths."""
    T = len(scores)

    # A constant stay term cancels between complete paths.
    # Each actual transition replaces stay with edge.
    edge = np.clip(edge, 0.01, 0.99)

    bonus = weight * (
        np.log(edge) - np.log1p(-edge)
    )

    best_score = -np.inf
    best_intervals = None

    for states in legal_sequences():
        if len(states) > T:
            continue

        prefix = np.vstack([
            np.zeros(3),
            np.cumsum(scores, axis=0)
        ])

        dp = np.full(T + 1, -np.inf)
        dp[0] = 0
        back = []

        for index, state in enumerate(states):
            next_dp = np.full(T + 1, -np.inf)
            previous = np.full(T + 1, -1, dtype=np.int32)

            maximum = -np.inf
            best_start = -1

            # Maintain the maximum prefix candidate.
            # Every retained state occupies at least one frame.
            for stop in range(1, T + 1):
                start = stop - 1

                value = (
                    dp[start] - prefix[start, state]
                )

                if index:
                    value += bonus[start]

                if value > maximum:
                    maximum = value
                    best_start = start

                if np.isfinite(maximum):
                    next_dp[stop] = (
                        maximum + prefix[stop, state]
                    )
                    previous[stop] = best_start

            dp = next_dp
            back.append(previous)

        if dp[T] <= best_score:
            continue

        intervals = []
        stop = T

        for state, previous in reversed(
            list(zip(states, back))
        ):
            begin = int(previous[stop])

            require(
                0 <= begin < stop,
                "Invalid edge backtrack"
            )

            intervals.append((state, begin, stop))
            stop = begin

        require(stop == 0, "Incomplete edge path")

        best_score = float(dp[T])
        best_intervals = list(reversed(intervals))

    require(
        best_intervals is not None,
        "No legal edge path"
    )

    return best_score, best_intervals

def self_test():
    rng = np.random.default_rng(20261129)

    for T in range(2, 9):
        for _ in range(5):
            scores = rng.normal(size=(T, 3))
            edge = rng.uniform(0.01, 0.99, T)

            for weight in (0.0, 1.0):
                actual, _ = edge_decode(
                    scores, edge, weight
                )

                expected = -np.inf

                bonus = weight * (
                    np.log(edge) - np.log1p(-edge)
                )

                for states in legal_sequences():
                    for cuts in itertools.combinations(
                        range(1, T),
                        len(states) - 1
                    ):
                        endpoints = (0,) + cuts + (T,)

                        score = sum(
                            scores[
                                endpoints[i]:
                                endpoints[i + 1],
                                state
                            ].sum()
                            for i, state in enumerate(states)
                        )

                        score += sum(
                            bonus[c] for c in cuts
                        )

                        expected = max(expected, score)

                require(
                    abs(actual - expected) < 1e-8,
                    "Exhaustive decoder test failed"
                )

    return 70

def lexical_intervals(intervals, dt):
    return [
        [begin * dt, stop * dt]
        for state, begin, stop in intervals
        if state != 0
    ]

def path_score(scores, intervals):
    return sum(
        scores[begin:stop, state].sum()
        for state, begin, stop in intervals
    )

report = {
    "experiment": "GNB-SING-08",
    "revision": 1,
    "edge_weight": 1.0,
    "edge_probability_clip": [0.01, 0.99],
    "activity_term": False,
    "duration_penalty": False,
    "new_inference": False,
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
    report["exhaustive_tests_passed"] = self_test()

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

    inventory = read(verified(
        j5 / "package/emission-inventory.json",
        "090e430d1845a62e16f719b9809496282fcdccd4397d6ea20dcbc016a5b48773"
    ))

    old = read(verified(
        j5 / "package/predictions.json",
        "a1e08c7b977327ca9bfff170ed15a8f1acb2c58c827b3412e03331119e994c43"
    ))

    activity = read(verified(
        j7 / "package/predictions.json",
        "329f5dd8a22c09b41a7a5ca75e66c756ac9245bbcb200ff5f3c453fb07a31323"
    ))

    vocab_path = verified(
        model / "vocab.yaml",
        "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
    )

    vocab = yaml.safe_load(vocab_path.read_text())
    require(vocab["SP"] == 0, "SP index mismatch")

    ids = [vocab[x] for x in ("SP", "aa", "iy")]

    prior = {r["fixture"]: r for r in old}
    activity_prior = {r["fixture"]: r for r in activity}

    require(
        len(inventory) == len(prior)
        == len(activity_prior) == 20,
        "Incomplete cohort"
    )

    require(
        {r["fixture"] for r in inventory}
        == set(prior) == set(activity_prior),
        "Fixture identity mismatch"
    )

    # No reference manifest or reference boundaries
    # are loaded during candidate decoding.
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

        baseline = baseline_decode(logp, dt)

        require(
            np.allclose(
                baseline,
                prior[name]["segmental"],
                atol=1e-8,
                rtol=0
            ),
            "Frozen baseline mismatch: " + name
        )

        edge_prob = np.clip(
            (
                1 / (
                    1 + np.exp(-np.clip(edge, -700, 700))
                ) - 0.1
            ) / 0.8,
            0, 1
        )

        edge_prob = np.clip(
            edge_prob + np.r_[0, edge_prob[:-1]],
            0, 1
        )

        zero_score, zero_path = edge_decode(
            logp, edge_prob, 0.0
        )

        zero_intervals = lexical_intervals(
            zero_path, dt
        )

        require(
            np.allclose(
                zero_intervals,
                baseline,
                atol=1e-8,
                rtol=0
            ),
            "Zero-edge graph parity failed: " + name
        )

        candidate_score, candidate_path = edge_decode(
            logp, edge_prob, 1.0
        )

        candidate = lexical_intervals(
            candidate_path, dt
        )

        predictions.append({
            "fixture": name,
            "baseline": baseline,
            "edge_candidate": candidate,
            "frozen_activity_candidate":
                activity_prior[name]["activity_candidate"],
            "zero_edge_parity": True,
            "baseline_objective": zero_score,
            "edge_objective": candidate_score,
            "edge_candidate_frame_score": float(
                path_score(logp, candidate_path)
            )
        })

        save("predictions.json", predictions)

        print(name, "baseline and edge graph verified",
              flush=True)

    require(len(predictions) == 20, "Incomplete predictions")

    report["predictions_sha256"] = sha(
        out / "predictions.json"
    )

    report["baseline_parity"] = True
    report["zero_edge_graph_parity"] = True

    save("results.json", report)

    # Only now access construction-defined references.
    fixtures = read(verified(
        j2 / "package/results.json",
        "058d7e19c5ae6a4f6b3f9218421fb369ff7184c3c6845554a3e35ce89df89513"
    ))["fixtures"]

    refs = {r["fixture"]: r for r in fixtures}

    variants = (
        "baseline",
        "edge_candidate",
        "frozen_activity_candidate"
    )

    for prediction in predictions:
        name = prediction["fixture"]
        fixture = refs[name]

        ref = read(verified(
            e2 / "fixtures" / (name + ".json"),
            fixture["reference_sha256"]
        ))

        for variant in variants:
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

    baseline_rows = [
        r for r in metrics
        if r["variant"] == "baseline"
    ]

    comparisons = {}

    for variant in variants[1:]:
        candidate_rows = [
            r for r in metrics
            if r["variant"] == variant
        ]

        paired = {}

        for key in keys:
            delta = np.array([
                abs(b[key]) - abs(a[key])
                for a, b in zip(
                    baseline_rows, candidate_rows
                )
            ])

            paired[key] = {
                "improved": int((delta < -0.001).sum()),
                "worsened": int((delta > 0.001).sum()),
                "unchanged": int(
                    (abs(delta) <= 0.001).sum()
                ),
                "regressions_over_80ms":
                    int((delta > 80).sum()),
                "maximum_regression_ms":
                    float(max(0, delta.max()))
            }

        comparisons[variant] = paired

    report.update({
        "result": "cohort_evaluated",
        "fixtures": 20,
        "occurrences_per_variant": 40,
        "groups": groups,
        "paired_comparisons": comparisons,
        "metrics_sha256": sha(out / "metrics.json"),
        "limitations": [
            "Exposed synthetic development cohort",
            "Exploratory fixed edge weight",
            "Not a reproduction of native SOFA decoding",
            "Activity comparator frozen from experiment 07",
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
