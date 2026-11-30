import hashlib
import itertools
import json
import time

from pathlib import Path

import numpy as np
import torch

import gpu_occupancy
import local_repair

OUT = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def oracle(logp,phones,bonus,minimum):
    """
    Independent exhaustive segment-duration oracle.
    Does not use the expanded GPU state graph.
    """

    T = len(logp)
    N = len(phones)

    best = -np.inf
    winners = []

    for d in itertools.product(
        range(T+1),
        repeat=2*N+1
    ):
        if sum(d)!=T:
            continue

        if any(
            d[2*i+1]<minimum[i]
            for i in range(N)
        ):
            continue

        labels = [0]*d[0]
        segments = []

        for i,p in enumerate(phones):
            start = len(labels)

            labels.extend(
                [p]*d[2*i+1]
            )

            segments.append(
                (start,len(labels))
            )

            labels.extend(
                [0]*d[2*i+2]
            )

        entries = {
            start:i
            for i,(start,end) in enumerate(segments)
        }

        score = 0.0

        for t,p in enumerate(labels):
            if t in entries:
                score += float(
                    bonus[entries[t],t]
                )

            score += float(logp[t,p])

        if score>best+1e-12:
            best = score
            winners = [segments]

        elif abs(score-best)<=1e-12:
            winners.append(segments)

    if not np.isfinite(best):
        return None

    return best,winners

rng = np.random.default_rng(20261130)

started = time.monotonic()

cases = 0
feasible = 0
impossible = 0
maximum_residual = 0.0

for phones in (
    [1],[2],[1,2],[1,1],[2,1],[2,2]
):
    N = len(phones)

    for T in range(1,7):
        for m in (1,2):
            minimum = [m]*N

            for mode in (
                "acoustic",
                "entry_bonus",
                "uniform"
            ):
                logp = rng.normal(
                    size=(T,3)
                )

                bonus = np.zeros(
                    (N,T)
                )

                if mode=="entry_bonus":
                    bonus = rng.normal(
                        size=(N,T)
                    )

                if mode=="uniform":
                    logp[:] = 0

                expected = oracle(
                    logp,phones,
                    bonus,minimum
                )

                actual = local_repair.decode(
                    logp,phones,
                    bonus,minimum
                )

                cases += 1

                assert (
                    (expected is None)
                    ==(actual is None)
                )

                if actual is None:
                    impossible += 1
                    continue

                feasible += 1

                residual = abs(
                    actual["score"]
                    -expected[0]
                )

                maximum_residual = max(
                    maximum_residual,
                    residual
                )

                assert residual<=1e-10

                assert (
                    actual["segments"]
                    in expected[1]
                )

    print(
        "Oracle sequence passed:",
        phones,
        flush=True
    )

assert cases==216

# Acoustic-only equivalence with the previously
# qualified GPU implementation.

equivalence = []

for N,T in (
    (5,50),
    (20,200),
    (60,1200)
):
    phones = rng.integers(
        1,40,size=N
    ).tolist()

    for uniform in (False,True):
        raw = (
            np.zeros((T,40))
            if uniform else
            rng.normal(size=(T,40))
        )

        baseline = gpu_occupancy.decode(
            raw,phones,
            optional_silence=True
        )

        candidate = local_repair.decode(
            raw,phones
        )

        expected = [
            (
                s["start_frame"],
                s["end_frame"]
            )
            for s in baseline["segments"]
        ]

        assert candidate["segments"]==expected

        assert np.array_equal(
            candidate["path"],
            baseline["path"]
        )

        residual = abs(
            candidate["score"]
            -baseline["score"]
        )

        assert residual<=1e-10

        equivalence.append({
            "occurrences":N,
            "frames":T,
            "uniform":uniform,
            "objective_residual":residual,
            "identical_path":True
        })

# Controlled entry-bonus test.
# Uniform emissions make every ordinary
# acoustic alignment equally optimal.

raw = np.zeros((40,3))
bonus = np.zeros((2,40))

bonus[0,8] = 20
bonus[1,25] = 20

fit = local_repair.decode(
    raw,[1,2],bonus
)

assert [
    a for a,b in fit["segments"]
]==[8,25]

# Minimum occupancy control.
# Silence dominates every frame, but each
# occurrence must retain its full minimum.

raw = np.full((100,3),-30.0)
raw[:,0] = 0

fit = local_repair.decode(
    raw,[1,2,1],
    minimum_frames=[4,7,3]
)

assert [
    b-a for a,b in fit["segments"]
]==[4,7,3]

# Verify local acoustic-only optimality using
# windows cut from complete baseline paths.
# Preserve all frames outside the window.

local_checks = []

for iteration in range(20):
    phones = rng.integers(
        1,8,size=12
    ).tolist()

    raw = rng.normal(
        size=(250,8)
    )

    baseline = gpu_occupancy.decode(
        raw,phones,
        optional_silence=True
    )

    segments = [
        (
            r["start_frame"],
            r["end_frame"]
        )
        for r in baseline["segments"]
    ]

    i = int(rng.integers(1,6))
    j = i+3

    left = segments[i-1][1]
    right = segments[j+1][0]

    graph = __import__(
        "occupancy"
    ).build(phones)

    frame_labels = graph["labels"][
        baseline["path"]
    ]

    original_score = float(
        raw[
            np.arange(left,right),
            frame_labels[left:right]
        ].sum()
    )

    fit = local_repair.decode(
        raw[left:right],
        phones[i:j+1]
    )

    residual = abs(
        fit["score"]-original_score
    )

    assert residual<=1e-8

    local_checks.append({
        "objective_residual":residual,
        "window_frames":right-left,
        "occurrences":j-i+1
    })

# Bounded-window GPU scalability.

stress = []

for N,T in (
    (12,4000),
    (24,12000),
    (48,24000)
):
    phones = rng.integers(
        1,40,size=N
    ).tolist()

    raw = rng.normal(
        size=(T,40)
    )

    bonus = rng.normal(
        size=(N,T)
    )

    torch.cuda.reset_peak_memory_stats()

    t0 = time.monotonic()

    fit = local_repair.decode(
        raw,phones,bonus,
        minimum_frames=[2]*N
    )

    row = {
        "occurrences":N,
        "frames":T,
        "states":fit["states"],
        "objective_residual":
            fit["objective_residual"],
        "seconds":time.monotonic()-t0,
        "peak_gpu_allocated_bytes":
            torch.cuda.max_memory_allocated()
    }

    stress.append(row)

    print(
        json.dumps(row),
        flush=True
    )

result = {
    "experiment":"GNB-SING-19B-2-QUALIFICATION",
    "complete":True,
    "oracle_comparisons":cases,
    "feasible_cases":feasible,
    "impossible_cases":impossible,
    "maximum_oracle_residual":maximum_residual,
    "baseline_equivalence":equivalence,
    "local_optimality_comparisons":len(local_checks),
    "maximum_local_objective_residual":max(
        x["objective_residual"]
        for x in local_checks
    ),
    "entry_bonus_control_passed":True,
    "minimum_occupancy_control_passed":True,
    "stress_tests":stress,
    "gpu_used":True,
    "cpu_decoder_fallback":False,
    "natural_audio_accessed":False,
    "natural_references_accessed":False,
    "new_acoustic_inference":False,
    "production_changes":False,
    "local_repair_sha256":
        sha(OUT/"local_repair.py"),
    "qualification_sha256":
        sha(OUT/"qualify.py"),
    "elapsed_seconds":
        time.monotonic()-started
}

(OUT/"results.json").write_text(
    json.dumps(result,indent=2)+"\n"
)

print(json.dumps(result,indent=2))

print(
    "=== CONSTRAINED REPAIR QUALIFICATION COMPLETE ==="
)
