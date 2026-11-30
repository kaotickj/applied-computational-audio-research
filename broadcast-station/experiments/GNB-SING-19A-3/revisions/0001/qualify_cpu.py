import hashlib
import itertools
import json
import time

from pathlib import Path

import numpy as np

import occupancy

OUT = Path(__file__).resolve().parent

def require(ok,message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def independent_oracle(
    logp,phones,optional_silence
):
    """
    Enumerate duration allocations independently
    of the decoder's state graph.

    Mandatory lexical duration >= 1.
    Optional silence duration >= 0.
    """

    T = len(logp)
    N = len(phones)

    count = 2*N+1 if optional_silence else N

    best = -np.inf

    best_segments = []

    for durations in itertools.product(
        range(T+1),repeat=count
    ):
        if sum(durations)!=T:
            continue

        lexical = (
            durations[1::2]
            if optional_silence
            else durations
        )

        if any(d<1 for d in lexical):
            continue

        labels = []

        segments = []

        if optional_silence:
            labels.extend(
                [0]*durations[0]
            )

            for i,p in enumerate(phones):
                start = len(labels)

                labels.extend(
                    [p]*durations[2*i+1]
                )

                segments.append(
                    (start,len(labels))
                )

                labels.extend(
                    [0]*durations[2*i+2]
                )

        else:
            for p,d in zip(phones,durations):
                start = len(labels)

                labels.extend([p]*d)

                segments.append(
                    (start,len(labels))
                )

        score = 0.0

        for t,label in enumerate(labels):
            score += float(logp[t,label])

        if score>best+1e-12:
            best = score
            best_segments = [segments]

        elif abs(score-best)<=1e-12:
            best_segments.append(segments)

    if not np.isfinite(best):
        return None

    return {
        "score":best,
        "segments":best_segments
    }

rng = np.random.default_rng(20261130)

started = time.monotonic()

passed = 0
feasible = 0
impossible = 0

maximum_residual = 0.0

sequences = [
    [1],
    [2],
    [1,2],
    [1,1],
    [2,1],
    [2,2]
]

for phones in sequences:
    for frames in range(1,7):
        raw = rng.normal(
            size=(frames,3)
        )

        raw -= raw.max(
            axis=1,keepdims=True
        )

        logp = raw-np.log(
            np.exp(raw).sum(
                axis=1,keepdims=True
            )
        )

        for matrix in (
            logp,
            np.zeros_like(logp)
        ):
            for silence in (False,True):
                expected = independent_oracle(
                    matrix,phones,silence
                )

                actual = occupancy.decode(
                    matrix,phones,
                    optional_silence=silence
                )

                require(
                    (expected is None)
                    ==(actual is None),
                    "Feasibility mismatch"
                )

                passed += 1

                if actual is None:
                    impossible += 1
                    continue

                feasible += 1

                residual = abs(
                    expected["score"]
                    -actual["score"]
                )

                require(
                    residual<=1e-10,
                    "Occupancy oracle mismatch"
                )

                segments = [
                    (
                        s["start_frame"],
                        s["end_frame"]
                    )
                    for s in actual["segments"]
                ]

                require(
                    segments in expected["segments"],
                    "Boundary oracle mismatch"
                )

                maximum_residual = max(
                    maximum_residual,residual
                )

# Structural negative control:
# Even overwhelming silence emissions cannot
# remove a mandatory lexical occurrence.

silence_dominant = np.full(
    (100,3),-100.0
)

silence_dominant[:,0] = 0.0

mandatory = occupancy.decode(
    silence_dominant,[1,2,1],
    optional_silence=True
)

require(
    mandatory is not None
    and len(mandatory["segments"])==3,
    "Silence-state collapse"
)

require(
    all(
        s["end_frame"]>s["start_frame"]
        for s in mandatory["segments"]
    ),
    "Zero-duration lexical state"
)

# Sustained occupancy positive control.

synthetic = np.full(
    (150,3),-30.0
)

synthetic[:10,0] = 0.0
synthetic[10:110,1] = 0.0
synthetic[110:120,0] = 0.0
synthetic[120:140,2] = 0.0
synthetic[140:,0] = 0.0

sustained = occupancy.decode(
    synthetic,[1,2],
    optional_silence=True
)

actual = [
    (
        s["start_frame"],
        s["end_frame"]
    )
    for s in sustained["segments"]
]

require(
    actual==[(10,110),(120,140)],
    "Sustained occupancy reconstruction failed"
)

# Repeated phonetic occurrences remain distinct
# even when they have identical acoustic labels.

repeated = np.full(
    (30,2),-25.0
)

repeated[:10,1] = 0.0
repeated[10:20,0] = 0.0
repeated[20:,1] = 0.0

fit = occupancy.decode(
    repeated,[1,1],
    optional_silence=True
)

require(
    [
        (
            s["start_frame"],
            s["end_frame"]
        )
        for s in fit["segments"]
    ]==[(0,10),(20,30)],
    "Repeated occurrence identity failed"
)

require(
    passed==144,
    "Incomplete oracle suite"
)

result = {
    "experiment":
        "GNB-SING-19A-1",
    "complete":True,
    "oracle_comparisons":passed,
    "feasible_cases":feasible,
    "impossible_cases":impossible,
    "maximum_objective_residual":
        maximum_residual,
    "silence_collapse_prevented":True,
    "sustained_occupancy_control_passed":True,
    "repeated_occurrence_control_passed":True,
    "sustained_control_segments":actual,
    "duration_caps":False,
    "reference_timestamps_accessed":False,
    "natural_audio_accessed":False,
    "new_acoustic_inference":False,
    "gpu_used":False,
    "production_changes":False,
    "occupancy_sha256":
        sha(OUT/"occupancy.py"),
    "qualification_sha256":
        sha(OUT/"qualify.py"),
    "elapsed_seconds":
        time.monotonic()-started
}

(OUT/"results.json").write_text(
    json.dumps(result,indent=2)+"\n"
)

print(json.dumps(result,indent=2))

print("Evidence:",OUT)
print("=== OCCUPANCY DECODER QUALIFIED ===")
