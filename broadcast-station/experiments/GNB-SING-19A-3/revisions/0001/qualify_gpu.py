import gc
import hashlib
import itertools
import json
import time

from pathlib import Path

import numpy as np
import torch

import occupancy
import gpu_occupancy

OUT = Path(__file__).resolve().parent

def require(ok,message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def save(name,value):
    (OUT/name).write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        )+"\n"
    )

def normalize(raw):
    raw = raw.astype(
        np.float64,copy=True
    )

    raw -= raw.max(
        axis=1,keepdims=True
    )

    return raw-np.log(
        np.exp(raw).sum(
            axis=1,keepdims=True
        )
    )

def oracle(logp,phones,optional_silence):
    """
    Independent duration-allocation enumeration.
    No dependency on the Viterbi state graph.
    """

    T = len(logp)
    N = len(phones)

    count = (
        2*N+1
        if optional_silence
        else N
    )

    best = -np.inf
    winners = []

    for durations in itertools.product(
        range(T+1),
        repeat=count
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
            winners = [segments]

        elif abs(score-best)<=1e-12:
            winners.append(segments)

    if not np.isfinite(best):
        return None

    return {
        "score":best,
        "segments":winners
    }

require(
    torch.version.hip
    and torch.cuda.is_available(),
    "ROCm GPU unavailable"
)

rng = np.random.default_rng(20261130)

started = time.monotonic()

passed = 0
feasible = 0
impossible = 0

maximum_oracle_residual = 0.0
maximum_cpu_residual = 0.0
maximum_reconstruction_residual = 0.0

sequences = [
    [1],[2],[1,2],[1,1],[2,1],[2,2]
]

print(
    "=== GPU OCCUPANCY ORACLE COMPARISONS ===",
    flush=True
)

for phones in sequences:
    for frames in range(1,7):
        raw = normalize(
            rng.normal(size=(frames,3))
        )

        for matrix in (
            raw,
            np.zeros_like(raw)
        ):
            for silence in (False,True):
                expected = oracle(
                    matrix,phones,silence
                )

                cpu = occupancy.decode(
                    matrix,phones,
                    optional_silence=silence
                )

                gpu = gpu_occupancy.decode(
                    matrix,phones,
                    optional_silence=silence
                )

                require(
                    (expected is None)
                    ==(cpu is None)
                    ==(gpu is None),
                    "GPU feasibility mismatch"
                )

                passed += 1

                if gpu is None:
                    impossible += 1
                    continue

                feasible += 1

                oracle_residual = abs(
                    gpu["score"]-expected["score"]
                )

                cpu_residual = abs(
                    gpu["score"]-cpu["score"]
                )

                require(
                    oracle_residual<=1e-10
                    and cpu_residual<=1e-10,
                    "GPU objective mismatch"
                )

                require(
                    np.array_equal(
                        cpu["path"],gpu["path"]
                    ),
                    "Deterministic CPU/GPU path mismatch"
                )

                actual = [
                    (
                        s["start_frame"],
                        s["end_frame"]
                    )
                    for s in gpu["segments"]
                ]

                require(
                    actual in expected["segments"],
                    "GPU boundary oracle mismatch"
                )

                maximum_oracle_residual = max(
                    maximum_oracle_residual,
                    oracle_residual
                )

                maximum_cpu_residual = max(
                    maximum_cpu_residual,
                    cpu_residual
                )

                maximum_reconstruction_residual = max(
                    maximum_reconstruction_residual,
                    gpu["objective_residual"]
                )

    print(
        "Oracle target passed:",phones,
        flush=True
    )

require(
    passed==144
    and feasible==128
    and impossible==16,
    "Incomplete oracle suite"
)

# Structural controls.

dominant = np.full(
    (100,3),-100.0
)

dominant[:,0] = 0.0

fit = gpu_occupancy.decode(
    dominant,[1,2,1],
    optional_silence=True
)

require(
    len(fit["segments"])==3
    and all(
        s["end_frame"]>s["start_frame"]
        for s in fit["segments"]
    ),
    "Complete silence collapse detected"
)

synthetic = np.full(
    (150,3),-30.0
)

synthetic[:10,0] = 0.0
synthetic[10:110,1] = 0.0
synthetic[110:120,0] = 0.0
synthetic[120:140,2] = 0.0
synthetic[140:,0] = 0.0

fit = gpu_occupancy.decode(
    synthetic,[1,2],
    optional_silence=True
)

sustained = [
    (
        s["start_frame"],
        s["end_frame"]
    )
    for s in fit["segments"]
]

require(
    sustained==[(10,110),(120,140)],
    "Sustained occupancy control failed"
)

repeated = np.full(
    (30,2),-25.0
)

repeated[:10,1] = 0.0
repeated[10:20,0] = 0.0
repeated[20:,1] = 0.0

fit = gpu_occupancy.decode(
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
    "Repeated occurrence control failed"
)

# Moderate deterministic equivalence tests.

moderate = []

print(
    "=== MODERATE CPU/GPU EQUIVALENCE ===",
    flush=True
)

for n,frames in (
    (10,100),
    (30,500),
    (60,1200)
):
    phones = rng.integers(
        1,40,size=n
    ).tolist()

    raw = normalize(
        rng.normal(size=(frames,40))
    )

    for silence in (False,True):
        t0 = time.monotonic()

        cpu = occupancy.decode(
            raw,phones,
            optional_silence=silence
        )

        cpu_seconds = time.monotonic()-t0

        gpu = gpu_occupancy.decode(
            raw,phones,
            optional_silence=silence
        )

        residual = abs(
            cpu["score"]-gpu["score"]
        )

        require(
            residual<=1e-9,
            "Moderate objective mismatch"
        )

        require(
            np.array_equal(
                cpu["path"],gpu["path"]
            ),
            "Moderate path mismatch"
        )

        row = {
            "occurrences":n,
            "frames":frames,
            "optional_silence":silence,
            "states":gpu["states"],
            "maximum_residual":residual,
            "cpu_seconds":cpu_seconds,
            "gpu_seconds":gpu["elapsed_seconds"],
            "identical_path":True
        }

        moderate.append(row)

        print(
            json.dumps(row),
            flush=True
        )

# Full-recording-scale workload.
# Largest fixture exceeds the longest natural
# SOFA frame sequence and target count.

scalability = []

print(
    "=== FULL-RECORDING GPU SCALABILITY ===",
    flush=True
)

for n,frames in (
    (100,10000),
    (300,30000),
    (650,66000)
):
    phones = rng.integers(
        1,40,size=n
    ).tolist()

    raw = normalize(
        rng.normal(size=(frames,40))
    )

    for silence in (False,True):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        gpu = gpu_occupancy.decode(
            raw,phones,
            optional_silence=silence
        )

        require(
            gpu is not None
            and len(gpu["segments"])==n,
            "Incomplete full-scale occupancy path"
        )

        require(
            gpu["objective_residual"]<=1e-8,
            "Full-scale objective reconstruction failed"
        )

        durations = np.asarray([
            s["end_frame"]-s["start_frame"]
            for s in gpu["segments"]
        ])

        require(
            (durations>=1).all(),
            "Missing mandatory lexical occupancy"
        )

        row = {
            "occurrences":n,
            "frames":frames,
            "states":gpu["states"],
            "optional_silence":silence,
            "objective_residual":
                gpu["objective_residual"],
            "lexical_frames":
                gpu["lexical_frames"],
            "silence_frames":
                gpu["silence_frames"],
            "one_frame_occurrences":
                int((durations==1).sum()),
            "gpu_recurrence_seconds":
                gpu["gpu_recurrence_seconds"],
            "elapsed_seconds":
                gpu["elapsed_seconds"],
            "peak_gpu_allocated_bytes":
                torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes":
                torch.cuda.max_memory_reserved()
        }

        scalability.append(row)

        save(
            "scalability-progress.json",
            scalability
        )

        print(
            json.dumps(row,indent=2),
            flush=True
        )

        del gpu

    del raw

result = {
    "experiment":"GNB-SING-19A-2",
    "complete":True,
    "gpu_used":True,
    "cpu_fallback":False,
    "device":torch.cuda.get_device_name(0),
    "torch":torch.__version__,
    "hip":torch.version.hip,
    "precision":"float64",
    "oracle_comparisons":passed,
    "feasible_cases":feasible,
    "impossible_cases":impossible,
    "maximum_oracle_residual":
        maximum_oracle_residual,
    "maximum_cpu_residual":
        maximum_cpu_residual,
    "maximum_reconstruction_residual":
        maximum_reconstruction_residual,
    "deterministic_path_equivalence":True,
    "silence_collapse_prevented":True,
    "sustained_occupancy_control_passed":True,
    "repeated_occurrence_control_passed":True,
    "moderate_comparisons":moderate,
    "scalability":scalability,
    "duration_caps":False,
    "occupancy_sha256":
        sha(OUT/"occupancy.py"),
    "gpu_occupancy_sha256":
        sha(OUT/"gpu_occupancy.py"),
    "qualification_sha256":
        sha(OUT/"qualify_gpu.py"),
    "natural_references_opened":False,
    "natural_audio_accessed":False,
    "new_acoustic_inference":False,
    "production_changes":False,
    "elapsed_seconds":
        time.monotonic()-started
}

save("results.json",result)

print(json.dumps(result,indent=2))

print("=== GPU OCCUPANCY QUALIFICATION COMPLETE ===")
