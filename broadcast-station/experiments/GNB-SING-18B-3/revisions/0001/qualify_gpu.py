import gc
import hashlib
import importlib.util
import json
import math
import time

from pathlib import Path

import numpy as np
import torch

import lattice
import gpu_lattice

ROOT = Path.home()/"AgentShared/research"
OUT = Path(__file__).resolve().parent

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def save(name, value):
    path = OUT/name

    path.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        )+"\n"
    )

def normalize(x):
    x = x.astype(np.float64, copy=True)

    x -= x.max(
        axis=1, keepdims=True
    )

    x -= np.log(
        np.exp(x).sum(
            axis=1, keepdims=True
        )
    )

    return x

def load_legacy():
    journal = (
        ROOT/"experiment-journals"
        /"broadcast-station--GNB-SING-16B-4--1"
    )

    receipt = json.loads(
        (journal/"finalization.json").read_text()
    )

    require(
        receipt["commit"] ==
        "1f75773ec40528ed2837bb4732005adf5f2d1966"
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        "Unverified legacy oracle"
    )

    source = journal/"package/reproduce.py"

    require(
        sha(source) ==
        "033eecc8f139ed09eb60ab7389fe6689"
        "145600221139a5c12567a41ddcf47898",
        "Legacy oracle identity changed"
    )

    spec = importlib.util.spec_from_file_location(
        "legacy_oracle", source
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module

require(
    torch.version.hip
    and torch.cuda.is_available(),
    "ROCm GPU unavailable"
)

started = time.monotonic()

legacy = load_legacy()

rng = np.random.default_rng(20261130)

cases = [
    (0, [[(1,)]]),
    (0, [[(1,)], [(1,)]]),
    (0, [[(1,)], [(2,)]]),
    (0, [[(1,), (2,)], [(1,)]]),
    (0, [[(1,), (1, 2)], [(2,)]]),
    (0, [[(1,), (1, 2)], [(2, 1), (1,)]]),
    (0, [[(1, 1)], [(2,)]]),
    (2, [[(0,)], [(0, 1)]]),
    (0, [[(1,), (1, 2)], [(2, 1), (1,)]]),
    (0, [[(1, 2), (1, 1)], [(2,), (1, 2)]]),
    (0, [[(1,)], [(1,)], [(1,)]]),
    (0, [[(1, 1), (2,)], [(1,), (2, 2)]])
]

passed = 0
feasible = 0
impossible = 0

maximum_residual = 0.0
maximum_normalization = 0.0

print(
    "=== GPU RAW-PATH ORACLE QUALIFICATION ===",
    flush=True
)

for case, (blank, choices) in enumerate(cases):
    for frames in range(1, 7):
        raw = normalize(
            rng.normal(size=(frames, 3))
        )

        for matrix in (
            raw, np.zeros_like(raw)
        ):
            expected = legacy.oracle(
                matrix,
                choices,
                blank,
                np
            )

            actual = gpu_lattice.posterior(
                matrix,
                choices,
                blank
            )

            require(
                (actual is None) == (expected is None),
                "GPU feasibility mismatch"
            )

            passed += 1

            if actual is None:
                impossible += 1
                continue

            feasible += 1

            residual = max(
                abs(
                    actual["log_partition"]
                    -expected["log_partition"]
                ),
                float(np.max(np.abs(
                    actual["entry"]-expected["entry"]
                ))),
                float(np.max(np.abs(
                    actual["exit"]-expected["exit"]
                )))
            )

            require(
                residual <= 1e-10,
                f"GPU oracle residual: {residual}"
            )

            maximum_residual = max(
                maximum_residual,
                residual
            )

            maximum_normalization = max(
                maximum_normalization,
                actual["normalization_residual"]
            )

    print(
        f"Oracle case {case+1}/{len(cases)} passed",
        flush=True
    )

require(
    passed == 144
    and feasible == 98
    and impossible == 46,
    "Oracle qualification count mismatch"
)

# Additional moderate-sized exact comparisons.

moderate = []

print(
    "=== MODERATE CPU-REFERENCE / GPU COMPARISON ===",
    flush=True
)

for n, frames in (
    (8, 64),
    (20, 160),
    (40, 320)
):
    choices = [
        [(1,), (1, 2), (2, 1)]
        for _ in range(n)
    ]

    matrix = normalize(
        rng.normal(size=(frames, 3))
    )

    t0 = time.monotonic()

    expected = lattice.posterior(
        matrix, choices, 0
    )

    cpu_seconds = time.monotonic()-t0

    actual = gpu_lattice.posterior(
        matrix, choices, 0
    )

    require(
        actual is not None
        and expected is not None,
        "Moderate fixture infeasible"
    )

    residual = max(
        abs(
            actual["log_partition"]
            -expected["log_partition"]
        ),
        float(np.max(np.abs(
            actual["entry"]-expected["entry"]
        ))),
        float(np.max(np.abs(
            actual["exit"]-expected["exit"]
        )))
    )

    require(
        residual <= 1e-9,
        "Moderate GPU posterior mismatch"
    )

    moderate.append({
        "occurrences": n,
        "frames": frames,
        "states": actual["states"],
        "maximum_residual": residual,
        "cpu_reference_seconds": cpu_seconds,
        "gpu_seconds": actual["elapsed_seconds"]
    })

    print(
        json.dumps(moderate[-1]),
        flush=True
    )

# Long-recording-scale numerical qualification.
# No corpus content or natural timestamps are used.

scalability = []

print(
    "=== GPU SCALABILITY QUALIFICATION ===",
    flush=True
)

for n, frames in (
    (100, 2000),
    (300, 6000),
    (600, 12000)
):
    choices = [
        [(1,), (1, 2), (2, 1)]
        for _ in range(n)
    ]

    matrix = normalize(
        rng.normal(size=(frames, 3))
    )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    actual = gpu_lattice.posterior(
        matrix, choices, 0
    )

    require(
        actual is not None,
        "Scalability fixture infeasible"
    )

    require(
        actual["normalization_residual"] <= 1e-6,
        "Long-sequence posterior normalization failure"
    )

    entry = actual["entry"]
    exit = actual["exit"]

    require(
        np.isfinite(entry).all()
        and np.isfinite(exit).all()
        and (entry >= 0).all()
        and (exit >= 0).all(),
        "Invalid long-sequence posterior"
    )

    require(
        np.max(np.abs(entry[:, -1])) <= 1e-12,
        "Impossible terminal entry probability"
    )

    require(
        np.max(np.abs(exit[:, 0])) <= 1e-12,
        "Impossible initial exit probability"
    )

    # Ordered occurrence entry and exit CDFs.
    entry_cdf = np.cumsum(entry, axis=1)
    exit_cdf = np.cumsum(exit, axis=1)

    order_violation = max(
        0.0,
        float(np.max(
            exit_cdf-entry_cdf
        )),
        float(np.max(
            entry_cdf[1:]-exit_cdf[:-1]
        ))
    )

    require(
        order_violation <= 1e-6,
        "Occurrence-order posterior violation"
    )

    record = {
        "occurrences": n,
        "frames": frames,
        "states": actual["states"],
        "edges": actual["edges"],
        "normalization_residual":
            actual["normalization_residual"],
        "maximum_order_violation":
            order_violation,
        "elapsed_seconds":
            actual["elapsed_seconds"],
        "peak_gpu_allocated_bytes":
            torch.cuda.max_memory_allocated(),
        "peak_gpu_reserved_bytes":
            torch.cuda.max_memory_reserved(),
        "device": actual["device"],
        "precision": actual["precision"]
    }

    scalability.append(record)

    save(
        "scalability-progress.json",
        scalability
    )

    print(
        json.dumps(record, indent=2),
        flush=True
    )

    del actual, entry, exit
    del entry_cdf, exit_cdf, matrix

result = {
    "experiment": "GNB-SING-18B-2",
    "complete": True,
    "gpu_used": True,
    "cpu_fallback": False,
    "device": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "hip": torch.version.hip,
    "precision": "float64",
    "oracle_comparisons": passed,
    "feasible_cases": feasible,
    "impossible_cases": impossible,
    "maximum_oracle_residual": maximum_residual,
    "maximum_oracle_normalization_residual":
        maximum_normalization,
    "moderate_comparisons": moderate,
    "scalability": scalability,
    "lattice_sha256": sha(OUT/"lattice.py"),
    "gpu_lattice_sha256":
        sha(OUT/"gpu_lattice.py"),
    "qualification_sha256":
        sha(OUT/"qualify_gpu.py"),
    "new_acoustic_inference": False,
    "natural_references_opened": False,
    "production_changes": False,
    "elapsed_seconds":
        time.monotonic()-started
}

save("results.json", result)

print(json.dumps(result, indent=2))

print("=== GPU POSTERIOR QUALIFICATION COMPLETE ===")
