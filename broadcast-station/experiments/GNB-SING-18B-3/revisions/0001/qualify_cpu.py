import hashlib
import importlib.util
import json
import math
import time

from pathlib import Path

import numpy as np
import lattice

ROOT = Path.home()/"AgentShared/research"
OUT = Path(__file__).resolve().parent

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def package(exp, commit):
    journal = (
        ROOT/"experiment-journals"
        /f"broadcast-station--{exp}--1"
    )

    receipt = read(journal/"finalization.json")

    require(
        receipt["commit"] == commit
        and receipt["academic"] == "verified"
        and receipt["publication"] == "published_verified"
        and receipt["outcome"] == "executed",
        "Unqualified immutable parent"
    )

    path = journal/"package"

    for row in read(path/"manifest.json")["files"]:
        require(
            sha(path/row["path"]) == row["sha256"],
            "Immutable parent checksum mismatch"
        )

    return path

def load(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module

started = time.monotonic()

parent = package(
    "GNB-SING-16B-4",
    "1f75773ec40528ed2837bb4732005adf5f2d1966"
)

legacy = load(
    "legacy_mixture",
    parent/"reproduce.py"
)

p15 = package(
    "GNB-SING-15B",
    "7a753faceda42bdbdc4096d4fe5ef6301004b383"
)

original = load(
    "qualified_posterior",
    p15/"posterior.py"
)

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

    # Ambiguous flattened targets with distinct
    # occurrence assignments.
    (0, [[(1,), (1, 2)], [(2, 1), (1,)]]),

    # Shared pronunciation prefixes and suffixes.
    (0, [[(1, 2), (1, 1)], [(2,), (1, 2)]]),

    # Repeat across occurrence boundaries.
    (0, [[(1,)], [(1,)], [(1,)]]),

    # Repeat within and between pronunciation options.
    (0, [[(1, 1), (2,)], [(1,), (2, 2)]])
]

passed = 0
feasible = 0
impossible = 0

max_residual = 0.0
max_normalization = 0.0

for case, (blank, choices) in enumerate(cases):
    for frames in range(1, 7):
        raw = legacy.log_softmax(
            rng.normal(size=(frames, 3)), np
        )

        for kind, matrix in (
            ("acoustic", raw),
            ("uniform", np.zeros_like(raw))
        ):
            expected = legacy.oracle(
                matrix, choices, blank, np
            )

            actual = lattice.posterior(
                matrix, choices, blank
            )

            require(
                (expected is None) == (actual is None),
                f"Feasibility mismatch: {case}/{frames}/{kind}"
            )

            if actual is None:
                impossible += 1
                passed += 1
                continue

            feasible += 1

            residual = max(
                abs(
                    expected["log_partition"]
                    -actual["log_partition"]
                ),
                float(np.max(np.abs(
                    expected["entry"]-actual["entry"]
                ))),
                float(np.max(np.abs(
                    expected["exit"]-actual["exit"]
                )))
            )

            require(
                residual <= 1e-10,
                f"Raw-path oracle mismatch: "
                f"{case}/{frames}/{kind}: {residual}"
            )

            legacy_fit = legacy.mixture(
                matrix, choices,
                blank, original, np
            )

            legacy_residual = max(
                abs(
                    legacy_fit["log_partition"]
                    -actual["log_partition"]
                ),
                float(np.max(np.abs(
                    legacy_fit["entry"]-actual["entry"]
                ))),
                float(np.max(np.abs(
                    legacy_fit["exit"]-actual["exit"]
                )))
            )

            require(
                legacy_residual <= 1e-10,
                "Previous exact mixture mismatch"
            )

            normalization = max(
                float(np.max(np.abs(
                    actual["entry"].sum(axis=1)-1
                ))),
                float(np.max(np.abs(
                    actual["exit"].sum(axis=1)-1
                )))
            )

            require(
                normalization <= 1e-10,
                "Occurrence posterior not normalized"
            )

            max_residual = max(
                max_residual,
                residual,
                legacy_residual
            )

            max_normalization = max(
                max_normalization,
                normalization
            )

            passed += 1

# Verify linear graph growth without enumerating
# the astronomically large pronunciation product.

growth = []

for n in (10, 100, 500, 1000):
    choices = [
        [(1,), (1, 2), (2, 1)]
        for _ in range(n)
    ]

    graph = lattice.build(choices, 0)

    growth.append({
        "occurrences": n,
        "states": len(graph["labels"]),
        "edges": len(graph["edges"]),
        "log10_pronunciation_hypotheses":
            n*math.log10(3)
    })

    require(
        len(graph["labels"]) <= 10*n+1,
        "Unexpected lattice state growth"
    )

    require(
        len(graph["edges"]) <= 40*n+1,
        "Unexpected lattice edge growth"
    )

result = {
    "experiment": "GNB-SING-18B-LATTICE-QUALIFICATION",
    "complete": True,
    "oracle_comparisons": passed,
    "feasible_cases": feasible,
    "impossible_cases": impossible,
    "maximum_absolute_residual": max_residual,
    "maximum_normalization_residual":
        max_normalization,
    "graph_growth": growth,
    "lattice_sha256": sha(OUT/"lattice.py"),
    "qualification_sha256": sha(OUT/"qualify.py"),
    "parent_mixture_sha256":
        sha(parent/"reproduce.py"),
    "new_acoustic_inference": False,
    "natural_references_opened": False,
    "gpu_used": False,
    "production_changes": False,
    "accelerated_implementation_qualified": False,
    "elapsed_seconds": time.monotonic()-started
}

require(
    passed == 144,
    "Incomplete qualification suite"
)

(OUT/"results.json").write_text(
    json.dumps(result, indent=2)+"\n"
)

print(json.dumps(result, indent=2))

print("=== PRONUNCIATION LATTICE QUALIFIED ===")
print("Evidence:", OUT)
