import hashlib
import itertools
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path.home() / "AgentShared/research"
OUT = Path.cwd()

EXP = "GNB-SING-19E-1"

SEED = 20261130
TEMPERATURE = 1.0
K = 5

SCORE_TOL = 1e-7
MASS_TOL = 1e-9

NEG = -np.inf

PARENT_COMMIT = "f7c8786bc4d2b4392600a0d3b0edf1c2eb6f0811"

PARENT = (
    ROOT / "experiment-journals"
    / "broadcast-station--GNB-SING-19C-2--1"
    / "package"
)

SOURCE_HASHES = {
    "occupancy.py":
        "10580b6e633f0f6a001a452c976428b6e0990c41b2dd785dfe3571d71af418f5",
    "local_repair.py":
        "d683b452dd11278bc6666e623a6c5cbcab4bc05bc9f38dc2109591a02aef6660"
}

REFERENCES = [
    {
        "id": "Rousso2026",
        "citation": (
            "Rousso, R., Cohen, E., and Keshet, J. (2026). "
            "Fully Differentiable Neural Forced Alignment "
            "via Soft Dynamic Programming. arXiv:2606.25460."
        ),
        "url": "https://arxiv.org/abs/2606.25460",
        "application": (
            "Motivates comparing maximum-score alignment "
            "with soft aggregation of alternative paths."
        ),
        "limitation": (
            "Speech model and differentiable training research; "
            "neither the FALCON model nor its implementation "
            "is imported or validated here."
        )
    },
    {
        "id": "Rabiner1989",
        "citation": (
            "Rabiner, L. R. (1989). A tutorial on hidden Markov "
            "models and selected applications in speech recognition. "
            "Proceedings of the IEEE, 77(2), 257-286."
        ),
        "url": "https://doi.org/10.1109/5.18626",
        "application": (
            "Established forward-backward and maximum-path "
            "dynamic-programming methodology."
        ),
        "limitation": (
            "Our graph uses existing unnormalized acoustic "
            "and entry scores, not a newly fitted generative HMM."
        )
    },
    {
        "id": "KimLee2026",
        "citation": (
            "Kim, H., and Lee, K. (2026). Vocal Music under "
            "Phoneme-Conditional Analysis. arXiv:2608.30823v1."
        ),
        "url": "https://arxiv.org/abs/2608.30823",
        "application": (
            "Duration-bias observations reported in section 3.4 "
            "motivate distinguishing accurate onsets from "
            "accurate complete occupancy."
        ),
        "limitation": (
            "Section 3.4 details were reviewed by the coordinator "
            "in issue comment 7278279158. Publication metadata "
            "and abstract were independently verified by the worker. "
            "No independent full-text replication claimed. "
            "NUS overlap prevents independent validation; "
            "their duration bins are not correction thresholds."
        )
    }
]

RESULT = {
    "experiment": EXP,
    "revision": 1,
    "complete": False,
    "synthetic_qualification_only": True,
    "natural_audio_accessed": False,
    "natural_references_accessed": False,
    "gpu_used": False,
    "actual_rocm_parity_established": False,
    "new_acoustic_inference": False,
    "parameter_fitting": False,
    "production_changes": False,
    "temperature": TEMPERATURE,
    "seed": SEED,
    "ai_assistance": "ChatGPT",
    "references": REFERENCES
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, data):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

    tmp.replace(path)

def lse(values):
    x = np.asarray(list(values), dtype=np.float64)

    if not len(x):
        return NEG

    return float(np.logaddexp.reduce(x))

def close(a, b, tol=SCORE_TOL):
    if np.isneginf(a) and np.isneginf(b):
        return

    require(
        np.isfinite(a) and np.isfinite(b),
        "Inconsistent finite/infinite score"
    )

    require(
        abs(a-b) <= tol,
        f"Numerical mismatch: {a} vs {b}"
    )

def arrays_close(a, b, tol=MASS_TOL):
    np.testing.assert_allclose(
        a, b, atol=tol, rtol=0
    )

def load_hard_references():
    for file, expected in SOURCE_HASHES.items():
        require(
            sha(PARENT / file) == expected,
            f"Parent source checksum mismatch: {file}"
        )

    sys.path.insert(0, str(PARENT))

    import occupancy
    import torch

    require(
        sha(Path(occupancy.__file__))
        == SOURCE_HASHES["occupancy.py"],
        "Unexpected occupancy import"
    )

    # CPU threads only; no GPU setting is modified.
    torch.set_num_threads(1)

    source = (PARENT / "local_repair.py").read_text()

    replacements = [
        (
            '    if not torch.version.hip or not torch.cuda.is_available():\n'
            '        raise RuntimeError("ROCm required")',
            '    # Synthetic CPU-only reference port.'
        ),
        (
            'device = torch.device("cuda")',
            'device = torch.device("cpu")'
        ),
        (
            '"device":"cuda"',
            '"device":"cpu_reference_port"'
        )
    ]

    for old, new in replacements:
        require(
            source.count(old) == 1,
            "Unexpected parent CPU-port anchor"
        )

        source = source.replace(old, new, 1)

    namespace = {
        "__name__": "qualified_cpu_reference_port"
    }

    exec(
        compile(source, "cpu_reference_port.py", "exec"),
        namespace
    )

    save("source-derivation.json", {
        "parent_commit": PARENT_COMMIT,
        "source_hashes": SOURCE_HASHES,
        "cpu_reference_port_sha256": hashlib.sha256(
            source.encode()
        ).hexdigest(),
        "substitutions": [
            {"original": a, "replacement": b}
            for a, b in replacements
        ],
        "hard_recurrence_modified": False,
        "actual_rocm_execution": False,
        "numpy_version": np.__version__,
        "torch_version": str(torch.__version__)
    })

    return occupancy, namespace["decode"]

def build(phones, minimum, optional_silence):
    require(
        bool(phones)
        and len(phones) == len(minimum)
        and all(p > 0 for p in phones)
        and all(m >= 1 for m in minimum),
        "Invalid synthetic target"
    )

    labels = [0] if optional_silence else []
    incoming = [[0]] if optional_silence else []

    first = []
    last = []

    for i, (phone, m) in enumerate(zip(phones, minimum)):
        start = len(labels)
        first.append(start)

        predecessors = []

        if m == 1:
            predecessors.append(start)

        if start > 0:
            predecessors.append(start-1)

        if optional_silence and i > 0:
            predecessors.append(last[-1])

        labels.append(phone)
        incoming.append(predecessors)

        for j in range(1, m):
            s = len(labels)

            labels.append(phone)
            incoming.append(
                [s, s-1] if j == m-1 else [s-1]
            )

        last.append(len(labels)-1)

        if optional_silence:
            s = len(labels)
            labels.append(0)
            incoming.append([s, s-1])

    starts = [0, first[0]] if optional_silence else [0]

    terminals = (
        [last[-1], len(labels)-1]
        if optional_silence else [last[-1]]
    )

    outgoing = [[] for _ in labels]

    for s, previous in enumerate(incoming):
        for p in previous:
            outgoing[p].append(s)

    return {
        "labels": np.asarray(labels, dtype=np.int64),
        "incoming": incoming,
        "outgoing": outgoing,
        "first": first,
        "last": last,
        "first_index": {
            s: i for i, s in enumerate(first)
        },
        "starts": starts,
        "terminals": terminals
    }

def entry_bonus(g, bonus, t, previous, s):
    i = g["first_index"].get(s)

    if i is not None and previous != s:
        return float(bonus[i, t])

    return 0.0

def signature(g, path):
    result = []

    for a, b in zip(g["first"], g["last"]):
        frames = np.flatnonzero(
            (path >= a) & (path <= b)
        )

        require(len(frames) > 0, "Missing lexical occurrence")

        result.append((
            int(frames[0]),
            int(frames[-1])+1
        ))

    return tuple(result)

def solve(raw, phones, bonus, minimum, optional_silence,
          mask=None, k=K):

    T = len(raw)
    g = build(phones, minimum, optional_silence)
    S = len(g["labels"])

    if T == 0:
        return None

    emission = raw[:, g["labels"]] / TEMPERATURE
    bonus = bonus / TEMPERATURE

    if mask is None:
        mask = np.ones((T, S), dtype=bool)

    require(mask.shape == (T, S), "Invalid constraint mask")

    alpha = np.full((T, S), NEG)
    beta = np.full((T, S), NEG)

    best = np.full((T, S), NEG)
    back = np.full((T, S), -1, dtype=np.int32)

    # Retain bounded k-best partial paths.
    # Intended only for tiny synthetic qualification.
    previous_k = [[] for _ in range(S)]

    for s in g["starts"]:
        if not mask[0, s]:
            continue

        value = float(emission[0, s]) + entry_bonus(
            g, bonus, 0, -1, s
        )

        alpha[0, s] = value
        best[0, s] = value
        previous_k[s] = [(value, (s,))]

    for t in range(1, T):
        current_k = [[] for _ in range(S)]

        for s, previous in enumerate(g["incoming"]):
            if not mask[t, s]:
                continue

            edges = [
                entry_bonus(g, bonus, t, p, s)
                for p in previous
            ]

            alpha[t, s] = lse(
                alpha[t-1, p] + e
                for p, e in zip(previous, edges)
            ) + emission[t, s]

            scores = [
                best[t-1, p] + e
                for p, e in zip(previous, edges)
            ]

            if scores:
                choice = int(np.argmax(scores))

                if np.isfinite(scores[choice]):
                    best[t, s] = (
                        scores[choice] + emission[t, s]
                    )

                    back[t, s] = previous[choice]

            alternatives = []

            for p, e in zip(previous, edges):
                for value, path in previous_k[p]:
                    alternatives.append((
                        float(value + e + emission[t, s]),
                        path + (s,)
                    ))

            alternatives.sort(
                key=lambda x: x[0], reverse=True
            )

            current_k[s] = alternatives[:k]

        previous_k = current_k

    terminals = g["terminals"]

    terminal = max(
        terminals, key=lambda s: best[-1, s]
    )

    hard_score = float(best[-1, terminal])
    logz = lse(alpha[-1, s] for s in terminals)

    if not np.isfinite(hard_score):
        require(np.isneginf(logz), "Impossible partition finite")
        return None

    path = np.empty(T, dtype=np.int32)
    path[-1] = terminal

    for t in range(T-1, 0, -1):
        path[t-1] = back[t, path[t]]

        require(
            path[t-1] >= 0,
            "Broken hard-path traceback"
        )

    for s in terminals:
        if mask[-1, s]:
            beta[-1, s] = 0.0

    for t in range(T-2, -1, -1):
        for p in range(S):
            if not mask[t, p]:
                continue

            beta[t, p] = lse(
                entry_bonus(g, bonus, t+1, p, s)
                + emission[t+1, s]
                + beta[t+1, s]
                for s in g["outgoing"][p]
                if mask[t+1, s]
            )

    backward_z = lse(
        emission[0, s]
        + entry_bonus(g, bonus, 0, -1, s)
        + beta[0, s]
        for s in g["starts"]
        if mask[0, s]
    )

    close(logz, backward_z)

    state_mass = np.exp(alpha + beta - logz)

    arrays_close(
        state_mass.sum(axis=1),
        np.ones(T)
    )

    alternatives = [
        row
        for s in terminals
        for row in previous_k[s]
    ]

    alternatives.sort(
        key=lambda x: x[0], reverse=True
    )

    alternatives = alternatives[:k]

    require(
        np.array_equal(
            np.asarray(alternatives[0][1]), path
        ),
        "K-best first path disagrees with hard recurrence"
    )

    joint = []
    entry = []
    exit = []

    for i, (first, last) in enumerate(
        zip(g["first"], g["last"])
    ):
        # Entry-prefix mass includes the first emission
        # and the once-per-occurrence entry bonus.
        prefix = np.full(T, NEG)

        if first in g["starts"] and mask[0, first]:
            prefix[0] = (
                emission[0, first] + bonus[i, 0]
            )

        for a in range(1, T):
            if mask[a, first]:
                prefix[a] = lse(
                    alpha[a-1, p]
                    + bonus[i, a]
                    for p in g["incoming"][first]
                    if p != first
                ) + emission[a, first]

        # Exit-suffix mass excludes the final lexical
        # state's current emission.
        suffix = np.full(T+1, NEG)

        if last in terminals and mask[-1, last]:
            suffix[T] = 0.0

        for b in range(1, T):
            suffix[b] = lse(
                entry_bonus(g, bonus, b, last, s)
                + emission[b, s]
                + beta[b, s]
                for s in g["outgoing"][last]
                if s != last and mask[b, s]
            )

        entry_mass = np.exp(
            prefix + beta[:, first] - logz
        )

        exit_mass = np.zeros(T+1)

        exit_mass[1:] = np.exp(
            alpha[:, last] + suffix[1:] - logz
        )

        # A fixed [a,b) interval has a unique internal
        # expanded-state path under this topology.
        #
        # This full matrix is deliberately synthetic-only.
        interval_mass = np.zeros((T, T+1))

        for a in range(T):
            if not np.isfinite(prefix[a]):
                continue

            value = prefix[a]

            for b in range(a+1, T+1):
                t = b-1

                if t > a:
                    s = min(first + t-a, last)

                    if not mask[t, s]:
                        break

                    value += emission[t, s]

                if b-a >= minimum[i]:
                    interval_mass[a, b] = np.exp(
                        value + suffix[b] - logz
                    )

        close(float(interval_mass.sum()), 1.0, MASS_TOL)
        close(float(entry_mass.sum()), 1.0, MASS_TOL)
        close(float(exit_mass.sum()), 1.0, MASS_TOL)

        arrays_close(
            interval_mass.sum(axis=1),
            entry_mass
        )

        arrays_close(
            interval_mass.sum(axis=0),
            exit_mass
        )

        joint.append(interval_mass)
        entry.append(entry_mass)
        exit.append(exit_mass)

    return {
        "graph": g,
        "score": hard_score,
        "logz": logz,
        "path": path,
        "segments": signature(g, path),
        "state_mass": state_mass,
        "joint": joint,
        "entry": entry,
        "exit": exit,
        "alternatives": alternatives
    }

def compositions(total, minima):
    # Independent exhaustive duration enumeration.
    if len(minima) == 1:
        if total >= minima[0]:
            yield (total,)
        return

    upper = total - sum(minima[1:])

    for value in range(minima[0], upper+1):
        for tail in compositions(
            total-value, minima[1:]
        ):
            yield (value,) + tail

def oracle(raw, phones, bonus, minimum, optional_silence):
    T = len(raw)
    N = len(phones)

    if T == 0:
        return []

    minima = (
        tuple(
            x
            for m in minimum
            for x in (0, m)
        ) + (0,)
        if optional_silence else tuple(minimum)
    )

    records = []

    for duration in compositions(T, minima):
        labels = []
        path = []
        segments = []

        state = 0

        if optional_silence:
            labels.extend([0]*duration[0])
            path.extend([state]*duration[0])
            state += 1

        for i, (phone, m) in enumerate(zip(phones, minimum)):
            length = (
                duration[2*i+1]
                if optional_silence else duration[i]
            )

            a = len(labels)

            labels.extend([phone]*length)

            path.extend(
                state + min(j, m-1)
                for j in range(length)
            )

            state += m

            segments.append((a, a+length))

            if optional_silence:
                silence_length = duration[2*i+2]

                labels.extend([0]*silence_length)
                path.extend([state]*silence_length)

                state += 1

        require(len(path) == T, "Oracle frame accounting")

        entries = {
            a: i for i, (a, b) in enumerate(segments)
        }

        score = 0.0

        for t, label in enumerate(labels):
            if t in entries:
                score += float(
                    bonus[entries[t], t]
                ) / TEMPERATURE

            score += float(raw[t, label]) / TEMPERATURE

        records.append({
            "score": score,
            "path": tuple(path),
            "segments": tuple(segments)
        })

    return records

def compare_oracle(actual, records, T):
    require(
        (actual is None) == (not records),
        "Feasibility disagreement"
    )

    if not records:
        return 0.0, 0.0

    scores = np.asarray([
        x["score"] for x in records
    ])

    expected_z = lse(scores)

    close(actual["score"], float(scores.max()))
    close(actual["logz"], expected_z)

    lookup = {
        x["path"]: x for x in records
    }

    hard_path = tuple(actual["path"].tolist())

    require(
        hard_path in lookup,
        "Hard path absent from oracle"
    )

    close(lookup[hard_path]["score"], actual["score"])

    require(
        len(set(x["segments"] for x in records)) == len(records),
        "Unexpected duplicate interval signature"
    )

    weights = np.exp(scores - expected_z)

    state = np.zeros_like(actual["state_mass"])

    joint = [
        np.zeros_like(m) for m in actual["joint"]
    ]

    for row, weight in zip(records, weights):
        state[np.arange(T), row["path"]] += weight

        for i, (a, b) in enumerate(row["segments"]):
            joint[i][a, b] += weight

    arrays_close(state, actual["state_mass"])

    residual = float(np.max(
        np.abs(state-actual["state_mass"])
    ))

    for i, expected in enumerate(joint):
        arrays_close(expected, actual["joint"][i])
        arrays_close(expected.sum(axis=1), actual["entry"][i])
        arrays_close(expected.sum(axis=0), actual["exit"][i])

        residual = max(
            residual,
            float(np.max(
                np.abs(expected-actual["joint"][i])
            ))
        )

    alternatives = actual["alternatives"]

    expected_scores = sorted(
        scores.tolist(), reverse=True
    )[:K]

    arrays_close(
        [score for score, _ in alternatives],
        expected_scores,
        SCORE_TOL
    )

    seen = set()

    for score, path in alternatives:
        require(path in lookup, "Illegal alternative")
        close(score, lookup[path]["score"])

        segments = lookup[path]["segments"]

        require(
            segments not in seen,
            "Alternative did not change occurrence boundaries"
        )

        seen.add(segments)

    return abs(actual["logz"]-expected_z), residual

def constraint_mask(g, T, constraints):
    mask = np.ones(
        (T, len(g["labels"])), dtype=bool
    )

    for i, (a, b) in constraints.items():
        first = g["first"][i]
        last = g["last"][i]

        # Disallow this occurrence outside its required
        # interval, and require it throughout the interval.
        mask[:a, first:last+1] = False
        mask[b:, first:last+1] = False

        mask[a:b, :first] = False
        mask[a:b, last+1:] = False

    return mask

def check_constraint(actual, records, raw, phones,
                     bonus, minimum, silence, constraints):

    selected = [
        r for r in records
        if all(
            r["segments"][i] == interval
            for i, interval in constraints.items()
        )
    ]

    constrained = solve(
        raw, phones, bonus, minimum, silence,
        mask=constraint_mask(
            actual["graph"], len(raw), constraints
        )
    )

    compare_oracle(constrained, selected, len(raw))

    if constrained is None:
        require(not selected, "Incorrect event infeasibility")
        return False

    delta = actual["score"]-constrained["score"]

    log_mass = constrained["logz"]-actual["logz"]

    require(delta >= -SCORE_TOL, "Negative score deficit")
    require(log_mass <= MASS_TOL, "Invalid event probability")

    expected_delta = actual["score"]-max(
        x["score"] for x in selected
    )

    expected_log_mass = lse(
        x["score"] for x in selected
    ) - actual["logz"]

    close(delta, expected_delta)
    close(log_mass, expected_log_mass)

    return True

def qualify():
    occupancy, repair_cpu = load_hard_references()

    rng = np.random.default_rng(SEED)

    counts = {
        "cases": 0,
        "feasible": 0,
        "impossible": 0,
        "oracle_paths_enumerated": 0,
        "basic_hard_path_comparisons": 0,
        "expanded_hard_path_comparisons": 0,
        "entry_exit_joint_comparisons": 0,
        "k_best_comparisons": 0,
        "feasible_constraints": 0,
        "impossible_constraints": 0,
        "score_shift_comparisons": 0,
        "repeated_label_cases": 0,
        "uniform_tie_cases": 0,
        "extreme_score_cases": 0
    }

    max_logz_residual = 0.0
    max_mass_residual = 0.0

    details = []

    sequences = (
        [1],
        [1, 2],
        [1, 1],
        [2, 1, 2],
        [1, 1, 1]
    )

    for phones in sequences:
        N = len(phones)

        for T in range(0, 8):
            for topology in (
                "basic_no_silence",
                "basic_optional_silence",
                "expanded_optional_silence"
            ):
                silence = topology != "basic_no_silence"

                minimum = (
                    [1+(i % 2) for i in range(N)]
                    if topology == "expanded_optional_silence"
                    else [1]*N
                )

                if topology == "expanded_optional_silence" and N == 1:
                    minimum = [2]

                for mode in (
                    "uniform", "random", "extreme"
                ):
                    if mode == "uniform":
                        raw = np.zeros((T, 3))
                    elif mode == "random":
                        raw = rng.normal(size=(T, 3))
                    else:
                        raw = (
                            rng.normal(size=(T, 3))*1000
                            - 10000
                        )

                    bonus = np.zeros((N, T))

                    if (
                        topology == "expanded_optional_silence"
                        and mode != "uniform"
                    ):
                        bonus = rng.normal(size=(N, T))

                    counts["cases"] += 1

                    if len(set(phones)) != N:
                        counts["repeated_label_cases"] += 1

                    if mode == "uniform":
                        counts["uniform_tie_cases"] += 1

                    if mode == "extreme":
                        counts["extreme_score_cases"] += 1

                    actual = solve(
                        raw, phones, bonus,
                        minimum, silence
                    )

                    records = oracle(
                        raw, phones, bonus,
                        minimum, silence
                    )

                    counts["oracle_paths_enumerated"] += len(records)

                    zerr, merr = compare_oracle(
                        actual, records, T
                    )

                    max_logz_residual = max(
                        max_logz_residual, zerr
                    )

                    max_mass_residual = max(
                        max_mass_residual, merr
                    )

                    if topology == "expanded_optional_silence":
                        hard = repair_cpu(
                            raw, phones, bonus, minimum
                        )
                    else:
                        hard = occupancy.decode(
                            raw, phones,
                            optional_silence=silence
                        )

                        graph = occupancy.build(
                            phones,
                            optional_silence=silence
                        )

                        derived = build(
                            phones, minimum, silence
                        )

                        require(
                            np.array_equal(
                                graph["labels"],
                                derived["labels"]
                            )
                            and graph["incoming"] == derived["incoming"]
                            and graph["starts"] == derived["starts"]
                            and graph["terminals"] == derived["terminals"],
                            "Basic graph topology changed"
                        )

                    require(
                        (actual is None) == (hard is None),
                        "Parent hard-path feasibility changed"
                    )

                    if actual is None:
                        counts["impossible"] += 1
                    else:
                        counts["feasible"] += 1

                        close(actual["score"], hard["score"])

                        require(
                            np.array_equal(
                                actual["path"], hard["path"]
                            ),
                            "Parent hard-path reproduction failed"
                        )

                        if topology == "expanded_optional_silence":
                            counts[
                                "expanded_hard_path_comparisons"
                            ] += 1
                        else:
                            counts[
                                "basic_hard_path_comparisons"
                            ] += 1

                        counts[
                            "entry_exit_joint_comparisons"
                        ] += N

                        counts["k_best_comparisons"] += 1

                        # Fixed synthetic event, chosen without
                        # reference to winning path scores.
                        constraints = {
                            0: (0, minimum[0])
                        }

                        if N > 1:
                            a = minimum[0]
                            constraints[1] = (
                                a, a+minimum[1]
                            )

                        feasible = check_constraint(
                            actual, records,
                            raw, phones, bonus, minimum,
                            silence, constraints
                        )

                        counts[
                            "feasible_constraints"
                            if feasible
                            else "impossible_constraints"
                        ] += 1

                        # Mandatory lexical occurrence cannot
                        # occupy an empty interval.
                        feasible = check_constraint(
                            actual, records,
                            raw, phones, bonus, minimum,
                            silence, {0: (0, 0)}
                        )

                        require(
                            not feasible,
                            "Empty lexical interval accepted"
                        )

                        counts["impossible_constraints"] += 1

                        # Framewise additive constants must not
                        # change normalized path probabilities.
                        shift = 64.0

                        shifted = solve(
                            raw+shift, phones, bonus,
                            minimum, silence
                        )

                        close(
                            shifted["logz"]-actual["logz"],
                            T*shift
                        )

                        close(
                            shifted["score"]-actual["score"],
                            T*shift
                        )

                        arrays_close(
                            shifted["state_mass"],
                            actual["state_mass"]
                        )

                        for a, b in zip(
                            shifted["joint"], actual["joint"]
                        ):
                            arrays_close(a, b)

                        counts["score_shift_comparisons"] += 1

                    details.append({
                        "phones": phones,
                        "frames": T,
                        "topology": topology,
                        "minimum_frames": minimum,
                        "score_mode": mode,
                        "feasible": actual is not None,
                        "oracle_paths": len(records),
                        "logz_residual": zerr,
                        "mass_residual": merr,
                        "hard_path_identical": True
                    })

        print(
            "Qualified synthetic sequence:",
            phones, flush=True
        )

    require(counts["cases"] == 360, "Case count mismatch")
    require(
        counts["feasible"] + counts["impossible"]
        == counts["cases"],
        "Qualification accounting mismatch"
    )

    require(
        counts["basic_hard_path_comparisons"]
        + counts["expanded_hard_path_comparisons"]
        == counts["feasible"],
        "Incomplete hard-path qualification"
    )

    require(
        counts["feasible_constraints"] > 0
        and counts["impossible_constraints"] > 0,
        "Constraint coverage incomplete"
    )

    save("qualification-cases.json", details)

    return {
        **counts,
        "maximum_log_partition_residual": max_logz_residual,
        "maximum_probability_mass_residual": max_mass_residual,
        "hard_path_reproduction_passed": True,
        "partition_normalization_passed": True,
        "joint_interval_mass_passed": True,
        "k_best_distinct_boundaries_passed": True,
        "constrained_partition_passed": True,
        "numerical_stability_passed": True
    }

def write_report(result):
    lines = [
        "# GNB-SING-19E-1: Exact probabilistic occupancy qualification",
        "",
        "## Research question",
        "",
        "Can the existing ordered occupancy objective be evaluated "
        "with exact maximum-path and normalized alternative-path "
        "calculations without changing its topology or hard output?",
        "",
        "## Methodology and research attribution",
        "",
        "The investigation of soft path aggregation is motivated "
        "by Rousso, Cohen and Keshet [Rousso2026]. Their speech "
        "training approach is not implemented here.",
        "",
        "The forward-backward and maximum-path recurrence follows "
        "established dynamic-programming principles [Rabiner1989]. "
        "Our occurrence-specific graph and interval-mass qualification "
        "are applications to the existing research decoder.",
        "",
        "Duration compression reported by Kim and Lee [KimLee2026] "
        "motivates distinguishing onset evidence from complete "
        "phoneme occupancy. No duration correction is fitted.",
        "",
        "The objective uses the original acoustic and entry scores "
        "with temperature fixed at 1.0. Optional silence, mandatory "
        "lexical occupancy, minimum-duration substates and predecessor "
        "ordering remain unchanged.",
        "",
        "Joint entry/exit interval mass is calculated directly, "
        "not as the product of marginal probabilities.",
        "",
        "The maximum-score deficit for a constrained event and the "
        "difference between constrained and unrestricted log partition "
        "functions are distinct quantities.",
        "",
        "The exhaustive duration oracle is independent of the "
        "dynamic-programming recurrence.",
        "",
        "## Primary internal evidence",
        "",
        f"https://github.com/kaotickj/applied-computational-audio-research/tree/{PARENT_COMMIT}/broadcast-station/experiments/GNB-SING-19C-2/revisions/0001",
        "",
        "https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7278279158",
        "",
        "https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7278432223",
        "",
        "## Qualification results",
        ""
    ]

    if result.get("complete"):
        lines.extend([
            "| Test | Result |",
            "| --- | ---: |"
        ])

        for key, value in result["qualification"].items():
            lines.append(
                f"| {key.replace('_', ' ')} | {value} |"
            )
    else:
        lines.append(
            "Qualification incomplete: "
            + result.get("error_type", "pending")
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "- Synthetic qualification only.",
        "- No natural recordings or timing references accessed.",
        "- No evidence of natural-recording timing improvement.",
        "- Full interval matrices and exhaustive enumeration are "
        "limited to tiny synthetic graphs.",
        "- Hard repair comparison uses a disclosed CPU port of "
        "the original torch recurrence, not actual ROCm execution.",
        "- Production-scale memory and runtime are unqualified.",
        "- Model-relative path mass is not calibrated physical "
        "boundary probability.",
        "- No external model code, weights or training data imported.",
        "- No production changes or parameter fitting.",
        "- Material AI assistance: ChatGPT.",
        "",
        "## References",
        ""
    ])

    for ref in REFERENCES:
        lines.extend([
            f"### [{ref['id']}]",
            "",
            ref["citation"],
            "",
            ref["url"],
            "",
            "Application: " + ref["application"],
            "",
            "Limitation: " + ref["limitation"],
            ""
        ])

    (OUT / "report.md").write_text("\n".join(lines) + "\n")

def main():
    started = time.monotonic()

    save("qualification-protocol.json", {
        "experiment": EXP,
        "seed": SEED,
        "temperature": TEMPERATURE,
        "score_tolerance": SCORE_TOL,
        "probability_tolerance": MASS_TOL,
        "k": K,
        "expected_cases": 360,
        "maximum_synthetic_frames": 7,
        "maximum_synthetic_occurrences": 3,
        "numeric_precision": "float64",
        "duration_prior_added": False,
        "topology_changed": False,
        "hard_recurrence_changed": False,
        "natural_data_access": False,
        "references": REFERENCES
    })

    qualification = qualify()

    RESULT.update({
        "complete": True,
        "qualification": qualification,
        "elapsed_seconds": time.monotonic()-started
    })

    save("results.json", RESULT)
    write_report(RESULT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print(json.dumps(RESULT, indent=2), flush=True)
    print("=== SYNTHETIC QUALIFICATION PASSED ===", flush=True)

if __name__ == "__main__":
    save("results.json", RESULT)
    save("source-derivation.json", {"complete": False})
    save("qualification-cases.json", [])
    save("qualification-protocol.json", {"experiment": EXP})

    write_report(RESULT)

    try:
        main()

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)
        write_report(RESULT)

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        raise
