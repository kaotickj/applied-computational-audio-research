import hashlib
import json
import resource
import runpy
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path.home() / "AgentShared/research"
OUT = Path.cwd()

EXP = "GNB-SING-19E-2A"
SEED = 202611302
K = 5
TEMPERATURE = 1.0

SCORE_TOL = 1e-7
MASS_TOL = 1e-9
STRESS_MASS_TOL = 1e-7

NEG = -np.inf

PARENT_COMMIT = "167bbd80d699726a7c812bd966d8bc39ba2236a5"

PARENT = (
    ROOT / "experiment-journals"
    / "broadcast-station--GNB-SING-19E-1--1"
    / "package"
)

PARENT_SHA = (
    "a688b473e9dfb10e67f44284fa24f8f56"
    "a2d1faf703cd78d2d208870f2419a88"
)

REFERENCES = [
    {
        "id": "Rabiner1989",
        "citation": (
            "Rabiner, L. R. (1989). A tutorial on hidden Markov "
            "models and selected applications in speech recognition. "
            "Proceedings of the IEEE, 77(2), 257-286."
        ),
        "url": "https://doi.org/10.1109/5.18626",
        "application": (
            "Forward-backward and maximum-path "
            "dynamic-programming methodology."
        ),
        "limitation": (
            "The present graph uses frozen acoustic and entry scores, "
            "not a newly estimated generative HMM."
        )
    },
    {
        "id": "Rousso2026",
        "citation": (
            "Rousso, R., Cohen, E., and Keshet, J. (2026). "
            "Fully Differentiable Neural Forced Alignment via "
            "Soft Dynamic Programming. arXiv:2606.25460."
        ),
        "url": "https://arxiv.org/abs/2606.25460",
        "application": (
            "Motivates comparing hard alignment with "
            "normalized alternative-path aggregation."
        ),
        "limitation": (
            "No external model, training procedure, or source "
            "implementation is imported. Speech evidence does "
            "not establish singing performance."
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
            "Duration-bias findings motivate joint interval "
            "diagnostics rather than onset-only confidence."
        ),
        "limitation": (
            "Inherited literature motivation from 19E-1 and "
            "coordinator comment 7278279158. No new full-text "
            "replication, threshold transfer, or independent "
            "natural validation is claimed."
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
    "predictions_changed": False,
    "parameter_fitting": False,
    "production_changes": False,
    "temperature": TEMPERATURE,
    "seed": SEED,
    "references": REFERENCES,
    "ai_assistance": "ChatGPT"
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(name, data):
    path = OUT / name
    temp = path.with_suffix(path.suffix + ".tmp")

    temp.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

    temp.replace(path)

def lse(x):
    x = np.asarray(x, dtype=np.float64)

    return (
        float(np.logaddexp.reduce(x))
        if x.size else NEG
    )

def close(a, b, tolerance=SCORE_TOL):
    if np.isneginf(a) and np.isneginf(b):
        return

    require(
        np.isfinite(a) and np.isfinite(b),
        "Finite/infinite mismatch"
    )

    require(
        abs(a-b) <= tolerance,
        f"Numerical residual exceeded tolerance: {a} vs {b}"
    )

def arrays_close(a, b, tolerance=MASS_TOL):
    np.testing.assert_allclose(
        a, b, atol=tolerance, rtol=0
    )

def load_parent():
    runner = PARENT / "reproduce.py"

    require(
        sha(runner) == PARENT_SHA,
        "Frozen 19E-1 runner mismatch"
    )

    previous = json.loads(
        (PARENT / "results.json").read_text()
    )

    require(
        previous["complete"]
        and previous["qualification"]["cases"] == 360
        and previous["qualification"]["hard_path_reproduction_passed"]
        and previous["qualification"]["joint_interval_mass_passed"],
        "Parent qualification unavailable"
    )

    return runpy.run_path(
        str(runner),
        run_name="qualified_19e1_parent"
    )

def boundaries(N, T, constraints):
    # Sentinel row N imposes no lexical event constraint.
    entry = np.ones((N+1, T), dtype=bool)
    exit = np.ones((N+1, T+1), dtype=bool)

    for i, pair in constraints.items():
        require(0 <= i < N, "Invalid occurrence constraint")

        starts, ends = pair

        entry[i] = False
        exit[i] = False

        for a in starts:
            require(0 <= a < T, "Invalid entry index")
            entry[i, a] = True

        for b in ends:
            require(0 <= b <= T, "Invalid exit index")
            exit[i, b] = True

    return entry, exit

def prepare_graph(parent, phones, minimum, silence):
    g = parent["build"](phones, minimum, silence)

    N = len(phones)
    S = len(g["labels"])

    first_map = {
        s: i for i, s in enumerate(g["first"])
    }

    last_map = {
        s: i for i, s in enumerate(g["last"])
    }

    W = max(map(len, g["incoming"]))

    pred = np.zeros((S, W), dtype=np.int32)
    valid = np.zeros((S, W), dtype=bool)

    enter = np.full((S, W), N, dtype=np.int32)
    leave = np.full((S, W), N, dtype=np.int32)

    for s, incoming in enumerate(g["incoming"]):
        for j, p in enumerate(incoming):
            pred[s, j] = p
            valid[s, j] = True

            if p != s:
                enter[s, j] = first_map.get(s, N)
                leave[s, j] = last_map.get(p, N)

    V = max(map(len, g["outgoing"]))

    succ = np.zeros((S, V), dtype=np.int32)
    succ_valid = np.zeros((S, V), dtype=bool)

    succ_enter = np.full((S, V), N, dtype=np.int32)
    succ_leave = np.full((S, V), N, dtype=np.int32)

    for p, outgoing in enumerate(g["outgoing"]):
        for j, s in enumerate(outgoing):
            succ[p, j] = s
            succ_valid[p, j] = True

            if p != s:
                succ_enter[p, j] = first_map.get(s, N)
                succ_leave[p, j] = last_map.get(p, N)

    return (
        g, pred, valid, enter, leave,
        succ, succ_valid, succ_enter, succ_leave,
        first_map, last_map
    )

def solve(parent, raw, phones, bonus, minimum,
          silence=True, constraints=None, k=K,
          tolerance=MASS_TOL):

    raw = np.asarray(raw, dtype=np.float64)
    bonus = np.asarray(bonus, dtype=np.float64)

    T = len(raw)
    N = len(phones)

    if T == 0:
        return None

    require(
        raw.ndim == 2
        and np.isfinite(raw).all()
        and bonus.shape == (N, T)
        and np.isfinite(bonus).all(),
        "Invalid score arrays"
    )

    (
        g, pred, valid, enter, leave,
        succ, succ_valid, succ_enter, succ_leave,
        first_map, last_map
    ) = prepare_graph(
        parent, phones, minimum, silence
    )

    S = len(g["labels"])
    W = pred.shape[1]

    entry_ok, exit_ok = boundaries(
        N, T, constraints or {}
    )

    emission = raw[:, g["labels"]] / TEMPERATURE

    bonus_ext = np.vstack([
        bonus / TEMPERATURE,
        np.zeros((1, T))
    ])

    alpha = np.full((T, S), NEG)
    beta = np.full((T, S), NEG)

    # Compact state/rank backpointers.
    # No complete partial-path tuples are retained.
    back = np.full((T, S, k), -1, dtype=np.int32)

    best = np.full((S, k), NEG)

    for s in g["starts"]:
        i = first_map.get(s, N)

        if entry_ok[i, 0]:
            value = emission[0, s] + bonus_ext[i, 0]

            alpha[0, s] = value
            best[s, 0] = value

    state_ids = np.arange(S)[:, None]

    for t in range(1, T):
        edge_ok = (
            valid
            & entry_ok[enter, t]
            & exit_ok[leave, t]
        )

        edge_bonus = bonus_ext[enter, t]

        a = alpha[t-1, pred] + edge_bonus

        a = np.where(edge_ok, a, NEG)

        alpha[t] = (
            np.logaddexp.reduce(a, axis=1)
            + emission[t]
        )

        candidates = (
            best[pred] + edge_bonus[:, :, None]
        )

        candidates = np.where(
            edge_ok[:, :, None], candidates, NEG
        )

        flat = candidates.reshape(S, W*k)

        # Stable sorting preserves predecessor order
        # and prior-rank order on tied candidate scores.
        choice = np.argsort(
            -flat, axis=1, kind="stable"
        )[:, :k]

        chosen = flat[state_ids, choice]

        previous_state = pred[
            state_ids, choice // k
        ]

        previous_rank = choice % k

        packed = previous_state*k + previous_rank

        back[t] = np.where(
            np.isfinite(chosen), packed, -1
        ).astype(np.int32)

        best = chosen + emission[t, :, None]

    terminals = [
        s for s in g["terminals"]
        if exit_ok[last_map.get(s, N), T]
    ]

    if not terminals:
        return None

    logz = lse(alpha[-1, terminals])

    if not np.isfinite(logz):
        require(
            np.isneginf(best[terminals]).all(),
            "Hard/soft feasibility disagreement"
        )

        return None

    for s in terminals:
        beta[-1, s] = 0.0

    for t in range(T-2, -1, -1):
        b = t+1

        allowed = (
            succ_valid
            & entry_ok[succ_enter, b]
            & exit_ok[succ_leave, b]
        )

        terms = (
            bonus_ext[succ_enter, b]
            + emission[b, succ]
            + beta[b, succ]
        )

        beta[t] = np.logaddexp.reduce(
            np.where(allowed, terms, NEG),
            axis=1
        )

    backward_z = lse([
        emission[0, s]
        + bonus_ext[first_map.get(s, N), 0]
        + beta[0, s]
        for s in g["starts"]
        if entry_ok[first_map.get(s, N), 0]
    ])

    close(logz, backward_z)

    terminal_candidates = [
        (float(best[s, rank]), s, rank)
        for s in terminals
        for rank in range(k)
        if np.isfinite(best[s, rank])
    ]

    terminal_candidates.sort(
        key=lambda row: row[0], reverse=True
    )

    paths = []
    signatures = set()

    for score, s, rank in terminal_candidates[:k]:
        path = np.empty(T, dtype=np.int32)

        path[-1] = s

        for t in range(T-1, 0, -1):
            packed = int(back[t, s, rank])

            require(
                packed >= 0,
                "Broken compact traceback"
            )

            s, rank = divmod(packed, k)
            path[t-1] = s

        segments = parent["signature"](g, path)

        require(
            segments not in signatures,
            "Duplicate boundary-changing alternative"
        )

        signatures.add(segments)

        paths.append({
            "score": score,
            "path": path,
            "segments": segments
        })

    require(bool(paths), "Missing feasible hard path")

    # Calculate state normalization in bounded frame blocks.
    max_norm_error = 0.0

    for a in range(0, T, 256):
        b = min(a+256, T)

        mass = np.exp(
            alpha[a:b] + beta[a:b] - logz
        )

        max_norm_error = max(
            max_norm_error,
            float(np.max(
                np.abs(mass.sum(axis=1)-1.0)
            ))
        )

    require(
        max_norm_error <= tolerance,
        "State normalization failed"
    )

    # One-dimensional entry and exit evidence.
    # No T-by-T interval matrix is allocated.
    prefix = np.full((N, T), NEG)
    suffix = np.full((N, T+1), NEG)

    entry_mass = np.zeros((N, T))
    exit_mass = np.zeros((N, T+1))

    for i, (first, last) in enumerate(
        zip(g["first"], g["last"])
    ):
        if first in g["starts"] and entry_ok[i, 0]:
            prefix[i, 0] = (
                emission[0, first] + bonus_ext[i, 0]
            )

        for j, p in enumerate(g["incoming"][first]):
            if p == first:
                continue

            allowed = (
                entry_ok[i, 1:]
                & exit_ok[leave[first, j], 1:T]
            )

            values = np.where(
                allowed,
                alpha[:-1, p] + bonus_ext[i, 1:],
                NEG
            )

            prefix[i, 1:] = np.logaddexp(
                prefix[i, 1:], values
            )

        prefix[i, 1:] += emission[1:, first]

        if last in terminals:
            suffix[i, T] = 0.0

        for j, s in enumerate(g["outgoing"][last]):
            if s == last:
                continue

            allowed = (
                exit_ok[i, 1:T]
                & entry_ok[succ_enter[last, j], 1:]
            )

            values = np.where(
                allowed,
                bonus_ext[succ_enter[last, j], 1:]
                + emission[1:, s]
                + beta[1:, s],
                NEG
            )

            suffix[i, 1:T] = np.logaddexp(
                suffix[i, 1:T], values
            )

        entry_mass[i] = np.exp(
            prefix[i] + beta[:, first] - logz
        )

        exit_mass[i, 1:] = np.exp(
            alpha[:, last] + suffix[i, 1:] - logz
        )

        close(
            float(entry_mass[i].sum()), 1.0, tolerance
        )

        close(
            float(exit_mass[i].sum()), 1.0, tolerance
        )

    retained = [
        alpha, beta, back, emission,
        prefix, suffix, entry_mass, exit_mass,
        entry_ok, exit_ok, bonus_ext
    ]

    return {
        "graph": g,
        "score": paths[0]["score"],
        "logz": logz,
        "path": paths[0]["path"],
        "segments": paths[0]["segments"],
        "alternatives": paths,
        "alpha": alpha,
        "beta": beta,
        "entry": entry_mass,
        "exit": exit_mass,
        "prefix": prefix,
        "suffix": suffix,
        "emission": emission,
        "minimum": minimum,
        "normalization_residual": max_norm_error,
        "retained_core_array_bytes": sum(
            a.nbytes for a in retained
        )
    }

def interval_log_mass(fit, i, a, b):
    T = len(fit["emission"])

    if not (
        0 <= a < b <= T
        and b-a >= fit["minimum"][i]
    ):
        return NEG

    start = fit["prefix"][i, a]
    end = fit["suffix"][i, b]

    if not np.isfinite(start) or not np.isfinite(end):
        return NEG

    first = fit["graph"]["first"][i]
    last = fit["graph"]["last"][i]

    frames = np.arange(a+1, b)
    states = np.minimum(first+frames-a, last)

    internal = float(
        fit["emission"][frames, states].sum()
    )

    return (
        float(start) + internal
        + float(end) - fit["logz"]
    )

def interval_mass(fit, i, a, b):
    return float(np.exp(
        interval_log_mass(fit, i, a, b)
    ))

def select_records(records, constraints):
    return [
        row for row in records
        if all(
            row["segments"][i][0] in starts
            and row["segments"][i][1] in ends
            for i, (starts, ends) in constraints.items()
        )
    ]

def compare_oracle(fit, records, T):
    require(
        (fit is None) == (not records),
        "Independent oracle feasibility disagreement"
    )

    if fit is None:
        return 0.0, 0.0, 0

    scores = np.array([
        r["score"] for r in records
    ])

    z = lse(scores)

    close(fit["score"], float(scores.max()))
    close(fit["logz"], z)

    weights = np.exp(scores-z)

    S = len(fit["graph"]["labels"])
    N = len(fit["minimum"])

    state = np.zeros((T, S))
    joint = [
        np.zeros((T, T+1))
        for _ in range(N)
    ]

    # The quadratic oracle is used exclusively
    # for bounded tiny synthetic test fixtures.
    for row, weight in zip(records, weights):
        state[np.arange(T), row["path"]] += weight

        for i, (a, b) in enumerate(row["segments"]):
            joint[i][a, b] += weight

    actual_state = np.exp(
        fit["alpha"] + fit["beta"] - fit["logz"]
    )

    arrays_close(actual_state, state)

    residual = float(
        np.max(np.abs(actual_state-state))
    )

    queries = 0

    for i, expected in enumerate(joint):
        arrays_close(
            fit["entry"][i], expected.sum(axis=1)
        )

        arrays_close(
            fit["exit"][i], expected.sum(axis=0)
        )

        for a in range(T):
            for b in range(a+1, T+1):
                actual = interval_mass(fit, i, a, b)

                close(actual, expected[a, b], MASS_TOL)

                residual = max(
                    residual,
                    abs(actual-expected[a, b])
                )

                queries += 1

    ordered = sorted(
        scores.tolist(), reverse=True
    )[:K]

    arrays_close(
        [r["score"] for r in fit["alternatives"]],
        ordered,
        SCORE_TOL
    )

    lookup = {
        r["path"]: r for r in records
    }

    for alternative in fit["alternatives"]:
        path = tuple(alternative["path"].tolist())

        require(path in lookup, "Illegal alternative path")

        close(
            alternative["score"],
            lookup[path]["score"]
        )

        require(
            alternative["segments"] == lookup[path]["segments"],
            "Occurrence identity changed"
        )

    return abs(fit["logz"]-z), residual, queries

def qualify(parent):
    rng = np.random.default_rng(SEED)

    occupancy, repair_cpu = parent["load_hard_references"]()

    counts = {
        "new_tiny_cases": 0,
        "feasible_tiny_cases": 0,
        "impossible_tiny_cases": 0,
        "parent_hard_path_comparisons": 0,
        "oracle_paths_enumerated": 0,
        "selected_interval_queries": 0,
        "feasible_events": 0,
        "impossible_events": 0,
        "multi_occurrence_events": 0,
        "score_shift_comparisons": 0
    }

    max_z = 0.0
    max_mass = 0.0

    fixtures = [
        ([1], [1], True),
        ([1, 1], [1, 1], False),
        ([1, 2], [1, 1], True),
        ([1, 1], [2, 1], True),
        ([2, 1, 2], [1, 2, 1], True),
        ([1, 1, 1], [2, 1, 2], True)
    ]

    details = []

    for phones, minimum, silence in fixtures:
        N = len(phones)

        for T in (0, 2, 5, 7):
            for mode in (
                "uniform", "random", "near_tie", "extreme"
            ):
                if mode == "uniform":
                    raw = np.zeros((T, 3))

                elif mode == "near_tie":
                    raw = (
                        rng.integers(-2, 3, size=(T, 3))
                        * 2.0**-28
                    )

                elif mode == "extreme":
                    raw = rng.normal(size=(T, 3))*1000-10000

                else:
                    raw = rng.normal(size=(T, 3))

                bonus = (
                    np.zeros((N, T))
                    if mode in ("uniform", "near_tie")
                    else rng.normal(size=(N, T))
                )

                # The original no-silence basic
                # decoder has no onset bonuses.
                if not silence:
                    bonus[:] = 0

                fit = solve(
                    parent, raw, phones, bonus,
                    minimum, silence
                )

                old = parent["solve"](
                    raw, phones, bonus,
                    minimum, silence
                )

                records = parent["oracle"](
                    raw, phones, bonus,
                    minimum, silence
                )

                counts["new_tiny_cases"] += 1
                counts["oracle_paths_enumerated"] += len(records)

                zerr, merr, queries = compare_oracle(
                    fit, records, T
                )

                max_z = max(max_z, zerr)
                max_mass = max(max_mass, merr)

                counts["selected_interval_queries"] += queries

                require(
                    (fit is None) == (old is None),
                    "19E-1 feasibility changed"
                )

                if fit is None:
                    counts["impossible_tiny_cases"] += 1

                    details.append({
                        "phones": phones,
                        "minimum": minimum,
                        "frames": T,
                        "mode": mode,
                        "optional_silence": silence,
                        "feasible": False
                    })

                    continue

                counts["feasible_tiny_cases"] += 1

                close(fit["score"], old["score"])
                close(fit["logz"], old["logz"])

                require(
                    np.array_equal(
                        fit["path"], old["path"]
                    ),
                    "19E-1 hard path changed"
                )

                if silence:
                    hard = repair_cpu(
                        raw, phones, bonus, minimum
                    )

                else:
                    hard = occupancy.decode(
                        raw, phones,
                        optional_silence=False
                    )

                require(
                    np.array_equal(
                        fit["path"], hard["path"]
                    ),
                    "Original hard decoder path changed"
                )

                close(fit["score"], hard["score"])

                counts["parent_hard_path_comparisons"] += 1

                for i in range(N):
                    arrays_close(
                        fit["entry"][i], old["entry"][i]
                    )

                    arrays_close(
                        fit["exit"][i], old["exit"][i]
                    )

                events = [
                    {
                        0: (
                            set(range(min(3, T))),
                            set(range(1, min(4, T+1)))
                        )
                    },
                    {0: (set(), set(range(T+1)))},
                    {0: ({0}, {0})}
                ]

                if N > 1:
                    events.append({
                        0: (
                            set(range(min(2, T))),
                            set(range(1, min(4, T+1)))
                        ),
                        1: (
                            set(range(min(5, T))),
                            set(range(1, T+1))
                        )
                    })

                for event in events:
                    if len(event) > 1:
                        counts["multi_occurrence_events"] += 1

                    expected = select_records(records, event)

                    candidate = solve(
                        parent, raw, phones, bonus,
                        minimum, silence, event
                    )

                    ze, me, q = compare_oracle(
                        candidate, expected, T
                    )

                    max_z = max(max_z, ze)
                    max_mass = max(max_mass, me)
                    counts["selected_interval_queries"] += q

                    if candidate is None:
                        counts["impossible_events"] += 1
                        continue

                    counts["feasible_events"] += 1

                    deficit = fit["score"]-candidate["score"]
                    log_mass = candidate["logz"]-fit["logz"]

                    require(
                        deficit >= -SCORE_TOL,
                        "Negative constrained deficit"
                    )

                    require(
                        log_mass <= MASS_TOL,
                        "Invalid constrained mass"
                    )

                    close(
                        deficit,
                        fit["score"]-max(
                            r["score"] for r in expected
                        )
                    )

                    close(
                        log_mass,
                        lse([
                            r["score"] for r in expected
                        ])-fit["logz"]
                    )

                shifted = solve(
                    parent, raw+64.0, phones,
                    bonus, minimum, silence
                )

                close(
                    shifted["logz"]-fit["logz"], T*64.0
                )

                arrays_close(
                    shifted["entry"], fit["entry"]
                )

                arrays_close(
                    shifted["exit"], fit["exit"]
                )

                counts["score_shift_comparisons"] += 1

                details.append({
                    "phones": phones,
                    "minimum": minimum,
                    "frames": T,
                    "mode": mode,
                    "optional_silence": silence,
                    "feasible": True,
                    "oracle_paths": len(records),
                    "hard_path_identical": True
                })

        print("Tiny graph qualified:", phones, flush=True)

    require(
        counts["new_tiny_cases"] == 96,
        "New fixture accounting mismatch"
    )

    require(
        counts["feasible_tiny_cases"]
        + counts["impossible_tiny_cases"]
        == counts["new_tiny_cases"],
        "Incomplete fixture accounting"
    )

    require(
        counts["feasible_events"] > 0
        and counts["impossible_events"] > 0
        and counts["multi_occurrence_events"] > 0,
        "Missing event qualification coverage"
    )

    save("qualification-cases.json", details)

    stress = []

    for N, T in (
        (5, 256),
        (17, 3072),
        (48, 24000)
    ):
        started = time.monotonic()

        phones = rng.integers(
            1, 40, size=N
        ).tolist()

        minimum = [
            2 if i % 3 == 0 else 1
            for i in range(N)
        ]

        raw = rng.normal(size=(T, 40))
        bonus = rng.normal(size=(N, T))

        fit = solve(
            parent, raw, phones, bonus,
            minimum, True,
            tolerance=STRESS_MASS_TOL
        )

        require(fit is not None, "Stress graph infeasible")

        scalable_seconds = time.monotonic()-started

        hard_started = time.monotonic()

        hard = repair_cpu(
            raw, phones, bonus, minimum
        )

        hard_seconds = time.monotonic()-hard_started

        require(
            np.array_equal(
                fit["path"], hard["path"]
            ),
            "Stress hard path changed"
        )

        close(fit["score"], hard["score"])

        selected_masses = []

        for i, (a, b) in enumerate(fit["segments"]):
            value = interval_mass(fit, i, a, b)

            require(
                np.isfinite(value)
                and 0 <= value <= 1+STRESS_MASS_TOL,
                "Invalid selected stress interval mass"
            )

            selected_masses.append(value)

        # Prespecified synthetic rectangular event.
        event = {
            0: (
                set(range(4)),
                set(range(minimum[0], minimum[0]+4))
            ),
            N-1: (
                set(range(T)),
                set(range(T-3, T+1))
            )
        }

        event_started = time.monotonic()

        candidate = solve(
            parent, raw, phones, bonus,
            minimum, True, event,
            k=1,
            tolerance=STRESS_MASS_TOL
        )

        event_seconds = time.monotonic()-event_started

        require(
            candidate is not None,
            "Expected feasible stress event impossible"
        )

        deficit = fit["score"]-candidate["score"]
        log_mass = candidate["logz"]-fit["logz"]

        require(
            deficit >= -SCORE_TOL,
            "Stress event deficit invalid"
        )

        require(
            log_mass <= STRESS_MASS_TOL,
            "Stress event mass invalid"
        )

        row = {
            "occurrences": N,
            "frames": T,
            "states": len(fit["graph"]["labels"]),
            "hard_path_identical": True,
            "alternative_count": len(fit["alternatives"]),
            "scalable_seconds": scalable_seconds,
            "cpu_parent_hard_seconds": hard_seconds,
            "constrained_event_seconds": event_seconds,
            "normalization_residual": (
                fit["normalization_residual"]
            ),
            "constrained_normalization_residual": (
                candidate["normalization_residual"]
            ),
            "retained_core_array_bytes": (
                fit["retained_core_array_bytes"]
            ),
            "process_peak_rss_kib": int(
                resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
            ),
            "hypothetical_full_joint_matrix_bytes": (
                N*T*(T+1)*8
            ),
            "full_joint_matrix_allocated": False,
            "selected_interval_queries": len(selected_masses),
            "event_score_deficit": deficit,
            "event_log_mass": log_mass,
            "temperature": TEMPERATURE
        }

        stress.append(row)

        save("stress-results.json", stress)

        print(json.dumps(row, indent=2), flush=True)

        del fit, candidate, hard, raw, bonus

    return {
        **counts,
        "maximum_log_partition_residual": max_z,
        "maximum_probability_mass_residual": max_mass,
        "stress_cases": len(stress),
        "maximum_stress_frames": max(
            r["frames"] for r in stress
        ),
        "maximum_stress_occurrences": max(
            r["occurrences"] for r in stress
        ),
        "all_hard_paths_reproduced": True,
        "selected_joint_queries_qualified": True,
        "multi_occurrence_constraints_qualified": True,
        "compact_alternatives_qualified": True,
        "full_joint_matrices_in_scalable_solver": False,
        "stress_results": stress
    }

def write_report(result):
    lines = [
        "# GNB-SING-19E-2A: Scalable probabilistic occupancy",
        "",
        "## Research question",
        "",
        "Can the qualified exact occupancy objective be evaluated "
        "on representative synthetic repair-window sizes without "
        "quadratic joint interval storage?",
        "",
        "## Methodology and attribution",
        "",
        "Forward-backward and maximum-path computation follow "
        "established dynamic-programming methodology [Rabiner1989].",
        "",
        "Comparison of hard alignment and normalized alternative "
        "paths is motivated by [Rousso2026]. Joint interval "
        "diagnostics are motivated by duration-compression evidence "
        "[KimLee2026]. No external algorithm implementation or "
        "model weights are imported.",
        "",
        "The compact backpointer implementation and selected "
        "interval queries are new engineering contributions to "
        "the existing qualified research graph.",
        "",
        "The existing graph, entry scores, acoustic scores, "
        "predecessor order, minimum occupancy and temperature "
        "remain unchanged.",
        "",
        "Entry and exit events are constrained directly on graph "
        "transitions. Joint interval mass is computed from prefix, "
        "internal occupancy and suffix scores, not the product "
        "of separate boundary marginals.",
        "",
        "The constrained maximum-score deficit and normalized "
        "log event mass remain distinct measurements.",
        "",
        "Core retained arrays scale with frames times states "
        "times bounded alternative count, plus linear "
        "occurrence-boundary arrays. Reported process peak RSS "
        "includes the interpreter, parent imports, tests and "
        "temporary allocations, not just solver arrays.",
        "",
        "## Internal provenance",
        "",
        f"https://github.com/kaotickj/applied-computational-audio-research/tree/{PARENT_COMMIT}/broadcast-station/experiments/GNB-SING-19E-1/revisions/0001",
        "",
        "https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7278588709",
        "",
        "https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7284876702",
        "",
        "## Results",
        ""
    ]

    if result["complete"]:
        q = result["qualification"]

        lines.extend([
            "| Measurement | Result |",
            "| --- | ---: |"
        ])

        for key, value in q.items():
            if key != "stress_results":
                lines.append(
                    f"| {key.replace('_', ' ')} | {value} |"
                )

        lines.extend([
            "",
            "## Synthetic scalability results",
            "",
            "| Frames | Occurrences | Solver seconds | Core array bytes |",
            "| ---: | ---: | ---: | ---: |"
        ])

        for row in q["stress_results"]:
            lines.append(
                f"| {row['frames']} | {row['occurrences']} | "
                f"{row['scalable_seconds']:.6f} | "
                f"{row['retained_core_array_bytes']} |"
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
        "- Synthetic CPU qualification only.",
        "- No natural recordings, timing references or new inference.",
        "- No actual ROCm parity established.",
        "- No physical-boundary calibration established.",
        "- No independent natural-recording validation.",
        "- Retained array accounting is not total peak memory.",
        "- Exhaustive oracle enumeration is confined to tiny fixtures.",
        "- Full interval matrices are used only by tiny test oracles.",
        "- No production deployment or parameter fitting.",
        "- Historical application handoff headings describing "
        "19D-2 and 19E-1 as guarded ROCm comparisons were "
        "inherited reporting-template wording, not the actual "
        "scientific execution. Immutable evidence is unchanged.",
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
        "parent_commit": PARENT_COMMIT,
        "parent_runner_sha256": PARENT_SHA,
        "seed": SEED,
        "temperature": TEMPERATURE,
        "alternative_count": K,
        "expected_new_tiny_cases": 96,
        "stress_fixtures": [
            {"occurrences": 5, "frames": 256},
            {"occurrences": 17, "frames": 3072},
            {"occurrences": 48, "frames": 24000}
        ],
        "score_tolerance": SCORE_TOL,
        "probability_tolerance": MASS_TOL,
        "stress_probability_tolerance": STRESS_MASS_TOL,
        "numeric_precision": "float64",
        "natural_data_access": False,
        "quadratic_solver_storage": False,
        "references": REFERENCES
    })

    parent = load_parent()

    qualification = qualify(parent)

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
    print("=== SCALABILITY QUALIFICATION PASSED ===", flush=True)

if __name__ == "__main__":
    save("results.json", RESULT)
    save("qualification-protocol.json", {"experiment": EXP})
    save("qualification-cases.json", [])
    save("source-derivation.json", {"complete": False})
    save("stress-results.json", [])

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
