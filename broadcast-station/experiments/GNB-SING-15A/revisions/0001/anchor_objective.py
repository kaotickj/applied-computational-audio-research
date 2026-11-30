import itertools
import math
import random
import sys

import numpy as np

import baseline
import compact
import anchor_decoder

ACTIVITY_WEIGHTS = {
    "A0": 0.0,
    "A125": 0.125,
    "A1000": 1.0
}

ANCHORS = {
    "C0": ("acoustic", 0.0),
    "C4": ("acoustic", 4.0),
    "C16": ("acoustic", 16.0),
    "U16": ("uniform", 16.0)
}

VARIANTS = {
    f"{a}_{c}": {
        "activity": aw,
        "posterior": kind,
        "anchor_weight": weight
    }
    for a, aw in ACTIVITY_WEIGHTS.items()
    for c, (kind, weight) in ANCHORS.items()
}

RADIUS_FRAMES = 17

FIELDS = (
    "score",
    "path",
    "runner_up_score",
    "runner_up_path",
    "score_margin"
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def window_mass(pmf):
    """
    Entry probability within a fixed window.

    No peak rescaling. Diffuse posteriors
    naturally produce smaller local bonuses.
    """

    require(
        pmf.ndim == 2
        and pmf.shape[0] == 2
        and np.isfinite(pmf).all()
        and (pmf >= 0).all(),
        "Invalid entry posterior"
    )

    require(
        np.allclose(
            pmf.sum(axis=1),
            1.0,
            atol=1e-8,
            rtol=0
        ),
        "Entry probability mass mismatch"
    )

    T = pmf.shape[1] - 1

    require(
        np.allclose(
            pmf[:, T],
            0.0,
            atol=1e-12,
            rtol=0
        ),
        "Impossible terminal entry mass"
    )

    pmf = pmf / pmf.sum(
        axis=1, keepdims=True
    )

    prefix = np.column_stack([
        np.zeros(2),
        np.cumsum(pmf, axis=1)
    ])

    frames = np.arange(T)

    lo = np.maximum(
        0, frames - RADIUS_FRAMES
    )

    hi = np.minimum(
        T, frames + RADIUS_FRAMES + 1
    )

    mass = (
        prefix[:, hi]
        - prefix[:, lo]
    ).T

    require(
        mass.min() >= -1e-12
        and mass.max() <= 1 + 1e-12,
        "Window probability outside bounds"
    )

    return np.clip(
        mass, 0.0, 1.0
    )


def objectives(selected, activity, pmfs):
    masses = {
        kind: window_mass(pmf)
        for kind, pmf in pmfs.items()
    }

    for variant, parameters in VARIANTS.items():
        scores = (
            selected
            + parameters["activity"] * activity
        )

        # Columns correspond to SP, AA, IY.

        bonuses = np.zeros_like(
            scores,
            dtype=np.float64
        )

        bonuses[:, 1:] = (
            parameters["anchor_weight"]
            * masses[parameters["posterior"]]
        )

        yield variant, scores, bonuses


def state_bonuses(graph, bonuses):
    """
    Assign bonuses using occurrence identity.
    Silence and subsequent states of a word
    receive no entry contribution.
    """

    T = len(bonuses)

    result = np.zeros(
        (T, len(graph["states"])),
        dtype=np.float64
    )

    for state in graph["states"]:
        occurrence = state["occurrence"]

        if (
            occurrence is not None
            and state["phone_index"] == 0
        ):
            result[:, state["id"]] = (
                bonuses[:, occurrence + 1]
            )

    return result


def comparable(result):
    if result is None:
        return None

    return {
        field: result[field]
        for field in FIELDS
    }


def path_terms(
    graph, emissions, bonuses, path
):
    labels = [
        state["phone"]
        for state in graph["states"]
    ]

    terms = []

    for t, state in enumerate(path):
        terms.append(float(
            emissions[t][labels[state]]
        ))

        if t == 0 or state != path[t - 1]:
            bonus = float(bonuses[t, state])

            if bonus != 0.0:
                terms.append(bonus)

    return terms


def sequential_sum(terms):
    score = terms[0]

    for term in terms[1:]:
        score += term

    return score


def verify_path(
    graph, emissions, bonuses,
    path, score, word_count
):
    baseline.inspect_path(
        graph, path, word_count
    )

    require(
        len(path) == len(emissions),
        "Incomplete path"
    )

    terms = path_terms(
        graph, emissions, bonuses, path
    )

    sequential = sequential_sum(terms)
    precise = math.fsum(terms)

    unit_roundoff = (
        sys.float_info.epsilon / 2
    )

    factor = (
        len(terms) - 1
    ) * unit_roundoff

    require(
        factor < 1,
        "Invalid numerical bound"
    )

    bound = (
        factor / (1 - factor)
        * math.fsum(
            abs(x) for x in terms
        )
        + 2 * math.ulp(precise)
    )

    residual = abs(score - precise)

    require(
        sequential == score,
        "Sequential reconstruction mismatch"
    )

    require(
        residual <= bound,
        "High-precision bound exceeded"
    )

    return {
        "sequential_exact_match": True,
        "high_precision_bound_pass": True,
        "absolute_residual": residual,
        "numerical_error_bound": bound
    }


def exhaustive(
    graph, emissions, bonuses
):
    """
    Independent tiny-fixture oracle.

    Enumerates complete paths using graph edges.
    No Viterbi pruning, ranks or backpointers.
    """

    if not emissions:
        return None

    labels = [
        state["phone"]
        for state in graph["states"]
    ]

    T = len(emissions)
    candidates = []

    def visit(path):
        t = len(path) - 1
        state = path[-1]

        value = emissions[t].get(
            labels[state],
            float("-inf")
        )

        if not math.isfinite(value):
            return

        if len(path) == T:
            if state in graph["ends"]:
                score = sequential_sum(
                    path_terms(
                        graph,
                        emissions,
                        bonuses,
                        path
                    )
                )

                candidates.append(
                    (score, path)
                )

            return

        for successor in graph[
            "successors"
        ][state]:
            visit(path + (successor,))

    for start in graph["starts"]:
        visit((start,))

    candidates.sort(
        key=lambda row: (-row[0], row[1])
    )

    if not candidates:
        return None

    score, path = candidates[0]

    if len(candidates) > 1:
        second, second_path = candidates[1]
    else:
        second = None
        second_path = None

    return {
        "score": score,
        "path": path,
        "runner_up_score": second,
        "runner_up_path": second_path,
        "score_margin": (
            score - second
            if second is not None
            else None
        )
    }


def qualify():
    cases = (
        baseline.named_fixtures()
        + list(
            baseline.randomized_fixtures()
        )
    )

    require(
        len(cases) == 114,
        "Fixture inventory mismatch"
    )

    rng = random.Random(20261130)

    count = 0
    zero_matches = 0

    for case in cases:
        graph = baseline.build_graph(
            case["words"]
        )

        emissions = case["emissions"]

        T = len(emissions)
        S = len(graph["states"])

        zero = np.zeros(
            (T, S), dtype=np.float64
        )

        mixed = zero.copy()

        for state in graph["states"]:
            if (
                state["occurrence"] is not None
                and state["phone_index"] == 0
            ):
                mixed[:, state["id"]] = [
                    rng.randint(0, 32) / 8
                    for _ in range(T)
                ]

        original = compact.decode_compact(
            graph, emissions
        )

        for profile, bonuses in (
            ("zero", zero),
            ("mixed", mixed)
        ):
            actual = (
                anchor_decoder.decode_compact(
                    graph,
                    emissions,
                    bonuses
                )
            )

            expected = exhaustive(
                graph,
                emissions,
                bonuses
            )

            require(
                comparable(actual) == expected,
                "Exhaustive anchor oracle mismatch: "
                + case["name"]
            )

            if profile == "zero":
                require(
                    comparable(actual)
                    == comparable(original),
                    "Zero-anchor parity mismatch"
                )

                zero_matches += 1

            if actual is not None:
                verify_path(
                    graph,
                    emissions,
                    bonuses,
                    actual["path"],
                    actual["score"],
                    len(case["words"])
                )

                if actual["runner_up_path"] is not None:
                    verify_path(
                        graph,
                        emissions,
                        bonuses,
                        actual["runner_up_path"],
                        actual["runner_up_score"],
                        len(case["words"])
                    )

            count += 1

    return {
        "fixture_count": len(cases),
        "exhaustive_comparisons": count,
        "exhaustive_matches": count,
        "zero_anchor_matches": zero_matches
    }


def independent_optimum(scores, bonuses):
    """
    Independent segmental best-score calculation.

    Enumerate optional leading, internal and
    trailing silence segments. Apply the lexical
    bonus exactly once at its segment start.
    """

    T = len(scores)

    prefix = np.vstack([
        np.zeros(3),
        np.cumsum(scores, axis=0)
    ])

    best = float("-inf")

    for leading, internal, trailing in (
        itertools.product(
            (False, True), repeat=3
        )
    ):
        sequence = (
            ([0] if leading else [])
            + [1]
            + ([0] if internal else [])
            + [2]
            + ([0] if trailing else [])
        )

        previous = np.full(
            T + 1, -np.inf
        )

        previous[0] = 0.0

        for state in sequence:
            candidates = (
                previous[:-1]
                - prefix[:-1, state]
                + bonuses[:, state]
            )

            current = np.full(
                T + 1, -np.inf
            )

            current[1:] = (
                prefix[1:, state]
                + np.maximum.accumulate(
                    candidates
                )
            )

            previous = current

        best = max(
            best, float(previous[T])
        )

    return best


def evaluate(
    baseline_module, graph, scores, bonuses
):
    emissions = [
        {
            "sp": float(row[0]),
            "aa": float(row[1]),
            "iy": float(row[2])
        }
        for row in scores
    ]

    require(
        scores.shape == bonuses.shape
        and scores.shape[1] == 3
        and np.isfinite(bonuses).all()
        and (bonuses >= 0).all()
        and (bonuses <= 16).all(),
        "Invalid anchor score matrix"
    )

    state_matrix = state_bonuses(
        graph, bonuses
    )

    result = anchor_decoder.decode_compact(
        graph,
        emissions,
        state_matrix
    )

    require(
        result is not None,
        "No feasible alignment"
    )

    optimum = independent_optimum(
        scores, bonuses
    )

    require(
        math.isclose(
            result["score"],
            optimum,
            abs_tol=1e-6,
            rel_tol=1e-9
        ),
        "Independent optimum mismatch"
    )

    checks = {}

    for path_key, score_key in (
        ("path", "score"),
        ("runner_up_path", "runner_up_score")
    ):
        path = result[path_key]

        if path is not None:
            checks[path_key] = verify_path(
                graph,
                emissions,
                state_matrix,
                path,
                result[score_key],
                2
            )

    require(
        result["runner_up_path"] is None
        or result["path"]
            != result["runner_up_path"],
        "Duplicate runner-up"
    )

    segments = baseline_module.inspect_path(
        graph, result["path"], 2
    )

    lexical = [
        row for row in segments
        if row["occurrence"] is not None
    ]

    require(
        [row["phone"] for row in lexical]
        == ["aa", "iy"],
        "Lexical identity mismatch"
    )

    silence = sum(
        row["end_frame"] - row["start_frame"]
        for row in segments
        if row["phone"] == "sp"
    )

    return {
        "lexical_intervals_frames": [
            [row["start_frame"], row["end_frame"]]
            for row in lexical
        ],
        "total_sp_frames": silence,
        "complete_silence_collapse":
            silence == 0,
        "optimal_score_match": True,
        "optimal_score_error":
            abs(result["score"] - optimum),
        "score_margin":
            result["score_margin"],
        "numerical_checks": checks
    }
