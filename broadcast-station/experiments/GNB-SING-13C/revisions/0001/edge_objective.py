import itertools
import math

import numpy as np

import transition
import qualification

from edge_audit import edge_transform


ACTIVITY_WEIGHTS = {
    "A0": 0.0,
    "A125": 0.125,
    "A1000": 1.0
}

EDGE_WEIGHTS = {
    "E0": 0.0,
    "E125": 0.125,
    "E250": 0.25,
    "E1000": 1.0
}

VARIANTS = {
    f"{a}_{e}": (aw, ew)
    for a, aw in ACTIVITY_WEIGHTS.items()
    for e, ew in EDGE_WEIGHTS.items()
}

EPSILON = 1e-6


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def objectives(selected, activity, raw_edge):
    edge = edge_transform(raw_edge)

    stay = np.log(
        1.0 - edge + EPSILON
    )

    advance = np.log(
        edge + EPSILON
    )

    for variant, (aw, ew) in VARIANTS.items():
        scores = selected + aw * activity

        if ew == 0:
            terms = [
                (0.0, 0.0)
            ] * len(scores)

        else:
            terms = list(zip(
                (ew * stay).tolist(),
                (ew * advance).tolist()
            ))

        terms[0] = (0.0, 0.0)

        yield variant, scores, terms


def independent_optimum(scores, terms):
    """
    Independent segmental maximum.

    Enumerate optional leading, internal and
    trailing SP segments. Each retained segment
    must have positive duration.

    Uses prefix sums and cumulative maxima,
    not graph transitions, ranks or backpointers.
    """

    T = len(scores)

    transition_terms = np.asarray(
        terms, dtype=np.float64
    )

    stay = transition_terms[:, 0].copy()
    advance = transition_terms[:, 1].copy()

    stay[0] = 0.0
    advance[0] = 0.0

    combined = scores + stay[:, None]

    prefix = np.vstack([
        np.zeros(3),
        np.cumsum(combined, axis=0)
    ])

    # Replace the stay contribution with an
    # advance contribution at each segment start.
    adjustment = advance - stay
    adjustment[0] = 0.0

    best = float("-inf")

    for leading, internal, trailing in itertools.product(
        (False, True),
        repeat=3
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
                + adjustment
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
            best,
            float(previous[T])
        )

    return best


def evaluate(
    baseline, graph, scores, terms
):
    emissions = [
        {
            "sp": float(row[0]),
            "aa": float(row[1]),
            "iy": float(row[2])
        }
        for row in scores
    ]

    result = transition.decode_compact(
        graph,
        emissions,
        transitions=terms
    )

    require(
        result is not None,
        "No feasible alignment"
    )

    optimum = independent_optimum(
        scores, terms
    )

    require(
        math.isclose(
            result["score"],
            optimum,
            rel_tol=1e-9,
            abs_tol=1e-6
        ),
        "Independent optimum mismatch"
    )

    checks = {}

    for path_key, score_key in (
        ("path", "score"),
        ("runner_up_path", "runner_up_score")
    ):
        path = result[path_key]

        if path is None:
            continue

        check = qualification.verify_path(
            graph,
            emissions,
            terms,
            path,
            result[score_key],
            2
        )

        require(
            check["sequential_exact_match"]
            and check[
                "high_precision_bound_pass"
            ],
            "Numerical verification failed"
        )

        checks[path_key] = check

    if result["runner_up_path"] is not None:
        require(
            result["path"]
            != result["runner_up_path"],
            "Duplicate runner-up path"
        )

    segments = baseline.inspect_path(
        graph,
        result["path"],
        2
    )

    lexical = [
        segment for segment in segments
        if segment["occurrence"] is not None
    ]

    require(
        [segment["phone"] for segment in lexical]
        == ["aa", "iy"],
        "Lexical identity mismatch"
    )

    silence = sum(
        segment["end_frame"]
        - segment["start_frame"]
        for segment in segments
        if segment["phone"] == "sp"
    )

    return {
        "lexical_intervals_frames": [
            [
                segment["start_frame"],
                segment["end_frame"]
            ]
            for segment in lexical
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
