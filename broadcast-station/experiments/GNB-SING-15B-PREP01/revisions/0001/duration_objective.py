import math

import numpy as np

import anchor_objective as anchor

from adapter import DT

NEG = float("-inf")

DURATIONS = {
    "D0": (None, 0.0),
    "S05W4": (0.5, 4.0),
    "S05W16": (0.5, 16.0),
    "S20W4": (2.0, 4.0),
    "S20W16": (2.0, 16.0)
}

VARIANTS = {
    f"{name}_{profile}": {
        "activity": 0.0,
        "anchor_weight": weight,
        "duration_scale_seconds": scale,
        "duration_weight": dw
    }
    for name, weight in (
        ("C0", 0.0),
        ("C16", 16.0)
    )
    for profile, (scale, dw) in DURATIONS.items()
}

# Explicit segment topology:
#
# 0: optional leading SP
# 1: mandatory AA
# 2: optional internal SP
# 3: mandatory IY
# 4: optional trailing SP

LABELS = (0, 1, 0, 2, 0)

PREDECESSORS = (
    (),
    (0,),
    (1,),
    (1, 2),
    (3,)
)

SUCCESSORS = (
    (1,),
    (2, 3),
    (3,),
    (4,),
    ()
)

STARTS = (0, 1)
ENDS = (3, 4)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def close(a, b):
    return math.isclose(
        a, b,
        abs_tol=1e-6,
        rel_tol=1e-9
    )


def duration_prior(frames, scale, weight):
    """
    Relative log-logistic density, shape = 2.

    The duration-independent normalization
    constant cancels because every candidate
    contains exactly two lexical occurrences.

    The maximum score is zero. Every positive
    duration has a finite score.
    """

    prior = np.zeros(
        frames + 1,
        dtype=np.float64
    )

    if weight == 0:
        return prior

    require(
        scale is not None
        and scale > 0
        and weight > 0,
        "Invalid duration parameters"
    )

    x = (
        np.arange(1, frames + 1)
        * DT / scale
    )

    mode = 1 / math.sqrt(3)

    maximum = (
        math.log(mode)
        - 2 * math.log1p(mode * mode)
    )

    relative = (
        np.log(x)
        - 2 * np.log1p(x * x)
        - maximum
    )

    prior[1:] = (
        weight * np.minimum(
            relative, 0.0
        )
    )

    require(
        np.isfinite(prior).all(),
        "Nonfinite duration prior"
    )

    return prior


def objectives(selected, activity, pmfs):
    mass = anchor.window_mass(
        pmfs["acoustic"]
    )

    scores = np.asarray(
        selected,
        dtype=np.float64
    )

    for name, parameters in VARIANTS.items():
        bonuses = np.zeros_like(
            scores
        )

        bonuses[:, 1:] = (
            parameters["anchor_weight"]
            * mass
        )

        prior = duration_prior(
            len(scores),
            parameters["duration_scale_seconds"],
            parameters["duration_weight"]
        )

        yield name, scores, (
            bonuses,
            prior,
            parameters["duration_weight"]
        )


def prefix_scores(scores):
    return np.vstack([
        np.zeros(3),
        np.cumsum(
            scores,
            axis=0,
            dtype=np.float64
        )
    ])


def forward(scores, bonuses, prior):
    """
    Exact segmental best-path search.

    No duration cutoff or approximate pruning.
    Float64 prefix sums implement the objective.

    Ties select the earliest segment start and
    then the earlier predecessor in the fixed
    predecessor ordering.
    """

    T = len(scores)

    require(
        T >= 2,
        "Insufficient lexical frames"
    )

    prefix = prefix_scores(scores)

    dp = np.full(
        (5, T + 1),
        NEG,
        dtype=np.float64
    )

    back_start = np.full(
        (5, T + 1),
        -1,
        dtype=np.int32
    )

    back_state = np.full_like(
        back_start, -2
    )

    for state, label in enumerate(LABELS):
        initial = np.full(
            T + 1, NEG
        )

        previous = np.full(
            T + 1,
            -2,
            dtype=np.int32
        )

        if state in STARTS:
            initial[0] = 0.0
            previous[0] = -1

        for predecessor in PREDECESSORS[state]:
            improved = (
                dp[predecessor] > initial
            )

            initial[improved] = (
                dp[predecessor, improved]
            )

            previous[improved] = (
                predecessor
            )

        values = (
            initial[:-1]
            - prefix[:-1, label]
            + bonuses[:, label]
        )

        if label == 0:
            # Silence has no duration prior.
            # Running maximum gives an O(T)
            # recurrence for this segment.

            maximum = np.maximum.accumulate(
                values
            )

            earlier = np.concatenate([
                [NEG],
                maximum[:-1]
            ])

            winning_starts = (
                np.maximum.accumulate(
                    np.where(
                        values > earlier,
                        np.arange(T),
                        0
                    )
                )
            )

            dp[state, 1:] = (
                prefix[1:, label]
                + maximum
            )

            back_start[state, 1:] = (
                winning_starts
            )

            back_state[state, 1:] = (
                previous[winning_starts]
            )

        else:
            # Evaluate every positive lexical
            # duration ending at each frame.

            for end in range(1, T + 1):
                candidates = (
                    values[:end]
                    + prior[end:0:-1]
                )

                start = int(
                    np.argmax(candidates)
                )

                score = candidates[start]

                if not math.isfinite(score):
                    continue

                dp[state, end] = (
                    prefix[end, label]
                    + score
                )

                back_start[state, end] = start

                back_state[state, end] = (
                    previous[start]
                )

    final = max(
        ENDS,
        key=lambda state: dp[state, T]
    )

    score = float(
        dp[final, T]
    )

    require(
        math.isfinite(score),
        "No feasible segmental path"
    )

    segments = []

    state = final
    end = T

    while state >= 0:
        start = int(
            back_start[state, end]
        )

        require(
            0 <= start < end,
            "Broken segment traceback"
        )

        segments.append(
            (state, start, end)
        )

        predecessor = int(
            back_state[state, end]
        )

        require(
            predecessor >= -1,
            "Broken predecessor identity"
        )

        state, end = (
            predecessor, start
        )

    require(
        end == 0,
        "Traceback does not cover audio"
    )

    segments.reverse()

    lexical = [
        [start, end]
        for state, start, end in segments
        if state in (1, 3)
    ]

    require(
        len(lexical) == 2,
        "Mandatory occurrence lost"
    )

    return score, lexical


def reverse_optimum(scores, bonuses, prior):
    """
    Independent reverse recurrence.

    Computes suffix optima, without using
    forward DP scores or backpointers.
    """

    T = len(scores)

    suffix = np.vstack([
        np.cumsum(
            scores[::-1],
            axis=0
        )[::-1],
        np.zeros(3)
    ])

    dp = np.full(
        (5, T + 1),
        NEG,
        dtype=np.float64
    )

    for state in reversed(range(5)):
        label = LABELS[state]

        following = np.full(
            T + 1, NEG
        )

        if state in ENDS:
            following[T] = 0.0

        for successor in SUCCESSORS[state]:
            following = np.maximum(
                following,
                dp[successor]
            )

        values = (
            following[1:]
            - suffix[1:, label]
        )

        if label == 0:
            maximum = (
                np.maximum.accumulate(
                    values[::-1]
                )[::-1]
            )

            dp[state, :T] = (
                suffix[:T, label]
                + bonuses[:, label]
                + maximum
            )

        else:
            for start in range(T):
                candidates = (
                    values[start:]
                    + prior[
                        1:T - start + 1
                    ]
                )

                dp[state, start] = (
                    suffix[start, label]
                    + bonuses[start, label]
                    + float(candidates.max())
                )

    return float(
        max(dp[state, 0] for state in STARTS)
    )


def direct_score(
    scores, bonuses, prior, intervals
):
    """
    Reconstruct the objective directly from
    the selected lexical intervals using fsum.

    No prefix-sum subtraction.
    """

    T = len(scores)

    (a, b), (c, d) = intervals

    require(
        0 <= a < b <= c < d <= T,
        "Invalid lexical intervals"
    )

    terms = []

    for t in range(T):
        if a <= t < b:
            label = 1
        elif c <= t < d:
            label = 2
        else:
            label = 0

        terms.append(
            float(scores[t, label])
        )

    terms.extend([
        float(bonuses[a, 1]),
        float(bonuses[c, 2]),
        float(prior[b - a]),
        float(prior[d - c])
    ])

    return math.fsum(terms)


def exhaustive_optimum(
    scores, bonuses, prior
):
    """
    Tiny-fixture independent oracle.

    Enumerate every pair of legal, mandatory
    lexical intervals. Remaining frames are SP.
    """

    T = len(scores)

    best = NEG

    for a in range(T - 1):
        for b in range(a + 1, T):
            for c in range(b, T):
                for d in range(c + 1, T + 1):
                    candidate = direct_score(
                        scores,
                        bonuses,
                        prior,
                        [[a, b], [c, d]]
                    )

                    best = max(
                        best, candidate
                    )

    return best


def qualify():
    rng = np.random.default_rng(20261130)

    comparisons = 0
    cases = 0
    maximum_residual = 0.0

    # 32 fixtures × 10 scoring profiles.

    for T in range(2, 10):
        for repetition in range(4):
            scores = (
                rng.integers(
                    -32, 1,
                    size=(T, 3)
                ) / 4.0
            )

            masses = (
                rng.integers(
                    0, 9,
                    size=(T, 2)
                ) / 8.0
            )

            for parameters in VARIANTS.values():
                bonuses = np.zeros_like(
                    scores
                )

                bonuses[:, 1:] = (
                    parameters["anchor_weight"]
                    * masses
                )

                prior = duration_prior(
                    T,
                    parameters[
                        "duration_scale_seconds"
                    ],
                    parameters[
                        "duration_weight"
                    ]
                )

                actual, intervals = forward(
                    scores, bonuses, prior
                )

                reverse = reverse_optimum(
                    scores, bonuses, prior
                )

                expected = exhaustive_optimum(
                    scores, bonuses, prior
                )

                reconstructed = direct_score(
                    scores,
                    bonuses,
                    prior,
                    intervals
                )

                residual = max(
                    abs(actual - expected),
                    abs(reverse - expected),
                    abs(
                        reconstructed
                        - expected
                    )
                )

                require(
                    residual <= 1e-10,
                    "Tiny exhaustive duration mismatch"
                )

                maximum_residual = max(
                    maximum_residual,
                    residual
                )

                comparisons += 1

            cases += 1

    require(
        cases == 32
        and comparisons == 320,
        "Incomplete duration qualification"
    )

    return {
        "fixture_count": cases,
        "exhaustive_comparisons":
            comparisons,
        "exhaustive_matches":
            comparisons,
        "maximum_absolute_residual":
            maximum_residual
    }


def evaluate(
    baseline, graph, scores, parameters
):
    bonuses, prior, weight = parameters

    expected_graph = [
        ("sp", None),
        ("aa", 0),
        ("sp", None),
        ("iy", 1),
        ("sp", None)
    ]

    require(
        [
            (
                state["phone"],
                state["occurrence"]
            )
            for state in graph["states"]
        ] == expected_graph,
        "Unsupported segment topology"
    )

    optimum, intervals = forward(
        scores, bonuses, prior
    )

    reverse = reverse_optimum(
        scores, bonuses, prior
    )

    require(
        close(optimum, reverse),
        "Forward/reverse optimum mismatch"
    )

    score_margin = None

    if weight == 0:
        # Preserve the original anchor decoder's
        # exact historical tie-breaking behavior.

        control = anchor.evaluate(
            baseline,
            graph,
            scores,
            bonuses
        )

        intervals = control[
            "lexical_intervals_frames"
        ]

        score_margin = control[
            "score_margin"
        ]

    reconstructed = direct_score(
        scores,
        bonuses,
        prior,
        intervals
    )

    require(
        close(reconstructed, optimum),
        "Reconstructed duration score mismatch"
    )

    (a, b), (c, d) = intervals

    silence = (
        len(scores)
        - (b - a)
        - (d - c)
    )

    require(
        silence >= 0,
        "Invalid silence accounting"
    )

    return {
        "lexical_intervals_frames":
            intervals,
        "total_sp_frames": silence,
        "complete_silence_collapse":
            silence == 0,
        "optimal_score_match": True,
        "optimal_score_error":
            abs(optimum - reverse),
        "score_margin": score_margin,
        "numerical_checks": {
            "best_path": {
                "direct_fsum_match": True,
                "absolute_residual":
                    abs(
                        optimum
                        - reconstructed
                    ),
                "absolute_tolerance": 1e-6,
                "relative_tolerance": 1e-9
            }
        }
    }
