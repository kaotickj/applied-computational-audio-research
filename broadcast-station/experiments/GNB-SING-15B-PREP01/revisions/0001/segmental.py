"""
General pronunciation-graph segmental decoder.

Best-path reference implementation.
No approximate pruning or hard duration limit.

AI assistance: ChatGPT.
"""

import math

import numpy as np

import baseline
from duration_objective import duration_prior

NEG = float("-inf")

VOWELS = frozenset(
    "aa ae ah ao aw ay eh er ey ih iy ow oy uh uw".split()
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def state_key(state):
    return (
        state["occurrence"],
        state["alternative"],
        state["phone_index"],
        state["phone"]
    )


def make_prior(T, weight):
    return duration_prior(
        T, 0.5, weight
    )


def decode(
    graph,
    emissions,
    anchors,
    duration_weight
):
    """
    Each emitting state consumes positive duration.

    State score:
        summed acoustic emissions
        + optional entry anchor
        + vowel duration prior.

    Non-self edges must form a forward DAG.

    Distinct repeated-phone states remain distinct.
    """

    T = len(emissions)
    states = graph["states"]
    S = len(states)

    if T == 0:
        return None

    incoming = [
        [] for _ in states
    ]

    for left, rights in (
        graph["successors"].items()
    ):
        for right in rights:
            if left == right:
                continue

            require(
                left < right,
                "Non-forward segment transition"
            )

            incoming[right].append(left)

    prior = make_prior(
        T, duration_weight
    )

    durations = np.zeros(
        T + 1,
        dtype=np.float64
    )

    dp = np.full(
        (S, T + 1),
        NEG,
        dtype=np.float64
    )

    back_start = np.full(
        (S, T + 1),
        -1,
        dtype=np.int32
    )

    back_state = np.full_like(
        back_start, -2
    )

    frame_indices = np.arange(T)

    acoustic_prefix = {}
    invalid_prefix = {}

    for phone in {
        state["phone"]
        for state in states
    }:
        values = np.asarray([
            frame.get(phone, NEG)
            for frame in emissions
        ], dtype=np.float64)

        require(
            not np.isnan(values).any()
            and not np.isposinf(values).any(),
            "Invalid acoustic emission"
        )

        valid = np.isfinite(values)

        acoustic_prefix[phone] = (
            np.concatenate([
                [0.0],
                np.cumsum(
                    np.where(
                        valid, values, 0.0
                    )
                )
            ])
        )

        invalid_prefix[phone] = (
            np.concatenate([
                [0],
                np.cumsum(~valid)
            ])
        )

    for sid, state in enumerate(states):
        phone = state["phone"]

        prefix = acoustic_prefix[phone]
        invalid = invalid_prefix[phone]

        initial = np.full(
            T + 1, NEG
        )

        predecessor = np.full(
            T + 1,
            -2,
            dtype=np.int32
        )

        if sid in graph["starts"]:
            initial[0] = 0.0
            predecessor[0] = -1

        for previous in sorted(
            incoming[sid]
        ):
            better = (
                dp[previous] > initial
            )

            initial[better] = (
                dp[previous, better]
            )

            predecessor[better] = previous

        bonus = anchors.get(
            state_key(state),
            np.zeros(T)
        )

        require(
            bonus.shape == (T,)
            and np.isfinite(bonus).all()
            and (bonus >= 0).all()
            and (bonus <= 16).all(),
            "Invalid anchor contribution"
        )

        state_prior = (
            prior
            if phone in VOWELS
            else durations
        )

        if state["occurrence"] is None:
            require(
                not np.any(bonus),
                "Unexpected silence anchor"
            )

        values = (
            initial[:-1]
            - prefix[:-1]
            + bonus
        )

        for end in range(1, T + 1):
            starts = frame_indices[:end]

            candidates = (
                values[:end]
                + state_prior[end - starts]
            )

            # No segment may occupy a frame at
            # which its emission is impossible.

            candidates = np.where(
                invalid[:end]
                == invalid[end],
                candidates,
                NEG
            )

            start = int(
                np.argmax(candidates)
            )

            maximum = float(
                candidates[start]
            )

            if not math.isfinite(maximum):
                continue

            dp[sid, end] = (
                prefix[end] + maximum
            )

            back_start[sid, end] = start

            back_state[sid, end] = (
                predecessor[start]
            )

    final = max(
        sorted(graph["ends"]),
        key=lambda sid: dp[sid, T]
    )

    score = float(
        dp[final, T]
    )

    if not math.isfinite(score):
        return None

    segments = []

    sid = final
    end = T

    while sid >= 0:
        start = int(
            back_start[sid, end]
        )

        require(
            0 <= start < end,
            "Invalid segment traceback"
        )

        segments.append(
            (sid, start, end)
        )

        previous = int(
            back_state[sid, end]
        )

        require(
            previous >= -1,
            "Missing segment predecessor"
        )

        sid, end = previous, start

    require(
        end == 0,
        "Incomplete traceback"
    )

    segments.reverse()

    path = tuple(
        sid
        for sid, start, end in segments
        for _ in range(end - start)
    )

    require(
        len(path) == T,
        "Incomplete frame coverage"
    )

    return {
        "score": score,
        "path": path
    }


def reconstruct(
    graph,
    emissions,
    anchors,
    duration_weight,
    path,
    word_count
):
    """
    Independent direct objective reconstruction.
    """

    segments = baseline.inspect_path(
        graph, path, word_count
    )

    prior = make_prior(
        len(emissions),
        duration_weight
    )

    terms = []

    for t, sid in enumerate(path):
        phone = graph["states"][sid]["phone"]

        value = float(
            emissions[t].get(phone, NEG)
        )

        require(
            math.isfinite(value),
            "Impossible occupied frame"
        )

        terms.append(value)

    for segment in segments:
        start = segment["start_frame"]
        end = segment["end_frame"]

        state = graph["states"][
            segment["state"]
        ]

        bonus = anchors.get(
            state_key(state)
        )

        if bonus is not None:
            terms.append(
                float(bonus[start])
            )

        if state["phone"] in VOWELS:
            terms.append(
                float(prior[end - start])
            )

    return math.fsum(terms), segments
