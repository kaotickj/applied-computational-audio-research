import itertools
import math

import numpy as np

NEG = float("-inf")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def topology(target):
    labels = [0]

    for label in target:
        require(label != 0, "Blank target label")
        labels.extend([label, 0])

    labels = np.array(
        labels, dtype=np.int64
    )

    S = len(labels)

    legal = np.eye(S, dtype=bool)

    for s in range(S - 1):
        legal[s, s + 1] = True

    for s in range(S - 2):
        if (
            labels[s + 2] != 0
            and labels[s + 2] != labels[s]
        ):
            legal[s, s + 2] = True

    starts = [0]

    if len(target):
        starts.append(1)

    ends = [S - 1]

    if len(target):
        ends.append(S - 2)

    return labels, legal, starts, ends


def forward_backward(logp, target):
    """
    Alpha includes the current-frame emission.
    Beta excludes the current-frame emission.

    Entry PMF:
        First frame occupying each lexical state.

    Exit PMF:
        Exclusive end frame of that lexical state.

    Occurrence identity is represented by state
    identity, not merely by the phoneme label.
    """

    T = len(logp)

    require(T > 0, "Empty acoustic input")

    labels, legal, starts, ends = topology(
        target
    )

    S = len(labels)

    emissions = logp[:, labels]

    alpha = np.full(
        (T, S), NEG,
        dtype=np.float64
    )

    beta = np.full_like(alpha, NEG)

    alpha[0, starts] = emissions[0, starts]

    for t in range(1, T):
        candidates = np.where(
            legal,
            alpha[t - 1, :, None],
            NEG
        )

        alpha[t] = (
            np.logaddexp.reduce(
                candidates, axis=0
            )
            + emissions[t]
        )

    logz = float(
        np.logaddexp.reduce(
            alpha[-1, ends]
        )
    )

    if not math.isfinite(logz):
        return None

    beta[-1, ends] = 0.0

    for t in range(T - 2, -1, -1):
        candidates = np.where(
            legal,
            (
                emissions[t + 1]
                + beta[t + 1]
            )[None, :],
            NEG
        )

        beta[t] = np.logaddexp.reduce(
            candidates, axis=1
        )

    backward_z = float(
        np.logaddexp.reduce(
            emissions[0, starts]
            + beta[0, starts]
        )
    )

    require(
        math.isclose(
            logz, backward_z,
            abs_tol=1e-8,
            rel_tol=1e-10
        ),
        "Forward/backward partition mismatch"
    )

    gamma = np.exp(
        alpha + beta - logz
    )

    entries = np.zeros(
        (len(target), T + 1),
        dtype=np.float64
    )

    exits = np.zeros_like(entries)

    # Initial lexical entry and terminal exit.

    for occurrence in range(len(target)):
        s = 2 * occurrence + 1

        if s in starts:
            entries[occurrence, 0] = (
                gamma[0, s]
            )

        if s in ends:
            exits[occurrence, T] = (
                gamma[-1, s]
            )

    transition_normalization_error = 0.0

    # Xi[t-1, i, j] is the posterior probability
    # of moving from state i at t-1 to j at t.

    for t in range(1, T):
        xi = np.exp(
            np.where(
                legal,
                (
                    alpha[t - 1, :, None]
                    + emissions[t, None, :]
                    + beta[t, None, :]
                    - logz
                ),
                NEG
            )
        )

        transition_normalization_error = max(
            transition_normalization_error,
            abs(float(xi.sum()) - 1.0),
            float(np.max(np.abs(
                xi.sum(axis=1)
                - gamma[t - 1]
            ))),
            float(np.max(np.abs(
                xi.sum(axis=0)
                - gamma[t]
            )))
        )

        for occurrence in range(len(target)):
            s = 2 * occurrence + 1

            incoming = xi[:, s].copy()
            incoming[s] = 0

            outgoing = xi[s, :].copy()
            outgoing[s] = 0

            entries[occurrence, t] = (
                incoming.sum()
            )

            exits[occurrence, t] = (
                outgoing.sum()
            )

    state_error = float(
        np.max(
            np.abs(gamma.sum(axis=1) - 1)
        )
    )

    event_error = 0.0

    if len(target):
        event_error = max(
            float(np.max(np.abs(
                entries.sum(axis=1) - 1
            ))),
            float(np.max(np.abs(
                exits.sum(axis=1) - 1
            )))
        )

    require(
        max(
            state_error,
            event_error,
            transition_normalization_error
        ) <= 1e-8,
        "Posterior normalization failure"
    )

    return {
        "log_partition": logz,
        "backward_partition": backward_z,
        "state_marginals": gamma,
        "entry": entries,
        "exit": exits,
        "state_normalization_error":
            state_error,
        "event_normalization_error":
            event_error,
        "transition_normalization_error":
            transition_normalization_error
    }


def raw_path_states(path):
    """
    Independently map a raw CTC path to
    occurrence-specific extended-state identities.

    Used only by the exhaustive tiny-path oracle.
    """

    states = []
    sequence = []

    previous = 0
    occurrence_count = 0

    for label in path:
        if label == 0:
            states.append(
                2 * occurrence_count
            )

        else:
            if label != previous:
                sequence.append(label)
                occurrence_count += 1

            states.append(
                2 * occurrence_count - 1
            )

        previous = label

    return tuple(sequence), states


def exhaustive_posterior(logp, target):
    T, classes = logp.shape
    S = 2 * len(target) + 1

    paths = []

    for path in itertools.product(
        range(classes), repeat=T
    ):
        sequence, states = raw_path_states(
            path
        )

        if sequence != tuple(target):
            continue

        score = math.fsum(
            float(logp[t, label])
            for t, label in enumerate(path)
        )

        paths.append((score, states))

    if not paths:
        return None

    logz = float(np.logaddexp.reduce([
        score for score, _ in paths
    ]))

    gamma = np.zeros(
        (T, S), dtype=np.float64
    )

    entries = np.zeros(
        (len(target), T + 1),
        dtype=np.float64
    )

    exits = np.zeros_like(entries)

    for score, states in paths:
        weight = math.exp(score - logz)

        for t, state in enumerate(states):
            gamma[t, state] += weight

        for occurrence in range(len(target)):
            s = 2 * occurrence + 1

            occupied = [
                t for t, state in enumerate(states)
                if state == s
            ]

            require(
                bool(occupied),
                "Oracle occurrence missing"
            )

            entries[
                occurrence, occupied[0]
            ] += weight

            exits[
                occurrence, occupied[-1] + 1
            ] += weight

    return {
        "log_partition": logz,
        "state_marginals": gamma,
        "entry": entries,
        "exit": exits
    }


def uniform_partition(frames, target):
    """
    Count legal paths using positive lexical
    durations and nonnegative blank durations.

    Repeated neighboring labels require a
    positive separating blank duration.
    """

    L = len(target)

    repeats = sum(
        a == b
        for a, b in zip(
            target, target[1:]
        )
    )

    if frames < L + repeats:
        return NEG

    return math.log(
        math.comb(
            frames + L - repeats,
            2 * L
        )
    )


def qualify():
    rng = np.random.default_rng(20261130)

    targets = [
        sequence
        for length in range(4)
        for sequence in itertools.product(
            (1, 2), repeat=length
        )
    ]

    count = 0
    feasible = 0
    impossible = 0
    repeated = 0
    max_residual = 0.0

    for T in range(1, 6):
        raw = rng.normal(
            size=(T, 3)
        )

        raw -= raw.max(
            axis=1, keepdims=True
        )

        raw -= np.log(
            np.exp(raw).sum(
                axis=1, keepdims=True
            )
        )

        for variant, logp in (
            ("uniform", np.zeros((T, 3))),
            ("acoustic", raw)
        ):
            for target in targets:
                actual = forward_backward(
                    logp, target
                )

                expected = exhaustive_posterior(
                    logp, target
                )

                require(
                    (actual is None)
                    == (expected is None),
                    "Oracle feasibility mismatch"
                )

                count += 1

                if actual is None:
                    impossible += 1
                    continue

                feasible += 1

                if any(
                    a == b
                    for a, b in zip(
                        target, target[1:]
                    )
                ):
                    repeated += 1

                errors = [
                    abs(
                        actual["log_partition"]
                        - expected["log_partition"]
                    )
                ]

                for field in (
                    "state_marginals",
                    "entry",
                    "exit"
                ):
                    delta = np.abs(
                        actual[field]
                        - expected[field]
                    )

                    if delta.size:
                        errors.append(
                            float(delta.max())
                        )

                if variant == "uniform":
                    errors.append(abs(
                        actual["log_partition"]
                        - uniform_partition(
                            T, target
                        )
                    ))

                residual = max(errors)

                require(
                    residual <= 1e-12,
                    "Exhaustive posterior mismatch"
                )

                max_residual = max(
                    max_residual, residual
                )

    require(
        count == 150,
        "Incomplete posterior qualification"
    )

    return {
        "comparisons": count,
        "passed": count,
        "feasible": feasible,
        "impossible": impossible,
        "repeated_label_feasible_cases":
            repeated,
        "maximum_absolute_residual":
            max_residual
    }


def summarize_pmf(pmf):
    total = float(pmf.sum())

    require(
        abs(total - 1.0) <= 1e-8,
        "Invalid event probability mass"
    )

    normalized = pmf / total

    cdf = np.cumsum(normalized)
    cdf[-1] = 1.0

    def quantile(q):
        return int(
            np.searchsorted(
                cdf, q, side="left"
            )
        )

    frames = np.arange(len(pmf))

    return {
        "mode_frame":
            int(np.argmax(normalized)),
        "median_frame":
            quantile(0.50),
        "lower_90_frame":
            quantile(0.05),
        "upper_90_frame":
            quantile(0.95),
        "mean_frame":
            float(np.dot(frames, normalized)),
        "peak_probability":
            float(normalized.max())
    }
