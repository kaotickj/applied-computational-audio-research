import math
import numpy as np

def build(choices, blank):
    """
    Weighted CTC pronunciation lattice.

    Each pronunciation option has its own token states
    and inter-token blank states. Occurrence-boundary
    blank states merge equivalent pronunciation histories.

    Equal option priors are applied exactly once when
    entering each pronunciation.
    """
    choices = [
        sorted(set(map(tuple, options)))
        for options in choices
    ]

    if not choices or any(
        not options
        or any(
            not option or blank in option
            for option in options
        )
        for options in choices
    ):
        raise ValueError("Invalid pronunciation choices")

    labels = []
    edges = []
    starts = []
    terminals = []
    entries = [[] for _ in choices]
    exits = [[] for _ in choices]
    groups = []

    def state(label):
        index = len(labels)
        labels.append(label)

        # Every CTC state permits a self-loop.
        edges.append((index, index, 0.0))

        return index

    boundaries = [
        state(blank)
        for _ in range(len(choices)+1)
    ]

    starts.append((boundaries[0], 0.0))
    terminals.append(boundaries[-1])

    previous = []

    for occurrence, options in enumerate(choices):
        current = []
        prior = -math.log(len(options))

        for option in options:
            tokens = [
                state(token)
                for token in option
            ]

            first = tokens[0]
            last = tokens[-1]

            edges.append((
                boundaries[occurrence],
                first,
                prior
            ))

            for old in previous:
                if labels[old] != labels[first]:
                    edges.append((old, first, prior))

            if occurrence == 0:
                starts.append((first, prior))

            for left, right in zip(tokens, tokens[1:]):
                between = state(blank)

                edges.append((left, between, 0.0))
                edges.append((between, right, 0.0))

                if labels[left] != labels[right]:
                    edges.append((left, right, 0.0))

            edges.append((
                last,
                boundaries[occurrence+1],
                0.0
            ))

            entries[occurrence].append(first)
            exits[occurrence].append(last)

            current.append(last)

        groups.append(current)
        previous = current

    terminals.extend(previous)

    # Cross-occurrence skip edges are already present.
    # A first-token entry excludes self-loops.
    # A last-token exit excludes self-loops.

    return {
        "labels": np.asarray(labels, dtype=np.int64),
        "edges": edges,
        "starts": starts,
        "terminals": terminals,
        "entries": entries,
        "exits": exits
    }

def posterior(logp, choices, blank):
    """
    Exact float64 reference implementation.

    This implementation is deliberately intended for
    bounded qualification fixtures. Long-recording
    execution requires the separately qualified
    accelerated implementation.
    """
    graph = build(choices, blank)

    labels = graph["labels"]
    edges = graph["edges"]
    starts = graph["starts"]
    terminals = graph["terminals"]

    T = len(logp)
    S = len(labels)
    N = len(choices)

    if T == 0:
        return None

    emissions = logp[:, labels]

    incoming = [[] for _ in range(S)]
    outgoing = [[] for _ in range(S)]

    for u, v, weight in edges:
        incoming[v].append((u, weight))
        outgoing[u].append((v, weight))

    forward = np.full((T, S), -np.inf)
    backward = np.full((T, S), -np.inf)

    for s, weight in starts:
        forward[0, s] = np.logaddexp(
            forward[0, s],
            weight+emissions[0, s]
        )

    for t in range(1, T):
        for s in range(S):
            values = [
                forward[t-1, u]+weight
                for u, weight in incoming[s]
            ]

            forward[t, s] = (
                np.logaddexp.reduce(values)
                +emissions[t, s]
            )

    logz = float(
        np.logaddexp.reduce(
            forward[-1, terminals]
        )
    )

    if not np.isfinite(logz):
        return None

    backward[-1, terminals] = 0.0

    for t in range(T-2, -1, -1):
        for s in range(S):
            backward[t, s] = np.logaddexp.reduce([
                weight
                +emissions[t+1, v]
                +backward[t+1, v]
                for v, weight in outgoing[s]
            ])

    entry = np.zeros((N, T+1))
    exit = np.zeros_like(entry)

    start_weights = dict(starts)
    terminal_set = set(terminals)

    for i in range(N):
        for s in graph["entries"][i]:
            if s in start_weights:
                entry[i, 0] += math.exp(
                    start_weights[s]
                    +emissions[0, s]
                    +backward[0, s]
                    -logz
                )

            for u, weight in incoming[s]:
                if u == s:
                    continue

                entry[i, 1:T] += np.exp(
                    forward[:-1, u]
                    +weight
                    +emissions[1:, s]
                    +backward[1:, s]
                    -logz
                )

        for s in graph["exits"][i]:
            for v, weight in outgoing[s]:
                if v == s:
                    continue

                exit[i, 1:T] += np.exp(
                    forward[:-1, s]
                    +weight
                    +emissions[1:, v]
                    +backward[1:, v]
                    -logz
                )

            if s in terminal_set:
                exit[i, T] += math.exp(
                    forward[-1, s]-logz
                )

    return {
        "entry": entry,
        "exit": exit,
        "log_partition": logz
    }
