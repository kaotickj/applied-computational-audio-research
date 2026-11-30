import math
import time

import numpy as np
import torch

import lattice

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def posterior(logp, choices, blank):
    """
    Exact weighted CTC lattice posterior.

    Neural inference is not performed here.

    GPU operations:
        forward recursion
        backward recursion
        transition probability evaluation

    Returned distributions retain occurrence identity.
    """

    require(
        torch.version.hip
        and torch.cuda.is_available(),
        "ROCm unavailable; CPU fallback prohibited"
    )

    device = torch.device("cuda")

    graph = lattice.build(choices, blank)

    labels = graph["labels"]
    edges = graph["edges"]

    T = len(logp)
    S = len(labels)
    N = len(choices)

    if T == 0:
        return None

    incoming = [[] for _ in range(S)]
    outgoing = [[] for _ in range(S)]

    for u, v, weight in edges:
        incoming[v].append((u, weight))
        outgoing[u].append((v, weight))

    def pack(neighbors):
        width = max(map(len, neighbors))

        indices = np.zeros(
            (S, width),
            dtype=np.int64
        )

        weights = np.full(
            (S, width),
            -np.inf,
            dtype=np.float64
        )

        for s, values in enumerate(neighbors):
            for j, (other, weight) in enumerate(values):
                indices[s, j] = other
                weights[s, j] = weight

        return (
            torch.as_tensor(
                indices, device=device
            ),
            torch.as_tensor(
                weights,
                dtype=torch.float64,
                device=device
            )
        )

    src, incoming_weight = pack(incoming)
    dst, outgoing_weight = pack(outgoing)

    label_tensor = torch.as_tensor(
        labels, device=device
    )

    raw = torch.as_tensor(
        logp,
        dtype=torch.float64,
        device=device
    )

    emission = raw[:, label_tensor]

    require(
        emission.is_cuda,
        "Emission tensor not resident on GPU"
    )

    started = time.monotonic()

    with torch.inference_mode():
        forward = torch.full(
            (T, S),
            -torch.inf,
            dtype=torch.float64,
            device=device
        )

        backward = torch.full_like(
            forward,
            -torch.inf
        )

        for state, weight in graph["starts"]:
            forward[0, state] = (
                weight+emission[0, state]
            )

        # Recurrence remains sequential in time,
        # parallel over all lattice states.
        for t in range(1, T):
            forward[t] = (
                torch.logsumexp(
                    forward[t-1][src]
                    +incoming_weight,
                    dim=1
                )
                +emission[t]
            )

        terminals = torch.as_tensor(
            graph["terminals"],
            dtype=torch.long,
            device=device
        )

        logz = torch.logsumexp(
            forward[-1, terminals],
            dim=0
        )

        if not bool(torch.isfinite(logz)):
            return None

        backward[-1, terminals] = 0.0

        for t in range(T-2, -1, -1):
            continuation = (
                emission[t+1]
                +backward[t+1]
            )

            backward[t] = torch.logsumexp(
                continuation[dst]
                +outgoing_weight,
                dim=1
            )

        # Build occurrence-level edge indexes.
        entry_edges = []
        exit_edges = []
        start_events = []
        end_events = []

        start_weights = dict(graph["starts"])
        terminal_set = set(graph["terminals"])

        for occurrence in range(N):
            for state in graph["entries"][occurrence]:
                if state in start_weights:
                    start_events.append((
                        occurrence,
                        state,
                        start_weights[state]
                    ))

                for u, weight in incoming[state]:
                    if u != state:
                        entry_edges.append((
                            occurrence,
                            u,
                            state,
                            weight
                        ))

            for state in graph["exits"][occurrence]:
                if state in terminal_set:
                    end_events.append((
                        occurrence,
                        state
                    ))

                for v, weight in outgoing[state]:
                    if v != state:
                        exit_edges.append((
                            occurrence,
                            state,
                            v,
                            weight
                        ))

        entry = torch.zeros(
            (N, T+1),
            dtype=torch.float64,
            device=device
        )

        exit = torch.zeros_like(entry)

        def accumulate(events, destination):
            if not events:
                return

            # Bounded temporary workspace for edge
            # posterior extraction. This does not
            # restrict GPU utilization or model size.
            batch_size = 256

            for first in range(
                0, len(events), batch_size
            ):
                batch = events[
                    first:first+batch_size
                ]

                occurrence = torch.tensor(
                    [e[0] for e in batch],
                    dtype=torch.long,
                    device=device
                )

                u = torch.tensor(
                    [e[1] for e in batch],
                    dtype=torch.long,
                    device=device
                )

                v = torch.tensor(
                    [e[2] for e in batch],
                    dtype=torch.long,
                    device=device
                )

                weight = torch.tensor(
                    [e[3] for e in batch],
                    dtype=torch.float64,
                    device=device
                )

                probability = torch.exp(
                    forward[:-1, u]
                    +weight[None, :]
                    +emission[1:, v]
                    +backward[1:, v]
                    -logz
                )

                destination[:, 1:T].index_add_(
                    0,
                    occurrence,
                    probability.T
                )

        accumulate(entry_edges, entry)
        accumulate(exit_edges, exit)

        for occurrence, state, weight in start_events:
            entry[occurrence, 0] += torch.exp(
                weight
                +emission[0, state]
                +backward[0, state]
                -logz
            )

        for occurrence, state in end_events:
            exit[occurrence, T] += torch.exp(
                forward[-1, state]-logz
            )

        torch.cuda.synchronize()

        require(
            bool(torch.isfinite(entry).all())
            and bool(torch.isfinite(exit).all()),
            "Nonfinite occurrence posterior"
        )

        normalization = max(
            float(
                (entry.sum(dim=1)-1)
                .abs().max().item()
            ),
            float(
                (exit.sum(dim=1)-1)
                .abs().max().item()
            )
        )

        result = {
            "entry":
                entry.cpu().numpy().copy(),
            "exit":
                exit.cpu().numpy().copy(),
            "log_partition":
                float(logz.item()),
            "normalization_residual":
                normalization,
            "states": S,
            "edges": len(edges),
            "frames": T,
            "occurrences": N,
            "device": "cuda",
            "precision": "float64",
            "elapsed_seconds":
                time.monotonic()-started
        }

    return result
