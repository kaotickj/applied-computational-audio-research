import time

import numpy as np
import torch

import occupancy

def require(ok,message):
    if not ok:
        raise RuntimeError(message)

def decode(
    logp,
    phones,
    silence=0,
    optional_silence=True
):
    """
    Exact GPU Viterbi implementation of the
    qualified monotonic occupancy graph.

    Mandatory lexical states, optional silence,
    unlimited state self-loops.

    No duration priors or acoustic weight fitting.
    """

    require(
        torch.version.hip
        and torch.cuda.is_available(),
        "ROCm unavailable; CPU fallback prohibited"
    )

    graph = occupancy.build(
        phones,
        silence,
        optional_silence
    )

    labels = graph["labels"]

    T = len(logp)
    S = len(labels)

    if T == 0:
        return None

    device = torch.device("cuda")

    require(
        np.isfinite(logp).all(),
        "Nonfinite input emissions"
    )

    started = time.monotonic()

    raw = torch.as_tensor(
        logp,
        dtype=torch.float64,
        device=device
    )

    label_tensor = torch.as_tensor(
        labels,
        dtype=torch.long,
        device=device
    )

    emission = raw[:,label_tensor]

    width = max(
        map(len,graph["incoming"])
    )

    previous = np.zeros(
        (S,width),
        dtype=np.int64
    )

    valid = np.zeros(
        (S,width),
        dtype=bool
    )

    for s,neighbors in enumerate(
        graph["incoming"]
    ):
        previous[s,:len(neighbors)] = neighbors
        valid[s,:len(neighbors)] = True

    previous = torch.as_tensor(
        previous,
        dtype=torch.long,
        device=device
    )

    valid = torch.as_tensor(
        valid,
        device=device
    )

    states = torch.arange(
        S,
        dtype=torch.long,
        device=device
    )

    require(
        emission.is_cuda,
        "Occupancy emissions not resident on GPU"
    )

    with torch.inference_mode():
        value = torch.full(
            (S,),
            -torch.inf,
            dtype=torch.float64,
            device=device
        )

        # Retain all backpointers, but only two
        # numerical recurrence rows are necessary.
        back = torch.full(
            (T,S),
            -1,
            dtype=torch.int32,
            device=device
        )

        for s in graph["starts"]:
            value[s] = emission[0,s]

        for t in range(1,T):
            candidates = value[previous]

            candidates = candidates.masked_fill(
                ~valid,
                -torch.inf
            )

            # torch.max returns the first maximal
            # position, matching NumPy argmax.
            best,choice = torch.max(
                candidates,
                dim=1
            )

            selected = previous[
                states,choice
            ]

            reachable = torch.isfinite(best)

            back[t] = torch.where(
                reachable,
                selected,
                -1
            ).to(torch.int32)

            value = best+emission[t]

        terminals = torch.as_tensor(
            graph["terminals"],
            dtype=torch.long,
            device=device
        )

        terminal_values = value[terminals]

        k = int(
            torch.argmax(
                terminal_values
            ).item()
        )

        terminal = graph["terminals"][k]

        score = float(
            terminal_values[k].item()
        )

        if not np.isfinite(score):
            return None

        torch.cuda.synchronize()

        # A single transfer avoids per-frame GPU
        # synchronization during scalar backtrace.
        pointers = back.cpu().numpy()

        recurrence_seconds = (
            time.monotonic()-started
        )

    path = np.empty(
        T,dtype=np.int32
    )

    path[-1] = terminal

    for t in range(T-1,0,-1):
        path[t-1] = pointers[
            t,path[t]
        ]

        require(
            path[t-1]>=0,
            "Invalid GPU backtrace"
        )

    require(
        int(path[0]) in graph["starts"]
        and int(path[-1]) in graph["terminals"],
        "Invalid path endpoints"
    )

    require(
        np.all(np.diff(path)>=0),
        "Nonmonotonic occupancy path"
    )

    # Validate every transition independently.
    for old,new in zip(path[:-1],path[1:]):
        require(
            int(old) in graph["incoming"][int(new)],
            "Illegal occupancy transition"
        )

    segments = []

    for occurrence,s in enumerate(
        graph["lexical"]
    ):
        start = int(
            np.searchsorted(path,s,side="left")
        )

        end = int(
            np.searchsorted(path,s,side="right")
        )

        require(
            end>start,
            "Mandatory lexical occupancy missing"
        )

        require(
            path[start]==s
            and path[end-1]==s,
            "Incorrect lexical segment identity"
        )

        segments.append({
            "occurrence":occurrence+1,
            "phone":int(labels[s]),
            "start_frame":start,
            "end_frame":end
        })

    # Reconstruct in the exact sequential
    # accumulation order of the CPU reference.
    reconstructed = 0.0

    for t,s in enumerate(path):
        reconstructed += float(
            logp[t,labels[s]]
        )

    residual = abs(
        reconstructed-score
    )

    require(
        np.isclose(
            reconstructed,
            score,
            atol=1e-10,
            rtol=1e-12
        ),
        "GPU objective reconstruction mismatch"
    )

    silence_frames = int(
        (labels[path]==silence).sum()
    )

    lexical_frames = sum(
        r["end_frame"]-r["start_frame"]
        for r in segments
    )

    require(
        silence_frames+lexical_frames==T,
        "Occupancy frame accounting mismatch"
    )

    return {
        "score":score,
        "path":path,
        "segments":segments,
        "reconstructed_score":reconstructed,
        "objective_residual":residual,
        "frames":T,
        "states":S,
        "occurrences":len(phones),
        "silence_frames":silence_frames,
        "lexical_frames":lexical_frames,
        "device":"cuda",
        "precision":"float64",
        "gpu_recurrence_seconds":
            recurrence_seconds,
        "elapsed_seconds":
            time.monotonic()-started
    }
