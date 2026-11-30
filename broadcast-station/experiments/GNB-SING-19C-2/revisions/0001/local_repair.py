import numpy as np
import torch
import occupancy

def decode(
    logp,
    phones,
    onset_bonus=None,
    minimum_frames=None
):
    """
    Exact monotonic occupancy decoder.

    Entry bonuses apply once per lexical occurrence.
    Minimum occupancy is represented by mandatory
    substates, not an approximate duration penalty.

    Optional silence remains unrestricted.
    """

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm required")

    logp = np.asarray(logp,dtype=np.float64)

    T,C = logp.shape
    N = len(phones)

    if minimum_frames is None:
        minimum_frames = [1]*N

    if onset_bonus is None:
        onset_bonus = np.zeros(
            (N,T),dtype=np.float64
        )

    onset_bonus = np.asarray(
        onset_bonus,dtype=np.float64
    )

    assert onset_bonus.shape==(N,T)
    assert np.isfinite(onset_bonus).all()
    assert np.isfinite(logp).all()
    assert len(minimum_frames)==N
    assert all(
        isinstance(m,(int,np.integer)) and m>=1
        for m in minimum_frames
    )
    assert all(0<p<C for p in phones)

    if T<sum(minimum_frames):
        return None

    labels = [0]
    incoming = [[0]]
    first = []
    last = []

    # Expand each occurrence into mandatory
    # sequential substates. Only the final
    # substate permits unrestricted self-loops.

    for i,(phone,m) in enumerate(
        zip(phones,minimum_frames)
    ):
        begin = len(labels)

        first.append(begin)

        labels.append(phone)

        predecessors = []

        if m==1:
            predecessors.append(begin)

        predecessors.append(begin-1)

        if i:
            predecessors.append(last[-1])

        incoming.append(predecessors)

        for j in range(1,m):
            s = len(labels)

            labels.append(phone)

            incoming.append(
                [s,s-1]
                if j==m-1
                else [s-1]
            )

        last.append(len(labels)-1)

        s = len(labels)

        labels.append(0)
        incoming.append([s,s-1])

    S = len(labels)

    device = torch.device("cuda")

    raw = torch.as_tensor(
        logp,
        dtype=torch.float64,
        device=device
    )

    emission = raw[:,torch.as_tensor(
        labels,
        dtype=torch.long,
        device=device
    )]

    width = max(map(len,incoming))

    pred = np.zeros(
        (S,width),dtype=np.int64
    )

    valid = np.zeros(
        (S,width),dtype=bool
    )

    entry_occurrence = np.full(
        (S,width),-1,dtype=np.int64
    )

    first_index = {
        s:i for i,s in enumerate(first)
    }

    for s,neighbors in enumerate(incoming):
        for k,p in enumerate(neighbors):
            pred[s,k] = p
            valid[s,k] = True

            if s in first_index and p!=s:
                entry_occurrence[s,k] = first_index[s]

    pred = torch.as_tensor(
        pred,device=device
    )

    valid = torch.as_tensor(
        valid,device=device
    )

    entry = torch.as_tensor(
        entry_occurrence,
        device=device
    )

    # Row zero is the no-entry-bonus row.
    # Remaining rows correspond to occurrences.

    bonus = torch.as_tensor(
        np.vstack([
            np.zeros((1,T)),
            onset_bonus
        ]),
        dtype=torch.float64,
        device=device
    )

    bonus_index = entry+1

    state_ids = torch.arange(
        S,device=device
    )

    with torch.inference_mode():
        value = torch.full(
            (S,),
            -torch.inf,
            dtype=torch.float64,
            device=device
        )

        back = torch.full(
            (T,S),-1,
            dtype=torch.int32,
            device=device
        )

        value[0] = emission[0,0]

        value[first[0]] = (
            emission[0,first[0]]
            +bonus[1,0]
        )

        for t in range(1,T):
            candidates = (
                value[pred]
                +bonus[bonus_index,t]
            )

            candidates = candidates.masked_fill(
                ~valid,-torch.inf
            )

            best,choice = candidates.max(dim=1)

            selected = pred[state_ids,choice]

            back[t] = torch.where(
                torch.isfinite(best),
                selected,
                -1
            ).to(torch.int32)

            value = best+emission[t]

        terminals = [last[-1],S-1]

        terminal_values = value[terminals]

        k = int(
            terminal_values.argmax().item()
        )

        score = float(
            terminal_values[k].item()
        )

        if not np.isfinite(score):
            return None

        pointers = back.cpu().numpy()

    path = np.empty(
        T,dtype=np.int32
    )

    path[-1] = terminals[k]

    for t in range(T-1,0,-1):
        path[t-1] = pointers[t,path[t]]

        if path[t-1]<0:
            raise RuntimeError(
                "Invalid traceback"
            )

    assert path[0] in (0,first[0])
    assert path[-1] in terminals

    for old,new in zip(
        path[:-1],path[1:]
    ):
        assert int(old) in incoming[int(new)]

    segments = []

    for i,(a,b) in enumerate(
        zip(first,last)
    ):
        start = int(
            np.searchsorted(
                path,a,side="left"
            )
        )

        end = int(
            np.searchsorted(
                path,b,side="right"
            )
        )

        assert end-start>=minimum_frames[i]

        segments.append((start,end))

    # Reproduce the exact recurrence ordering.
    # Every onset bonus is added once.

    reconstructed = float(
        logp[0,labels[path[0]]]
    )

    if path[0]==first[0]:
        reconstructed += float(
            onset_bonus[0,0]
        )

    for t in range(1,T):
        s = int(path[t])

        if (
            s!=path[t-1]
            and s in first_index
        ):
            reconstructed += float(
                onset_bonus[
                    first_index[s],t
                ]
            )

        reconstructed += float(
            logp[t,labels[s]]
        )

    residual = abs(
        reconstructed-score
    )

    assert residual<=1e-8

    return {
        "score":score,
        "segments":segments,
        "path":path,
        "objective_residual":residual,
        "device":"cuda",
        "states":S
    }
