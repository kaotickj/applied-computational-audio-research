import numpy as np

def build(phones, silence=0, optional_silence=True):
    if not phones or silence in phones:
        raise ValueError("Invalid lexical target")

    if optional_silence:
        labels = [silence]

        for phone in phones:
            labels.extend([phone, silence])

        lexical = list(range(1,len(labels),2))

    else:
        labels = list(phones)
        lexical = list(range(len(labels)))

    S = len(labels)

    incoming = [[s] for s in range(S)]

    for s in range(1,S):
        incoming[s].append(s-1)

    if optional_silence:
        for s in lexical[1:]:
            incoming[s].append(s-2)

        starts = [0,1]
        terminals = [S-2,S-1]

    else:
        starts = [0]
        terminals = [S-1]

    return {
        "labels":np.asarray(labels,dtype=np.int64),
        "lexical":lexical,
        "incoming":incoming,
        "starts":starts,
        "terminals":terminals
    }

def decode(logp, phones, silence=0, optional_silence=True):
    graph = build(
        phones,silence,optional_silence
    )

    labels = graph["labels"]
    T = len(logp)
    S = len(labels)

    if T == 0:
        return None

    value = np.full((T,S),-np.inf)

    back = np.full(
        (T,S),-1,dtype=np.int32
    )

    for s in graph["starts"]:
        value[0,s] = logp[0,labels[s]]

    for t in range(1,T):
        for s,previous in enumerate(
            graph["incoming"]
        ):
            scores = value[t-1,previous]

            k = int(np.argmax(scores))

            if not np.isfinite(scores[k]):
                continue

            value[t,s] = (
                scores[k]+logp[t,labels[s]]
            )

            back[t,s] = previous[k]

    terminal = max(
        graph["terminals"],
        key=lambda s:value[-1,s]
    )

    score = float(value[-1,terminal])

    if not np.isfinite(score):
        return None

    path = np.empty(T,dtype=np.int32)
    path[-1] = terminal

    for t in range(T-1,0,-1):
        path[t-1] = back[t,path[t]]

        if path[t-1] < 0:
            raise RuntimeError("Broken backtrace")

    segments = []

    for occurrence,s in enumerate(
        graph["lexical"]
    ):
        frames = np.flatnonzero(path==s)

        if not len(frames):
            raise RuntimeError(
                "Mandatory lexical state omitted"
            )

        if frames[-1]-frames[0]+1 != len(frames):
            raise RuntimeError(
                "Noncontiguous lexical occupancy"
            )

        segments.append({
            "occurrence":occurrence+1,
            "phone":int(labels[s]),
            "start_frame":int(frames[0]),
            "end_frame":int(frames[-1])+1
        })

    reconstructed = 0.0

    for t,s in enumerate(path):
        reconstructed += float(logp[t,labels[s]])

    if not np.isclose(
        reconstructed,score,
        atol=1e-10,rtol=1e-12
    ):
        raise RuntimeError(
            "Objective reconstruction mismatch"
        )

    return {
        "score":score,
        "path":path,
        "segments":segments,
        "reconstructed_score":reconstructed
    }
