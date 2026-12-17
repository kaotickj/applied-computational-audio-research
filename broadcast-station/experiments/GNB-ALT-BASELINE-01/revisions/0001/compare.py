"""ACAR #46. Retrospective transcript selection bounds, never a recognizer.

Use Python 3.11+ without -O. Supply the ACAR GNB-CONSENSUS-01 r2
scorer directory as argv[1]. With no other arguments, run synthetic
checks and published contrasts. Optionally supply a private JSON with
reference (string), map (spacing dictionary) and blocks (list of dicts
with Q, W and C strings, null C if stopped). No raw text is printed.
See report.md for assumptions, source attribution and interpretation.
"""
from itertools import product, accumulate
from pathlib import Path
import json
import sys

def published():
    # MIREX 2026 results, WER only. Units are percentage points.
    rows = {
        'Jam-ALT': [14.70, 28.60, 25.93, 26.22],
        'MUSDB-ALT': [16.17, 27.40, 21.81, 23.62],
        'JamendoLyrics++': [17.68, 26.25, 21.44, 24.95],
    }
    competition = {}
    for name,(leader,w,q,m) in rows.items():
        competition[name]=dict(leader=leader,whisper=w,qwen_route=q,merge=m,
            merge_minus_qwen_pp=round(m-q,2),whisper_minus_qwen_pp=round(w-q,2))
    # Syed et al. 2025, Table IV. No cross-paper or cross-corpus aggregation.
    effects={}
    for k,v in {'Jam-ALT':[(23.02,20.35),(22.87,20.72)],
                'MUSDB-ALT':[(25.82,22.72),(21.90,20.07),(17.51,14.98)]}.items():
        effects[k]={}
        for source,(native,cut) in zip(('mix','estimate','studio'),v):
            effects[k][source]=dict(native=native,rms_vad=cut,
                                    native_minus_rms_vad_pp=round(native-cut,2))
    return dict(mirex_2026_wer_percent=competition,syed_2025_wer_percent=effects)

def step(ref, d, word):
    """Append one hypothesis token, update cost against every ref prefix."""
    nxt=[d[0]+1]
    for i,a in enumerate(ref):
        nxt.append(min(nxt[i]+1,d[i+1]+1,d[i]+int(a!=word)))
    return nxt

def minimum(ref, graph):
    """Each stage offers parallel token sequences, including epsilon."""
    d=list(range(len(ref)+1))
    for choices in graph:
        ends=[]
        for seq in choices:
            row=d
            for word in seq:
                row=step(ref,row,word)
            ends.append(row)
        d=list(map(min,zip(*ends)))
    return d[-1]

def near(ref,h,cuts):
    """Lexical proximity only. Count all cost ties via min/max, no time claims."""
    tok={i for c in cuts for i in range(c-2,c+2) if 0<=i<len(h)}
    gaps={g for c in cuts for g in range(c-2,c+3) if 0<=g<=len(h)}
    def add(p,amount,inside):
        n=amount*int(inside)
        return (p[0]+amount,p[1]+n,p[2]+n)
    prev=[(0,0,0)]
    for j in range(len(h)):
        prev.append(add(prev[-1],1,j in tok))
    for a in ref:
        row=[add(prev[0],1,0 in gaps)]
        for j,b in enumerate(h):
            opts=[add(prev[j],int(a!=b),j in tok),add(row[j],1,j in tok),
                  add(prev[j+1],1,j+1 in gaps)]
            cost=min(t[0] for t in opts)
            row.append((cost,min(t[1] for t in opts if t[0]==cost),
                             max(t[2] for t in opts if t[0]==cost)))
        prev=row
    err,lo,hi=prev[-1]
    return dict(words=len(h),gaps=len(h)+1,near_words=len(tok),near_gaps=len(gaps),
                internal_cuts=len(cuts),unique_text_positions=len(set(cuts)),
                edits=err,min_near=lo,max_near=hi)

def build(blocks, engines, columns):
    whole=[]
    aligned=[]
    for row in blocks:
        q=row['Q']
        # An unavailable recognizer cannot supply a token or a blank.
        on=[k for k in engines if row.get(k) is not None]
        whole.append([row[k] for k in on])
        c,w=[row[k] if k in on else q for k in 'CW']
        projected={k:[] for k in on}
        for indices in columns(q,c,w):
            choices=set()
            for k,i in zip('QCW',indices):
                if k not in on:
                    continue
                seg=() if i is None else (row[k][i],)
                choices.add(seg)
                projected[k].extend(seg)
            aligned.append(sorted(choices))
        assert all(projected[k]==row[k] for k in on)
    return whole,aligned

def analyze(reference,blocks,mapping,scorer):
    tokens,score,columns=scorer
    out={}
    for mode,conv in [('strict',{}),('spacing',mapping)]:
        ref=[x for s in reference.splitlines() for x in tokens(s,conv)]
        # First recover token streams exactly like the consensus comparison.
        normalized=[{k:None if v is None else ' '.join(tokens(v,{}))
                     for k,v in row.items()} for row in blocks]
        b=[{k:None if v is None else tokens(v,conv) for k,v in row.items()}
           for row in normalized]
        modes={}
        for k in 'QCW':
            text=' '.join(row[k] or '' for row in normalized)
            hyp=sum([row[k] or [] for row in b],[])
            if tokens(text,conv)!=hyp:
                raise ValueError('Convention crosses a block, needs separate protocol')
            m=score(reference,text,conv)
            assert m['N']==len(ref)
            modes[k]={t:m[t] for t in ('S','D','I','edits','hypothesis_words')}
        q=sum([row['Q'] for row in b],[])
        around=near(ref,q,list(accumulate(len(row['Q']) for row in b))[:-1])
        bounds={}
        for variant in ('Q','QC','QW','QCW'):
            whole,cols=build(b,variant,columns)
            wb,cb=minimum(ref,whole),minimum(ref,cols)
            assert cb<=wb<=modes['Q']['edits']
            bounds[variant]=dict(whole_min=wb,column_min=cb)
        assert bounds['Q']['column_min']==around['edits']==modes['Q']['edits']
        out[mode]=dict(N=len(ref),single=modes,bounds=bounds,edge=around)
    return out

def checks(scorer):
    _,score,columns=scorer
    # Compare graph DP to exhaustive hypotheses and the archived flat scorer.
    samples=[list(x) for n in range(3) for x in product('ab',repeat=n)]
    trials=0
    for ref in samples[1:]:
        for q,c in product(samples,repeat=2):
            cases=[dict(Q=q,C=c,W=['b']),dict(Q=['a'],C=None,W=c)]
            for graph in build(cases,'QCW',columns):
                want=min(score(' '.join(ref),' '.join(t for p in path for t in p))['edits']
                         for path in product(*graph))
                assert want==minimum(ref,graph)
                trials+=1
    assert near([],list('abcdef'),[3])['min_near']==4
    tie=near(list('aaaaaa'),list('aaaaaaa'),[3])
    assert tie['edits']==1 and (tie['min_near'],tie['max_near'])==(0,1)
    assert near(['x'],[],[0,0])['min_near']==1
    assert near(['x'],[],[])['max_near']==0
    return dict(exhaustive_graph_cases=trials,edge_checks=4)

def dependencies(root):
    sys.path.insert(0,str(root))
    from score import tokens,score
    from vote import columns
    return tokens,score,columns

if __name__=='__main__':
    sc=dependencies(Path(sys.argv[1]).resolve())
    results=dict(checks=checks(sc),published=published())
    if len(sys.argv)>2:
        a=json.loads(Path(sys.argv[2]).read_text())
        results['archive']=analyze(a['reference'],a['blocks'],a['map'],sc)
    print(json.dumps(results,indent=2))
