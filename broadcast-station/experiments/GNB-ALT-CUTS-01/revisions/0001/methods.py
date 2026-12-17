"""GNB-ALT-CUTS-01. Python 3.11+, no dependencies apart from sibling scorers.
All cut coordinates are integer samples, ends exclusive. Input is mono s16le.
"""
import array,sys,itertools,math
from metrics import block
from score import tokens,score
RATE=16000

def energy(raw):
    a=array.array('h',raw)
    if sys.byteorder!='little':a.byteswap()
    out=[]
    for i in range(0,len(a),320):
        v=a[i:i+320]
        out.append(math.sqrt(sum(x*x for x in v)/len(v)))
    peak=max(out)
    quiet=[v<peak*.1 or not peak for v in out]
    spans=[];j=0
    for flag,g in itertools.groupby(quiet):
        n=len(list(g));end=min((j+n)*320,len(a))
        if flag and end-j*320>=RATE:spans.append((j*320,end))
        j+=n
    return spans,quiet

def gaps(segments,n):
    # A segment contained in an earlier segment cannot manufacture a gap.
    prev=None;out=[]
    for s,e in sorted(segments):
        start,end=round(s*RATE),round(e*RATE)
        if end<=start or end<=0 or start>=n:continue
        if prev is not None and start>prev:out.append((prev,start))
        prev=max(prev or 0,end)
    return out

def partition(n,spans=None,limit=30):
    assert n>0
    pts=sorted((a+b)//2 for a,b in spans or [] if 0<=a<b<=n)
    cuts=[0];forced=0
    while n-cuts[-1]>limit*RATE:
        right=cuts[-1]+limit*RATE
        viable=[p for p in pts if cuts[-1]+20*RATE<=p<=right]
        if not viable and spans is not None:forced+=1
        cuts.append(max(viable,default=right))
    cuts.append(n)
    assert all(0<e-s<=limit*RATE for s,e in zip(cuts,cuts[1:]))
    return cuts,forced

def anchor(x,y):
    """First seek the rightmost shared three-token ending in x, then in y.
    Maximize prefix extension at the chosen ends, at most 12 tokens.
    """
    for i in range(len(x),2,-1):
        for j in range(len(y),2,-1):
            if x[i-3:i]==y[j-3:j]:
                m=3
                while m<min(12,i,j) and x[i-1-m]==y[j-1-m]:m+=1
                return dict(delta=(len(y)-j)-(len(x)-i),anchor=m,end=j)
    return None

def corroborate(primary,alt1,alt2,clock,quiet,seconds):
    """Three independently decoded views, clock contains (word, start, end)
    from a separate recognizer on the original. No reference text.
    """
    r=[anchor(primary,y) for y in (alt1,alt2)]
    state='no-anchor';hint=None
    if all(r):
        d=[row['delta'] for row in r]
        state='no-consistent-difference'
        if min(d)>=3:hint='short'
        if max(d)<=-3:hint='extra'
    support=False
    if hint=='extra':support=len(quiet)>=150 and all(quiet[-150:])
    if hint=='short':
        alignment=anchor(primary,[w[0] for w in clock])
        if alignment:
            after=clock[alignment['end']:]
            # Require at least two timed subsequent words overlapping two
            # non-quiet vocal frames apiece. This is weak evidence only.
            k=0
            for word,s,e in after:
                if not word:continue
                k+=sum(not z for z in quiet[max(0,int(s*50)):max(0,math.ceil(e*50))])>=2
            support=k>=2
    cue=bool(hint and support)
    if hint:state='cue' if cue else 'acoustic-abstention'
    return dict(state=state,direction=hint,differences=[a['delta'] if a else None for a in r],
                acoustic_support=support,cue=cue,replay_s=min(seconds,60) if cue else 0,
                loop=bool(block(primary)['span']))

def test():
    assert partition(64*RATE,[(22*RATE,24*RATE),(24*RATE,26*RATE)])==([0,25*RATE,55*RATE,64*RATE],1)
    assert partition(60*RATE,[])==([0,30*RATE,60*RATE],1)
    assert gaps([(1,7),(3,4),(6,8),(9,10)],11*RATE)==[(8*RATE,9*RATE)]
    assert energy(bytes(32000))[0]==[(0,RATE)]
    a='alpha beta gamma delta epsilon zeta'.split()
    b=a+['seven','eight','nine']
    c=[(w,i,i+.4) for i,w in enumerate(b)]
    q=[False]*450+[True]*150
    assert corroborate(a,b,b,c,q,12)['cue']
    assert not corroborate(a,b,b,c,[True]*600,12)['cue']
    assert corroborate(b,a,a,c,q,12)['cue']
    assert not corroborate(b,a,a,c,q[:-1],12)['cue']
    assert not corroborate(a*2,a*2,a*2,c,q,12)['cue']
    assert not corroborate(b,a,b,c,q,12)['cue']
    assert not corroborate([],a,b,c,q,12)['cue']
    assert not corroborate(b,b,b,c,q,12)['cue']
    return 12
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

def detect(primary, alternate, full=True):
    """Accept token lists, no lyric sheet. Retain original positions and repeats."""
    gap = len(alternate) - len(primary)
    out = dict(primary_words=len(primary), alternate_words=len(alternate),
               length_cue=gap >= 8 if full else None, cue=False, abstain=True)
    ends = {}
    for end in range(5, len(alternate)+1):
        for size in range(5, min(12, end)+1):
            ends.setdefault(''.join(alternate[end-size:end]), set()).add(end)
    for skipped in range(3):
        end = len(primary)-skipped
        for size in range(min(12, end), 4, -1):
            hits = ends.get(''.join(primary[end-size:end]))
            if hits:
                excess = len(alternate)-max(hits)-skipped
                out.update(skipped=skipped, anchor_words=size,
                           placements=len(hits), continuation=excess,
                           cue=excess>=8, abstain=False)
                return out
    return out


def line_stats(sheet,text,mapping):
    """Same traceback as score.py, attaching insertions to the next line
    (to the last line for a trailing insertion). Diagnostic only.
    """
    lines=[tokens(l,mapping) for l in sheet.splitlines() if l.strip()]
    r=sum(lines,[]);h=tokens(text,mapping)
    ids=[i for i,l in enumerate(lines) for _ in l]
    table=[list(range(len(h)+1))]
    for i,x in enumerate(r):
        row=[i+1]
        for j,y in enumerate(h):
            row.append(min(row[-1]+1,table[-1][j+1]+1,table[-1][j]+(x!=y)))
        table.append(row)
    i,j=len(r),len(h);hits=[0]*len(lines);ops=[]
    while i or j:
        if i and j and table[i][j]==table[i-1][j-1]+(r[i-1]!=h[j-1]):
            i-=1;j-=1;o='M' if r[i]==h[j] else 'S'
        elif i and table[i][j]==table[i-1][j]+1:i-=1;o='D'
        else:j-=1;o='I'
        if o!='M':hits[ids[min(i,len(r)-1)]]+=1
        ops.append(o)
    assert sum(hits)==table[-1][-1]
    return dict(affected=sum(x>0 for x in hits),by_line=hits,first=hits[0],last=hits[-1],
                longest_insertion_run=max([len(list(g)) for a,g in itertools.groupby(ops) if a=='I'] or [0]),
                last_match_excess=len(list(itertools.takewhile(lambda op:op=='I',ops))))
if __name__=='__main__':print(test())
