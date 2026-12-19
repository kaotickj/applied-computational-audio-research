"""Clock components from GNB-ALT-CUTS-01. Boundaries in 16 kHz samples."""
RATE=16000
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

