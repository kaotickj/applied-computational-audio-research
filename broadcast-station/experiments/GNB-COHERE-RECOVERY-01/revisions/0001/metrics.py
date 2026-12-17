"""ACAR diagnostic. Text scoring after frozen recognition. Requires score.py."""
from score import tokens,score

def block(h):
    # Excess loops beyond a legitimate adjacent pair. Report the longest span.
    best=(0,0,0)
    for i in range(len(h)):
        for size in range(1,min(12,(len(h)-i)//3)+1):
            phrase=h[i:i+size]
            n=1
            while h[i+n*size:i+(n+1)*size]==phrase:
                n+=1
            if n>=3 and n*size>=9:
                best=max(best,(n*size,n,size))
    return dict(span=best[0],cycles=best[1],period=best[2])

def matches(h, phrase, max_subs):
    """Max disjoint equal-length matches within a substitution budget."""
    assert len(phrase)>0
    n=i=0
    while i+len(phrase)<=len(h):
        if sum(a!=b for a,b in zip(phrase,h[i:i+len(phrase)]))<=max_subs:
            n+=1
            i+=len(phrase)
        else:
            i+=1
    return n

def assess(text, phrase=None, repeat=None, sheet=None, mapping=None):
    h=tokens(text,{})
    row=dict(words=len(h),loop=block(h))
    if phrase:
        row['exact_occurrences']=matches(h,phrase,0)
    if repeat:
        row['repeat_exact']=matches(h,repeat,0)
        row['repeat_approximate']=matches(h,repeat,3)
    if sheet:
        row['strict']=score(sheet,text)
        row['sensitivity']=score(sheet,text,mapping)
    return row

def check():
    x='one two three four five'.split()
    assert matches(x*2,x,0)==2 and matches(x*2,x,3)==2
    assert block(x*2)['span']==0 and block(x*3)['span']==15
    assert block(['z']*30)['span']==30 and block([])['span']==0
    assert score('a b c','a c')['D']==1
    assert matches(x[:3]+['more','words'],x,2)==1

if __name__=='__main__':
    check()
