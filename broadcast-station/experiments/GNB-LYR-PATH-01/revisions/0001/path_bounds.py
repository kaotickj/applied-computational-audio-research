"""Enumerate minimum-path properties without expanding paths.
Use with score.py. Arguments are the same as that scorer.
"""
from pathlib import Path
import json
import sys
from score import tokens

def bounds(reference, hypothesis, compounds=None):
    lines=[tokens(line,compounds or {}) for line in reference.splitlines() if line.strip()]
    a=sum(lines,[])
    b=tokens(hypothesis,compounds or {})
    n,m=len(a),len(b)
    assert n and all(lines)
    # Tuple fields: cost, path count, always deleted mask, ever deleted mask,
    # shortest and longest all-deleted reference suffix, min and max D.
    prev=[]
    for i in range(n+1):
        row=[]
        for j in range(m+1):
            if not i and not j:
                row.append((0,1,0,0,0,0,0,0))
                continue
            incoming=[]
            if i:
                c,w,u,v,l,h,x,y=prev[j]
                bit=1<<(i-1)
                incoming.append((c+1,w,u|bit,v|bit,l+1,h+1,x+1,y+1))
            if j:
                c,w,u,v,l,h,x,y=row[j-1]
                incoming.append((c+1,w,u,v,l,h,x,y))
            if i and j:
                c,w,u,v,l,h,x,y=prev[j-1]
                incoming.append((c+(a[i-1]!=b[j-1]),w,u,v,0,0,x,y))
            best=min(t[0] for t in incoming)
            ways=ever=longest=most=0
            always=(1<<i)-1
            shortest=least=i
            for c,w,u,v,l,h,x,y in incoming:
                if c==best:
                    ways+=w
                    always &= u
                    ever |= v
                    shortest=min(shortest,l)
                    longest=max(longest,h)
                    least=min(least,x)
                    most=max(most,y)
            row.append((best,ways,always,ever,shortest,longest,least,most))
        prev=row
    cost,ways,always,ever,lo,hi,least,most=prev[-1]
    pos=0
    lost=[]
    for num,line in enumerate(lines,1):
        mask=((1<<len(line))-1)<<pos
        if always & mask == mask:
            lost.append(num)
        pos+=len(line)
    return dict(reference_words=n,hypothesis_words=m,minimum_edits=cost,
                optimal_path_count=ways,deleted_on_every_path=always.bit_count(),
                deleted_on_some_path=ever.bit_count(),ambiguous_deletion_positions=(ever^always).bit_count(),
                deleted_suffix_range=[lo,hi],deletions_range=[least,most],
                insertions_range=[least+m-n,most+m-n],
                substitutions_range=[cost-2*most-m+n,cost-2*least-m+n],
                whole_lines_deleted_on_every_path=lost)

if __name__=='__main__':
    args=[Path(x) for x in sys.argv[1:]]
    print(json.dumps(bounds(args[0].read_text(),args[1].read_text(),
                            json.loads(args[2].read_text()) if len(args)>2 else {}),indent=2))
