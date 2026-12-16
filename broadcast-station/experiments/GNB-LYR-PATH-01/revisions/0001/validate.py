"""Exhaustive check on a two-token alphabet with lengths 1..4 vs 0..4."""
from itertools import product
from path_bounds import bounds

def paths(a,b,i=0,j=0,ops='',deleted=()):
    if i==len(a) and j==len(b):
        yield (len(ops)-ops.count('M'),ops,deleted)
    if i<len(a):
        yield from paths(a,b,i+1,j,ops+'D',deleted+(i,))
    if j<len(b):
        yield from paths(a,b,i,j+1,ops+'I',deleted)
    if i<len(a) and j<len(b):
        yield from paths(a,b,i+1,j+1,ops+('M' if a[i]==b[j] else 'S'),deleted)

def check():
    assert __debug__
    cases=0
    seq=[s for n in range(5) for s in product('ab',repeat=n)]
    for a in seq[1:]:
        for b in seq:
            outcome=bounds('\n'.join(a),' '.join(b))
            all_paths=list(paths(a,b))
            optimum=min(c for c,_,_ in all_paths)
            best=[(ops,set(positions)) for c,ops,positions in all_paths if c==optimum]
            forced=set.intersection(*(d for _,d in best))
            possible=set.union(*(d for _,d in best))
            assert outcome['minimum_edits']==optimum
            assert outcome['optimal_path_count']==len(best)
            assert outcome['whole_lines_deleted_on_every_path']==[i+1 for i in sorted(forced)]
            assert outcome['deleted_on_some_path']==len(possible)
            for op,key in [('I','insertions'),('D','deletions'),('S','substitutions')]:
                vals=[s.count(op) for s,d in best]
                assert outcome[key+'_range']==[min(vals),max(vals)]
            tails=[len(a)-1-max(set(range(len(a)))-d,default=-1) for s,d in best]
            assert outcome['deleted_suffix_range']==[min(tails),max(tails)]
            cases+=1
    assert cases==930
    return cases

if __name__=='__main__':
    print(check())
