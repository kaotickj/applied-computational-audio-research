"""Text-only ending alerts. Use Python 3.11+ with score.py and path_bounds.py."""
from score import tokens
from path_bounds import bounds
import sys
from pathlib import Path
import json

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

def label(sheet, primary, mapping=None):
    """Evaluation only. Remove any direction-only or punctuation-only lines first."""
    sheet = '\n'.join(l for l in sheet.splitlines() if tokens(l, {}))
    result = bounds(sheet, primary, mapping)
    lo, hi = result['deleted_suffix_range']
    return dict(deleted_range=[lo, hi], reference_words=result['reference_words'],
                proxy='positive' if lo>=8 else 'negative' if hi<8 else 'ambiguous')

def summarize(rows, flag):
    return dict(pairs=len(rows), cues=sum(r[flag] for r in rows),
                abstentions=sum(r['abstain'] for r in rows) if flag=='cue' else 0,
                **{k:dict(n=sum(r['proxy']==k for r in rows),
                          cued=sum(r['proxy']==k and r[flag] for r in rows),
                          uncued=sum(r['proxy']==k and not r[flag] for r in rows))
                   for k in ['positive','negative','ambiguous']})

def check():
    a='alpha beta gamma delta epsilon'.split()
    t='z '*8
    tests=[
        (a,a,False,False), (a,a+t.split(),True,False),
        (a,a+t.split()[1:],False,False), (a,a+t.split()+a,False,False),
        (a,a+t.split()+a+t.split(),True,False),
        (a+['extra'],a+t.split(),False,False),
        (a+['extra'],a+t.split()+['z'],True,False),
        (a,['z']*18,False,True), (a[:4],a+t.split(),False,True),
        (a+['sun','lit'],a+['sunlit']+t.split(),True,False),
        (a+['x','y'],a+t.split()+['z','z'],True,False)]
    for left,right,cue,abstain in tests:
        copy = left[:],right[:]
        r=detect(left,right)
        assert (r['cue'],r['abstain'])==(cue,abstain)
        assert copy==(left,right)
    assert label(' '.join(a)+' '+t,' '.join(a))['proxy']=='positive'
    return len(tests)+1

if __name__ == '__main__':
    if len(sys.argv)==1:
        print(check())
    else:
        x,y=[tokens(Path(f).read_text(),{}) for f in sys.argv[1:3]]
        print(json.dumps(detect(x,y,'--partial' not in sys.argv)))
