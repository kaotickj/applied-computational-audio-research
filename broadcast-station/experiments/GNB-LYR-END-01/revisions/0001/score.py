"""ACAR GNB-LYR-RETRO-01. Python 3.11+. Run with two local text filenames.
Example: python3 score.py reference.txt prediction.txt
Supply one sung line per reference line, excluding non-lyric directions.
Optional third filename contains a JSON map from spaced to joined compounds.
No text, filenames, or source fingerprints are emitted.
"""
import json
import re
import sys
from itertools import groupby
from pathlib import Path

def tokens(text, compounds):
    text = text.lower().replace("’", "'")
    for split, joined in compounds.items():
        text = re.sub(r"\b"+re.escape(split)+r"\b", joined, text)
    return re.findall(r"[a-z]+(?:'[a-z]+)*", text)

def score(reference, candidate, compounds=None):
    compounds = compounds or {}
    rows = [tokens(line, compounds) for line in reference.splitlines() if line.strip()]
    assert rows and all(rows)
    a = sum(rows, [])
    b = tokens(candidate, compounds)
    n, m = len(a), len(b)
    # Unit-cost edit distance. Equal-cost paths use a fixed backward order.
    dist = [list(range(m+1))]
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(dist[-1][j-1]+(x!=y),dist[-1][j]+1,row[-1]+1))
        dist.append(row)
    i, j, ops = n, m, []
    while i or j:
        if i and j and dist[i][j] == dist[i-1][j-1]+(a[i-1]!=b[j-1]):
            ops.append('M' if a[i-1]==b[j-1] else 'S')
            i-=1
            j-=1
        elif i and dist[i][j]==dist[i-1][j]+1:
            ops.append('D')
            i-=1
        else:
            ops.append('I')
            j-=1
    ops.reverse()
    ref_ops = ''.join(x for x in ops if x!='I')
    pos = 0
    skipped = 0
    for row in rows:
        skipped += ref_ops[pos:pos+len(row)]=='D'*len(row)
        pos += len(row)
    err = dist[n][m]
    assert len(ref_ops)==n and n-ops.count('D')+ops.count('I')==m
    assert err==sum(ops.count(x) for x in 'SDI')
    return dict(N=n, hypothesis_words=m, S=ops.count('S'),D=ops.count('D'),I=ops.count('I'),
                edits=err,WER=round(err/n,8),one_minus_WER=round(1-err/n,8),
                lines=len(rows), all_deleted_lines=skipped,
                deletion_runs=sorted([sum(1 for _ in g) for op,g in groupby(ops) if op=='D'],reverse=True),
                terminal_deletions=len(ref_ops)-len(ref_ops.rstrip('D')))

if __name__=='__main__':
    paths=[Path(x) for x in sys.argv[1:]]
    print(json.dumps(score(paths[0].read_text(), paths[1].read_text(),
                           json.loads(paths[2].read_text()) if len(paths)>2 else {}),indent=2))
