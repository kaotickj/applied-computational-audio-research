"""GNB-ALT-TRANSFER-01. Version 1. Scoring only, after prediction sealing.
Use the sibling ACAR modules score, metrics, methods. No I/O on import.
"""
import re
from collections import Counter
from itertools import groupby
from score import tokens,score
from metrics import matches,block
from methods import line_stats,near

PERSONAL={'sun light':'sunlight'}  # Synthetic demonstration only.
DIRECTION=re.compile(r"^(?:(?:final|last|first|second|third|fourth|repeated|double|short|soft|long|opening|closing|slow|extended|spoken|quiet|half.time|softly|instrumental|repeat|big|full|band|guitar|piano|sax(?:ophone)?|bass|drum[s]?|organ|hammond|harmonica|fiddle|tenor|electric|acoustic|slide|blues|music|banjo|crowd|gang|group|sung)\s+)*(?:verse|v\d|chorus|pre[- ]?chorus|post[- ]?chorus|interlude|intro|outro|solo|hook|instrumental|bridge|refrain|break|breakdown|riff|fill|turnaround|drop|intermission|tag|fade|coda|ending|reprise|build|pickup|vamp|call and response|chant|vocals?|ad[- ]?libs?|pause|spoken|section|end|shout|stop|key change|prelude|music)(?:\b|\d)",re.I)
ROLE=re.compile(r'^(?:gang|backing|background|lead|group|male|female|crowd|all|crew|everyone|choir|singer|echo|call|response|vocal|duet|spoken|shout|chant|soloist|answer|ad[- ]?lib)(?:\s+(?:vocal[s]?|singer[s]?|shout[s]?|response|softly|voice[s]?|chant|in unison))*\s*:\s*(.+)$',re.I)
def classify(x):
    s=x.strip()
    m=ROLE.fullmatch(s)
    if m:return 'role',m[1].strip(' “"”')
    if not tokens(x,{}):return 'symbol',''
    if DIRECTION.match(s) and not any(t in s for t in (':','“','”','"')):return 'direction',''
    return 'unresolved',x

def normalize(text,actions=None):
    # Log every decision. Explicit, prediction-blind overrides are private.
    decisions=[]
    def replace(m):
        i=str(len(decisions))
        src=m[1]
        kind,out=classify(src)
        if actions is not None and i in actions:
            kind,out=actions[i]
            assert kind in {'direction','role','sung','unresolved'}
            assert (not out and kind=='direction') or (out and out in src)
        decisions.append({'src':src,'kind':kind,'kept':out})
        return ' '+out+' '
    replaced=re.sub(r'\[([^\[\]]*)\]',replace,text.replace('\r\n','\n').replace('\r','\n'))
    clean='\n'.join(' '.join(x.split()) for x in replaced.splitlines() if tokens(x,{}))
    return clean,decisions,dict(bracket_types=dict(Counter(x['kind'] for x in decisions)),
                               unbalanced=bool('[' in replaced or ']' in replaced),digits_present=bool(re.search(r'\d',clean)))

def insertion_check(a,b,cuts):
    # Same tied edit path as score.py. A single occurrence is counted once.
    table=[list(range(len(b)+1))]
    for i,x in enumerate(a):
        row=[i+1]
        for j,y in enumerate(b):
            row.append(min(row[-1]+1,table[-1][j+1]+1,table[-1][j]+int(x!=y)))
        table.append(row)
    i,j=len(a),len(b)
    rev=[]
    while i or j:
        if i and j and table[i][j]==table[i-1][j-1]+(a[i-1]!=b[j-1]):
            i-=1;j-=1;op='M' if a[i]==b[j] else 'S'
        elif i and table[i][j]==table[i-1][j]+1:i-=1;op='D'
        else:j-=1;op='I'
        rev.append((op,j))
    around={j for c in cuts for j in range(c-2,c+2)}
    runs=[list(g) for k,g in groupby(rev[::-1],lambda op:op[0]) if k=='I']
    small=[g for g in runs if len(g)<=2]
    return dict(total=sum(map(len,runs)),small_runs=len(small),small_words=sum(map(len,small)),
                small_words_near=sum(j in around for g in small for _,j in g),
                small_runs_touching=sum(any(j in around for _,j in g) for g in small),large_runs=len(runs)-len(small))

def measure(sheet,parts,mapping):
    text=' '.join(parts)
    rows=[tokens(x,mapping) for x in sheet.splitlines() if x.strip()]
    a=sum(rows,[]);b=tokens(text,mapping)
    cuts=[len(tokens(' '.join(parts[:i]),mapping)) for i in range(1,len(parts))]
    s=score(sheet,text,mapping)
    loc=near(a,b,cuts)
    assert loc['edits']==s['edits'] and len(a)==s['N']
    ins=insertion_check(a,b,cuts)
    assert ins['total']==s['I']
    lines=line_stats(sheet,text,mapping)
    assert sum(lines['by_line'])==s['edits']
    mult=Counter(tuple(x) for x in rows if len(x)>=3)
    rep={t:n for t,n in mult.items() if n>1}
    count={t:matches(b,list(t),0) for t in rep}
    retained=sum(min(count[t],rep[t]) for t in rep)
    # Also report unambiguous reference-side line results under the fixed path.
    rep_untouched=sum(tuple(t) in rep and not edits for t,edits in zip(rows,lines['by_line']))
    s.update(joins=loc,insertions=ins,lines_touched=lines,loop=block(b),repeated_lines=len(rep),
             occurrences=sum(rep.values()),found_exact=retained,repeated_line_unedited=rep_untouched,
             surplus_repeat_matches=sum(max(0,count[t]-rep[t]) for t in rep),
             terminal_proxy=s['terminal_deletions']>=3 or lines['last_match_excess']>=3,
             clean_end=not (s['terminal_deletions'] or lines['last_match_excess'] or lines['last']),
             numeric_gate=s['edits']*50<=s['N'] and not s['I'])
    return s

def tests():
    a,d,meta=normalize('[Intro]\n[Verse 1]\nred blue\n[GROUP: “Yes, yes”]\n[abc]')
    assert a=='red blue\nYes, yes\nabc' and meta['bracket_types']=={'direction':2,'role':1,'unresolved':1}
    assert normalize('[Verse: "word"]')[2]['bracket_types']=={'unresolved':1}
    for parts in [['red blue sky','red blue sky'],['red','blue sky red blue sky']]:
        m=measure('red blue sky\nred blue sky',parts,{})
        assert m['occurrences']==m['found_exact']==2 and m['numeric_gate']
    m=measure('red blue sky\nred blue sky',['red blue sky',''],{})
    assert m['all_deleted_lines']==1 and not m['terminal_proxy'] and m['found_exact']==1
    # Identical repeats have no identifiable missing side. Check a distinct suffix too.
    m=measure('red blue sky\nnow we go',['red blue sky',''],{})
    assert m['all_deleted_lines']==1 and m['terminal_proxy'] and m['terminal_deletions']==3
    m=measure('red blue sky',['red blue','too sky'],{})
    assert m['I']==m['insertions']['small_words_near']==1 and not m['numeric_gate']
    assert measure('sunlight',['sun light'],PERSONAL)['edits']==0
    assert measure('sunlight',['sun light'],{})['edits']==2
    return True
if __name__=='__main__':assert tests()
