"""Offline scoring and policy replay. No language model or raw words needed for --replay."""
import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

def norm(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*",unicodedata.normalize('NFKC',s).casefold().replace('’',"'"))

def edits(r,h):
    # Minimum edit distance, then deterministic last-operation priority S, D, I.
    a=[(i,0,0,i) for i in range(len(h)+1)]
    for j,x in enumerate(r,1):
        b=[(j,0,j,0)]
        for i,y in enumerate(h,1):
            if x==y: b.append(a[i-1]); continue
            v=[]
            for k,t in enumerate((a[i-1],a[i],b[-1]),1):
                u=list(t); u[0]+=1; u[k]+=1; v.append(tuple(u))
            b.append(min(v,key=lambda z:z[0]))
        a=b
    e,s,d,i=a[-1]
    assert len(r)-d+i==len(h) and s+d+i==e
    return {'S':s,'D':d,'I':i,'N':len(r),'errors':e}

def metrics(rows,k):
    v={m:sum(row[k][m] for row in rows) for m in ('S','D','I','N','errors')}
    v['WER']=round(v['errors']/v['N'],6)
    v['one_minus_WER']=round(1-v['errors']/v['N'],6)
    v['exact']=sum(r[k]['ok'] and r[k]['errors']==0 for r in rows)
    v['coverage']=sum(r[k]['ok'] for r in rows)
    v['wall_s']=round(sum(r[k]['wall_s'] for r in rows),4)
    v['RTF']=round(v['wall_s']/sum(r['seconds'] for r in rows),4)
    v['peak_worker_rss_KiB']=max((r[k]['rss_kib'] or 0 for r in rows),default=0) or None
    return v

def route(x,p):
    if p=='all': return 'listen'
    if x['physical_alert']: return 'listen'
    a,b=x['W'],x['Q']
    if p in ('W','Q'):
        if not x[p]['ok']: return 'listen'
        return 'retry' if x[p]['errors'] else 'clear'
    if p=='cascade' and a['ok'] and not a['errors']: return 'clear'
    if not (a['ok'] and b['ok']) or not x['agree']: return 'listen'
    return 'retry' if a['errors'] else 'clear'

def review(rows,p):
    by={c:[r for r in rows if route(r,p)==c] for c in ('clear','listen','retry')}
    calls={'all':[], 'W':['W'], 'Q':['Q'], 'dual':['W','Q'], 'cascade':['W']}[p]
    use=[(r,f) for r in rows for f in calls]
    if p=='cascade':use+=[(r,'Q') for r in rows if not r['physical_alert'] and r['W']['ok'] and r['W']['errors']]
    return {'groups':{c:[r['id'] for r in g] for c,g in by.items()},
            'counts':{c:len(g) for c,g in by.items()},
            'flagged':len(rows)-len(by['clear']),
            'flagged_fraction':round(1-len(by['clear'])/len(rows),5),
            'flagged_audio_s':round(sum(r['seconds'] for c in ('listen','retry') for r in by[c]),4),
            'listen_only_audio_s':round(sum(r['seconds'] for r in by['listen']),4),
            'scheduled_ASR_calls':len(use),
            'replayed_ASR_wall_s':round(sum(r[f]['wall_s'] for r,f in use),4)}

def aggregate(rows):
    groups={'all':rows,'U':rows[:4],'F':rows[4:]}
    out={}
    for label,g in groups.items():
        pairs=[r for r in g if r['W']['ok'] and r['Q']['ok']]
        counts=collections.Counter(('both_exact' if not r['W']['errors'] and not r['Q']['errors'] else
            'W_only_exact' if not r['W']['errors'] else 'Q_only_exact' if not r['Q']['errors'] else
            'same_mismatch' if r['agree'] else 'different_mismatches') for r in pairs)
        out[label]={'segments':len(g),'seconds':round(sum(r['seconds'] for r in g),4),
            'paired':len(pairs),'agreement':sum(r['agree'] for r in pairs),'breakdown':dict(counts),
            'physical_alerts':[r['id'] for r in g if r['physical_alert']],
            'scorers':{f:metrics(g,f) for f in ('W','Q')},
            'policy':{p:review(g,p) for p in ('all','W','Q','dual','cascade')}}
    return out

if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--replay': raise SystemExit('Usage: python3 score.py --replay results.json')
    data=json.loads(Path(sys.argv[2]).read_text())
    agg=aggregate(data['rows'])
    if agg!=data['summary']: raise SystemExit('Replay failed')
    print(json.dumps(agg,indent=2))
