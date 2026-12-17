"""ACAR 46. Position-preserving, exploratory three-model comparison.
Uses score.py and metrics.py from the previous ACAR recovery experiment.
All paths use unit costs with the scorer's diagonal, delete, insert tie order.
"""
from score import tokens,score
from metrics import block
import math
from collections import Counter


def path(a,b):
    d=[list(range(len(b)+1))]
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(d[-1][j-1]+(x!=y),d[-1][j]+1,row[-1]+1))
        d.append(row)
    i,j=len(a),len(b)
    out=[]
    while i or j:
        if i and j and d[i][j]==d[i-1][j-1]+(a[i-1]!=b[j-1]):
            i-=1
            j-=1
            out.append((i,j))
        elif i and d[i][j]==d[i-1][j]+1:
            i-=1
            out.append((i,None))
        else:
            j-=1
            out.append((None,j))
    return list(reversed(out))


def project(base,other):
    gap=[[] for _ in range(len(base)+1)]
    matched=[None]*len(base)
    next_pos=0
    for i,j in path(base,other):
        if i is None:
            gap[next_pos].append(j)
        else:
            matched[i]=j
            next_pos=i+1
    return gap,matched


def columns(q,c,w):
    cg,cm=project(q,c)
    wg,wm=project(q,w)
    for i in range(len(q)+1):
        left,right=cg[i],wg[i]
        for a,b in path([c[j] for j in left],[w[j] for j in right]):
            yield None,None if a is None else left[a],None if b is None else right[b]
        if i<len(q):
            yield i,cm[i],wm[i]


def support(samples,interval):
    if not interval:
        return False
    a,b=interval
    clip=samples[max(0,round((a-.15)*16000)):round((b+.15)*16000)]
    return any(sum(v*v for v in part)/len(part) > (32768**2)*10**(-4.5)
               for i in range(0,len(clip),1600) if len(part:=clip[i:i+1600])>=800)


def decide(item,samples,stem=True):
    dur=item['duration']
    q,c=[tokens(item[m]['text'],{}) for m in ('Q','C')]
    w=[]
    anchors=[]
    for s in item['W']['segments']:
        for x in s['words']:
            a,b=x['start'],min(x['end'],dur)
            for t in tokens(x['word'],{}):
                w.append(t)
                anchors.append((a,b) if 0<=a<b<=dur else None)
    assert w==tokens(' '.join(x['text'] for x in item['W']['segments']),{})
    def available(m,t):
        return item[m]['status'] in ('empty','text') and not block(t)['span']
    qc,cc,wc=available('Q',q),available('C',c),not block(w)['span']
    rows=[]
    for i,j,k in columns(q,c,w):
        a=q[i] if i is not None else ''
        b=c[j] if j is not None else ''
        z=w[k] if k is not None else ''
        t=anchors[k] if k is not None else None
        backed=support(samples,t) if stem else False
        supported=qc and cc and wc and backed
        if supported and a==b==z:
            tag='unanimous'
        elif supported and b==z and b:
            tag='propose'
        elif supported and a and (a==b or a==z):
            tag='retain'
        else:
            tag='review'
        rows.append(dict(Q=a,C=b,W=z,M=b if tag=='propose' else a,
                         tag=tag,t=t,support=backed,
                         pair=(a!=z or not qc or not wc),
                         all3=tag!='unanimous', unresolved=tag=='review',
                         changes=tag in ('propose','review')))
    if not rows and not (qc and cc and wc):
        rows.append(dict(Q='',C='',W='',M='',tag='review',t=None,support=False,
                         pair=not(qc and wc),all3=True,unresolved=True,changes=True))
    for name,original in zip(('Q','C','W'),(q,c,w)):
        assert [r[name] for r in rows if r[name]]==original
    for i,r in enumerate(rows):
        if r['t']:
            a,b=r['t']
        else:
            a=next((x['t'][0] for x in rows[:i][::-1] if x['t']),0)
            b=next((x['t'][1] for x in rows[i+1:] if x['t']),dur)
            if a>=b:
                a,b=0,dur
        r['cue']=[item['start']+max(0,a-2),item['start']+min(dur,b+2)]
    return rows


def spans(rows,rule):
    out=[]
    for a,b in sorted(r['cue'] for r in rows if r[rule]):
        if out and a<=out[-1][1]:
            out[-1][1]=max(b,out[-1][1])
        else:
            out.append([a,b])
    return out


def burden(rows,rule):
    x=spans(rows,rule)
    return dict(cues=len(x),seconds=round(sum(b-a for a,b in x),3),
                flagged_columns=sum(r[rule] for r in rows))


def join(rows,key):
    return ' '.join(r[key] for r in rows if r[key])


def lines(sheet,rows,key,rule):
    groups=[tokens(x,{}) for x in sheet.splitlines() if x.strip()]
    a=sum(groups,[])
    owners=[n for n,group in enumerate(groups) for _ in group]
    idx=[j for j,r in enumerate(rows) if r[key]]
    b=[rows[j][key] for j in idx]
    locations={}
    errors=Counter()
    current=0
    for i,j in path(a,b):
        if i is not None:
            current=owners[i]
        if j is not None:
            locations[idx[j]]=current
        if i is None or j is None or a[i]!=b[j]:
            errors[current]+=1
    assert sum(errors.values())==score(sheet,join(rows,key))['edits']
    alerted=set()
    for i,r in enumerate(rows):
        if r[rule]:
            if i in locations:
                alerted.add(locations[i])
            else:
                for seq in (range(i-1,-1,-1),range(i+1,len(rows))):
                    nearest=next((locations[n] for n in seq if n in locations),None)
                    if nearest is not None:
                        alerted.add(nearest)
    wrong=set(errors)
    return dict(lines=len(groups),discrepant=len(wrong),flagged=len(alerted),
                true_alerts=len(alerted & wrong),false_alerts=len(alerted-wrong),
                missed=len(wrong-alerted),missed_edits=sum(errors[i] for i in wrong-alerted),
                review=burden(rows,rule)),errors


def checks():
    for a,b,c in [('a b a b','a b a b','a b a b'),('a','x a','b x a'),('','x',''),('','','')]:
        seq=[x.split() for x in (a,b,c)]
        data=list(columns(*seq))
        for n,s in enumerate(seq):
            assert [s[x[n]] for x in data if x[n] is not None]==s
    def demo(q,c,w,vol=5000,status='text'):
        words=[dict(word=z,start=i,end=i+0.5) for i,z in enumerate(w.split())]
        return decide(dict(start=0,duration=5,Q=dict(text=q,status='text'),C=dict(text=c,status=status),
                           W=dict(segments=[dict(words=words,text=w)])),[vol]*80000)
    assert join(demo('red','blue','blue'),'M')=='blue'
    assert join(demo('red','blue','blue',0),'M')=='red'
    assert join(demo('red','',''),'M')=='red'
    assert join(demo('a c','a b c','a b c'),'M')=='a b c'
    assert demo('a','','a',status='stop19')[0]['unresolved']
    assert join(demo('a b a b','a b a b','a b a b'),'M')=='a b a b'
    assert not demo('','','')
    d=demo('a b','a c','a c')
    assert lines('a\nc',d,'Q','pair')[0]['true_alerts']==1
    assert lines('a\nc',d,'M','changes')[0]['false_alerts']==1
    assert burden(d,'pair')['seconds']==3.5
