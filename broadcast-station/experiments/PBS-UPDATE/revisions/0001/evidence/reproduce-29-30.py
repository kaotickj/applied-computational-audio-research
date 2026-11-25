# PBS development-corpus reproduction (offline; no model calls)
import json, re, unicodedata, sys
from pathlib import Path
from collections import defaultdict, Counter
D = Path(sys.argv[1]) if len(sys.argv)>1 else Path('pbs-evidence')
NUM = dict(zip(map(str,range(21)), 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()))
ORD = {x.replace(' ',''): [x.replace(' ',''),x] for x in ['fire water','lamp light','dug out','school days','switch blade','pay check','mail box','cross word','pawn shop']}
DOM = {k:v.split('|') for k,v in {
'nukacola':'nuka cola|nukacola','goodneighbor':'goodneighbor|good neighbor','deathclaws':'deathclaws|death claws','deathclaw':'deathclaw|death claw','radstorms':'radstorms|rad storms',"radstorm's":"radstorm's|rad storm's",'radstorm':'radstorm|rad storm','bottlecaps':'bottlecaps|bottle caps','bottlecap':'bottlecap|bottle cap','redrocket':'red rocket|redrocket','diamondcity':'diamond city','thirdrail':'third rail','glowingsea':'glowing sea','supermutants':'super mutants|supermutants','minuteman':'minuteman|minute man','minutemen':'minutemen|minute men','trashcancarla':'trashcan carla|trash can carla','bunkerhill':'bunker hill','wonderglue':'wonderglue|wonder glue','radsoaked':'rad soaked'}.items()}
DOM.update({x:[x] for x in 'ghoul ghouls brahmin geiger commonwealth magnolia hancock institute quantum codsworth preston quincy gunners murphy jet sanctuary cambridge synths fallout'.split()})
TERMS={'@'+x for x in DOM}
def norm(s, f=False):
    t=[NUM.get(x,x) for x in re.findall(r"[a-z]+(?:'[a-z]+)*|[0-9]+",unicodedata.normalize('NFKC',s).lower().replace('’',"'"))]
    rr=[(v.split(),('@' if f and k in DOM else '')+k) for k,vs in [*(DOM.items() if f else []),*ORD.items()] for v in vs]
    rr.sort(key=lambda x:-len(x[0]))
    out=[]; i=0
    while i<len(t):
        match=next(((v,k) for v,k in rr if t[i:i+len(v)]==v),None)
        if match: v,k=match;out.append(k);i+=len(v)
        else: out.append(t[i]);i+=1
    return out

def align(a,b):
    n,m=len(a),len(b); dp=[[0]*(m+1) for _ in range(n+1)]; op=[bytearray(m+1) for _ in range(n+1)]
    for i in range(1,n+1):dp[i][0]=i;op[i][0]=1
    for j in range(1,m+1):dp[0][j]=j;op[0][j]=2
    for i in range(1,n+1):
        for j in range(1,m+1):
            v=(dp[i-1][j-1]+(a[i-1]!=b[j-1]),dp[i-1][j]+1,dp[i][j-1]+1);dp[i][j]=min(v);op[i][j]=v.index(dp[i][j])
    p=[];i=n;j=m
    while i or j:
        o=op[i][j]
        if o==0:i-=1;j-=1;p.append((i,j))
        elif o==1:i-=1;p.append((i,None))
        else:j-=1;p.append((None,j))
    return dp[n][m],list(reversed(p))
def onto(q,b):
    _,pairs=align(q,b); m=[None]*len(q); gaps=[[] for _ in range(len(q)+1)]; pos=0
    for i,j in pairs:
        if i is None:gaps[pos].append(b[j])
        else:m[i]=None if j is None else b[j];pos=i+1
    return m,gaps

def vote(q,c,k,domain=False,bias=False):
    C,G=onto(q,c);K,H=onto(q,k);out=[]
    for i in range(len(q)+1):
        if G[i] and G[i]==H[i]:out.extend(G[i])
        if i==len(q):break
        a,b,z=q[i],C[i],K[i];v=b if b==z else a
        possible={x for x in (a,b,z) if x in TERMS}
        if domain and bias and len(possible)==1 and v not in TERMS:v=next(iter(possible))
        if v is not None:out.append(v)
    return out

def score(ref,h):
    e,p=align(ref,h); s=Counter(n=len(ref),errors=e,term=sum(x in TERMS for x in ref),sub=0,ins=0,delete=0,term_errors=0)
    for i,j in p:
        if i is None:s['ins']+=1
        elif j is None:s['delete']+=1
        elif ref[i]!=h[j]:s['sub']+=1
        if i is not None and ref[i] in TERMS and (j is None or ref[i]!=h[j]):s['term_errors']+=1
    return s

# Experiments 29 and 30, reconstructed from the frozen historical report.
# The first argument is the directory containing cohere-expanded-report.json.
from collections import Counter, defaultdict
import itertools
rows=json.loads((D/'cohere-expanded-report.json').read_text())['results']
groups={}
for r in rows:
    if r['classification']!='vocal': continue
    f=r['corpus']=='fallout'; g=groups.setdefault(r['title'], {'ref':r['reference'],'f':f,'src':{}})
    assert g['ref']==r['reference']
    m='F' if r['mode']=='full_mix' else 'S'
    for e,k,t in [('Q','qwen_status','qwen_transcript'),('C','status','transcript'),('K','canary_status','canary_transcript')]:
        if r[k]=='completed': g['src'][e+m]=norm(r[t],f)

def consensus(base,src,policy,bias=False):
    maps={k:onto(base,v) for k,v in src.items()}; out=[]
    for i in range(len(base)+1):
        for kind in (1,0):
            if kind==0 and i==len(base):continue
            orig=() if kind==1 else base[i]; votes=[]
            for e in 'QCK':
                vals=[maps[e+m][kind][i] for m in policy[e] if e+m in maps]
                if kind==1: vals=list(map(tuple,vals))
                if vals and all(v==vals[0] for v in vals): votes.append(vals[0])
            val=next((v for v,n in Counter(votes).items() if n>=2),orig)
            if bias and kind==0 and val not in TERMS:
                opts={v for v in votes if v in TERMS}
                if len(opts)==1: val=next(iter(opts))
            if kind==1:out.extend(val)
            elif val is not None:out.append(val)
    return out

def mask_runs(mask,n):
    out=[False]*len(mask); i=0
    while i<len(mask):
        if not mask[i]:i+=1;continue
        j=i+1
        while j<len(mask) and mask[j]:j+=1
        if j-i>=n:out[i:j]=[True]*(j-i)
        i=j
    return out

def loops(q):
    m=[False]*len(q)
    for i in range(len(q)):
        for n in range(2,13):
            if i+n*3>len(q):break
            k=1
            while i+(k+1)*n<=len(q) and q[i:i+n]==q[i+k*n:i+(k+1)*n]:k+=1
            if k>=3 and k*n>=9 and len(set(q[i:i+n]))>=2:m[i:i+k*n]=[True]*(k*n)
    return m

agg=defaultdict(Counter); risk=defaultdict(Counter); details=[]; remaining=[]
for title,g in groups.items():
    f=g['f']; src=g['src']; base=src.get('QS',src.get('QF'))
    if base is None:continue  # ordinary Good Shoes Qwen abort; not silently a successful case
    ref=norm(g['ref'],f); all_modes={e:'FS' for e in 'QCK'}
    opts={'primary':base,'consensus':consensus(base,src,all_modes), 'domain_consensus':consensus(base,src,all_modes,f)}
    if f:
        hybrid={'Q':'S','C':'F' if 'CF' in src else 'S','K':'S' if 'KS' in src else 'F'}
        opts.update(stem_majority=consensus(base,src,{e:'S' for e in 'QCK'}),hybrid=consensus(base,src,hybrid),hybrid_bias=consensus(base,src,hybrid,True))
        if 'QF' in src:opts['full_primary']=src['QF'];opts['full_majority']=consensus(src['QF'],src,{e:'F' for e in 'QCK'})
        fallback=next((src[k] for k in ('QF','CF','KF') if k in src),None)
        if fallback is not None:opts['full_fallback']=fallback
        opts['oracle']=min(src.values(),key=lambda x:score(ref,x)['errors'])
    group='fallout' if f else 'ordinary'; scores={k:dict(score(ref,h)) for k,h in opts.items()}
    for k,v in scores.items():agg[group,k].update(v)
    cand=opts['domain_consensus']; truth,_=onto(cand,ref); maps={k:onto(cand,v)[0] for k,v in src.items()}
    evidence=[]
    for i,w in enumerate(cand):
        eng=[[maps[e+m][i] for m in 'FS' if e+m in maps] for e in 'QCK'];eng=[x for x in eng if x]
        evidence.append(dict(support=sum(w in x for x in eng),stable=sum(all(v==w for v in x) for x in eng),omit=sum(all(v is None for v in x) for x in eng),available=len(eng)))
    low=[e['support']<2 for e in evidence]; weak=[e['stable']<2 for e in evidence]; omit=[e['omit']>=2 for e in evidence]
    inter=[w in 'oh ooh ah uh mmm hmm yeah hey woo whoa'.split() and v for w,v in zip(cand,low)]
    loop=loops(cand); run=mask_runs(low,3); broad=mask_runs(weak,3)
    masks={'single_engine':low,'stable_under_two':weak,'two_engines_omit':omit,'single_run3':run,'unstable_run3':broad,'interjection_single':inter,'loop':loop,'combined':[any(x) for x in zip(loop,omit,inter,run)],'combined_broad':[any(x) for x in zip(loop,omit,inter,broad)]}
    labs=['ins' if t is None else 'correct' if t==w else 'sub' for t,w in zip(truth,cand)]
    for k,m in masks.items():
        c=Counter(l for l,v in zip(labs,m) if v);c['flag']=sum(m);c['deletedErrors']=score(ref,[w for w,v in zip(cand,m) if not v])['errors'];risk[group,k].update(c)
    for i,l in enumerate(labs):
        if l=='ins':remaining.append(dict(title=title,corpus=group,index=i,word=cand[i],context=cand[max(0,i-3):i+4],**evidence[i]))
    details.append(dict(title=title,corpus=group,available=list(src),scores=scores,reviewed=cand,reference=ref,evidence=evidence))
assert (agg['fallout','primary']['n'],agg['fallout','primary']['errors'],agg['fallout','domain_consensus']['errors'],agg['fallout','domain_consensus']['ins'])==(3080,199,169,29)
assert (agg['ordinary','domain_consensus']['n'],agg['ordinary','domain_consensus']['errors'],agg['ordinary','domain_consensus']['ins'])==(1721,76,4)
assert (risk['fallout','combined_broad']['flag'],risk['fallout','combined_broad']['ins'],risk['fallout','combined_broad']['deletedErrors'])==(44,3,198)
assert len(remaining)==33
output={'experiment29':{f'{g}/{k}':dict(v) for (g,k),v in agg.items()},'experiment30':{f'{g}/{k}':dict(v) for (g,k),v in risk.items()},'remaining_insertions':remaining,'recordings':details,'reference_verified':False}
print(json.dumps(output,indent=2))
