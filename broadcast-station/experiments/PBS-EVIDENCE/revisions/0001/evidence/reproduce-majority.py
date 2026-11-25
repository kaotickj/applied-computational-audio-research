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
rows=json.loads((D/'cohere-expanded-report.json').read_text())['results']
agg=defaultdict(Counter);counts=Counter()
for r in rows:
    if r['classification']!='vocal':continue
    f=r['corpus']=='fallout'; group='fallout' if f else 'ordinary';counts[group,'jobs']+=1
    for label,key in [('qwen','qwen_status'),('cohere','status'),('canary','canary_status')]:counts[group,label]+=r[key]=='completed'
    if not all(r[k]=='completed' for k in ('qwen_status','status','canary_status')):continue
    counts[group,'matched']+=1
    q,c,k,ref=[norm(r[x],f) for x in ('qwen_transcript','transcript','canary_transcript','reference')]
    for label,h in [('qwen',q),('cohere',c),('canary',k),('majority',vote(q,c,k,f)),('domain_bias',vote(q,c,k,f,True))]:agg[group,label].update(score(ref,h))
for (group,label),s in agg.items():print(group,label,dict(s), 'accuracy',round(100*(1-s['errors']/s['n']),4))
assert (agg['ordinary','qwen']['errors'],agg['ordinary','majority']['errors'],agg['ordinary','majority']['ins'])==(96,76,4)
assert (agg['fallout','qwen']['errors'],agg['fallout','majority']['errors'],agg['fallout','domain_bias']['errors'])==(249,221,213)
assert agg['fallout','domain_bias']['term_errors']==15
print('Historical token-level majority comparison reproduced.')
print('Coverage:',dict(counts))
