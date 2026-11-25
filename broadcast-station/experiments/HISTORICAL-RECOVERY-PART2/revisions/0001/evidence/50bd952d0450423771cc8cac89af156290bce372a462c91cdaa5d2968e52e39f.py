"""Score frozen owner text against saved outputs only; never invoke a model."""
from pathlib import Path
import json,re,sys,html,hashlib

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'development-candidate/src/gnb_player'))
from review_repetition import inspect_regions

def tokens(text):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*",text.casefold().replace('’',"'"),re.UNICODE)

def edit_counts(reference, hypothesis):
    a,b=tokens(reference),tokens(hypothesis)
    if not a:return {'reference_words':0,'hypothesis_words':len(b),'wer':None,'inserted_tokens_on_empty_reference':len(b)}
    table=[[(0,0,0,0)]*(len(b)+1) for _ in range(len(a)+1)]
    for i in range(1,len(a)+1):table[i][0]=(i,0,i,0)
    for j in range(1,len(b)+1):table[0][j]=(j,0,0,j)
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            if a[i-1]==b[j-1]:table[i][j]=table[i-1][j-1];continue
            cost,s,d,k=table[i-1][j-1];sub=(cost+1,s+1,d,k)
            cost,s,d,k=table[i-1][j];delete=(cost+1,s,d+1,k)
            cost,s,d,k=table[i][j-1];insert=(cost+1,s,d,k+1)
            table[i][j]=min([sub,delete,insert],key=lambda x:x[0])
    cost,s,d,i=table[-1][-1]
    return {'reference_words':len(a),'hypothesis_words':len(b),'substitutions':s,'deletions':d,'insertions':i,'errors':cost,'wer':cost/len(a)}

assert edit_counts('a b c','a x c d')=={'reference_words':3,'hypothesis_words':4,'substitutions':1,'deletions':0,'insertions':1,'errors':2,'wer':2/3}
assert edit_counts('a b c','a c')['deletions']==1
assert edit_counts('', 'oh oh')['wer'] is None

results=[]
for fixture in ['murkwater','instrumental']:
    f=json.loads((ROOT/'stage-a-separation'/fixture/'fixture.json').read_text())
    candidates=[('Heart original',ROOT/'stage-a-separation'/fixture/'original-heart/heart.json'),
                ('Heart separated',ROOT/'stage-a-separation'/fixture/'separated-heart/heart.json'),
                ('Qwen0.6B original',ROOT/'stage-b-alternative'/(fixture+'-qwen')/'qwen.json')]
    if fixture=='murkwater':candidates.append(('Qwen0.6B explicit names',ROOT/'stage-b-alternative/murkwater-context-qwen/qwen.json'))
    for name,p in candidates:
        d=json.loads(p.read_text());text=d['text'];metrics=edit_counts(f['reference_text'],text)
        regions=d.get('regions',[{'start':0,'end':f['duration_seconds'],'text':text}])
        holds=inspect_regions(regions)
        names={n:n.casefold() in tokens(text) for n in ['Murkwater','Mirelurk']} if fixture=='murkwater' else {}
        results.append({'fixture':fixture,'condition':name,'source_sha256':f['source_sha256'],
          'original_seconds':[f['original_offset_seconds'],f['original_offset_seconds']+f['duration_seconds']],
          'reference':f['reference_text'],'output':text,'metrics':metrics,'exact_names':names,
          'repetition_guard_held_regions':len(holds),'instrumentality_input':'owner-known only, not a detector result' if fixture=='instrumental' else 'owner-confirmed vocal passage',
          'elapsed_inside_adapter_seconds':d['elapsed_seconds'],'peak_rss_kib':d.get('peak_rss_kib'),
          'evidence_path':str(p),'evidence_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
          'whole_song_validated':False})
summary={'normalization':'Unicode lowercase; strip punctuation except internal apostrophes; no phonetic/name/contraction substitutions. DP ties prefer substitution then deletion then insertion.',
 'scope':'One17second owner-reviewed vocal passage and one30second owner-confirmed instrumental; no population/full-song claim.',
 'reference_limit':'Text frozen from owner-accepted final Murkwater candidate. No independent timestamp gold or new owner audition. Existing boundaries choose a complete phrase; no boundary-intersecting reference words.',
 'results':results,'decision':'No default model switch or separation adoption supported. Neither recognizer is a reliable instrumental detector. Explicit names fix only one target in this sample.',
 'alignment_status':'Unrun: deployment coordination hold after three Qwen ASR calls.'}
(ROOT/'saved-comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
head='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Private lyrics comparison</title><style>body{font:17px system-ui;max-width:1000px;margin:35px auto;padding:0 20px;background:#15202b;color:#eef2f6}article{padding:18px;border:1px solid #526477;border-radius:8px;margin:16px 0}p{line-height:1.5}audio{width:100%}small{color:#b8c5d2}button{font:inherit;padding:8px}code{word-break:break-all}</style><h1>Private lyrics comparison</h1><p>No publication or approval. These are raw candidates, including known errors. Timing comparisons are paused; no word highlighting is claimed here.</p>'''
parts=[head]
for fixture,title in [('murkwater','Murkwater Blues · original83.5–100.5seconds'),('instrumental','When the Saxophone Cries · original30–60seconds')]:
    entries=[r for r in results if r['fixture']==fixture]
    parts.append('<h2>'+html.escape(title)+'</h2><p>Original mixture</p><audio controls preload="metadata" src="stage-a-separation/'+fixture+'/original-16k.wav"></audio><p>Separated vocal stem (may contain instruments)</p><audio controls preload="metadata" src="stage-a-separation/'+fixture+'/vocals-16k.wav"></audio>')
    parts.append('<p><b>Owner reference:</b> '+html.escape(entries[0]['reference'] or 'Instrumental; no sung words expected.')+'</p>')
    for r in entries:
        metric=('WER %.1f%% (%d/%d words)'%(100*r['metrics']['wer'],r['metrics']['errors'],r['metrics']['reference_words'])) if r['metrics']['wer'] is not None else str(r['metrics']['hypothesis_words'])+' invented output tokens; WER undefined for empty reference'
        parts.append('<article><b>'+html.escape(r['condition'])+'</b><p>'+html.escape(r['output'])+'</p><small>'+html.escape(metric)+' · repetition-held regions: '+str(r['repetition_guard_held_regions'])+'</small></article>')
parts.append('<p>Corrected supplied text is not an automatic transcription result. Review holds do not prove instrumental detection. No audio leaves this computer.</p><script>document.querySelectorAll("audio").forEach(a=>a.addEventListener("play",()=>document.querySelectorAll("audio").forEach(b=>{if(b!==a)b.pause()})));</script></html>')
(ROOT/'private-comparison.html').write_text(''.join(parts))
print(json.dumps([{'condition':r['condition'],'fixture':r['fixture'],'metrics':r['metrics'],'exact_names':r['exact_names'],'holds':r['repetition_guard_held_regions']} for r in results],indent=2))
