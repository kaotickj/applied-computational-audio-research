from pathlib import Path
import json,math,statistics,hashlib,sys,html

ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'development-candidate/src/gnb_player'))
from alignment_contract import restore_source_timeline,validate_native_words
stage=ROOT/'stage-b-alternative'
reference_path=ROOT.parents[1]/'live-radio-diagnostic-20261029/next-quality-pilot/alignment-only/told-vs-crop-20261029T210600Z/crop-12.5-30/alignment-output.json'
reference=json.loads(reference_path.read_text())['source_timed_words']
q=json.loads((stage/'opening-qwen/qwen.json').read_text())
raw=json.loads((stage/'opening-qwen/raw-qwen-timestamps.json').read_text())
post=json.loads((stage/'opening-qwen/postprocessed-qwen-timestamps.json').read_text())
assert len(raw['raw_timestamp_ms'])==len(q['words'])*2==40
repairs=[];qwords=[]
for i,(item,fixed) in enumerate(zip(q['words'],post)):
    original=raw['raw_timestamp_ms'][2*i:2*i+2]
    changed=[key for j,key in enumerate(['start_time','end_time']) if original[j]!=fixed[key]]
    flags=[]
    if changed:
        flags.append('model_timestamp_repaired')
        repairs.append({'index':i,'text':item['text'],'raw_ms':original,'after_ms':[fixed['start_time'],fixed['end_time']],'changed_boundaries':changed})
    if item['start_time']>=item['end_time']:flags.append('zero_or_negative_duration')
    qwords.append({'text':item['text'],'start':item['start_time'],'end':item['end_time'],
                   'region':0,'flags':flags,'raw_timestamp_ms':original,
                   'highlight_allowed':item['end_time']>item['start_time']})
variants=[{'id':'qwen','title':'Qwen · full intro · unreviewed','words':qwords,
           'note':'First onset is promising; repaired timestamps and a zero-duration word require listening. No crop or onset hint supplied.'}]
for name,title in [('opening-ctc','CTC · full intro · known early-onset failure'),
                   ('opening-cropped-ctc','CTC · manual crop · matches previously accepted approach')]:
    d=json.loads((stage/name/'align.json').read_text());request=json.loads((stage/name/'request.json').read_text());offset=request['original_offset_seconds']
    native=[w for cue in d['segments'] for w in cue['words']]
    mapped=restore_source_timeline(native,clip_start=offset,clip_end=30,source_duration=184.8)
    variants.append({'id':name,'title':title,'words':mapped,'note':'Original-song coordinates. The12.5s crop was manually chosen in earlier testing, not automatically detected.' if offset else 'Full original0–30s; no vocal-onset hint. Geometric validity does not make the intro placement correct.'})
assert all([w['text'] for w in v['words']]==[w['text'] for w in reference] for v in variants)
for v in variants:
    v['cues']=[]
    for first,last in [(0,8),(8,20)]:
        words=v['words'][first:last]
        v['cues'].append({'first':first,'last':last,'start':min(w['start'] for w in words),'end':max(w['end'] for w in words)})
    deltas=[w[k]-ref[k] for w,ref in zip(v['words'],reference) for k in ['start','end']]
    absolute=sorted(abs(x) for x in deltas)
    v['comparison_to_owner_accepted_ctc']={'first_word_start':v['words'][0]['start'],
      'first_word_difference_seconds':v['words'][0]['start']-reference[0]['start'],
      'median_absolute_boundary_difference_seconds':statistics.median(absolute),
      'p90_absolute_boundary_difference_seconds':absolute[math.ceil(.9*len(absolute))-1],
      'maximum_absolute_boundary_difference_seconds':absolute[-1],
      'note':'Differences from owner-listening-accepted CTC spans; not error scores against independently annotated ground truth.'}
try:
    validate_native_words(qwords,[{'start':0,'end':30,'text':' '.join(w['text'] for w in qwords)}])
except ValueError as e:qwen_validation={'accepted_for_timed_candidate':False,'reason':str(e)}
else:qwen_validation={'accepted_for_timed_candidate':True}
summary={'scope':'Murkwater Blues original0–30s, fixed owner-corrected20-word reference, no transcription calls in alignment stage.',
 'source_sha256':'35a15d4d1dcf4f052d7cb45243bb4adaaae99eca3c2af2b17b7665bdef738236',
 'source_audio':'stage-b-alternative/opening-0-30.wav',
 'preview_audio_sha256':hashlib.sha256((stage/'opening-0-30.wav').read_bytes()).hexdigest(),
 'reference_path':str(reference_path),'reference_limit':'Owner accepted prior displayed sample by listening; no independently annotated sample-accurate word boundaries.',
 'qwen_native_grid_ms':80,'qwen_repairs':repairs,'qwen_changed_boundary_count':sum(len(x['changed_boundaries']) for x in repairs),
 'qwen_validation':qwen_validation,'variants':variants,'new_listening_acceptance':False}
anchor_path=ROOT/'OWNER-TOLD-ONSET-20261102.json'
if anchor_path.exists():
    anchor=json.loads(anchor_path.read_text());assert anchor['source_sha256']==summary['source_sha256']
    summary['owner_onset_anchor']=anchor
    for v in variants:
        v['difference_from_current_owner_onset_seconds']=v['words'][0]['start']-anchor['accepted_start_seconds']
    variants[0]['note']='Owner accepted Told onset14.24s only. Later word boundaries and repaired timestamps remain unreviewed.'
(ROOT/'alignment-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
data=json.dumps(summary,ensure_ascii=False).replace('</','<\\/')
core=(ROOT/'alignment-preview-core.js').read_text()
page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Murkwater alignment comparison</title><style>body{font:18px system-ui;max-width:1020px;margin:32px auto;padding:0 20px;background:#15202b;color:#edf2f7}button,select{font:inherit;padding:9px;margin:5px 5px 5px 0}audio{width:100%}#clock{font:30px ui-monospace,monospace;margin:20px 0}#lyrics{min-height:120px;line-height:2;font-size:24px;border:1px solid #718397;border-radius:8px;padding:18px}.active{text-decoration:underline;color:#ffcf87}.uncertain{border-bottom:1px dotted #ffb6a3}p{line-height:1.5}small{color:#b9c9d6}#span{font-family:monospace}</style><h1>Murkwater · alignment comparison</h1><p>Private, unapproved test. All three choices use the same original0–30second audio and the same supplied words. Owner accepted Qwen’s Told onset at14.24s. That supersedes the earlier14.22 estimate for this word only; later Qwen boundaries remain unreviewed.</p><label>Timing candidate <select id="variant"></select></label><p id="note"></p><audio id="audio" controls preload="metadata" src="stage-b-alternative/opening-0-30.wav"></audio><div><button id="opening">Replay opening from12s</button><button id="land">Listen near “land”</button><button id="own">Listen near “own”</button><button data-seek="-.05">−0.050s</button><button data-seek=".05">+0.050s</button></div><div id="clock">0.000s</div><small>Original-song playback clock from audio.currentTime; millisecond display, not guaranteed sample-accurate.</small><div id="lyrics" aria-live="off"></div><p id="span"></p><p id="flags"></p><p>Qwen repaired four timestamp boundaries; “own” has zero duration and cannot receive a valid underline. The dotted words need review. No automatic timing shift, transcript correction, approval or publication was applied.</p><script>const DATA=__DATA__;__CORE__
const audio=document.getElementById('audio'),select=document.getElementById('variant'),lyrics=document.getElementById('lyrics');
for(const v of DATA.variants){const o=document.createElement('option');o.value=v.id;o.textContent=v.title;select.appendChild(o)}
function selected(){return DATA.variants.find(v=>v.id===select.value)}
function render(){const v=selected(),t=audio.currentTime,f=frameAt(v,t);document.getElementById('clock').textContent=t.toFixed(3)+'s';document.getElementById('note').textContent=v.note;lyrics.replaceChildren();if(!f.cue){lyrics.textContent='Waiting / no lyric phrase at this time'}else{for(let i=f.cue.first;i<f.cue.last;i++){const w=v.words[i],s=document.createElement('span');s.textContent=w.text+' ';s.className=(i===f.active?'active ':'')+((w.flags||[]).length?'uncertain':'');lyrics.appendChild(s)}}const w=f.active>=0?v.words[f.active]:null;document.getElementById('span').textContent=w?w.text+' · '+w.start.toFixed(3)+' → '+w.end.toFixed(3)+'s':'No active word highlight';document.getElementById('flags').textContent=v.id==='qwen'?'Listen especially to me / Murkwater, land, and my / own. Native model predictions used an80ms grid.':'This comparison does not validate automatic vocal-window selection.';}
function seek(t){audio.pause();audio.currentTime=Math.max(0,Math.min(30,t));render()}
select.addEventListener('change',render);for(const event of ['timeupdate','seeking','seeked','pause','play','ended','loadedmetadata'])audio.addEventListener(event,render);
document.querySelectorAll('[data-seek]').forEach(b=>b.addEventListener('click',()=>seek(audio.currentTime+Number(b.dataset.seek))));document.getElementById('opening').onclick=()=>seek(12);document.getElementById('land').onclick=()=>seek(17.5);document.getElementById('own').onclick=()=>seek(25.3);
function tick(){if(!audio.paused)render();requestAnimationFrame(tick)}render();requestAnimationFrame(tick);
</script></html>'''.replace('\n+','\n').replace('__DATA__',data).replace('__CORE__',core)
(ROOT/'alignment-comparison.html').write_text(page)
print(json.dumps({'qwen_changed_boundaries':summary['qwen_changed_boundary_count'],'qwen_validation':qwen_validation,'comparison':[{v['title']:v['comparison_to_owner_accepted_ctc']} for v in variants]},indent=2))
