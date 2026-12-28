"""ACAR VS-MULTI-REVIEW-01. Run through the shared finalizer with private locations.json.
Each family receives the same isolated single chunk. Only the scorer opens original text.
"""
import ast, array, collections, hashlib, itertools, json, os, platform, subprocess
import sys, time, traceback, wave
from pathlib import Path
from score import aggregate, edits, norm

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(p): return json.loads(Path(p).read_text())

def save(p,x):
    p=Path(p)
    tmp=p.with_name(p.name+'.part')
    with tmp.open('x') as f:
        json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(p)

def require(v,label):
    if not v: raise RuntimeError(label)

def event(**fields):
    with open('private/events.jsonl','a') as log:
        print(json.dumps(dict(time_ns=time.time_ns(),**fields)),file=log,flush=True)
        os.fsync(log.fileno())

def run_lengths(seq):
    return [(k,sum(1 for _ in group)) for k,group in itertools.groupby(seq)]

def measure(data):
    a=array.array('h',data)
    if sys.byteorder!='little': a.byteswap()
    quiet=[]
    for start in range(0,len(a),240):
        block=a[start:start+240]
        if len(block)==240:
            quiet.append(sum(v*v for v in block)<=len(block)*32768**2*10**(-4.2))
    lo=sum(1 for _ in itertools.takewhile(bool,quiet))
    hi=sum(1 for _ in itertools.takewhile(bool,reversed(quiet)))
    longest=max((n for k,n in run_lengths(quiet) if k),default=0)
    rails=[v in (-32768,32767) for v in a]
    hard=max((n for k,n in run_lengths(rails) if k),default=0)
    return dict(frames=len(a),seconds=len(a)/24000,leading_ms=lo*10,trailing_ms=hi*10,
                max_quiet_ms=longest*10,rail_samples=sum(rails),max_rail_run=hard,
                peak_abs=max(map(abs,a)),entry_step_from_zero=abs(a[0]),exit_step_to_zero=abs(a[-1]),
                physical_alert=longest>200 or hard>=3)

def prep(where,pin):
    rows=[]; joins=[]; sources={}
    for arm in ('U','F'):
        root=Path(where[arm]); meta=root/'results.json'; wav=root/'narration.wav'
        require(sha(meta)==pin[arm]['metadata'],'source metadata')
        m=read(meta)
        require(sha(wav)==m['wav_sha256']==pin[arm]['wav'],'original audio')
        require(m['manuscript_sha256']==pin['text'] and len(m['segments'])==4,'manuscript identity')
        require(m['history']=={'U':'none','F':'fixed'}[arm],'history')
        sources[arm]={k:m[k] for k in ['model_revision','backend','torch','transformers','hip','application_commit',
            'wav_sha256','manuscript_sha256','seed','history','synthesis_and_assembly_s','peak_gpu_allocated_bytes','duration_s']}
        with wave.open(str(wav)) as f:
            require((f.getframerate(),f.getsampwidth(),f.getnchannels(),f.getcomptype())==(24000,2,1,'NONE'),'PCM format')
            for j,seg in enumerate(m['segments'],1):
                if j>1:
                    require(f.readframes(4320)==bytes(8640),'assembly gap')
                require(f.tell()==seg['start_frame'] and seg['chunk']==j and seg['seed']==420300+j,'chunk map')
                data=f.readframes(seg['end_frame']-seg['start_frame'])
                require(f.tell()==seg['end_frame'],'incomplete audio')
                row=dict(id=arm+str(j),start=seg['start_frame'],end=seg['end_frame'],
                         pcm_sha256=hashlib.sha256(data).hexdigest(),**measure(data))
                if j>1:
                    joins.append(dict(pair=rows[-1]['id']+'-'+row['id'],gap_ms=180,
                       boundary_quiet_ms=rows[-1]['trailing_ms']+180+row['leading_ms'],
                       max_step_pcm16=max(rows[-1]['exit_step_to_zero'],row['entry_step_from_zero'])))
                rows.append(row)
                event(step='archived segment',item=row['id'],pcm=row['pcm_sha256'])
            require(f.tell()==f.getnframes(),'extra audio')
    # Finish this analysis before any ASR. The prior jobs have distinct conditioning.
    save('acoustics.json',dict(rows=rows,joins=joins,sources=sources,same_setting_retry_pairs=0))
    return rows,joins

def convert(rows,where):
    for x in rows:
        with wave.open(str(Path(where[x['id'][0]])/'narration.wav')) as f:
            f.setpos(x['start']); raw=f.readframes(x['frames'])
        require(hashlib.sha256(raw).hexdigest()==x['pcm_sha256'],'PCM changed')
        dest=Path('private')/(x['id']+'.wav')
        cmd=['/usr/bin/ffmpeg','-nostdin','-loglevel','error','-f','s16le','-ar','24000','-ac','1','-i','pipe:0',
             '-map_metadata','-1','-ac','1','-ar','16000','-c:a','pcm_s16le','-bitexact','-n',str(dest)]
        event(command=cmd)
        subprocess.run(cmd,input=raw,timeout=20,check=True)
        x['input_sha256']=sha(dest)

def recognize(family,row,where):
    name=row['id']; dest=Path('private')/(name+'-'+family); dest.mkdir()
    audio=Path('private')/(name+'.wav')
    require(sha(audio)==row['input_sha256'],'changed ASR input')
    cmd=['/usr/bin/bwrap','--die-with-parent','--unshare-pid','--unshare-net','--unshare-ipc','--clearenv']
    env=dict(HOME='/scratch',USER='worker',LOGNAME='worker',PATH='/usr/bin:/bin',LANG='C.UTF-8',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1',
             CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',GNB_LYRICS_LANGUAGE='en',
             GNB_LYRICS_TRANSCRIPTION_ENGINE='qwen3-asr-0.6b',GNB_LYRICS_TRANSCRIPTION_MODEL='/model')
    for k,v in env.items(): cmd+=['--setenv',k,v]
    for p in ['/usr','/lib','/lib64','/bin','/etc/alternatives','/etc/ld.so.cache','/sys/devices/system/cpu']:
        cmd+=['--ro-bind',p,p]
    cmd+=['--dev','/dev','--proc','/proc','--tmpfs','/tmp','--tmpfs','/scratch','--tmpfs','/dev/shm']
    for path,inside in [(where[family+'_site'],'/site'),(where[family+'_model'],'/model'),(audio.resolve(),'/in.wav'),
                         (Path('recognize.py').resolve(),'/recognize.py')]:
        cmd+=['--ro-bind',str(path),inside]
    if family=='W': cmd+=['--ro-bind',where['worker'],'/worker.py']
    else:
        for filename in ('lyrics_pipeline.py','lyrics_recognition.py','lyrics_signal.py'):
            cmd+=['--ro-bind',str(Path(where['backend'])/filename),'/backend/'+filename]
    cmd+=['--bind',str(dest.resolve()),'/out','--chdir','/scratch','--','/usr/bin/python3.13','-I','-B','/recognize.py',family]
    event(step='ASR',item=name,family=family,command=cmd)
    t=time.monotonic()
    with (dest/'stderr.log').open('xb') as log:
        try: code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=150).returncode
        except subprocess.TimeoutExpired: code=124
    info=dict(exit=code,wall_s=round(time.monotonic()-t,6),rss_kib=None,ok=False,sha256=None)
    if code==0:
        raw=dest/'words.json'; info['sha256']=sha(raw)
        info['rss_kib']=read(dest/'usage.json')['max_rss_kib']
        words=read(raw)['transcription']
        require(isinstance(words,list) and all(isinstance(w['text'],str) for w in words),'output schema')
        info['ok']=True
        raw.chmod(0o400)
    event(step='finish',item=name,family=family,**info)
    return info

def run_asr(rows,where):
    # One cold, isolated call per input. Abort the affected family after a launch error.
    for family in ('W','Q'):
        aborted=False
        for r in rows:
            r[family]=(dict(exit=None,wall_s=0,rss_kib=None,ok=False,sha256=None) if aborted else recognize(family,r,where))
            aborted=not r[family]['ok']
            save('private/partial.json',rows)
    save('predictions.json',rows)
    Path('predictions.json').chmod(0o400)
    digest=sha('predictions.json')
    event(step='prediction freeze',sha256=digest)
    return digest

def score(rows,where,pin):
    passages=[]
    for arm in ('U','F'):
        path=Path(where[arm])/'reproduce.py'
        require(sha(path)==pin[arm]['script'],'reference runner changed')
        nodes=ast.parse(path.read_text()).body
        ref,=[ast.literal_eval(x.value) for x in nodes if isinstance(x,ast.Assign) and any(getattr(y,'id',None)=='TEXT' for y in x.targets)]
        require(hashlib.sha256(ref.encode()).hexdigest()==pin['text'],'reference changed')
        passages.append(ref.splitlines())
    require(passages[0]==passages[1] and len(passages[0])==4,'reference segmentation')
    for item in rows:
        r=norm(passages[0][int(item['id'][1])-1])
        h={}
        for k in ['W','Q']:
            d=item[k]; h[k]=[]
            if d['ok']:
                p=Path('private')/(item['id']+'-'+k)/'words.json'
                require(sha(p)==d['sha256'],'prediction changed')
                h[k]=norm(' '.join(x['text'] for x in read(p)['transcription']))
            d.update(edits(r,h[k]))
            d['adjacent_repeat_pairs']=sum(a==b for a,b in zip(h[k],h[k][1:]))
            d['empty']=not bool(h[k])
        item['agree']=item['W']['ok'] and item['Q']['ok'] and h['W']==h['Q']
        item['reference_wpm']=round(len(r)*60/item['seconds'],2)
    return aggregate(rows)

def describe(summary,rows,joins,status,digest,elapsed):
    pooled=summary['all']; n=len(rows)
    def ids(g):return ', '.join(g) or 'none'
    def table(g):return ' | '.join(str(x) for x in g)
    lines=[
        '# Would another recognizer change which chunks get reviewed?',
        '', 'VS-MULTI-REVIEW-01 · exploratory saved-audio pilot · '+status+' · 28 December 2026',
        '', 'Kaotick Jay, ACAR. Codex assisted with design, literature, implementation, analysis and reporting. The operator develops Voice Studio. No independent listening or product release is claimed.',
        '', '## Decision',
        '', f"Across {pooled['paired']} of {n} chunks with both outputs, the two families returned identical normalized transcripts on {pooled['agreement']}. "
            f"The strict two-family rule nominated {pooled['policy']['dual']['counts']['retry']} for a possible retry, sent {pooled['policy']['dual']['counts']['listen']} straight to listening and left {pooled['policy']['dual']['counts']['clear']} without a flag. "
            'These decisions concern screening alone. No audio was regenerated or replaced.',
        '', 'The two archived conditions use different history. There are **zero matched same-setting retry pairs**. Neither a gain in speech quality nor a reduction in hands-on editing time is identified. Keep original takes and investigate disagreements before automating replacement.',
        '', '## What each recognizer returned',
        '', 'Each rate measures disagreement with the intended script. The same four scripted chunks occur twice. Counts are descriptive. Only one passage family is available, so a population interval would be misleading.',
        '', '| Subset | Family | Returned | Exact | S | D | I | N | WER | 1 − WER | Wall s | RTF | Peak MiB |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in summary.items():
        for f,m in v['scorers'].items():
            lines.append('| '+table([k,f,str(m['coverage'])+'/'+str(v['segments']),m['exact'],m['S'],m['D'],m['I'],m['N'],
                 format(m['WER'],'.2%'),format(m['one_minus_WER'],'.2%'),m['wall_s'],m['RTF'],
                 round(m['peak_worker_rss_KiB']/1024,1) if m['peak_worker_rss_KiB'] else 'NA'])+' |')
    lines += ['', 'U uses no conditioning history. F uses fixed synthetic history. W is faster-whisper small.en. Q is Qwen3-ASR 0.6B. Failures count as empty for scoring and force human review. Time includes cold process startup and decoding, excluding common preparation. Peak is maximum reported RSS per successful worker. No GPU was exposed to either worker.',
              '', '## Review burden on identical audio', '',
              '| Rule | Clear | Listen now | Retry candidates | Flagged audio s | ASR calls planned | ASR wall s |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for p,m in pooled['policy'].items():
        lines.append('| '+table([p,*[m['counts'][k] for k in ['clear','listen','retry']],m['flagged_audio_s'],m['scheduled_ASR_calls'],m['replayed_ASR_wall_s']])+' |')
    missed=[r['id'] for r in rows if r['id'] in pooled['policy']['cascade']['groups']['clear'] and r['id'] not in pooled['policy']['dual']['groups']['clear']]
    lines += ['', 'The all-listen baseline covers the eight dry speech segments, excluding inserted gaps. Flagged audio includes potential retries. Listening in context, adjudication, synthesis, restarts and edits add work outside this proxy. The cascade reuses measured calls. Its totals are a replay, never a second timed run.',
              '', 'The cascade would leave these dual-review flags unseen — '+ids(missed)+'. A disagreement cannot identify which transcript, if either, is right.',
              '', '## Segment audit', '',
              '| Chunk | Seconds | Longest quiet ms | Rail samples | W S/D/I | Q S/D/I | Pair | Dual action |',
              '|---|---:|---:|---:|---|---|---|---|']
    for r in rows:
        scores=['/'.join(str(r[k][x]) for x in 'SDI') if r[k]['ok'] else 'unavailable' for k in ('W','Q')]
        action=next(a for a,g in pooled['policy']['dual']['groups'].items() if r['id'] in g)
        pair=('same' if r['agree'] else 'different') if r['W']['ok'] and r['Q']['ok'] else 'missing'
        lines.append('| '+table([r['id'],round(r['seconds'],3),r['max_quiet_ms'],r['rail_samples'],*scores,pair,action])+' |')
    lines+=['', 'Both takes have three verified 180 ms digital gaps. Including adjacent low-energy blocks, join quiet ranged from '+str(min(x['boundary_quiet_ms'] for x in joins))+' to '+str(max(x['boundary_quiet_ms'] for x in joins))+' ms. This does not measure intended pauses or audible defects.',
            '', 'Direct listening alerts from the physical checks — '+ids(pooled['physical_alerts'])+'. No listener labels were used. False accepts, false rejects, unsupported speech, identity, prosody, preference and newly introduced defects remain unmeasured. Small edit counts cannot certify any of them.',
            '', '## Evidence and next step',
            '', f"Cold ASR calls total {pooled['policy']['dual']['replayed_ASR_wall_s']:.2f} s over {pooled['seconds']:.2f} s of dry audio. Wall time through scoring including integrity checks, slicing and common conversion was {elapsed:.2f} s. Failures and skipped calls are explicit in [the results](results.json).",
            '', 'Prediction manifest SHA-256 `'+digest+'`. See [frozen protocol, research basis and next pilot](protocol.md), [file identities](pins.json), [signal diagnostics](acoustics.json) and [frozen predictions by hash](predictions.json). The next experiment needs matched retakes, separate character and language strata, human adjudication and full-context listening. Preserve whole passages for independent testing.',
            '', 'No application change is needed for this isolated research. Private recordings, references, predictions, runtime locations and logs remain local.']
    Path('report.md').write_text('\n'.join(lines)+'\n')

def main():
    start=time.monotonic()
    where=read('locations.json')
    reg=read(where['registration'])
    require(Path(reg['evidence_root']).resolve()==Path.cwd() and reg['key']==where['key'],'registration')
    for f,h in reg['spec']['public_context']['frozen_files'].items():
        require(sha(f)==h,'preregistration checksum')
    Path('private').mkdir(mode=0o700)
    pin=read('pins.json'); event(step='registered',job=reg['key'])
    rows,joins=prep(where,pin)
    print('Private source identity, frame accounting and pre-ASR diagnostics saved.',flush=True)
    for f,h in pin['files'].items():
        require(sha(where['files'][f])==h,'runtime identity '+f)
    convert(rows,where)
    digest=run_asr(rows,where)
    require(digest==sha('predictions.json'),'prediction freeze')
    rows=read('predictions.json')
    event(step='scoring starts',frozen=digest)
    summary=score(rows,where,pin)
    status='executed' if summary['all']['paired']==len(rows) else 'incomplete'
    elapsed=round(time.monotonic()-start,4)
    save('results.json',dict(scientific_status=status,rows=rows,summary=summary,joins=joins,
         prediction_freeze_sha256=digest,wall_through_scoring_s=elapsed,regenerations=0,
         independent_labels=None,VRAM='GPU devices excluded',protocol_sha256=sha('protocol.md')))
    describe(summary,rows,joins,status,digest,elapsed)
    save('disposition.json',{'scientific_status':status,'paired':summary['all']['paired'],'intended':len(rows)})
    event(step='completed',outcome=status,results_sha256=sha('results.json'))
    print(status,summary['all'],flush=True)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        traceback.print_exc()
        save('disposition.json',{'scientific_status':'failed','error_type':type(exc).__name__,
            'last_outputs':[p for p in ('acoustics.json','predictions.json','results.json') if Path(p).is_file()],
            'details':'Private traceback retained for diagnosis. Do not repeat successful predictions.'})
        raise
