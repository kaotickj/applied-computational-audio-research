"""Authorized matched minute: audio-only ASR first, then two supplied-text alignments."""
from pathlib import Path
import os, sys, json, hashlib, subprocess, signal, time, fcntl, datetime, wave

ROOT=Path(__file__).resolve().parent
CPU='/home/kaotickj/Recovery-Batch-3/opt/gnb-lyrics-quality/bin/python'
SOURCE=ROOT/'input/Seven Hours Short.mp3'
SOURCE_SHA='2029cf0ffa730acdad1d2f006de28f4721d843a5d7c26a009c9ff008f4772432'
env={**os.environ,'OMP_NUM_THREADS':'6','MKL_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6',
     'NUMEXPR_NUM_THREADS':'6','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
     'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'','HIP_VISIBLE_DEVICES':''}
receipt={'stage':'E Seven Hours Short matched original0–60 seconds','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'maximum_model_calls':6,'planned_model_calls':3,'maximum_model_seconds':480,'maximum_overall_seconds':480,
         'threads':6,'backend':'CPU FP32','calls':[],'model_seconds':0,'publication':False,
         'chunking':'None:60s below installed ASR1200s and forced-aligner180s limits; offsets0, no overlap/dedup',
         'order':'B audio-only ASR first, A known text alignment second, B self-transcript alignment third',
         'shared_lock':'not acquired','workers_stopped':True}
def atomic(path,obj):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def store():atomic(ROOT/'receipt.json',receipt)
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def precheck(name):
    memory={s.split(':')[0]:int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemTotal:','MemAvailable:'))}
    if memory['MemAvailable']<12*1024**2:raise RuntimeError('Less than12GiB available; no process stopped')
    conflicts=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:
            args=(p/'cmdline').read_bytes().split(b'\0');names=[Path(x.decode(errors='replace')).name for x in args if x]
            if any(n in names for n in ['review_worker.py','review_backend.py','whisper-cli','llama-server','heart-once.py','qwen_once.py','qwen_once_minute.py','resume_alignment.py','qwen_context_once.py','run_seven_hours.py','run_vocabulary.py','run_minute.py']):conflicts.append(int(p.name))
            if names and names[0]=='ollama' and b'runner' in args:conflicts.append(int(p.name))
        except (OSError,ValueError):continue
    gpu={}
    for f in ['mem_info_vram_used','mem_info_vram_total','gpu_busy_percent']:
        q=Path('/sys/class/drm/card0/device')/f
        if q.exists():gpu[f]=q.read_text().strip()
    receipt.setdefault('prechecks',[]).append({'before':name,'memory_kib':memory,'load':os.getloadavg(),'conflicting_model_pids':conflicts,'gpu_observed_not_used':gpu});store()
    if conflicts:raise RuntimeError('Other model processes present; not stopped: '+str(conflicts))
def run(name,request):
    if len(receipt['calls'])>=6:raise RuntimeError('Call budget exhausted')
    precheck(name)
    work=ROOT/name;work.mkdir(exist_ok=False);atomic(work/'request.json',request)
    limit=min(150,480-receipt['model_seconds'],deadline-time.monotonic())
    if limit<1:raise RuntimeError('Stage time budget exhausted')
    row={'name':name,'limit_seconds':limit,'status':'running','request_sha256':digest(work/'request.json')};receipt['calls'].append(row);receipt['workers_stopped']=False;store()
    print(json.dumps({'event':'start','call':len(receipt['calls']),'name':name,'limit_seconds':limit}),flush=True)
    start=time.monotonic();peak=0;reason=None
    with (work/'run.log').open('x') as log:
        proc=subprocess.Popen([CPU,str(ROOT/'qwen_once_minute.py'),str(work/'request.json')],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        row['pid']=proc.pid;store()
        try:
            while proc.poll() is None:
                try:
                    vals=[int(l.split()[1]) for l in Path(f'/proc/{proc.pid}/status').read_text().splitlines() if l.startswith(('VmRSS:','VmHWM:'))];peak=max([peak]+vals)
                except OSError:pass
                if time.monotonic()-start>limit:reason='timeout'
                if peak>10*1024**2:reason='10GiB memory cap'
                if reason:break
                time.sleep(.2)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=3)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=3)
            used=time.monotonic()-start;receipt['model_seconds']+=used
            row.update(elapsed_seconds=used,peak_rss_kib=peak,exit_code=proc.returncode,status=reason or ('completed' if proc.returncode==0 else 'failed'),worker_stopped=True)
            receipt['workers_stopped']=True;store()
    print(json.dumps({'event':'completed',**row}),flush=True)
    if row['status']!='completed':raise RuntimeError(name+': '+row['status'])
    return json.loads((work/'qwen.json').read_text())


phase=sys.argv[1]
if phase not in ('asr','align'):raise SystemExit('Choose asr or align')
if os.geteuid()!=1000:raise SystemExit('Unprivileged kaotickj execution required')
if phase=='asr':
    if (ROOT/'receipt.json').exists():raise SystemExit('Receipt exists; never repeat a completed call')
    receipt['stage_started_epoch']=time.time();receipt['deadline_epoch']=time.time()+480
else:
    receipt=json.loads((ROOT/'receipt.json').read_text())
    if receipt.get('status')!='awaiting_reference_selection':raise SystemExit('Not awaiting alignment; inspect before retry')
    if len(receipt['calls'])!=1 or receipt['calls'][0]['status']!='completed':raise SystemExit('ASR not complete')
    receipt['shared_lock']='not acquired'
def cancel(sig,frame):raise InterruptedError('Cancelled; no automatic retry')
signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)
begin=time.monotonic();deadline=begin+max(0,receipt['deadline_epoch']-time.time());lock=None
try:
    if deadline-begin<1:raise RuntimeError('Original eight-minute stage deadline exhausted; no new model call')
    lock=os.open('/run/lock/gnb-ai-gpu.lock',os.O_RDONLY|os.O_NOFOLLOW)
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);receipt['shared_lock']='acquired';store();precheck(phase+' preflight')
    assert digest(SOURCE)==SOURCE_SHA
    identities={}
    for name,expected in [('qwen3-asr-0.6b','79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea'),('qwen3-forced-aligner-0.6b','47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7')]:
        model=Path('/srv/ai/models/transcription')/name/'model.safetensors';actual=digest(model);assert actual==expected;identities[name]={'path':str(model),'sha256':actual}
    receipt['model_identities']=identities;store()
    wav=ROOT/'audio-000000-000060.wav'
    if phase=='asr':
        subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','6','-protocol_whitelist','file,pipe','-i',str(SOURCE),'-t','60','-vn','-sn','-ar','16000','-ac','1','-c:a','pcm_s16le','-n',str(wav)],check=True,timeout=30,env=env)
    with wave.open(str(wav)) as f:assert f.getnframes()==960000 and f.getframerate()==16000 and f.getnchannels()==1
    common={'wav':str(wav),'source_sha256':SOURCE_SHA,'audio_sha256':digest(wav),'original_offset_seconds':0,'duration_seconds':60}
    if phase=='asr':
        run('B-audio-only-asr',dict(common,mode='asr'))
        receipt['status']='awaiting_reference_selection'
    else:
        pure=json.loads((ROOT/'B-audio-only-asr/qwen.json').read_text())
        frozen=json.loads((ROOT/'known-reference-frozen.json').read_text());assert frozen['source_sha256']==SOURCE_SHA
        receipt['known_reference_sha256']=digest(ROOT/'known-reference-frozen.json')
        run('A-known-lyrics-alignment',dict(common,mode='align',reference_text=frozen['text'],text_provenance='user supplied lyrics; selected minute prefix unreviewed against audio'))
        from importlib.util import spec_from_file_location,module_from_spec
        guard_path=ROOT.parent/'development-candidate/src/gnb_player/review_repetition.py';spec=spec_from_file_location('guard',guard_path);guard=module_from_spec(spec);spec.loader.exec_module(guard)
        held=guard.inspect_regions([{'start':0,'end':60,'text':pure['text']}]);atomic(ROOT/'B-repetition-review.json',{'held_passages':held,'note':'Text-only guard; absence is not accuracy or instrumental detection'})
        if pure['text'].strip() and not guard.held_indices(held):
            run('B-self-transcript-alignment',dict(common,mode='align',reference_text=pure['text'],text_provenance='exact newly generated B transcript; no reference correction',asr_result_sha256=digest(ROOT/'B-audio-only-asr/qwen.json')))
        else:receipt['unrun_reason']='B alignment withheld: empty/repetition-held output'
        receipt['status']='complete'
except BaseException as e:
    receipt.update(status='stopped',error=type(e).__name__+': '+str(e));raise
finally:
    if lock is not None:os.close(lock)
    receipt.update(shared_lock='released' if receipt['shared_lock']=='acquired' else 'not acquired',overall_seconds=time.time()-receipt['stage_started_epoch'])
    store()
