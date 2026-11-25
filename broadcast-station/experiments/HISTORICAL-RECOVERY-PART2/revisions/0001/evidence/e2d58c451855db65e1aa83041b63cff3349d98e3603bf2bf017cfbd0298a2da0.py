"""Authorized matched minute: audio-only ASR first, then two supplied-text alignments."""
from pathlib import Path
import os, sys, json, hashlib, subprocess, signal, time, fcntl, datetime, wave

ROOT=Path(__file__).resolve().parent
CPU='/home/kaotickj/Recovery-Batch-3/opt/gnb-lyrics-quality/bin/python'
env={**os.environ,'OMP_NUM_THREADS':'6','MKL_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6',
     'NUMEXPR_NUM_THREADS':'6','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
     'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'','HIP_VISIBLE_DEVICES':''}
receipt={'stage':'D vocabulary paired screen','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'maximum_model_calls':6,'planned_model_calls':6,'maximum_model_seconds':480,'maximum_overall_seconds':480,
         'threads':6,'backend':'CPU FP32','calls':[],'model_seconds':0,'publication':False,
         'chunking':'None:21/30/30second clips; exact source offsets recorded; no overlap/dedup',
         'order':'Each fixture baseline first, then hinted; no alignment calls',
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
            if any(n in names for n in ['review_worker.py','review_backend.py','whisper-cli','llama-server','heart-once.py','qwen_once.py','qwen_once_minute.py','qwen_context_once.py','resume_alignment.py']):conflicts.append(int(p.name))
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
    limit=min(120,480-receipt['model_seconds'],deadline-time.monotonic())
    if limit<1:raise RuntimeError('Stage time budget exhausted')
    row={'name':name,'limit_seconds':limit,'status':'running','request_sha256':digest(work/'request.json')};receipt['calls'].append(row);receipt['workers_stopped']=False;store()
    print(json.dumps({'event':'start','call':len(receipt['calls']),'name':name,'limit_seconds':limit}),flush=True)
    start=time.monotonic();peak=0;reason=None
    with (work/'run.log').open('x') as log:
        proc=subprocess.Popen([CPU,str(ROOT/'qwen_context_once.py'),str(work/'request.json')],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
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


if (ROOT/'receipt.json').exists():raise SystemExit('Receipt exists; inspect before any retry')
if os.geteuid()!=1000:raise SystemExit('Ordinary kaotickj execution required')
def cancel(sig,frame):raise InterruptedError('Cancelled; no automatic retry')
signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)
begin=time.monotonic();deadline=begin+480;lock=None
try:
    lock=os.open('/run/lock/gnb-ai-gpu.lock',os.O_RDONLY|os.O_NOFOLLOW)
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);receipt['shared_lock']='acquired';store();precheck('decode and identity')
    fixtures=json.loads((ROOT/'fixtures.json').read_text())
    receipt['fixture_manifest_sha256']=digest(ROOT/'fixtures.json')
    receipt['plan_sha256']=digest(ROOT.parent/'fallout-vocabulary-profile-20261102/PAIRED-TEST-PLAN.json')
    receipt['profile_sha256']=digest(ROOT.parent/'fallout-vocabulary-profile-20261102/draft-lexicon.json')
    model=Path('/srv/ai/models/transcription/qwen3-asr-0.6b/model.safetensors');assert digest(model)=='79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea'
    receipt['model_weights_sha256']=digest(model);store()
    for f in fixtures:
        assert digest(f['source'])==f['source_sha256']
        assert digest(f['reference']['path'])==f['reference']['sha256']
    for f in fixtures:
        start,end=f['range_seconds'];duration=end-start;wav=ROOT/('case'+str(f['case_index'])+'.wav')
        subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','6','-protocol_whitelist','file,pipe','-i',f['source'],'-ss',str(start),'-t',str(duration),'-vn','-sn','-ar','16000','-ac','1','-c:a','pcm_s16le','-n',str(wav)],check=True,timeout=30,env=env)
        with wave.open(str(wav)) as w:assert w.getnframes()==round(duration*16000) and w.getframerate()==16000 and w.getnchannels()==1
        for condition,context in [('baseline',''),('hinted',f['context'])]:
            request={'mode':'asr','wav':str(wav),'source_sha256':f['source_sha256'],'audio_sha256':digest(wav),'original_offset_seconds':start,'duration_seconds':duration,'context':context}
            run('case'+str(f['case_index'])+'-'+condition,request)
    receipt['status']='complete'
except BaseException as e:
    receipt.update(status='stopped',error=type(e).__name__+': '+str(e));raise
finally:
    if lock is not None:os.close(lock)
    receipt.update(shared_lock='released' if receipt['shared_lock']=='acquired' else 'not acquired',overall_seconds=time.monotonic()-begin)
    store()
