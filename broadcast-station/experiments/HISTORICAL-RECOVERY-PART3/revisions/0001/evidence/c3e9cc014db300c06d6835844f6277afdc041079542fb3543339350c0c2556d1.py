"""Six serial CPU model calls, offline, under the shared coordination lock."""
from pathlib import Path
import os, sys, json, hashlib, subprocess, signal, time, fcntl, datetime

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[1]
SRC=Path('/home/kaotickj/Recovered-Projects-20261027/broadcast/src/gnb_player')
HEART='/opt/gnb-reading-voice/bin/python'
CPU='/home/kaotickj/Recovery-Batch-3/opt/gnb-lyrics-quality/bin/python'
MODEL=BASE/'models/HeartTranscriptor-oss/918f88917c17489c1f8dbae0165cd1019c4d5cd3'
assert MODEL.is_dir(), MODEL
env=os.environ.copy()
env.update(OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',OPENBLAS_NUM_THREADS='6',
 NUMEXPR_NUM_THREADS='6',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
 PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',
 GNB_LYRICS_CPU_THREADS='6',GNB_LYRICS_GPU='0',GNB_LYRICS_ROCM_SEPARATION='0',
 GNB_LYRICS_SEPARATOR_MODEL='/srv/ai/models/transcription/htdemucs',
 GNB_LYRICS_MODEL_ROOT='/srv/ai/models/transcription')
env.pop('GNB_GPU_HELPER_ACTIVE',None)
receipt={'stage':'Qwen0.6B recognition/context and independent fixed-text alignment','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'maximum_model_calls':6,'maximum_model_seconds':480,'threads':6,'backend':'CPU FP32','calls':[],
 'preserve_originals':True,'publication':False,'model_revision':'918f88917c17489c1f8dbae0165cd1019c4d5cd3'}
def atomic(p,d):
 t=p.with_suffix('.partial');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');os.replace(t,p)
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def store():atomic(ROOT/'resume-receipt.json',receipt)
def memory():
 return {line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
def precheck():
 assert memory()['MemAvailable']>=12*1024**2,'Less than 12GiB available'
 conflicts=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit() or int(p.name)==os.getpid():continue
  try:
   cmd=(p/'cmdline').read_bytes().split(b'\0');names=[Path(x.decode(errors='replace')).name for x in cmd if x]
   if any(x in names for x in ['review_worker.py','review_backend.py','whisper-cli','llama-server','heart-once.py']):conflicts.append(int(p.name))
   if names and names[0]=='ollama' and b'runner' in cmd:conflicts.append(int(p.name))
  except (OSError,ValueError):pass
 assert not conflicts, f'Competing named inference jobs {conflicts}; not stopped'
 receipt['precheck']={'memory_kib':memory(),'load':os.getloadavg(),'conflicts':conflicts}
elapsed=0.0
def run_call(name,args,work,timeout):
 global elapsed
 assert len(receipt['calls'])<6
 remaining=480-elapsed
 assert remaining>1,'Stage model-time budget exhausted'
 lim=min(timeout,remaining)
 row={'name':name,'limit_seconds':lim,'argv':args,'status':'running'}
 receipt['calls'].append(row);store(); print(json.dumps({'event':'start','name':name,'call':len(receipt['calls']),'remaining_seconds':remaining}),flush=True)
 start=time.monotonic();peak=0;why=None
 with (work/'run.log').open('x') as log:
  p=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  row['pid']=p.pid;store()
  try:
   while p.poll() is None:
    try:
     rss=next(int(l.split()[1]) for l in Path(f'/proc/{p.pid}/status').read_text().splitlines() if l.startswith('VmRSS:'));peak=max(peak,rss)
    except (OSError,StopIteration):pass
    if time.monotonic()-start>lim:why='timeout'
    if peak>10*1024**2:why='memory_cap'
    if why:
     os.killpg(p.pid,signal.SIGTERM)
     try:p.wait(timeout=3)
     except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
     break
    time.sleep(.2)
  finally:
   if p.poll() is None:os.killpg(p.pid,signal.SIGKILL);p.wait()
  duration=time.monotonic()-start;elapsed+=duration
  row.update(elapsed_seconds=duration,peak_rss_kib=peak,exit_code=p.returncode,status=why or ('completed' if p.returncode==0 else 'failed'),worker_stopped=p.poll() is not None)
  receipt['model_seconds']=elapsed;store();print(json.dumps({'event':'complete',**row}),flush=True)
  if p.returncode or why:raise RuntimeError(name+' '+row['status'])

def decode(src,dst,rate,channels,start=None,duration=None):
 args=['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(src)]
 if start is not None:args+=['-ss',str(start),'-t',str(duration)]
 args+=['-ar',str(rate),'-ac',str(channels),'-c:a','pcm_s16le','-n',str(dst)]
 subprocess.run(args,check=True,timeout=30,env=env)

if (ROOT/'resume-receipt.json').exists():raise SystemExit('Resume receipt exists; inspect outcome, do not duplicate')
prior=ROOT/'coordination-checkpoint.json'
receipt=json.loads(prior.read_text());assert len(receipt['calls'])==3 and all(c['status']=='completed' for c in receipt['calls'])
receipt['prior_checkpoint_sha256']=digest(prior);receipt['resumed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
receipt.pop('error',None);receipt['status']='resuming_remaining_alignment';receipt['stop_classification']='deployment_hold_cleared'
receipt['baseline_heart_revision']=receipt.pop('model_revision');receipt['model_identity_manifest']=str(ROOT.parent/'qwen-local-identity.json')
receipt['note']='Prior3 ASR calls retained; only remaining3 alignment calls executed. GPU devices intentionally unused.'
elapsed=float(receipt['model_seconds']);receipt['before_alignment_calls']=[]
assert 0<elapsed<480
lock=open('/run/lock/gnb-ai-gpu.lock','r')
try:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);precheck();receipt['shared_lock']='acquired';store()
 source=Path('/srv/gnbmedia/murkwater_blues.mp3');source_sha=digest(source)
 assert source_sha=='35a15d4d1dcf4f052d7cb45243bb4adaaae99eca3c2af2b17b7665bdef738236'
 reference=receipt['alignment_reference']['text']
 candidate=ROOT.parent/'development-candidate/src/gnb_player/review_backend.py'
 for name,wav,offset in [('opening-qwen',ROOT/'opening-0-30.wav',0),('opening-ctc',ROOT/'opening-0-30.wav',0),('opening-cropped-ctc',ROOT/'opening-12.5-30.wav',12.5)]:
  precheck();gpu={}
  for field in ['mem_info_vram_used','mem_info_vram_total','gpu_busy_percent']:
   p=Path('/sys/class/drm/card0/device')/field
   if p.exists():gpu[field]=p.read_text().strip()
  receipt['before_alignment_calls'].append({'call':name,'host':receipt['precheck'],'gpu_observed_not_used':gpu});store()
  work=ROOT/name;work.mkdir(exist_ok=True)
  assert not any((work/f).exists() for f in ['request.json','run.log','qwen.json','align.json']), 'Possible previous attempt; inspect before running'
  request={'mode':'align','wav':str(wav),'reference_text':reference,'source_sha256':source_sha,'audio_sha256':digest(wav),'original_offset_seconds':offset,'config':{'heart_model':str(MODEL)}}
  atomic(work/'request.json',request)
  if name=='opening-qwen':args=[CPU,str(ROOT/'qwen_once.py'),str(work/'request.json')]
  else:
   cache=work/'torch-cache/hub/checkpoints';cache.mkdir(parents=True)
   (cache/'wav2vec2_fairseq_base_ls960_asr_ls960.pth').symlink_to('/srv/ai/models/alignment/wav2vec2_fairseq_base_ls960_asr_ls960.pth')
   args=[CPU,str(candidate),'--stage','align','--request',str(work/'request.json')]
  run_call(name,args,work,120)
 receipt['status']='complete';receipt['unrun']=[]
except BaseException as e:
 receipt['status']='stopped';receipt['error']=type(e).__name__+': '+str(e);raise
finally:
 fcntl.flock(lock,fcntl.LOCK_UN);lock.close();receipt['shared_lock']='released';receipt['workers_stopped']=all(x.get('worker_stopped',False) for x in receipt['calls']);store()
