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
receipt={'stage':'original versus separated Heart, two fixed clips','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'maximum_model_calls':6,'maximum_model_seconds':480,'threads':6,'backend':'CPU FP32','calls':[],
 'preserve_originals':True,'publication':False,'model_revision':'918f88917c17489c1f8dbae0165cd1019c4d5cd3'}
def atomic(p,d):
 t=p.with_suffix('.partial');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');os.replace(t,p)
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def store():atomic(ROOT/'receipt.json',receipt)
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

if (ROOT/'receipt.json').exists():raise SystemExit('Receipt exists: do not duplicate this stage')
lock=open('/run/lock/gnb-ai-gpu.lock','r+')
try:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 precheck();receipt['shared_lock']='acquired';store()
 refpath=BASE.parent/'live-radio-diagnostic-20261029/next-quality-pilot/alignment-only/full-song-20261029T221804Z/owner-corrections-v2-20261029T225555Z/corrected-accepted-timing-data.json'
 ref=json.loads(refpath.read_text())
 fixtures=[('murkwater',Path('/srv/gnbmedia/murkwater_blues.mp3'),83.5,17,'35a15d4d1dcf4f052d7cb45243bb4adaaae99eca3c2af2b17b7665bdef738236'),
           ('instrumental',Path('/srv/gnbmedia/when_the_saxophone_cries.mp3'),30,30,'4dac67cdb0bd4e4ebb2f748a61ed0fa9d95694e9d548da9bb0892071cc7345c7')]
 receipt['fixtures']=[]
 for name,source,offset,duration,expected in fixtures:
  assert digest(source)==expected,'Source changed'
  folder=ROOT/name;folder.mkdir()
  original=folder/'original-16k.wav';stereo=folder/'original-44k.wav'
  decode(source,original,16000,1,offset,duration);decode(source,stereo,44100,2,offset,duration)
  words=[w for w in ref['words'] if w['start']>=offset and w['end']<=offset+duration] if name=='murkwater' else []
  fixture={'id':name,'source':str(source),'source_sha256':expected,'original_offset_seconds':offset,'duration_seconds':duration,'original_wav_sha256':digest(original),
   'reference_text':' '.join(w['text'] for w in words),'reference_kind':'owner-accepted final full-song text' if name=='murkwater' else 'owner-confirmed instrumental; no lexical words',
   'reference_source':str(refpath) if name=='murkwater' else 'owner instrumentality designation','reference_words':words,'crop_boundaries_intersect_reference_words':any(w['start']<offset<w['end'] or w['start']<offset+duration<w['end'] for w in ref['words']) if name=='murkwater' else False}
  atomic(folder/'fixture.json',fixture);receipt['fixtures'].append(fixture);store()
  a=folder/'original-heart';a.mkdir();request={'wav':str(original),'source_sha256':expected,'config':{'heart_model':str(MODEL)},'mode':'extract'}
  atomic(a/'request.json',request)
  run_call(name+' original Heart',[HEART,str(SRC/'review_backend.py'),'--stage','heart','--request',str(a/'request.json')],a,120)
  s=folder/'separation';s.mkdir();stem=s/'vocals-44k.wav'
  run_call(name+' HTDemucs',[CPU,str(ROOT/'separate.py'),str(stereo),str(stem),str(s)],s,120)
  separated=folder/'vocals-16k.wav';decode(stem,separated,16000,1)
  b=folder/'separated-heart';b.mkdir();request={**request,'wav':str(separated)};atomic(b/'request.json',request)
  run_call(name+' separated Heart',[HEART,str(SRC/'review_backend.py'),'--stage','heart','--request',str(b/'request.json')],b,120)
  fixture['separated_wav_sha256']=digest(separated);atomic(folder/'fixture.json',fixture);store()
 receipt['status']='complete'
except BaseException as e:
 receipt['status']='stopped';receipt['error']=type(e).__name__+': '+str(e)
 raise
finally:
 fcntl.flock(lock,fcntl.LOCK_UN);lock.close();receipt['shared_lock']='released';receipt['workers_stopped']=all(x.get('worker_stopped',False) for x in receipt['calls']);store()
