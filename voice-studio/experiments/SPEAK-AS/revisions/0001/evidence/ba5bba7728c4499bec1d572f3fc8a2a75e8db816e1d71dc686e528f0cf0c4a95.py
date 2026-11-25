import os,sys,json,time,subprocess,signal,fcntl,shutil,datetime,wave
from pathlib import Path
from PyQt6.QtCore import QCoreApplication,QProcessEnvironment,QProcess
B=Path(__file__).resolve().parent;ROOT=B.parents[2]
sys.path.insert(0,str(ROOT/'voice-studio/src'))
from chatterbox_studio.warm_client import WarmClient
app=QCoreApplication([]);client=WarmClient(idle_ms=60000);cfg=json.loads((ROOT/'staged-launchers-v2/speak-as.json').read_text())
start=time.monotonic();events=[];results=[];errors=[];samples=[];asr=None
report={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'no_microphone':True,'candidate_mitigation':'PVS_INDEX_EAGER_SEMANTIC=1','events':events,'samples':samples}
D=Path('/sys/class/drm/card0/device')
def event(name,**kw):
 e=dict(name=name,seconds=round(time.monotonic()-start,3),**kw);events.append(e);print(json.dumps(e),flush=True)
def observe():
 mem=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())
 s={'elapsed':time.monotonic()-start,'busy':int((D/'gpu_busy_percent').read_text()),'vram':int((D/'mem_info_vram_used').read_text()),'vram_total':int((D/'mem_info_vram_total').read_text()),'ram_available':int(mem['MemAvailable'].split()[0])*1024,'temperatures':{f.with_name(f.name.replace('_input','_label')).read_text().strip():int(f.read_text())/1000 for f in (D/'hwmon').glob('hwmon*/temp*_input')}};samples.append(s);return s
def check(s,initial=False):
 for k,maximum in {'edge':80,'junction':95,'mem':90}.items():
  if k not in s['temperatures'] or s['temperatures'][k]>=maximum:raise RuntimeError('Thermal guard: '+k)
 if s['ram_available']<(16 if initial else 4)*1024**3:raise RuntimeError('Insufficient available system RAM')
 if s['vram_total']-s['vram']<(8 if initial else .5)*1024**3:raise RuntimeError('Insufficient GPU memory')
 if initial and s['busy']>=15:raise RuntimeError('GPU busy at preflight')
def check_no_compute():
 r=subprocess.run(['fuser','/dev/kfd'],capture_output=True,text=True)
 if r.stdout.strip():raise RuntimeError('Existing compute holder: '+r.stdout.strip())
def lock_free():
 try:
  with open(cfg['gpu_lock'],'r+') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  return True
 except BlockingIOError:return False
def wait_for(predicate,limit):
 end=min(start+300,time.monotonic()+limit);last=0
 while time.monotonic()<end:
  app.processEvents()
  if errors:raise RuntimeError(errors[-1])
  if predicate():return
  if time.monotonic()-last>=1:
   check(observe())
   holders=subprocess.run(['fuser','/dev/kfd'],capture_output=True,text=True).stdout.split()
   own=str(int(client.process.processId()))
   others=[pid for pid in holders if pid!=own]
   if others:raise RuntimeError('New competing compute holder; aborting: '+','.join(others))
   last=time.monotonic()
  time.sleep(.02)
 raise TimeoutError('Bounded test deadline reached')
client.progress.connect(lambda msg:event('stage',message=msg));client.completed.connect(results.append);client.failed.connect(errors.append)
try:
 check_no_compute();check(observe(),True)
 if not lock_free():raise RuntimeError('Shared GPU guard held; not starting')
 shutil.copy2(ROOT/'evidence/warm-benchmark/asr-input.wav',B/'input.wav')
 asr_env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',GGML_VK_VISIBLE_DEVICES='',VK_ICD_FILENAMES='/nonexistent/cpu-only.json')
 event('asr-start')
 with (B/'asr.log').open('w') as log:
  asr=subprocess.Popen([cfg['whisper_executable'],'-ng','-t','2','-m',cfg['whisper_model'],'-f',str(B/'input.wav'),'-otxt','-of',str(B/'transcript'),'-l','en'],stdout=log,stderr=subprocess.STDOUT,env=asr_env,start_new_session=True)
  wait_for(lambda:asr.poll() is not None,90)
 if asr.returncode:raise RuntimeError('ASR failed')
 text=(B/'transcript.txt').read_text().strip();report['transcript']=text
 if text!='This is a short local test.':raise RuntimeError('Unexpected transcript: '+text)
 event('asr-complete',transcript=text)
 check_no_compute();check(observe(),True)
 env=QProcessEnvironment.systemEnvironment()
 for k in ('CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','GGML_VK_VISIBLE_DEVICES','VK_ICD_FILENAMES','HSA_OVERRIDE_GFX_VERSION'):env.remove(k)
 env.insert('PVS_GPU_LOCK',cfg['gpu_lock'])
 env.insert('PVS_INDEX_EAGER_SEMANTIC','1')
 req=dict(engine='index25',device='cuda',repo=cfg['index_repo'],text=text,voice_path='/home/kaotickj/.local/share/PlaguedAI/voices/Mama_Mire_DJ_Approved.wav',emotion_audio_path=str(B/'input.wav'),output_path=str(B/'output.wav'),language='en',speed=1.0)
 event('index-start');began=time.monotonic()
 client.submit(cfg['index_python'],req,env,script=B/'worker_diagnostic.py')
 wait_for(lambda:bool(results),240)
 report['index_seconds']=time.monotonic()-began;report['result']=results[0]
 if lock_free():raise RuntimeError('Worker did not retain GPU guard')
 with wave.open(str(B/'output.wav'),'rb') as w:report['output_seconds']=w.getnframes()/w.getframerate()
 event('index-complete',result=results[0]);report['status']='passed'
except Exception as exc:
 report.update(status='blocked-or-failed',error=str(exc));event('stopped',error=str(exc))
finally:
 if asr and asr.poll() is None:
  os.killpg(asr.pid,signal.SIGTERM)
  try:asr.wait(timeout=3)
  except subprocess.TimeoutExpired:os.killpg(asr.pid,signal.SIGKILL);asr.wait()
 report['worker_stopped']=client.stop(wait=True);app.processEvents()
 report.update(final=observe(),lock_free=lock_free(),total_seconds=time.monotonic()-start)
 (B/'result.json').write_text(json.dumps(report,indent=2)+'\n')
 event('cleanup',worker_stopped=report['worker_stopped'],lock_free=report['lock_free'])
raise SystemExit(0 if report['status']=='passed' and report['worker_stopped'] else 1)
