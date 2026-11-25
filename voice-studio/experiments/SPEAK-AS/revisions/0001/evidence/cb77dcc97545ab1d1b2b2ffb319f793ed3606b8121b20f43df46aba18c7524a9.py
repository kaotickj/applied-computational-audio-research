"""Single bounded synthetic-audio test. Never capture microphone or kill others."""
import datetime,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
from PyQt6.QtCore import QCoreApplication,QProcessEnvironment

B=Path(__file__).resolve().parent;ROOT=B.parents[2]
sys.path.insert(0,str(ROOT/'voice-studio/src'))
from chatterbox_studio.warm_client import WarmClient
from chatterbox_studio.gpu_safety import check_temperatures
app=QCoreApplication([]);client=WarmClient(idle_ms=60000)
cfg=json.loads((ROOT/'staged-launchers-v2/speak-as.json').read_text())
D=Path('/sys/class/drm/card0/device')
start=time.monotonic();events=[];samples=[];errors=[];results=[]
asr=None;holder_query=None;last_temp=0;last_holders=0;gpu_started=None
report={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'no_microphone':True,'masks':{'HSA_CU_MASK':'0:0-3','ROC_GLOBAL_CU_MASK':'0:0-3'},
        'events':events,'samples':samples,'gpu_deadline_seconds':120}

def event(name,**values):
    item=dict(name=name,seconds=round(time.monotonic()-start,3),**values)
    events.append(item);print(json.dumps(item),flush=True)

def observe():
    mem=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())
    hw=next((D/'hwmon').glob('hwmon*'))
    s={'elapsed':time.monotonic()-start,'busy':int((D/'gpu_busy_percent').read_text()),
       'vram':int((D/'mem_info_vram_used').read_text()),'vram_total':int((D/'mem_info_vram_total').read_text()),
       'ram_available':int(mem['MemAvailable'].split()[0])*1024,
       'temperatures':{p.with_name(p.name.replace('_input','_label')).read_text().strip():int(p.read_text())/1000 for p in hw.glob('temp*_input')},
       'fan_rpm':int((hw/'fan1_input').read_text()),'power_watts':int((hw/'power1_average').read_text())/1e6}
    samples.append(s);return s

def resource_check(s,initial=False):
    check_temperatures(D,starting=initial)
    if s['ram_available']<(16 if initial else 4)*1024**3:raise RuntimeError('Insufficient available system RAM')
    if s['vram_total']-s['vram']<(8 if initial else .5)*1024**3:raise RuntimeError('Insufficient GPU memory')
    if initial and s['busy']>=15:raise RuntimeError('GPU busy at preflight')

def lock_free():
    try:
        with open(cfg['gpu_lock'],'r+') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return True
    except BlockingIOError:return False

def holders_now():
    r=subprocess.run(['fuser','/dev/kfd'],capture_output=True,text=True,timeout=3)
    if r.returncode not in (0,1):raise RuntimeError('Cannot inspect compute holders: '+r.stderr)
    return r.stdout.split()

def preflight():
    holders=holders_now()
    if holders:raise RuntimeError('Existing compute holder; not starting: '+','.join(holders))
    resource_check(observe(),True)
    if not lock_free():raise RuntimeError('Shared GPU lock held; not starting')

def watch():
    global last_temp,last_holders,holder_query
    app.processEvents()
    now=time.monotonic()
    if now-last_temp>=.25:
        resource_check(observe());last_temp=now
    if holder_query is not None and holder_query.poll() is not None:
        out,err=holder_query.communicate()
        if holder_query.returncode not in (0,1):raise RuntimeError('Compute holder check failed: '+err)
        other=[pid for pid in out.split() if pid!=str(int(client.process.processId()))]
        holder_query=None
        if other:raise RuntimeError('Competing compute appeared; aborting own worker: '+','.join(other))
    if holder_query is None and now-last_holders>=.5:
        holder_query=subprocess.Popen(['fuser','/dev/kfd'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        last_holders=now
    if holder_query is not None and now-last_holders>3:raise RuntimeError('Compute holder check stalled')
    if errors:raise RuntimeError(errors[-1])

def wait_for(predicate,seconds):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        watch()
        if predicate():return
        time.sleep(.01)
    raise TimeoutError('Bounded stage deadline reached')

client.progress.connect(lambda message:event('stage',message=message))
client.completed.connect(results.append);client.failed.connect(errors.append)
try:
    if (B/'result.json').exists():raise RuntimeError('Refusing to replace a previous result')
    topology=[]
    for p in Path('/sys/class/kfd/kfd/topology/nodes').glob('*/properties'):
        values=dict(line.split(' ',1) for line in p.read_text().splitlines())
        if int(values.get('simd_count',0)):topology.append(values)
    report['topology']=topology
    if len(topology)!=1 or topology[0]['drm_render_minor']!='128' or topology[0]['gfx_target_version']!='110002':
        raise RuntimeError('Target GPU mapping changed; review required')
    preflight();event('preflight-passed')
    shutil.copy2(ROOT/'evidence/warm-benchmark/asr-input.wav',B/'input.wav')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',GGML_VK_VISIBLE_DEVICES='',VK_ICD_FILENAMES='/nonexistent/cpu-only.json')
    event('asr-start');asr_start=time.monotonic()
    with (B/'asr.log').open('x') as log:
        asr=subprocess.Popen([cfg['fast_asr_executable'],'-m',cfg['fast_asr_model'],'-f',str(B/'input.wav'),'-otxt','-of',str(B/'transcript'),'-ng','-l','en','-t','4'],env=env,stdout=log,stderr=subprocess.STDOUT)
        wait_for(lambda:asr.poll() is not None,30)
    if asr.returncode:raise RuntimeError('CPU transcription failed')
    text=(B/'transcript.txt').read_text().strip();report['asr_seconds']=time.monotonic()-asr_start
    if text!='This is a short local test.':raise RuntimeError('Unexpected synthetic transcript')
    event('asr-complete',seconds_in_stage=report['asr_seconds'])
    preflight()
    gpu_env=QProcessEnvironment.systemEnvironment()
    for key in ('CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','GGML_VK_VISIBLE_DEVICES','VK_ICD_FILENAMES','HSA_OVERRIDE_GFX_VERSION','HSA_CU_MASK','ROC_GLOBAL_CU_MASK'):
        gpu_env.remove(key)
    for key,value in {'PVS_GPU_LOCK':cfg['gpu_lock'],'PVS_GPU_SYSFS':str(D),'PVS_INDEX_EAGER_SEMANTIC':'1','ROCR_VISIBLE_DEVICES':'0','HSA_CU_MASK':'0:0-3','ROC_GLOBAL_CU_MASK':'0:0-3'}.items():gpu_env.insert(key,value)
    req=dict(engine='index25',device='cuda',repo=cfg['index_repo'],text=text,
             voice_path='/home/kaotickj/.local/share/PlaguedAI/voices/Mama_Mire_DJ_Approved.wav',
             emotion_audio_path=str(B/'input.wav'),output_path=str(B/'output.wav'),language='en',speed=1.0)
    event('index-start');gpu_started=time.monotonic()
    client.submit(cfg['index_python'],req,gpu_env,script=B/'worker_diagnostic.py')
    wait_for(lambda:bool(results),120)
    report['gpu_seconds']=time.monotonic()-gpu_started;report['result']=results[0]
    if lock_free():raise RuntimeError('GPU lock not retained by model worker')
    event('audio-produced',gpu_seconds=report['gpu_seconds']);report['status']='audio-produced'
except Exception as exc:
    report.update(status='blocked-or-failed',error=str(exc));event('stopped',error=str(exc))
finally:
    if asr and asr.poll() is None:asr.kill();asr.wait(timeout=3)
    if holder_query and holder_query.poll() is None:holder_query.kill();holder_query.wait(timeout=3)
    report['worker_stopped']=client.stop(wait=True);app.processEvents()
    if gpu_started is not None:report['gpu_total_seconds']=time.monotonic()-gpu_started
    report.update(lock_free=lock_free(),final=observe(),total_seconds=time.monotonic()-start)
    report['remaining_compute_holders']=holders_now()
    try:
        cgroup=next(x.split(':',2)[2] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
        report['service_memory_peak']=int((Path('/sys/fs/cgroup')/cgroup.lstrip('/')/'memory.peak').read_text())
    except (OSError,StopIteration,ValueError):pass
    (B/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    event('cleanup',worker_stopped=report['worker_stopped'],lock_free=report['lock_free'],remaining_compute_holders=report['remaining_compute_holders'])
raise SystemExit(0 if report['status']=='audio-produced' and report['worker_stopped'] else 1)
