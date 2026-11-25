from pathlib import Path
import datetime, fcntl, hashlib, json, os, subprocess, threading, time
BASE=Path(__file__).resolve().parent;OUT=BASE/'extraction'
os.umask(0o077)
lock=(BASE/'inference.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (OUT/'whisper-receipt.json').exists(), 'Already recorded; do not repeat'
for name in ['llama-server','whisper-cli']:
    assert subprocess.run(['pgrep','-x',name],capture_output=True).returncode != 0,'Other inference active'
assert subprocess.run(['pgrep','-f',r'^(/[^ ]*/)?ollama runner'],capture_output=True).returncode != 0
LIB='/home/kaotickj/Recovery-Batch-3/opt/gnb-whisper-vulkan-src/build/bin'
EXE=LIB+'/whisper-cli'
model=Path('/srv/ai/models/transcription/whisper-vulkan/ggml-large-v3-q5_0.bin')
h=hashlib.sha256()
with model.open('rb') as f:
    while x:=f.read(8*1024**2):h.update(x)
receipt={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'model':str(model),'model_sha256':h.hexdigest(),'quantization':'q5_0',
         'runtime':EXE,'cpu_threads':6,'gpu_device_requested':0,'results':[],
         'comparison_status':'Heart GPU comparison blocked; standalone baseline only',
         'quality_acceptance':'not established; no complete ground truth for Murkwater'}
env={**os.environ,'LD_LIBRARY_PATH':LIB,'OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6'}
receipt['version']=subprocess.run([EXE,'--version'],env=env,capture_output=True,text=True).stdout.strip()
for item in json.loads((OUT/'fixtures.json').read_text()):
    prefix=OUT/('whisper-'+item['id']); samples=[];done=threading.Event();p=None
    args=[EXE,'-m',str(model),'-f',item['clip'],'-t','6','-p','1','-dev','0',
          '-l','en','-nf','-bs','5','-bo','5','-tp','0','-ojf','-of',str(prefix)]
    def sample():
        while not done.wait(.25):
            x={}
            for v in Path('/sys/class/drm').glob('card*/device/mem_info_vram_used'):x['vram_used_bytes']=int(v.read_text())
            try:
                st=dict(v.split(':',1) for v in Path(f'/proc/{p.pid}/status').read_text().splitlines() if ':' in v)
                x['hwm_kib']=int(st.get('VmHWM','0').split()[0])
            except FileNotFoundError:pass
            samples.append(x)
    start=time.monotonic()
    with prefix.with_suffix('.log').open('w') as log:
        p=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT)
        threading.Thread(target=sample,daemon=True).start()
        try:p.wait(timeout=150)
        except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=10)
        finally:done.set()
    entry={'fixture':item['id'],'args':args,'original_start_seconds':item['original_start_seconds'],
           'elapsed_seconds':round(time.monotonic()-start,3),'exit_code':p.returncode,
           'peak_vram_used_bytes':max((x.get('vram_used_bytes',0) for x in samples),default=None),
           'peak_process_rss_kib':max((x.get('hwm_kib',0) for x in samples),default=None)}
    if prefix.with_suffix('.json').exists():
        raw=json.loads(prefix.with_suffix('.json').read_text())
        entry['native_result_path']=str(prefix.with_suffix('.json'))
        entry['segments']=[]
        for seg in raw.get('transcription',[]):
            entry['segments'].append({'text':seg['text'],
                'original_start_seconds':item['original_start_seconds']+seg['offsets']['from']/1000,
                'original_end_seconds':item['original_start_seconds']+seg['offsets']['to']/1000})
    receipt['results'].append(entry)
    (OUT/'whisper-receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(entry),flush=True)
    if p.returncode:break
receipt['owned_processes_stopped']=True
(OUT/'whisper-receipt.json').write_text(json.dumps(receipt,indent=2))
