from pathlib import Path
import datetime, fcntl, hashlib, json, os, socket, subprocess, sys, threading, time, urllib.request

os.umask(0o077)
BASE = Path(__file__).resolve().parent
EXE = '/home/kaotickj/Documents/ChatGPT/D and D Game Manager 4/dj-writer-repair/runtime/llama-vulkan/llama-server'
kind = sys.argv[1]
assert kind in ('12b','31b')
mode = sys.argv[2] if len(sys.argv)>2 else 'initial'
assert mode in ('initial','correction')
run = BASE/('writing-private' if mode=='initial' else 'writing-correction-private')/kind
run.mkdir(parents=True, exist_ok=True)
lock = (BASE/'inference.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
if (run/'receipt.json').exists(): raise SystemExit('Run already recorded; inspect before repeating')
preflight_api = None
try:
    with urllib.request.urlopen('http://127.0.0.1:11434/api/ps',timeout=3) as r:
        if json.load(r).get('models'): raise SystemExit('Ollama model loaded; avoid overlap')
    preflight_api = 'no models loaded'
except (OSError,TimeoutError) as e:
    preflight_api = repr(e)
    # Independent host runner, RAM, and VRAM checks below still apply.
if subprocess.run(['pgrep','-f',r'^(/[^ ]*/)?ollama runner'],capture_output=True).returncode == 0:
    raise SystemExit('Ollama runner active; avoid overlap')
for name in ['llama-server','whisper-cli']:
    if subprocess.run(['pgrep','-x',name],capture_output=True).returncode == 0:
        raise SystemExit('Other inference process active')
if kind == '12b':
    manifest = Path('/srv/ai/models/ollama/manifests/registry.ollama.ai/library/gemma4/12b-it-q8_0')
    layer = next(x for x in json.loads(manifest.read_text())['layers'] if x['mediaType'].endswith('.model'))
    model = Path('/srv/ai/models/ollama/blobs')/layer['digest'].replace(':','-')
    gpu_layers = 999
else:
    manifest = BASE/'sources/gemma31-manifest.json'
    layer = next(x for x in json.loads(manifest.read_text())['layers'] if x['mediaType'].endswith('.model'))
    model = BASE/'models/gemma4-31b-it-q4_K_M'/layer['digest'].replace(':','-')
    gpu_layers = 36
assert model.is_file() and model.stat().st_size == layer['size']
with socket.socket() as s:
    s.bind(('127.0.0.1',0)); port = s.getsockname()[1]
args = [EXE,'--model',str(model),'--host','127.0.0.1','--port',str(port),
        '--device','Vulkan0','--gpu-layers',str(gpu_layers),'--threads','6','--threads-batch','6',
        '--ctx-size','2048','--parallel','1','--batch-size','256','--ubatch-size','128',
        '--jinja','--reasoning','off','--cache-ram','0']
receipt = dict(model=str(model),digest=layer['digest'],args=args,ollama_preflight=preflight_api,mode=mode,
               started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               backend='Vulkan0',cpu_threads=6,results=[],quality_acceptance='pending blind human review')
(run/'launch.json').write_text(json.dumps(receipt,indent=2))
samples=[]; done=threading.Event(); p=None
def resources():
    x={'t':time.monotonic()}
    for v in Path('/sys/class/drm').glob('card*/device/mem_info_vram_used'): x['vram_used_bytes']=int(v.read_text())
    mem=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    x['mem_available_kib']=int(mem['MemAvailable'].split()[0])
    if p and p.poll() is None:
        try:
            st=dict(line.split(':',1) for line in Path(f'/proc/{p.pid}/status').read_text().splitlines() if ':' in line)
            x['rss_kib']=int(st.get('VmRSS','0').split()[0]);x['hwm_kib']=int(st.get('VmHWM','0').split()[0])
        except FileNotFoundError: pass
    return x
def monitor():
    while not done.wait(.5): samples.append(resources())
def call(route,data=None,timeout=5):
    req=urllib.request.Request(f'http://127.0.0.1:{port}'+route,
        data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r:return json.load(r)
briefs=(BASE/'prep/extracted/lyrics-test-pack/generation/01-narrative-briefs.txt').read_text()
brief=briefs.split('BRIEF B1: NIGHT-SHIFT MECHANIC\n',1)[1].split('\nBRIEF B2:',1)[0].strip()
template=(BASE/'prep/extracted/lyrics-test-pack/generation/03-chorus-candidate.txt').read_text().split('TASK\n',1)[1].split('\nFor B1,',1)[0].strip()
angles=['The speaker cannot yet accept what the key means.',
        'The speaker recognizes the part he played in the argument.',
        'The speaker is afraid to make the next move but chooses to act.']
t=time.monotonic()
try:
    receipt['resources_before']=resources()
    if receipt['resources_before']['mem_available_kib'] < 27*1024*1024: raise RuntimeError('Insufficient service RAM headroom')
    if receipt['resources_before'].get('vram_used_bytes',0) > 2*1024**3: raise RuntimeError('GPU busy before test')
    with (run/'server.log').open('w') as log:
        p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6'})
        thread=threading.Thread(target=monitor,daemon=True);thread.start()
        while time.monotonic()-t < 180:
            if p.poll() is not None: raise RuntimeError('Model server exited during loading')
            try:
                if call('/health').get('status') == 'ok':break
            except Exception:pass
            time.sleep(1)
        else:raise TimeoutError('Load exceeded 180 seconds')
        receipt['load_seconds']=round(time.monotonic()-t,3)
        props=call('/props');(run/'props.json').write_text(json.dumps(props,indent=2))
        chat_template=props.get('chat_template','')
        receipt['chat_template_sha256']=hashlib.sha256(chat_template.encode()).hexdigest()
        receipt['resources_ready']=resources()
        slots=list(enumerate(zip(angles,[101,202,303]),1))
        if mode=='correction':slots=[slots[1]]
        for index,(angle,seed) in slots:
            prompt=template.replace('{NARRATIVE_BRIEF}',brief).replace('{EMOTIONAL_ANGLE}',angle)
            request={'messages':[{'role':'user','content':prompt}], 'max_tokens':160,
                     'temperature':.8,'top_p':.95,'top_k':64,'min_p':0,
                     'repeat_penalty':1,'presence_penalty':0,'frequency_penalty':0,
                     'seed':seed,'stream':False,'cache_prompt':False,
                     'chat_template_kwargs':{'enable_thinking':False}}
            if mode=='correction':
                request=json.loads((BASE/'writing-private/diagnosis/proposed-request.json').read_text())
                assert request['seed']==202 and request['max_tokens']==256
            (run/f'request-{index}.json').write_text(json.dumps(request,indent=2))
            started=time.monotonic();result=call('/v1/chat/completions',request,timeout=150)
            (run/f'response-{index}.json').write_text(json.dumps(result,indent=2))
            message=result['choices'][0]['message'];text=message.get('content') or ''
            (run/f'chorus-{index}.txt').write_text(text)
            entry=dict(angle=index,seed=seed,elapsed_seconds=round(time.monotonic()-started,3),
                       usage=result.get('usage'),timings=result.get('timings'),
                       finish_reason=result['choices'][0].get('finish_reason'),
                       line_count=len([v for v in text.splitlines() if v.strip()]),
                       nonempty=bool(text.strip()),resources_after=resources())
            receipt['results'].append(entry)
            (run/'progress.json').write_text(json.dumps(receipt,indent=2))
            print(json.dumps({'model':kind,'completed_candidate':index,'elapsed_seconds':entry['elapsed_seconds']}),flush=True)
            if not text.strip():raise RuntimeError('Empty candidate; stop without repeat')
        receipt['completed']=True
except Exception as e:
    receipt.update(completed=False,error=repr(e))
finally:
    if p and p.poll() is None:
        p.terminate()
        try:p.wait(timeout=15)
        except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
    done.set()
    receipt.update(owned_server_stopped=p is None or p.poll() is not None,
                   total_seconds=round(time.monotonic()-t,3),resources_after=resources())
    if samples:
        receipt['peak_vram_used_bytes']=max(x.get('vram_used_bytes',0) for x in samples)
        receipt['peak_process_rss_kib']=max(x.get('hwm_kib',0) for x in samples)
        receipt['minimum_mem_available_kib']=min(x['mem_available_kib'] for x in samples)
    (run/'resources.json').write_text(json.dumps(samples,indent=2))
    (run/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)
