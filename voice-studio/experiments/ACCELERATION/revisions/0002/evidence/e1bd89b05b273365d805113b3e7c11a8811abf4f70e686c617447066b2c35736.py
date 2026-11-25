"""Bounded private wheel staging and model-free import probe; no source hooks."""
from pathlib import Path, PurePosixPath
import hashlib, json, os, signal, stat, subprocess, sys, time, urllib.request, zipfile

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT.parent / 'voice-studio-qualification-evidence'
PLAN = EVIDENCE / 'chatterbox-rocm-pypi-metadata-20261025/resolved-download-manifest.json'
CAP, RESERVE, TRANSFER, RSS = 512*2**20, 20*2**30, 13_000_000, 3*2**30
report = {'status':'started','authorized_scope':'Seven pinned wheels, private overlay, first model-free import/signature probe only',
          'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), 'destination':str(ROOT),
          'limits':{'increment_bytes':CAP,'free_reserve_bytes':RESERVE,'download_bytes':TRANSFER,'probe_seconds':30,'probe_rss_bytes':RSS,'cpu_threads':2},
          'downloads':[],'cached_verification':[],'space_samples':[], 'models_constructed':False,
          'gpu_queries_or_kernels':False,'windows_access':False,'production_changes':False,
          'rollback':'Cease use of this private directory. Existing application, runtime and settings are unchanged.'}
downloaded = 0

def save():
    temp=ROOT/'receipt.json.tmp'
    temp.write_text(json.dumps(report,indent=2)+'\n')
    os.replace(temp,ROOT/'receipt.json')

def usage():
    total=0
    for current, dirs, files in os.walk(ROOT,followlinks=False):
        for name in dirs+files:
            s=(Path(current)/name).lstat()
            total += s.st_blocks*512
    return total

def guard(stage, scan=True):
    s=os.statvfs(ROOT); free=s.f_bavail*s.f_frsize
    used=usage() if scan else None
    if free < RESERVE: raise RuntimeError(f'Free reserve breached at {stage}: {free}')
    if used is not None and used > CAP: raise RuntimeError(f'Private increment cap breached at {stage}: {used}')
    if scan:
        report['space_samples'].append({'stage':stage,'free_bytes':free,'private_allocated_bytes':used})
    return free,used

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1024*1024):
            guard('hash',False);h.update(chunk)
    return h.hexdigest()

def mapped_name(info):
    parts=PurePosixPath(info.filename).parts
    if not parts or info.filename.startswith('/') or '..' in parts or '\\' in info.filename:
        raise RuntimeError('Unsafe wheel member path')
    kind=(info.external_attr >>16)&0o170000
    if kind==stat.S_IFLNK: raise RuntimeError('Wheel symlink member rejected')
    if parts[0].endswith('.data'):
        if len(parts)<3: return None
        category=parts[1]
        if category in ('purelib','platlib'):parts=parts[2:]
        elif category=='scripts':parts=('bin',)+parts[2:]
        elif category=='headers':parts=('headers',)+parts[2:]
        elif category=='data':parts=parts[2:]
        else:raise RuntimeError('Unknown wheel data category')
    return Path(*parts)

def main():
    global downloaded
    os.umask(0o077)
    for name in ('downloads','overlay','tmp','cache','logs'):(ROOT/name).mkdir(exist_ok=False)
    guard('before_verification');save()
    plan=json.loads(PLAN.read_text())
    old=json.loads(Path(plan['existing_reuse_manifest']).read_text())
    assert len(old['wheels'])==39 and len(plan['new_wheels'])==7
    wheels=[]
    for row in old['wheels']:
        p=Path(row['path']);before=p.stat()
        if not p.is_file() or p.is_symlink():raise RuntimeError(f'Unexpected cached wheel path: {p}')
        actual=digest(p);after=p.stat()
        expected=row['sha256_from_previously_verified_lock']
        if actual!=expected or before.st_size!=row['bytes'] or (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise RuntimeError(f'Cached wheel identity mismatch: {p.name}')
        report['cached_verification'].append({'filename':p.name,'bytes':after.st_size,'expected_sha256':expected,'actual_sha256':actual,'status':'verified'})
        wheels.append(p)
    guard('all39_cached_hashes_verified');save()
    for row in plan['new_wheels']:
        guard('before_download')
        p=ROOT/'downloads'/row['filename']
        req=urllib.request.Request(row['url'],headers={'User-Agent':'VoiceStudio-ApprovedPrivateOverlay/1.0','Accept-Encoding':'identity'})
        h=hashlib.sha256();size=0
        with urllib.request.urlopen(req,timeout=20) as response, p.open('xb') as f:
            if response.geturl()!=row['url']:raise RuntimeError('Unplanned package redirect')
            length=response.headers.get('Content-Length')
            if length and int(length)!=row['bytes']:raise RuntimeError('Publisher Content-Length mismatch')
            while True:
                guard('download',False)
                remaining=min(TRANSFER-downloaded,row['bytes']+1-size)
                if remaining<=0:raise RuntimeError('Transfer or package-size bound reached')
                chunk=response.read(min(1024*1024,remaining))
                if not chunk:break
                downloaded+=len(chunk);size+=len(chunk)
                if downloaded>TRANSFER or size>row['bytes']:raise RuntimeError('Transfer/package size bound exceeded')
                f.write(chunk);h.update(chunk)
        actual=h.hexdigest()
        if size!=row['bytes'] or actual!=row['sha256']:raise RuntimeError(f'Publisher hash/size mismatch: {p.name}')
        report['downloads'].append({'filename':p.name,'url':row['url'],'bytes':size,'expected_sha256':row['sha256'],'actual_sha256':actual,'status':'verified'})
        wheels.append(p);report['download_bytes']=downloaded;guard('downloaded_'+p.name);save()
    entries=[];destinations={};payload=rounded=largest=0
    for p in wheels:
        with zipfile.ZipFile(p) as z:
            if any(i.flag_bits&1 for i in z.infolist()):raise RuntimeError('Encrypted wheel rejected')
            for info in z.infolist():
                target=mapped_name(info)
                if target is None or info.is_dir():continue
                key=str(target)
                if key in destinations:raise RuntimeError(f'Wheel member collision: {key}')
                destinations[key]=p.name
                payload+=info.file_size;rounded+=((info.file_size+4095)//4096)*4096;largest=max(largest,info.file_size)
                entries.append((p,info.filename,target,info.file_size))
    current=usage();allowance=32*2**20
    proposed=current+rounded+largest+allowance
    report['zip_preflight']={'wheel_count':len(wheels),'member_count':len(entries),'uncompressed_payload_bytes':payload,'rounded_4k_file_bytes':rounded,'largest_member_bytes':largest,'existing_private_bytes':current,'cache_log_directory_allowance_bytes':allowance,'conservative_peak_bytes':proposed,'cap_bytes':CAP,'passed':proposed<=CAP}
    guard('zip_preflight');save()
    if proposed>CAP:raise RuntimeError('ZIP preflight exceeds approved512MiB increment')
    # No source packages, setup scripts, build backends or entry points are run.
    by_wheel={}
    for entry in entries:by_wheel.setdefault(entry[0],[]).append(entry)
    for p, items in by_wheel.items():
        with zipfile.ZipFile(p) as z:
            for _, member,target,expected_size in items:
                guard('extract',False)
                dest=ROOT/'overlay'/target;dest.parent.mkdir(parents=True,exist_ok=True)
                partial=dest.with_name(dest.name+'.pvs-partial');count=0
                with z.open(member) as source,partial.open('xb') as output:
                    while chunk:=source.read(1024*1024):
                        guard('extract_chunk',False);count+=len(chunk)
                        if count>expected_size:raise RuntimeError('Unexpected expanded member length')
                        output.write(chunk)
                if count!=expected_size:raise RuntimeError('Expanded member length mismatch')
                os.replace(partial,dest)
        guard('extracted_'+p.name);save()
    report['overlay_prepared']=True
    probe=ROOT/'probe.py'
    probe.write_text('''import os,sys,json,inspect,importlib.metadata as md,time
from pathlib import Path
r=Path(__file__).resolve().parent
sys.path.insert(0,str(r/'overlay'))
sys.path.append('/opt/gnb-reading-voice/lib/python3.13/site-packages')
result={'stage':'start','python':sys.version,'executable':sys.executable,'models_constructed':False,'gpu_queries_or_kernels':False}
(r/'logs/import-result.json').write_text(json.dumps(result,indent=2))
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
import torchaudio
import chatterbox
from chatterbox.tts_turbo import ChatterboxTurboTTS
classes=[chatterbox.ChatterboxTTS,chatterbox.ChatterboxMultilingualTTS,ChatterboxTurboTTS]
result.update(stage='passed',torch=torch.__version__,torchaudio=torchaudio.__version__,hip_build=torch.version.hip,
 imports={'chatterbox':str(Path(chatterbox.__file__).resolve()),'torch':str(Path(torch.__file__).resolve())},
 versions={name:md.version(name) for name in ('chatterbox-tts','resemble-perth','librosa','transformers','diffusers','safetensors','pillow','ml-dtypes','wrapt','audioop-lts','standard-aifc','standard-sunau','standard-chunk')},
 signatures={c.__name__:{name:str(inspect.signature(getattr(c,name))) for name in ('generate','from_local','from_pretrained') if hasattr(c,name)} for c in classes})
(r/'logs/import-result.json').write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(result))
''')
    env=os.environ.copy()
    for key in ('PYTHONPATH','PYTHONHOME','HSA_OVERRIDE_GFX_VERSION'):env.pop(key,None)
    env.update({'TMPDIR':str(ROOT/'tmp'),'TEMP':str(ROOT/'tmp'),'TMP':str(ROOT/'tmp'),
        'XDG_CACHE_HOME':str(ROOT/'cache'),'TORCH_HOME':str(ROOT/'cache/torch'),'HF_HOME':str(ROOT/'cache/hf'),
        'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1',
        'NUMBA_CACHE_DIR':str(ROOT/'cache/numba'),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','NUMEXPR_NUM_THREADS':'2',
        'HIP_VISIBLE_DEVICES':'','ROCR_VISIBLE_DEVICES':'','CUDA_VISIBLE_DEVICES':''})
    command=['/opt/gnb-reading-voice/bin/python','-I','-B','-S',str(probe)]
    report['probe']={'command':command,'gpu_visibility':'empty in child only','timeout_seconds':30,'max_rss_bytes':0}
    with (ROOT/'logs/import.stdout').open('wb') as stdout,(ROOT/'logs/import.stderr').open('wb') as stderr:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
        start=time.monotonic();reason=None
        while child.poll() is None:
            try:
                lines=Path(f'/proc/{child.pid}/status').read_text().splitlines()
                rss=int(next((l.split()[1] for l in lines if l.startswith('VmRSS:')),'0'))*1024
                report['probe']['max_rss_bytes']=max(report['probe']['max_rss_bytes'],rss)
                guard('probe',False)
                if rss>RSS:reason='RSS cap exceeded'
                if time.monotonic()-start>30:reason='Wall timeout exceeded'
                if usage()>CAP:reason='Private increment cap exceeded'
            except FileNotFoundError:pass
            except Exception as e:reason=str(e)
            if reason:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=2)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                break
            time.sleep(0.2)
        report['probe'].update(returncode=child.wait(),wall_seconds=round(time.monotonic()-start,3),stop_reason=reason)
    result=ROOT/'logs/import-result.json'
    if result.exists():report['probe']['result']=json.loads(result.read_text())
    guard('after_probe');save()
    if report['probe']['returncode']!=0 or reason:raise RuntimeError('Model-free import probe failed; no automatic dependency changes')
    report['status']='passed_model_free_import_signatures_only'

try:
    main()
except BaseException as exc:
    report.update(status='stopped',error=f'{type(exc).__name__}: {exc}',download_bytes=downloaded)
finally:
    report['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    try:guard('final')
    except Exception as exc:report['final_guard_error']=str(exc)
    save()
    print(json.dumps({'status':report['status'],'error':report.get('error'),'download_bytes':downloaded,'cached_verified':len(report['cached_verification']),'new_verified':len(report['downloads']),'receipt':str(ROOT/'receipt.json'),'probe':report.get('probe'),'zip_preflight':report.get('zip_preflight')}))
