import os,json,subprocess,time,signal,datetime,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
gpu=Path('/sys/class/drm/renderD128/device')
state=root/'execution.json'
assert not state.exists(),'Inspect prior outcome before any repeat'
def conflict(own=()):
 found=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit() or int(p.name) in own:continue
  try:
   exe=os.readlink(p/'exe');name=(p/'comm').read_text().strip()
   if '/steamapps/common/' in exe or name.lower().endswith('.exe') or name.lower() in ['obs','obs-studio','wineserver','cs2','gamescope']:found.append({'pid':int(p.name),'name':name})
   for fd in (p/'fd').iterdir():
    try:
     if os.readlink(fd)=='/dev/kfd':found.append({'pid':int(p.name),'compute_holder':True})
    except (FileNotFoundError,ProcessLookupError):pass
  except (FileNotFoundError,ProcessLookupError):pass
 return found
assert not conflict(),'GPU conflict; defer without model load'
total=int((gpu/'mem_info_vram_total').read_text());used=int((gpu/'mem_info_vram_used').read_text());busy=int((gpu/'gpu_busy_percent').read_text())
assert total-used>12*1024**3+512*1024**2 and busy<=20,'GPU capacity/busy guard'
assert shutil.disk_usage(root).free>20*1024**3+512*1024**2
for s in Path('/proc/meminfo').read_text().splitlines():
 if s.startswith('MemAvailable:'):assert int(s.split()[1])*1024>16*1024**3
for name in ['cache','config','data','state','hf','torch','numba']:
 p=root/name;p.mkdir(mode=0o700,exist_ok=True);os.chown(p,1000,1000)
r={'status':'starting','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu_before':{'total':total,'used':used,'busy_percent':busy},'samples':[],'limits':{'seconds':300,'rss':12*1024**3,'disk_increment':512*1024**2,'cpu_threads':6},'no_downloads_or_settings_changes':True}
def save():state.write_text(json.dumps(r,indent=2)+'\n')
env={**os.environ,'HF_HOME':str(root/'hf'),'HF_HUB_CACHE':str(root/'hf/hub'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_IMPLICIT_TOKEN':'1','HF_HUB_DISABLE_TELEMETRY':'1','XDG_CONFIG_HOME':str(root/'config'),'XDG_DATA_HOME':str(root/'data'),'XDG_CACHE_HOME':str(root/'cache'),'XDG_STATE_HOME':str(root/'state'),'TORCH_HOME':str(root/'torch'),'NUMBA_CACHE_DIR':str(root/'numba'),'MPLCONFIGDIR':str(root/'cache/mpl'),'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'6','MKL_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','TOKENIZERS_PARALLELISM':'false'}
for key in ['HSA_OVERRIDE_GFX_VERSION','PYTHONPATH','PYTHONHOME','CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES']:env.pop(key,None)
cmd=['runuser','-u','kaotickj','--','/opt/gnb-reading-voice/bin/python','-I','-B','-S',str(root/'render_probe.py')]
def members(pgid):
 rows=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   f=(p/'stat').read_text().rsplit(')',1)[1].split()
   if int(f[2])==pgid and f[0]!='Z':rows.append((int(p.name),p))
  except (FileNotFoundError,ProcessLookupError):pass
 return rows
start=time.monotonic();stop=None;last_conflict=0;baseline=sum(p.stat().st_blocks*512 for p in root.rglob('*') if p.is_file())
with (root/'render.log').open('xb') as log:
 child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 r.update(status='running',entry_pid=child.pid,command=cmd);save()
 while child.poll() is None:
  own=members(child.pid);rss=0
  for _,p in own:
   try:
    for s in (p/'status').read_text().splitlines():
     if s.startswith('VmRSS:'):rss+=int(s.split()[1])*1024
   except (FileNotFoundError,ProcessLookupError):pass
  elapsed=time.monotonic()-start
  r['samples'].append({'seconds':round(elapsed,2),'rss':rss,'vram_used':int((gpu/'mem_info_vram_used').read_text()),'root_available':shutil.disk_usage(root).free})
  if elapsed>300:stop='wall bound'
  elif rss>12*1024**3:stop='RSS bound'
  elif shutil.disk_usage(root).free<20*1024**3:stop='disk reserve'
  elif (root/'render.log').stat().st_size>2*1024**2:stop='log bound'
  if elapsed-last_conflict>=2:
   last_conflict=elapsed;other=conflict([n for n,_ in own])
   if other:r['conflicting_new_workload']=other;stop='new game/stream/GPU workload; stop own probe only'
   if sum(p.stat().st_blocks*512 for p in root.rglob('*') if p.is_file())-baseline>512*1024**2:stop='private disk bound'
  if stop:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=5)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
   break
  save();time.sleep(.5)
r.update(status='completed' if child.returncode==0 else 'failed',exit=child.returncode,stop_reason=stop,elapsed_seconds=time.monotonic()-start,active_processes=[n for n,_ in members(child.pid)])
if (root/'result.json').exists():r['result']=json.loads((root/'result.json').read_text())
save();print(json.dumps({k:r.get(k) for k in ['status','exit','stop_reason','elapsed_seconds','active_processes','result']},indent=2))
