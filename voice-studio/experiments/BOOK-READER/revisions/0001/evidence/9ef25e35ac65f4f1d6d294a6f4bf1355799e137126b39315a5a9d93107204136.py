import os,time,json,signal,subprocess
from pathlib import Path
from datetime import datetime,timezone
base=Path(__file__).parent;root=base/('gpu105-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir();out=root/'cuda';out.mkdir()
def sensors():
 data={}
 for folder in Path('/sys/class/hwmon').glob('hwmon*'):
  name=(folder/'name').read_text().strip()
  if name not in ('amdgpu','k10temp'):continue
  for f in folder.glob('temp*_input'):
   lab=f.with_name(f.name.replace('_input','_label'));data[name+':'+(lab.read_text().strip() if lab.exists() else f.stem)]=int(f.read_text())/1000
 return data
ps=subprocess.check_output(['ps','-eo','args'],text=True)
if any(x in line for line in ps.splitlines() for x in ('/cpu_child.py ','/warm_child.py ','/nano-device-check/bench.py ')):raise RuntimeError('Another narration benchmark/worker is active')
baseline={'temperatures':sensors(),'vram_used':int(Path('/sys/class/drm/card0/device/mem_info_vram_used').read_text())};print(root,flush=True)
with (out/'process.log').open('w') as log,(root/'temperature-trace.jsonl').open('w',buffering=1) as trace:
 proc=subprocess.Popen(['/opt/gnb-reading-voice/bin/python','-I','-B',str(base/'bench.py'),'cuda',str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 start=time.monotonic();stopped=None;samples=[]
 while proc.poll() is None:
  now=sensors();sample={'elapsed_seconds':round(time.monotonic()-start,3),'utc':datetime.now(timezone.utc).isoformat(),**now};samples.append(sample);trace.write(json.dumps(sample)+'\n')
  if now.get('amdgpu:junction',0)>105:stopped='hotspot exceeded user-authorized 105C threshold'
  elif now.get('amdgpu:mem',0)>=108 or now.get('amdgpu:edge',0)>=110:stopped='other GPU sensor reached hardware critical temperature'
  elif max(v for k,v in now.items() if k.startswith('k10temp:'))>=95:stopped='CPU temperature safety limit'
  elif time.monotonic()-start>240:stopped='benchmark timeout'
  if stopped:
   os.killpg(proc.pid,signal.SIGTERM)
   try:proc.wait(timeout=10)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
   break
  time.sleep(.25)
 time.sleep(3)
 report={'returncode':proc.returncode,'stopped':stopped,'elapsed_seconds':time.monotonic()-start,'baseline':baseline,'peak_temperatures':{k:max(s[k] for s in samples) for k in baseline['temperatures']},'after':sensors(),'after_vram_used':int(Path('/sys/class/drm/card0/device/mem_info_vram_used').read_text()),'hotspot_cutoff':'strictly greater than 105C','full_trace':str(root/'temperature-trace.jsonl')}
 (root/'monitor.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
