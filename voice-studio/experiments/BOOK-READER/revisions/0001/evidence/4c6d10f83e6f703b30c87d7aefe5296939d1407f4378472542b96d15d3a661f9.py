import os,sys,time,json,signal,subprocess
from pathlib import Path
from datetime import datetime,timezone
base=Path(__file__).parent;root=base/('run-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir();print(root,flush=True)
def sensors():
 out={}
 for folder in Path('/sys/class/hwmon').glob('hwmon*'):
  name=(folder/'name').read_text().strip()
  if name not in ('amdgpu','k10temp'):continue
  for f in folder.glob('temp*_input'):
   label=f.with_name(f.name.replace('_input','_label'));out[name+':'+(label.read_text().strip() if label.exists() else f.stem)]=int(f.read_text())/1000
 return out
records=[]
time.sleep(10)
for mode in ('cpu','cuda'):
 # Do not begin alongside a newly opened reader's model worker.
 ps=subprocess.check_output(['ps','-eo','args'],text=True)
 if any(x in line for line in ps.splitlines() for x in ('/cpu_child.py ','/warm_child.py ')):raise RuntimeError('Narration worker appeared; benchmark not started')
 baseline={'temperatures':sensors(),'vram_used':int(Path('/sys/class/drm/card0/device/mem_info_vram_used').read_text())};out=root/mode;out.mkdir()
 with (out/'process.log').open('w') as log:
  proc=subprocess.Popen(['/opt/gnb-reading-voice/bin/python','-I','-B',str(base/'bench.py'),mode,str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  start=time.monotonic();stopped=None;samples=[]
  while proc.poll() is None:
   now=sensors();samples.append({'elapsed':time.monotonic()-start,**now})
   if max(now.values())>=90 or time.monotonic()-start>240:
    stopped='thermal threshold' if max(now.values())>=90 else 'timeout';os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    break
   time.sleep(.5)
  records.append({'mode':mode,'returncode':proc.returncode,'stopped':stopped,'baseline':baseline,'peak_temperatures':{k:max(s[k] for s in samples) for k in samples[0] if k!='elapsed'},'after':sensors(),'after_vram_used':int(Path('/sys/class/drm/card0/device/mem_info_vram_used').read_text())})
  (root/'monitor.json').write_text(json.dumps(records,indent=2));print(json.dumps(records[-1]),flush=True)
  if proc.returncode:break
 time.sleep(3)
print('FINISHED '+str(root),flush=True)
