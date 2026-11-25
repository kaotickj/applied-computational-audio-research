import json, os, subprocess, tempfile, time, hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
T=Path('/home/kaotickj/Documents/Codex/2026-11-11/seed-voice-trials')
S=Path(__file__).parent
O=Path(tempfile.mkdtemp(prefix='results-',dir=S))
env=os.environ.copy()
for k in ('LD_LIBRARY_PATH','PYTHONPATH','PYTHONHOME'):env.pop(k,None)
env['PYTHONDONTWRITEBYTECODE']='1'
requests=[]
for i,(label,source,reference) in enumerate([
 ('cold','low','mama-mire'),('warm','low','mama-mire'),
 ('changed-source','high','mama-mire'),('changed-reference','low','johnny-boom-boom'),
 ('returned-reference','low','mama-mire')],1):
 requests.append(dict(id=str(i),engine='seed_v1',source=str(T/f'fixtures/source-{source}.wav'),reference=str(T/f'fixtures/reference-{reference}-10s.wav'),repo=str(T/'seed-vc'),cache=str(T/'cache'),manifest=str(T/'model-manifest.json'),output_path=str(O/f'{label}.wav'),device='cuda'))
print('ARTIFACT_DIR',O,flush=True)
with (O/'worker.log').open('w') as log:
 p=subprocess.Popen([str(T/'.venv/bin/python'),'-B',str(S/'warm_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,env=env)
 print('WORKER_PID',p.pid,flush=True)
 try:stdout,_=p.communicate(''.join(json.dumps(r)+'\n' for r in requests),timeout=420)
 except subprocess.TimeoutExpired:p.kill();stdout,_=p.communicate()
results=[json.loads(l) for l in stdout.splitlines() if l.strip()]
checks=[]
for req in requests:
 path=Path(req['output_path'])
 if path.exists():
  a,sr=sf.read(path);checks.append(dict(file=str(path),sample_rate=sr,duration=len(a)/sr,finite=bool(np.isfinite(a).all()),peak=float(abs(a).max()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
report=dict(worker_pid=p.pid,exit_code=p.returncode,results=results,audio_checks=checks)
(O/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
raise SystemExit(not(p.returncode==0 and len(results)==len(requests) and all(r.get('ok') for r in results)))
