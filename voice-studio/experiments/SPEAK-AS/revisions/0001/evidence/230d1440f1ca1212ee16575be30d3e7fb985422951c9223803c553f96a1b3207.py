import json,os,sys,time,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent; T=Path('/home/kaotickj/Documents/Codex/2026-11-11/seed-voice-trials'); R=Path('/home/kaotickj/git/plagues-voice-studio-linux-bethesda')
env=os.environ.copy()
for key in ('LD_LIBRARY_PATH','PYTHONPATH','PYTHONHOME'):env.pop(key,None)
env['PYTHONDONTWRITEBYTECODE']='1';env['OMP_NUM_THREADS']='2'
requests=[]
for i,source in enumerate([T/'fixtures/source-normal.wav',T/'fixtures/source-normal.wav',T/'natural-tests/6109c30f000219bb/source-original.wav']):
 requests.append(dict(id=str(i+1),engine='seed_v1',source=str(source),reference=str(T/'fixtures/reference-mama-mire-10s.wav'),repo=str(T/'seed-vc'),cache=str(T/'cache'),manifest=str(T/'model-manifest.json'),output_path=str(B/f'worker-{i+1}.wav'),device='cuda'))
with (B/'worker.log').open('w') as log:
 p=subprocess.Popen([str(T/'.venv/bin/python'),'-B',str(R/'src/chatterbox_studio/warm_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,env=env)
 for req in requests:p.stdin.write(json.dumps(req)+'\n')
 p.stdin.close();results=[]
 for line in p.stdout:
  result=json.loads(line);results.append(result);print(json.dumps(result),flush=True)
 code=p.wait()
report={'results':results,'exit_code':code,'status':'passed' if code==0 and len(results)==len(requests) and all(x.get('ok') for x in results) else 'failed'}
(B/'worker-results.json').write_text(json.dumps(report,indent=2)+'\n')
raise SystemExit(report['status']!='passed')
