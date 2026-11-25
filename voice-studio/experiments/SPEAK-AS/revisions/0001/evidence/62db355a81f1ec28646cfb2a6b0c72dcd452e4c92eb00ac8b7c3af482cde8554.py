import json,os,subprocess,hashlib
from pathlib import Path
B=Path(__file__).resolve().parent; T=Path('/home/kaotickj/Documents/Codex/2026-11-11/seed-voice-trials'); R=Path('/home/kaotickj/git/plagues-voice-studio-linux-bethesda')
env=os.environ.copy()
for key in ('LD_LIBRARY_PATH','PYTHONPATH','PYTHONHOME'):env.pop(key,None)
env['PYTHONDONTWRITEBYTECODE']='1'
requests=[]
for i,reference in enumerate([T/'fixtures/reference-mama-mire-10s.wav',Path.home()/'.local/share/PlaguedAI/voices/Mama_Mire_DJ_Approved.wav']):
 requests.append(dict(id=str(i+1),engine='seed_v1',source=str(T/'natural-tests/6109c30f000219bb/source-original.wav'),reference=str(reference),repo=str(T/'seed-vc'),cache=str(T/'cache'),manifest=str(T/'model-manifest.json'),output_path=str(B/f'final-packaged-natural-{i+1}.wav'),device='cuda'))
with (B/'final-packaged-worker.log').open('w') as log:
 p=subprocess.Popen([str(T/'.venv/bin/python'),'-B',str(R/'dist/speak-as-seed-v1-20261111/PlaguesVoiceStudio030Experimental/_internal/chatterbox_studio/warm_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,env=env)
 for req in requests:p.stdin.write(json.dumps(req)+'\n')
 p.stdin.close();results=[]
 for line in p.stdout:
  result=json.loads(line);results.append(result);print(json.dumps(result),flush=True)
 code=p.wait()
report={'results':results,'exit_code':code,'status':'passed' if code==0 and len(results)==len(requests) and all(x.get('ok') for x in results) else 'failed'}
import numpy as np,soundfile as sf
original=T/'natural-tests/6109c30f000219bb/v1-f0-auto/natural-source-to-mama-mire.wav'
a,rate=sf.read(original)
report['reviewed_trial_sha256']=hashlib.sha256(original.read_bytes()).hexdigest()
report['comparison']=[]
for req in requests:
 path=Path(req['output_path'])
 if not path.exists():continue
 b,br=sf.read(path)
 report['comparison'].append({'file':str(path),'sample_rate':br,'duration':len(b)/br,'finite':bool(np.isfinite(b).all()),'peak':float(abs(b).max()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'exact_pcm_match':rate==br and np.array_equal(a,b),'waveform_correlation':float(np.corrcoef(a,b)[0,1]) if a.shape==b.shape else None})
(B/'final-packaged-worker-results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
raise SystemExit(report['status']!='passed')
