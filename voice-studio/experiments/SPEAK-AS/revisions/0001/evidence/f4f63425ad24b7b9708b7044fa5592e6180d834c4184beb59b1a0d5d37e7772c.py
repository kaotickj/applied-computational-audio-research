import json,sys,time,random,hashlib,shutil,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent
ROOT=B.parents[1]
sys.path.insert(0,str(ROOT/'voice-studio/src/chatterbox_studio'))
from warm_worker import offline,Session
offline()
import torch,numpy as np,soundfile as sf
cfg=json.loads((ROOT/'staged-launchers-v2/speak-as.json').read_text())
session=Session();report={'runs':[],'status':'running'}
source=ROOT/'evidence/warm-benchmark/asr-input.wav'
reference=Path('/home/kaotickj/.local/share/PlaguedAI/voices/Mama_Mire_DJ_Approved.wav')
report['original_reference_sha256']=hashlib.sha256(reference.read_bytes()).hexdigest()
req=dict(engine='index25',device='cuda',repo=cfg['index_repo'],text='This is a short local test.',voice_path=str(reference),emotion_audio_path=str(source),language='en',speed=1.0)
def save(): (B/'runtime-result.json').write_text(json.dumps(report,indent=2)+'\n')
def run(name,seconds,voice=None):
 req.update(reference_seconds=seconds,output_path=str(B/(name+'.wav')))
 if voice: req['voice_path']=str(voice)
 torch.manual_seed(42);random.seed(42);np.random.seed(42)
 t=time.monotonic();result=session(req)
 y,sr=sf.read(req['output_path'])
 result.update(name=name,wall_seconds=time.monotonic()-t,duration_seconds=len(y)/sr,finite=bool(np.isfinite(y).all()),clipped_samples=int((np.abs(y)>=1).sum()),sha256=hashlib.sha256(Path(req['output_path']).read_bytes()).hexdigest())
 report['runs'].append(result);save();print(json.dumps(result),flush=True)
 return result
try:
 a=run('fast-cold',5);b=run('fast-warm',5);c=run('full-warm',0);d=run('fast-again',5)
 assert a['reference_seconds']==5 and not a['reference_note']
 assert b['warm'] and d['warm'] and c['reference_seconds']==0
 assert a['sha256']==b['sha256']==d['sha256'],'Fast setting not stable across cold/warm/full toggle'
 old=ROOT/'evidence/gpu-short-reference-repeat-20261111/short-5s-repeat.wav'
 report['matches_user_heard_sample']=hashlib.sha256(old.read_bytes()).hexdigest()==b['sha256']
 copy=B/'temporary-reference.wav';shutil.copy2(reference,copy)
 e=run('new-path-fast',5,copy)
 assert e['sha256']==b['sha256'],'New reference path changes equivalent input'
 copy.write_bytes(reference.read_bytes())
 f=run('same-path-replaced-fast',5,copy)
 assert f['sha256']==b['sha256'],'Same path refresh changed equivalent input'
 copy.unlink()
 report['reference_unchanged']=hashlib.sha256(reference.read_bytes()).hexdigest()==report['original_reference_sha256']
 assert report['reference_unchanged']
 report['status']='passed'
except BaseException as exc:
 report.update(status='failed',error=repr(exc));raise
finally:
 session.release();save()
