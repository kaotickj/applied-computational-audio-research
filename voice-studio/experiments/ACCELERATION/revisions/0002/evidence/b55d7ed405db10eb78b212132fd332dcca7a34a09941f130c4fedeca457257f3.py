import os,sys,json,time,hashlib,traceback,resource
from pathlib import Path
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'voice-studio-qualification/src'))
from chatterbox_studio.engine import Engine
from chatterbox_studio.jobs import NarrationJob
OUT=BASE/'full-route';OUT.mkdir(mode=0o700,exist_ok=True)
assert not (OUT/'result.json').exists(),'Inspect prior result before repeat'
r={'stage':'starting','host_torch_imported':'torch' in sys.modules,'model':'turbo','reference':'Mama Mire','settings_changed':False}
def save():(OUT/'result.json').write_text(json.dumps(r,indent=2)+'\n')
save();start=time.monotonic()
try:
 import soundfile as sf,numpy as np
 source=BASE.parent/'voice-studio-qualification'
 r['source_hashes']={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source/'src/chatterbox_studio'/n for n in ['engine.py','jobs.py','rocm.py','rocm_child.py','rocm_fft.py']]}
 ref=Path('/home/kaotickj/.local/share/PlaguedAI/voices/Mama_Mire_DJ_Approved.wav');ref_sha=hashlib.file_digest(ref.open('rb'),'sha256').hexdigest()
 job=NarrationJob.new(text='The next train leaves at 9:05 a.m.',model='turbo',device='rocm',language='en',voice_path=str(ref),voice_id='9f21b84b306943469b2c36c14513aaaa',output_path=str(OUT/'turbo-mama-mire-gpu.wav'),rocm_python='/opt/gnb-reading-voice/bin/python',rocm_overlay=str(BASE.parent/'voice-studio-rocm-probe/overlay'),rocm_gpu_lock='/run/lock/gnb-ai-gpu.lock')
 r['job']=job.as_json();save()
 audio=Engine().render(job,lambda m:print(m,flush=True),lambda n,t:print(f'Progress {n}/{t}',flush=True),lambda:False)
 data,sr=sf.read(audio);info=sf.info(audio);meta=json.loads(audio.with_suffix('.json').read_text())
 assert info.frames>0 and np.isfinite(data).all()
 assert meta['device_used']=='rocm' and meta['runtime']['actual_backend']=='rocm' and meta['runtime']['cpu_fallback'] is False
 assert 'torch' not in sys.modules,'Parent CPU app imported Torch for external route'
 assert hashlib.file_digest(ref.open('rb'),'sha256').hexdigest()==ref_sha
 r.update(stage='passed_full_app_engine_route',elapsed_seconds=time.monotonic()-start,host_torch_imported=False,wav={'path':str(audio),'sha256':hashlib.file_digest(audio.open('rb'),'sha256').hexdigest(),'duration_seconds':info.duration,'frames':info.frames,'sample_rate':sr,'peak_abs':float(np.max(np.abs(data))),'finite':True},runtime=meta['runtime'],reference_unchanged=True)
 save();print(json.dumps(r,indent=2))
except BaseException as e:
 r.update(stage='failed',error=repr(e),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-start);save();raise
