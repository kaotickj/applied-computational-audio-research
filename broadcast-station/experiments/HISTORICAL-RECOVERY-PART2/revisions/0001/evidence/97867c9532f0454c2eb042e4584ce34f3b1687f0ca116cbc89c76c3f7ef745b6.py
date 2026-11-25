import os, sys, json, time, random, hashlib, fcntl, traceback, threading, glob, faulthandler
import resource
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
faulthandler.enable()
faulthandler.dump_traceback_later(120, repeat=True)
from pathlib import Path
from types import SimpleNamespace
B=Path(__file__).resolve().parent; R=B/'seed-vc'; os.chdir(R); sys.path.insert(0,str(R))
mode=sys.argv[1]; O=B/'outputs'/mode; O.mkdir(parents=True,exist_ok=True)
os.environ.update(HF_HOME=str(B/'cache/hf'),HF_HUB_CACHE=str(R/'checkpoints'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(B/'cache'),NUMBA_CACHE_DIR=str(B/'cache/numba'),MPLCONFIGDIR=str(B/'cache/matplotlib'),MIOPEN_USER_DB_PATH=str(B/'cache/miopen-db'),MIOPEN_CUSTOM_CACHE_DIR=str(B/'cache/miopen'))
for x in ['numba','matplotlib','miopen-db','miopen']:(B/'cache'/x).mkdir(parents=True,exist_ok=True)
import numpy as np, torch, torchaudio, soundfile as sf
assert torch.cuda.is_available(), 'GPU unavailable: no CPU fallback permitted'
lock=open('/run/lock/gnb-ai-gpu.lock','r+')
start=time.monotonic()
while True:
 try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); break
 except BlockingIOError:
  if time.monotonic()-start>600: raise RuntimeError('Cooperative GPU lock stayed busy for 600 seconds')
  time.sleep(1)
stop=threading.Event();telemetry=[]
def monitor():
 paths=glob.glob('/sys/class/drm/card*/device/gpu_busy_percent')+glob.glob('/sys/class/drm/card*/device/hwmon/hwmon*/temp*_input')+glob.glob('/sys/class/drm/card*/device/hwmon/hwmon*/power1_average')
 while not stop.wait(0.5):
  row={'elapsed':time.monotonic()-start}
  for p in paths:
   try:row[p]=int(Path(p).read_text().strip())
   except OSError:pass
  telemetry.append(row)
threading.Thread(target=monitor,daemon=True).start()
report={'mode':mode,'status':'running','torch':torch.__version__,'hip':torch.version.hip,'device':torch.cuda.get_device_name(0),'gpu_settings_changed':False,'microphone_accessed':False,'network_inference':False,'runs':[],'settings':{'diffusion_steps':30,'length_adjust':1.0,'seed':1709,'cfg':0.7}}
def persist(): (O/'benchmark.json').write_text(json.dumps(report,indent=2))
try:
 if mode=='v1-f0-auto':
  import inference as model
  original_loader=model.load_models; cached=[]
  def cached_loader(args):
   if not cached:cached.extend(original_loader(args))
   return cached
  model.load_models=cached_loader
  # Torchaudio 2.10 save requires TorchCodec; equivalent PCM16 output using SoundFile avoids that unrelated dependency.
  def save_soundfile(uri,src,sample_rate,**kwargs):sf.write(str(uri),src.detach().cpu().numpy().T,sample_rate,subtype='PCM_16')
  model.torchaudio.save=save_soundfile
  report['compatibility']=['Only output writer switched from torchaudio.save to soundfile PCM16; model inference remains upstream.','load_models result retained in memory for warm comparisons.']
  report['settings'].update(f0_condition=True,auto_f0_adjust=True,semi_tone_shift=0,fp16=True)
 else:
  import inference_v2 as model
  report['settings'].update(convert_style=False,anonymization_only=False,compile=False,style_encoder_precision='float32 for ROCm compatibility')
  report['compatibility']=['Materialize CPU parameters and buffers before GPU transfer, verified exact equality.','CAMPPlus style encoder in float32 to avoid observed ROCm FP16 convolution segfault; content and diffusion remain FP16 autocast.']
 for i,(speaker,name) in enumerate([('mama-mire','low'),('mama-mire','low'),('mama-mire','normal'),('mama-mire','high'),('mama-mire','paused'),('johnny-boom-boom','low'),('johnny-boom-boom','high')]):
  source=B/'fixtures'/f'source-{name}.wav'; target=B/'fixtures'/f'reference-{speaker}-10s.wav'
  tag=f'{i+1:02d}-{speaker}-{name}'+('-cold' if i==0 else '-warm')
  out=O/(tag+'.wav'); rundir=O/tag;rundir.mkdir(exist_ok=True)
  args=SimpleNamespace(source=str(source),target=str(target),output=str(rundir),diffusion_steps=30,length_adjust=1.0,inference_cfg_rate=0.7,f0_condition=True,auto_f0_adjust=True,semi_tone_shift=0,checkpoint=None,config=None,fp16=True,intelligibility_cfg_rate=0.7,similarity_cfg_rate=0.7,top_p=0.9,temperature=1.0,repetition_penalty=1.0,convert_style=False,anonymization_only=False,ar_checkpoint_path=None,cfm_checkpoint_path=None,compile=False)
  random.seed(1709); np.random.seed(1709); torch.manual_seed(1709); torch.cuda.manual_seed_all(1709)
  torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
  print('START',tag,flush=True)
  if mode=='v1-f0-auto':
   model.main(args); generated=list(rundir.glob('*.wav')); assert len(generated)==1; data,sr=sf.read(generated[0]);sf.write(out,data,sr,subtype='PCM_16')
  else:
   sr,data=model.convert_voice_v2(str(source),str(target),args);sf.write(out,data,sr,subtype='PCM_16')
  torch.cuda.synchronize();elapsed=time.perf_counter()-t
  data,sr=sf.read(out); info=sf.info(source)
  row={'tag':tag,'source':str(source),'reference':str(target),'output':str(out),'elapsed_seconds':elapsed,'source_seconds':info.duration,'output_seconds':len(data)/sr,'sample_rate':sr,'realtime_factor':elapsed/info.duration,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,'finite':bool(np.isfinite(data).all()),'clipped_samples':int(np.sum(np.abs(data)>=.9999)),'peak':float(np.max(np.abs(data))),'sha256':hashlib.sha256(out.read_bytes()).hexdigest()}
  report['runs'].append(row);persist();print('RESULT',json.dumps(row),flush=True)
 report['status']='completed'
except BaseException as e:
 report['status']='failed';report['error']=repr(e);traceback.print_exc();raise
finally:
 faulthandler.cancel_dump_traceback_later();stop.set();report['telemetry_samples']=len(telemetry);persist();(O/'telemetry.json').write_text(json.dumps(telemetry));fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
