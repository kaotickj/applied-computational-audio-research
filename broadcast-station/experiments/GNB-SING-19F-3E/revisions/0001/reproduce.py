"""CPU-only synthetic waveform to pinned MTL/BDR heads; no recordings."""
import hashlib,importlib.util,json,math,os,sys,time,traceback,types
from pathlib import Path
import numpy as np
OUT=Path.cwd()
SOURCE_SHA='592dc532a3e26bad9aa3bec699b78dd0da54072f185478a16b496ecf85352e79'
ASSETS={'mtl':('checkpoint_MTL','0294e60369ed9ebae22e3041c2261f6a3cedad03c556bf9dd2abf7d081718a69'), 'bdr':('checkpoint_BDR','7d0a321a8283c49e98d5e41b3fc7192ef7de68a6c1cb67ffe144a768605d4f0e')}
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,obj):(OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def main():
 import torch,torchaudio
 assert torch.__version__=='2.10.0+rocm7.1' and torchaudio.__version__=='2.10.0+rocm7.1'
 assert not torch.cuda.is_initialized()
 source=Path(os.environ['GNB_3A_EVIDENCE'])/'private-upstream-source/model.py';assert sha(source)==SOURCE_SHA
 assets=Path(os.environ['GNB_3B_EVIDENCE'])/'private-extracted-models'
 old=sys.modules.get('utils');stub=types.ModuleType('utils')
 def unavailable(*args,**kwargs):raise RuntimeError('G2P outside this bounded test')
 stub.notes_to_pc=unavailable;sys.modules['utils']=stub
 try:
  spec=importlib.util.spec_from_file_location('pinned_joint_pitch_model',source)
  module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 finally:
  if old is None:sys.modules.pop('utils',None)
  else:sys.modules['utils']=old
 models={}
 for name,(file,digest) in ASSETS.items():
  archive=assets/(file+'.npz');assert sha(archive)==digest
  with np.load(archive,allow_pickle=False) as z:state={k:torch.from_numpy(z[k].copy()).cpu() for k in z.files}
  model=module.AcousticModel(1,256,(41,47),32) if name=='mtl' else module.BoundaryDetection(1,32,1,32)
  model=model.cpu().eval();model.load_state_dict(state,strict=True)
  assert all(p.device.type=='cpu' for p in model.parameters());models[name]=model
 sr=22050;hop=256;resolution=3*hop/sr;cases=[]
 with torch.inference_mode():
  for seconds in (1,2):
   samples=sr*seconds;t=torch.arange(samples,dtype=torch.float32)/sr
   waveform=0.05*torch.sin(2*math.pi*220*t)
   waveform[samples//4]+=0.5;waveform[3*samples//4]+=0.5
   mel=module.train_audio_transforms(waveform)
   assert mel.ndim==2 and mel.shape[0]==128 and bool(torch.isfinite(mel).all())
   x=mel.unsqueeze(0).unsqueeze(0).cpu();outputs={}
   for name,model in models.items():
    start=time.monotonic();y=model(x);elapsed=time.monotonic()-start
    expected=(1,mel.shape[1]//3,41,47) if name=='mtl' else (1,mel.shape[1]//3,1)
    assert tuple(y.shape)==expected and bool(torch.isfinite(y).all())
    outputs[name]={'shape':list(y.shape),'finite':True,'elapsed_seconds':elapsed}
   trim=int((samples/sr)//resolution)
   assert trim<=outputs['mtl']['shape'][1]
   cases.append({'duration_seconds':seconds,'samples':samples,'mel_frames':int(mel.shape[1]),'model_frames':outputs['mtl']['shape'][1],'upstream_nominal_trim_frames':trim,'outputs':outputs})
 assert not torch.cuda.is_initialized()
 save('results.json',{'experiment':'GNB-SING-19F-3E','complete':True,'scope':'Owner-run CPU synthetic waveform transform and checkpoint forward','source_sha256':SOURCE_SHA,'sample_rate_hz':sr,'inferred_default_mel_hop_samples':hop,'upstream_nominal_resolution_seconds':resolution,'cases':cases,'strict_checkpoint_load':True,'audio_recordings_read':False,'GPU_used':False,'decoder_run':False,'private_outputs_published':False,'limitations':['Frame counts and upstream nominal resolution do not prove absolute physical frame centers or timing accuracy.','Synthetic tones/impulses are not singing performance evidence.','Full upstream G2P and checkpoint deployment rights remain unqualified.'],'ai_assistance':'ChatGPT'})
 save('status.json',{'scientific_status':'executed'})
if __name__=='__main__':
 try:main()
 except BaseException:
  save('status.json',{'scientific_status':'failed'});(OUT/'private-error.log').write_text(traceback.format_exc());raise
