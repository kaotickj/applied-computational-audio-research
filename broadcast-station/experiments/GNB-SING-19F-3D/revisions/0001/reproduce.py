"""Private, CPU-only synthetic checkpoint forward. No audio or GPU use."""
import hashlib, importlib.util, json, os, sys, time, traceback, types
from pathlib import Path
import numpy as np

OUT=Path.cwd()
SOURCE_SHA='592dc532a3e26bad9aa3bec699b78dd0da54072f185478a16b496ecf85352e79'
ASSETS={
 'baseline':('checkpoint_Baseline','11e7703742c8087c7b89892027661f3469c0d260a3b89df1147748f87347933d',(1,8,41)),
 'mtl':('checkpoint_MTL','0294e60369ed9ebae22e3041c2261f6a3cedad03c556bf9dd2abf7d081718a69',(1,8,41,47)),
 'bdr':('checkpoint_BDR','7d0a321a8283c49e98d5e41b3fc7192ef7de68a6c1cb67ffe144a768605d4f0e',(1,8,1)),
}
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def main():
 import torch,torchaudio
 assert torch.__version__=='2.10.0+rocm7.1' and torchaudio.__version__=='2.10.0+rocm7.1'
 assert not torch.cuda.is_initialized()
 root=Path(os.environ['GNB_3A_EVIDENCE']);archive=Path(os.environ['GNB_3B_EVIDENCE'])/'private-extracted-models'
 source=root/'private-upstream-source/model.py';assert sha(source)==SOURCE_SHA
 # The pinned source imports utils, which constructs unavailable G2P at import time.
 # Its forward methods do not call notes_to_pc; the stub fails if unexpectedly used.
 prior=sys.modules.get('utils');stub=types.ModuleType('utils')
 def unavailable(*args,**kwargs):raise RuntimeError('G2P is outside this qualification')
 stub.notes_to_pc=unavailable;sys.modules['utils']=stub
 try:
  spec=importlib.util.spec_from_file_location('pinned_joint_pitch_model',source)
  module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 finally:
  if prior is None:sys.modules.pop('utils',None)
  else:sys.modules['utils']=prior
 cases=[];x=torch.zeros((1,1,128,24),dtype=torch.float32,device='cpu')
 with torch.inference_mode():
  for name,(filename,digest,expected) in ASSETS.items():
   path=archive/(filename+'.npz');assert sha(path)==digest
   with np.load(path,allow_pickle=False) as stored:
    state={key:torch.from_numpy(stored[key].copy()).cpu() for key in stored.files}
   if name=='baseline':model=module.AcousticModel(1,256,41,32)
   elif name=='mtl':model=module.AcousticModel(1,256,(41,47),32)
   else:model=module.BoundaryDetection(1,32,1,32)
   model=model.cpu().eval();model.load_state_dict(state,strict=True)
   assert all(p.device.type=='cpu' for p in model.parameters())
   start=time.monotonic();y=model(x);elapsed=time.monotonic()-start
   assert tuple(y.shape)==expected and bool(torch.isfinite(y).all())
   cases.append({'model':name,'output_shape':list(y.shape),'parameter_count':sum(p.numel() for p in model.parameters()),'finite':True,'elapsed_seconds':elapsed,'checkpoint_npz_sha256':digest,'output_min':float(y.min()),'output_max':float(y.max())})
   del model,state,y
 assert not torch.cuda.is_initialized()
 save('results.json',{'experiment':'GNB-SING-19F-3D','complete':True,'scope':'CPU synthetic forward with exact private extracted checkpoints','source_sha256':SOURCE_SHA,'cases':cases,'strict_state_load':True,'GPU_used':False,'audio_read':False,'recording_inference':False,'private_weights_published':False,'limitations':['Tiny synthetic CPU forward does not establish singing alignment, native timing, full dependency path, operational deployment rights, independent validation or production readiness.','Pinned source utils import was isolated from its G2P initializer.'],'ai_assistance':'ChatGPT'})
 save('status.json',{'scientific_status':'executed'})
if __name__=='__main__':
 try:main()
 except BaseException:
  save('status.json',{'scientific_status':'failed'});(OUT/'private-error.log').write_text(traceback.format_exc());raise
