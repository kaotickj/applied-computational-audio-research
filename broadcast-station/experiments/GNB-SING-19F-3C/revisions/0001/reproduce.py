import hashlib,importlib.util,json,os,sys,time,traceback,types
from pathlib import Path
OUT=Path.cwd()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 import torch,torchaudio
 source=Path(os.environ['GNB_3A_EVIDENCE'])/'private-upstream-source/model.py'
 assert sha(source)=='592dc532a3e26bad9aa3bec699b78dd0da54072f185478a16b496ecf85352e79'
 # Isolate unrelated G2P initialization; the forward methods do not call notes_to_pc.
 previous=sys.modules.get('utils');stub=types.ModuleType('utils')
 def unavailable(*args,**kwargs):raise RuntimeError('G2P path intentionally not qualified')
 stub.notes_to_pc=unavailable;sys.modules['utils']=stub
 try:
  spec=importlib.util.spec_from_file_location('pinned_joint_pitch_model',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 finally:
  if previous is None:sys.modules.pop('utils',None)
  else:sys.modules['utils']=previous
 x=torch.zeros((1,1,128,24),dtype=torch.float32)
 cases=[]
 with torch.inference_mode():
  for name,cls,args,expected in [('baseline',module.AcousticModel,(1,256,41,32),(1,8,41)),('mtl',module.AcousticModel,(1,256,(41,47),32),(1,8,41,47)),('bdr',module.BoundaryDetection,(1,32,1,32),(1,8,1))]:
   t=time.monotonic();model=cls(*args).cpu().eval();y=model(x)
   assert tuple(y.shape)==expected and bool(torch.isfinite(y).all())
   cases.append({'model':name,'output_shape':list(y.shape),'finite':True,'seconds':time.monotonic()-t,'parameters':sum(p.numel() for p in model.parameters())})
 save('results.json',{'experiment':'GNB-SING-19F-3C','complete':True,'scope':'CPU synthetic architecture forward only, random weights','pinned_source_sha256':sha(source),'runtime':{'torch':torch.__version__,'torchaudio':torchaudio.__version__},'cases':cases,'checkpoint_weights_loaded':False,'audio_read':False,'gpu_used':False,'recording_inference':False,'G2P_isolated':True,'limitations':['Upstream full import path is unavailable because g2p_en is absent; synthetic forward uses an isolated utils stub.','Random-weight output shapes do not qualify checkpoint parity, operational rights, native timing, acoustic accuracy, or production behavior.'],'ai_assistance':'ChatGPT'});save('status.json',{'scientific_status':'executed'})
if __name__=='__main__':
 try:main()
 except BaseException:
  save('status.json',{'scientific_status':'failed'});(OUT/'private-error.log').write_text(traceback.format_exc());raise
