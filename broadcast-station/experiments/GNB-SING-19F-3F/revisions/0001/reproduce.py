"""Owner-run 10-second NUS development capture; no reference, decoder, or GPU."""
import hashlib,importlib.util,json,os,sys,time,traceback,types
from pathlib import Path
import numpy as np
OUT=Path.cwd();SOURCE_SHA='592dc532a3e26bad9aa3bec699b78dd0da54072f185478a16b496ecf85352e79'
INPUT_MANIFEST_SHA='fdc2292e9ae000a86da10700bbaf59213160f49435407c36e1c32161438855b4'
AUDIO_SHA='ddc8a7ac700593fc086f2868436be152fa206bbf2b9070651d3441933d6d9902'
RIGHTS_SHA='537353d06955cc194e8dd130d243782b560b7602330d0d38a76b01b38ad66f0c'
ASSETS={'mtl':('checkpoint_MTL','0294e60369ed9ebae22e3041c2261f6a3cedad03c556bf9dd2abf7d081718a69'),'bdr':('checkpoint_BDR','7d0a321a8283c49e98d5e41b3fc7192ef7de68a6c1cb67ffe144a768605d4f0e')}
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,obj):(OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def main():
 import soundfile as sf,torch,torchaudio
 assert torch.__version__=='2.10.0+rocm7.1' and torchaudio.__version__=='2.10.0+rocm7.1'
 assert not torch.cuda.is_initialized()
 rights_path=Path(os.environ['GNB_17C_EVIDENCE'])/'rights-review.json';assert sha(rights_path)==RIGHTS_SHA
 rights=json.loads(rights_path.read_text());assert rights['research_only_data'] and rights['owner_authorized_research_test'] and not rights['raw_redistribution']
 manifest=Path(os.environ['GNB_17D_EVIDENCE'])/'private-inference-inputs.json';assert sha(manifest)==INPUT_MANIFEST_SHA
 rows=json.loads(manifest.read_text());row=next(r for r in rows if r['recording']=='JLEE_05');assert row['audio_sha256']==AUDIO_SHA
 path=Path(row['audio_path']);assert sha(path)==AUDIO_SHA
 info=sf.info(path);assert info.samplerate==44100 and info.channels==1 and info.frames>441000
 pcm,sr=sf.read(path,frames=441000,dtype='float32',always_2d=False);assert sr==44100 and pcm.shape==(441000,) and np.isfinite(pcm).all()
 source=Path(os.environ['GNB_3A_EVIDENCE'])/'private-upstream-source/model.py';assert sha(source)==SOURCE_SHA
 prior=sys.modules.get('utils');stub=types.ModuleType('utils')
 def unavailable(*args,**kwargs):raise RuntimeError('G2P outside this bounded capture')
 stub.notes_to_pc=unavailable;sys.modules['utils']=stub
 try:
  spec=importlib.util.spec_from_file_location('pinned_joint_pitch_model',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 finally:
  if prior is None:sys.modules.pop('utils',None)
  else:sys.modules['utils']=prior
 with torch.inference_mode():
  waveform=torchaudio.functional.resample(torch.from_numpy(pcm.copy()).cpu(),44100,22050)
  assert waveform.ndim==1 and waveform.numel()==220500 and bool(torch.isfinite(waveform).all())
  mel=module.train_audio_transforms(waveform);assert mel.ndim==2 and mel.shape[0]==128 and bool(torch.isfinite(mel).all())
  x=mel.unsqueeze(0).unsqueeze(0).cpu();outputs={};private={}
  for name,(filename,digest) in ASSETS.items():
   archive=Path(os.environ['GNB_3B_EVIDENCE'])/'private-extracted-models'/(filename+'.npz');assert sha(archive)==digest
   with np.load(archive,allow_pickle=False) as z:state={k:torch.from_numpy(z[k].copy()).cpu() for k in z.files}
   model=module.AcousticModel(1,256,(41,47),32) if name=='mtl' else module.BoundaryDetection(1,32,1,32)
   model=model.cpu().eval();model.load_state_dict(state,strict=True);assert all(p.device.type=='cpu' for p in model.parameters())
   t=time.monotonic();y=model(x);elapsed=time.monotonic()-t
   assert y.ndim==(4 if name=='mtl' else 3) and y.shape[0]==1 and y.shape[1]==mel.shape[1]//3 and bool(torch.isfinite(y).all())
   if name=='mtl':
    assert tuple(y.shape[2:])==(41,47)
    joint=y.squeeze(0).cpu().numpy().astype('<f4',copy=True);phone=torch.sum(y,dim=3).squeeze(0).cpu().numpy().astype('<f4',copy=True);private['mtl_joint_logits']=joint;private['mtl_phone_logits']=phone
   else:
    assert y.shape[2]==1;private['bdr_sigmoid']=y.squeeze(0).squeeze(-1).cpu().numpy().astype('<f4',copy=True)
   outputs[name]={'frames':int(y.shape[1]),'finite':True,'elapsed_seconds':elapsed,'checkpoint_npz_sha256':digest}
   del model,state,y
  assert outputs['mtl']['frames']==outputs['bdr']['frames']
  archive=OUT/'private-emissions.npz';np.savez_compressed(archive,**private)
  with np.load(archive,allow_pickle=False) as z:
   assert set(z.files)==set(private)
   for k,v in private.items():assert np.array_equal(z[k],v)
 assert not torch.cuda.is_initialized()
 save('results.json',{'experiment':'GNB-SING-19F-3F','complete':True,'recording':'JLEE_05','source_audio_sha256':AUDIO_SHA,'source_seconds_start':0,'source_seconds_duration':10,'source_sample_rate':44100,'model_sample_rate':22050,'resampled_pcm_sha256':hashlib.sha256(waveform.numpy().astype('<f4').tobytes()).hexdigest(),'mel_frames':int(mel.shape[1]),'outputs':outputs,'private_emissions_sha256':sha(archive),'reference_opened':False,'decoder_run':False,'blind_recognition':False,'GPU_used':False,'raw_audio_or_logits_published':False,'limitations':['Bounded development excerpt, not full-recording context or independent holdout.','Output frames and scores do not establish physical endpoint accuracy or lyric recognition.','Resampling uses pinned explicit torchaudio call, not established upstream librosa numerical parity.','Checkpoint deployment rights and full upstream dependency path remain unqualified.'],'ai_assistance':'ChatGPT'})
 save('status.json',{'scientific_status':'executed'})
if __name__=='__main__':
 try:main()
 except BaseException:
  save('status.json',{'scientific_status':'failed'});(OUT/'private-error.log').write_text(traceback.format_exc());raise
