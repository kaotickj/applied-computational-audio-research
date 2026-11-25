"""One existing-weight Chatterbox GPU qualification, never a model download."""
import os,sys,json,time,hashlib,traceback,fcntl,resource,faulthandler
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
faulthandler.enable(all_threads=True)
sys.path[:0]=[str(ROOT/'stable-source/src'),str(ROOT.parent/'voice-studio-rocm-probe/overlay')]
sys.path.append('/opt/gnb-reading-voice/lib/python3.13/site-packages')
RESULT=ROOT/'result.json'
r={'status':'starting','text':'The next train leaves at nine oh five a.m.','source_commit':'a3cbb1353b67113a161357f45a4df8de134eb426','model':'english','models_downloaded':False,'settings_changed':False}
def save():RESULT.write_text(json.dumps(r,indent=2)+'\n')
save();start=time.monotonic()
try:
 assert not os.environ.get('HSA_OVERRIDE_GFX_VERSION'),'hardware override forbidden'
 lock=open('/run/lock/gnb-ai-gpu.lock','r+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 r['gpu_lock']='held exclusively, nonblocking';save()
 import torch
 # This runtime crashes compiling MIOpen convolutions and rocFFT transforms.
 # Native GPU convolution + direct GPU DFT avoid both compiler paths.
 torch.backends.cudnn.enabled=False
 torch.set_num_threads(6);torch.set_num_interop_threads(1)
 assert torch.version.hip and torch.cuda.is_available(),'HIP GPU unavailable'
 props=torch.cuda.get_device_properties(0)
 r['backend']={'torch':torch.__version__,'hip':torch.version.hip,'device':torch.cuda.get_device_name(0),'ordinal':0,'total_memory':props.total_memory,'gcn_arch':getattr(props,'gcnArchName',None),'hardware_override':None}
 gpu=Path('/sys/class/drm/renderD128/device')
 r['backend']['physical_pci']=str(gpu.resolve().name)
 r['backend']['pci_vendor']=(gpu/'vendor').read_text().strip()
 r['backend']['pci_device']=(gpu/'device').read_text().strip()
 r['backend']['device_count']=torch.cuda.device_count()
 r['backend']['miopen_enabled']=torch.backends.cudnn.enabled
 assert r['backend']['pci_vendor']=='0x1002' and r['backend']['pci_device']=='0x7480','Unexpected physical PCI identity'
 assert torch.cuda.device_count()==1 and str(r['backend']['gcn_arch']).startswith('gfx1102') and props.total_memory==int((gpu/'mem_info_vram_total').read_text()),'Ambiguous GPU/architecture/VRAM identity'
 torch.cuda.set_per_process_memory_fraction(min(.75,12*1024**3/props.total_memory),0)
 torch.manual_seed(1234);torch.cuda.manual_seed_all(1234);torch.cuda.reset_peak_memory_stats(0)
 from chatterbox.tts import ChatterboxTTS
 from chatterbox_studio.engine import Engine
 from chatterbox_studio.jobs import NarrationJob
 weights=Path('/home/kaotickj/.local/share/PlaguedAI/models/chatterbox/english')
 required=['ve.safetensors','t3_cfg.safetensors','s3gen.safetensors','tokenizer.json','conds.pt']
 assert all((weights/f).is_file() and (weights/f).stat().st_size>0 for f in required),'Incomplete existing weights'
 r['weights']={'path':str(weights),'files':{f:(weights/f).stat().st_size for f in required}}
 hits={};parameters={};handles=[]
 def tensors(x):
  if isinstance(x,torch.Tensor):yield x
  elif isinstance(x,(list,tuple)):
   for y in x:yield from tensors(y)
  elif isinstance(x,dict):
   for y in x.values():yield from tensors(y)
 def loader(model,device):
  assert model=='english' and device=='cuda'
  r['status']='loading_existing_weights_on_gpu';save();loaded=ChatterboxTTS.from_local(weights,device='cuda')
  from chatterbox_studio.rocm_fft import install_rocm_fft_compat
  r['fft_compatibility']=install_rocm_fft_compat(loaded)
  r['fft_gpu_evidence']={}
  target=loaded.s3gen.mel2wav
  for method in ['_stft','_istft']:
   original=getattr(target,method)
   def transform(*args,_method=method,_original=original,**kwargs):
    result=_original(*args,**kwargs)
    outputs=list(tensors(result));assert outputs and all(x.device.type=='cuda' for x in outputs),'FFT left GPU'
    if _method not in r['fft_gpu_evidence']:
     r['fft_gpu_evidence'][_method]=[{'device':str(x.device),'shape':list(x.shape)} for x in outputs];save()
    return result
   setattr(target,method,transform)
  for component in ['t3','s3gen','ve']:
   obj=getattr(loaded,component);counts=Counter(str(p.device) for p in obj.parameters())
   parameters[component]=dict(counts);assert counts and all(k=='cuda:0' for k in counts),'CPU parameter fallback: '+component
   def hook(module,inputs,output,component=component):
    if component in hits:return
    for x in list(tensors(inputs))+list(tensors(output)):
     if x.device.type=='cuda':
      hits[component]={'device':str(x.device),'shape':list(x.shape),'module':type(module).__name__}
      r['gpu_forward_evidence']=dict(hits);save();break
   for sub in obj.modules():
    if not list(sub.children()):handles.append(sub.register_forward_hook(hook))
  r['gpu_parameters']=parameters;r['status']='generating';save();return loaded
 def report(msg):
  print(msg,flush=True)
 def progress(done,total):r['progress']=[done,total];save()
 job=NarrationJob.new(text=r['text'],model='english',device='cuda',language='en',voice_path='',voice_id='',output_path=str(ROOT/'chatterbox-original-gpu.wav'),profile='natural_narration',max_chars=220,pause_ms=180)
 r['job']=job.as_json();save();path=Engine(model_loader=loader).render(job,report,progress,lambda:False)
 assert 't3' in hits and 's3gen' in hits,'Missing actual GPU forward evidence'
 torch.cuda.synchronize()
 import soundfile as sf
 info=sf.info(str(path));assert info.frames>0 and info.samplerate==24000
 r.update(status='passed_real_gpu_synthesis',gpu_forward_evidence=hits,peak_gpu_allocated=torch.cuda.max_memory_allocated(0),peak_gpu_reserved=torch.cuda.max_memory_reserved(0),elapsed_seconds=time.monotonic()-start,wav={'path':str(path),'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),'frames':info.frames,'sample_rate':info.samplerate,'duration_seconds':info.duration},listening_acceptance=False)
 save()
except BaseException as e:
 r.update(status='failed',error=repr(e),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-start);save();raise
finally:
 try:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
 except NameError:pass
