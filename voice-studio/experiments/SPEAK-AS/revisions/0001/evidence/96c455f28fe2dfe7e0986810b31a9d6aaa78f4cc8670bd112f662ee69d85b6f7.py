import os,sys,time,json,faulthandler
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
ROOT=Path(__file__).resolve().parents[3];B=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'voice-studio/src/chatterbox_studio'))
from warm_worker import offline
offline();faulthandler.dump_traceback_later(60,repeat=True)
import torch
# Fail closed if any code attempts to initialize GPU execution.
def forbidden(*args,**kwargs):raise RuntimeError('GPU initialization prohibited in CPU-only probe')
torch.cuda._lazy_init=forbidden
torch.set_num_threads(2)
from transformers import Wav2Vec2BertModel
start=time.monotonic();model=Wav2Vec2BertModel.from_pretrained('/srv/ai/models/index-tts/2.5/hf_cache/w2v-bert-2.0',local_files_only=True)
assert all(p.device.type=='cpu' for p in model.parameters())
def mapping(t):
 ptr=t.data_ptr()
 for line in Path('/proc/self/maps').read_text().splitlines():
  a,b=[int(x,16) for x in line.split()[0].split('-')]
  if a<=ptr<b:return line
 return None
parameters=list(model.named_parameters());first=parameters[0]
record={'torch':torch.__version__,'cpu_only':True,'model_load_seconds':time.monotonic()-start,'parameter_count':len(parameters),'parameter_bytes':sum(p.numel()*p.element_size() for _,p in parameters),'first_parameter':first[0],'first_mapping_before':mapping(first[1]),'all_cpu':True}
# Incrementally validate exact values against the still-live original tensor.
count=0;total=0
@torch.no_grad()
def copy_exact(t):
 global count,total
 if t.device.type!='cpu':raise RuntimeError('Unexpected non-CPU tensor')
 result=t.clone()
 assert torch.equal(t,result), 'Value mismatch'
 assert t.dtype==result.dtype and t.shape==result.shape
 assert t.data_ptr()!=result.data_ptr() or not t.numel()
 count+=1;total+=t.numel()*t.element_size();return result
began=time.monotonic();model._apply(copy_exact)
record.update(copy_seconds=time.monotonic()-began,copied_tensor_count=count,copied_bytes=total,first_mapping_after=mapping(next(model.parameters())),all_values_equal=True,total_seconds=time.monotonic()-start)
faulthandler.cancel_dump_traceback_later();(B/'result.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2),flush=True)
