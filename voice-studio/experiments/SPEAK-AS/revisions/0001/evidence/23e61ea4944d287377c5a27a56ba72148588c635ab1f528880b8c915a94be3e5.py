import os,sys,time,json,faulthandler
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',GGML_VK_VISIBLE_DEVICES='')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'voice-studio/src/chatterbox_studio'))
from warm_worker import offline
offline()
sys.path.insert(0,str(ROOT/'staged-launchers-v2/index-repo'))
faulthandler.dump_traceback_later(30)
start=time.monotonic()
import torch
from indextts.infer_v2_5 import IndexTTS2
faulthandler.cancel_dump_traceback_later()
print(json.dumps({'torch':torch.__version__,'hip':torch.version.hip,'model_constructed':False,'gpu_visibility':'explicitly disabled','seconds':time.monotonic()-start,'constructor_imported':True}),flush=True)
