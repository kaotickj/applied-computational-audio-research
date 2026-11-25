import os,sys,json,inspect,importlib.metadata as md,time
from pathlib import Path
r=Path(__file__).resolve().parent
sys.path.insert(0,str(r/'overlay'))
sys.path.append('/opt/gnb-reading-voice/lib/python3.13/site-packages')
result={'stage':'start','python':sys.version,'executable':sys.executable,'models_constructed':False,'gpu_queries_or_kernels':False}
(r/'logs/import-result.json').write_text(json.dumps(result,indent=2))
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
import torchaudio
import chatterbox
from chatterbox.tts_turbo import ChatterboxTurboTTS
classes=[chatterbox.ChatterboxTTS,chatterbox.ChatterboxMultilingualTTS,ChatterboxTurboTTS]
result.update(stage='passed',torch=torch.__version__,torchaudio=torchaudio.__version__,hip_build=torch.version.hip,
 imports={'chatterbox':str(Path(chatterbox.__file__).resolve()),'torch':str(Path(torch.__file__).resolve())},
 versions={name:md.version(name) for name in ('chatterbox-tts','resemble-perth','librosa','transformers','diffusers','safetensors','pillow','ml-dtypes','wrapt','audioop-lts','standard-aifc','standard-sunau','standard-chunk')},
 signatures={c.__name__:{name:str(inspect.signature(getattr(c,name))) for name in ('generate','from_local','from_pretrained') if hasattr(c,name)} for c in classes})
(r/'logs/import-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
