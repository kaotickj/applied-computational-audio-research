import os,sys,time,json,hashlib,socket,resource
from pathlib import Path
from datetime import datetime,timezone
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',OMP_NUM_THREADS='6',MKL_NUM_THREADS='6')
os.nice(10);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
root=Path(__file__).parent/('long-run-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir()
base=Path('/usr/lib/plagues-voice-studio/_internal/rocm_source');overlay=Path.home()/'Documents/Codex/2026-10-25/task/voice-studio-rocm-probe/overlay'
sys.path[:0]=[str(overlay),str(base)]
connect=socket.socket.connect
connect_ex=socket.socket.connect_ex
def offline(sock,address):
 if sock.family in (socket.AF_INET,socket.AF_INET6):raise RuntimeError('Offline CPU benchmark: network prohibited')
 return connect(sock,address)
def offline_ex(sock,address):
 if sock.family in (socket.AF_INET,socket.AF_INET6):raise RuntimeError('Offline CPU benchmark: network prohibited')
 return connect_ex(sock,address)
socket.socket.connect=offline;socket.socket.connect_ex=offline_ex
import torch,numpy as np,soundfile as sf
from chatterbox_studio.engine import Engine,load_model,local_model_path
from chatterbox_studio.jobs import NarrationJob
from types import ModuleType
shim=ModuleType('imageio_ffmpeg');shim.get_ffmpeg_exe=lambda:'/usr/bin/ffmpeg';sys.modules['imageio_ffmpeg']=shim
torch.set_num_threads(6);torch.set_num_interop_threads(1)
assert not torch.cuda.is_available(),'GPU must be hidden'
source=Path.home()/"Music/Plague's Voice Studio/Elantris-Sabrina-Reader-sample-20261111-155322"
request=json.loads((source/'sample-request.json').read_text());text=request['job']['text'];reference=Path(request['job']['voice_path'])
checks={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (reference,source/'Elantris-Sabrina-Reader.wav')}
model_path=local_model_path('nano');assert model_path is not None
loads=[]
def loader(model,device):
 assert device=='cpu'
 start=time.monotonic();result=load_model(model,device,local_only=True,model_path=model_path);loads.append(time.monotonic()-start)
 for component in ('t3','s3gen','ve'):
  assert all(p.device.type=='cpu' for p in getattr(result,component).parameters()),component
 return result
engine=Engine(model_loader=loader,local_only=True,output_peak_limit=0.891250938)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core
extra = """The road curved away from the village, following a river whose surface caught the early light. Beyond the bridge, fields rose toward a line of dark trees. Mara stopped to listen. Water moved over the stones, and somewhere in the branches a bird called twice.

"Did you bring the map?" she asked. Thomas opened his bag and laughed. "The map, the bread, and three apples. I remembered everything except a dry pair of socks." They crossed the bridge carefully, keeping their hands on the cold wooden rail.

At half past seven, they reached the old station. A notice beside the door listed two departures: the morning train to the coast and the evening service to the northern towns. The ticket clerk looked up, adjusted his glasses, and asked where they wanted to go.

Mara had imagined this moment for years. Now that it had arrived, the answer seemed less obvious. She thought of the garden at home, the unfinished letter on her desk, and the promise she had made to return before winter. Then she put the folded map on the counter.

"Two tickets to the coast, please." The clerk counted the coins slowly. Outside, a whistle sounded through the mist. Thomas lifted their bags, but Mara remained for one more moment, watching sunlight spread across the empty platform. There was time. They had finally begun.

By midday, the countryside had changed. Low hills gave way to flat meadows, and the river widened until its far bank disappeared behind reeds. They shared the last apple and spoke about the places they hoped to visit. Neither knew what tomorrow would bring, but both were ready to find out."""
text=text+'\n\n'+extra
parts=core.parts(text)
(root/'input.txt').write_text(text)
results=[];started=time.monotonic()
try:
 for i,text in enumerate(parts):
  torch.manual_seed(731)
  job=NarrationJob(text=text,model='nano',device='cpu',language='en',voice_path=str(reference),output_path=str(root/f'nano-{i+1}.wav'),voice_id=request['job']['voice_id'],profile='clear_narration',max_chars=220,pause_ms=180)
  start=time.monotonic();output=engine.render(job,lambda t:print(t,flush=True),lambda n,total:print(f'Progress {n}/{total}',flush=True),lambda:False);elapsed=time.monotonic()-start
  audio,sr=sf.read(output);seconds=len(audio)/sr
  row={'pass':i+1,'warm':i>0,'render_seconds':elapsed,'audio_seconds':seconds,'real_time_factor':elapsed/seconds,'sample_rate':sr,'finite':bool(np.isfinite(audio).all()),'peak':float(np.abs(audio).max()),'output':str(output),'cpu_threads':torch.get_num_threads(),'all_model_parameters_cpu':True,'ready_after_seconds':time.monotonic()-started,'characters':len(text)}
  results.append(row);print('RESULT '+json.dumps(row),flush=True)
  (root/'results.json').write_text(json.dumps({'results':results,'model_load_seconds':loads,'complete':False},indent=2))
 unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in checks.items())
 (root/'results.json').write_text(json.dumps({'results':results,'model_load_seconds':loads,'complete':True,'originals_unchanged':unchanged,'gpu_visible':torch.cuda.is_available(),'baseline':str(source/'Elantris-Sabrina-Reader.wav'),'text_file':str(root/'input.txt'),'profile':'clear_narration','model':'nano'},indent=2))
 print('RESULTS '+str(root/'results.json'),flush=True)
except BaseException as error:
 (root/'results.json').write_text(json.dumps({'results':results,'model_load_seconds':loads,'complete':False,'error':str(error)},indent=2));raise
