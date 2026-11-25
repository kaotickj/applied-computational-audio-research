import os,sys,socket,time,json
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4')
sys.path.insert(0,'/home/kaotickj/Recovery-Batch-3/opt/gnb-lyrics/lib/python3.13/site-packages')
connect=socket.socket.connect
def offline(sock,address):
 if sock.family in (socket.AF_INET,socket.AF_INET6):raise OSError('Offline CPU ASR probe')
 return connect(sock,address)
socket.socket.connect=offline
start=time.monotonic()
from faster_whisper import WhisperModel
import ctranslate2
B=Path(__file__).resolve().parent;ROOT=B.parents[2]
m=WhisperModel('/srv/ai/models/transcription/small.en',device='cpu',compute_type='int8',cpu_threads=4,num_workers=1,local_files_only=True)
loaded=time.monotonic()
results={'device':'cpu','compute_type':'int8','load_with_import_seconds':loaded-start,'ctranslate2':ctranslate2.__version__,'clips':[]}
inputs=[('short',ROOT/'evidence/warm-benchmark/asr-input.wav'),('verified_jay',Path('/srv/ai/references/kaotickj/linux-accepted-20261028/voices/81361cb0a5484c578f8cf97e0bf50dd3.wav'))]
for name,path in inputs:
 began=time.monotonic();segments,info=m.transcribe(str(path),language='en',beam_size=5,vad_filter=False,condition_on_previous_text=False)
 text=' '.join(s.text.strip() for s in segments).strip();result={'name':name,'text':text,'seconds':time.monotonic()-began,'input_seconds':info.duration};results['clips'].append(result);print(json.dumps(result),flush=True)
results['total_seconds']=time.monotonic()-start;(B/'result.json').write_text(json.dumps(results,indent=2)+'\n')
