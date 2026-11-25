import os,time,subprocess,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[2];cfg=json.loads((ROOT/'staged-launchers-v2/speak-as.json').read_text())
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',GGML_VK_VISIBLE_DEVICES='',VK_ICD_FILENAMES='/nonexistent/cpu-only.json',OMP_NUM_THREADS='2')
start=time.monotonic()
with (B/'four-threads-ui-env.log').open('w') as log:
 p=subprocess.run([cfg['whisper_executable'],'-ng','-t','4','-m',cfg['whisper_model'],'-f',str(ROOT/'evidence/warm-benchmark/asr-input.wav'),'-otxt','-of',str(B/'four-threads-ui-env'),'-l','en'],stdout=log,stderr=subprocess.STDOUT,env=env,timeout=90)
r={'threads':4,'seconds':time.monotonic()-start,'returncode':p.returncode,'gpu':False,'transcript':(B/'four-threads-ui-env.txt').read_text().strip() if (B/'four-threads-ui-env.txt').exists() else ''}
assert r['transcript']=='This is a short local test.'
(B/'ui-env-result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
