from pathlib import Path
import json,subprocess,time,os
B=Path(__file__).resolve().parent
root=B.parents[1]
config=json.loads((root/'staged-launchers-v2/speak-as.json').read_text())
script=Path('/home/kaotickj/git/plagues-voice-studio-linux-bethesda/dist/speak-as-20261111/PlaguesVoiceStudio030Experimental/_internal/chatterbox_studio/warm_worker.py')
request=dict(engine='index25',device='cuda',repo=config['index_repo'],text='This is a short local test.',voice_path='/home/kaotickj/.local/share/PlaguedAI/voices/Mama_Mire_DJ_Approved.wav',emotion_audio_path=str(root/'evidence/warm-benchmark/asr-input.wav'),language='en',speed=1.0,reference_seconds=5)
report={'script':str(script),'runs':[]}
with (B/'packaged-worker-stderr.log').open('w') as log:
 p=subprocess.Popen([config['index_python'],str(script)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True)
 try:
  for i in (1,2):
   request.update(id=str(i),output_path=str(B/f'packaged-{i}.wav'))
   p.stdin.write(json.dumps(request)+'\n');p.stdin.flush()
   line=p.stdout.readline();r=json.loads(line);assert r['ok'],r
   assert r['reference_seconds']==5 and not r['reference_note']
   assert r['warm']==(i==2)
   r['pid']=p.pid;report['runs'].append(r);print(json.dumps(r),flush=True)
  report['status']='passed'
 finally:
  p.stdin.close();p.wait();report['exit_code']=p.returncode
(B/'packaged-worker-result.json').write_text(json.dumps(report,indent=2)+'\n')
