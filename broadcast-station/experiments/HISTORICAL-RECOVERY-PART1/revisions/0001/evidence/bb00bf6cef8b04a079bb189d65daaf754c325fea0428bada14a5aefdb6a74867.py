import sys,time,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import soundfile as sf
import numpy as np
from warm_transport import WarmSession
import core
root=Path(__file__).parent/('comparison-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir()
voice=next(v for v in core.voices() if v['name']=='Sabrina Reader')
texts=['Welcome to the book reader. This short sample checks how soon the first section is ready to hear.']*2+['The next section is prepared separately, so completed audio can play while the reader keeps working.']
baseline=core.APP/'benchmarks/reader-20261111T233446Z';results=[]
try:
 with WarmSession() as session:
  for i,text in enumerate(texts,1):
   start=time.monotonic();output=session.render(text,voice,root/f'part-{i}.wav',lambda s:print(s,flush=True),lambda:False);elapsed=time.monotonic()-start
   audio,sr=sf.read(output);old,old_sr=sf.read(baseline/('part-2.wav' if i==3 else 'part-1.wav'))
   result={'part':i,'seconds':elapsed,'audio_seconds':len(audio)/sr,'real_time_factor':elapsed/(len(audio)/sr),'sample_rate':sr,'finite':bool(np.isfinite(audio).all()),'peak':float(np.abs(audio).max()),'exact_baseline_pcm':bool(sr==old_sr and np.array_equal(audio,old)),'sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
   results.append(result);print('PART_RESULT '+json.dumps(result),flush=True);core.save_json(root/'results.json',{'parts':results,'complete':False})
   if not result['exact_baseline_pcm']:raise RuntimeError('Baseline PCM mismatch; candidate not accepted.')
 core.save_json(root/'results.json',{'parts':results,'complete':True});print('RESULTS '+str(root/'results.json'),flush=True)
except BaseException as error:
 core.save_json(root/'results.json',{'parts':results,'complete':False,'error':str(error)});raise
