import sys,json,time,wave,hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import soundfile as sf
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core
root=Path(__file__).parent/('reader-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
root.mkdir()
voice=next(v for v in core.voices() if v['name']=='Sabrina Reader')
reference=core.SHARED/'voices'/voice['file'];before=hashlib.sha256(reference.read_bytes()).hexdigest()
texts=['Welcome to the book reader. This short sample checks how soon the first section is ready to hear.', 'The next section is prepared separately, so completed audio can play while the reader keeps working.']
results=[];started=time.monotonic()
try:
 for i,text in enumerate(texts,1):
  path=root/f'part-{i}.wav'
  output=core.measured_render(text,voice,path,lambda message:print(message,flush=True),lambda:False)
  audio,sr=sf.read(output)
  result=json.loads(output.with_suffix('.timing.json').read_text())
  result.update(part=i,ready_after_seconds=round(time.monotonic()-started,3),finite=bool(np.isfinite(audio).all()),peak=float(np.abs(audio).max()),sample_rate=sr,output=str(output))
  results.append(result);core.save_json(root/'results.json',{'parts':results,'reference_unchanged':hashlib.sha256(reference.read_bytes()).hexdigest()==before,'complete':False})
  print('PART_READY '+json.dumps(result),flush=True)
 core.save_json(root/'results.json',{'parts':results,'reference_unchanged':hashlib.sha256(reference.read_bytes()).hexdigest()==before,'complete':True})
 print('RESULTS '+str(root/'results.json'),flush=True)
except Exception as error:
 core.save_json(root/'results.json',{'parts':results,'complete':False,'error':str(error),'reference_unchanged':hashlib.sha256(reference.read_bytes()).hexdigest()==before});raise
