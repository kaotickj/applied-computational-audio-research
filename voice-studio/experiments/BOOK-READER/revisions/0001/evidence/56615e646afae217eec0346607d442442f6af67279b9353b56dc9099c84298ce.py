import json,sys
from pathlib import Path
import numpy as np
import soundfile as sf
root=Path(sys.argv[1]);data=json.loads((root/'results.json').read_text());rows=data['results']
assert data['complete']
combined=[];silences=[]
for row in rows:
 a,sr=sf.read(row['output']);combined.append(a)
 frame=480;n=len(a)//frame
 rms=np.sqrt(np.mean(a[:n*frame].reshape(n,frame)**2,axis=1))
 flags=rms<0.001
 intervals=[];start=None
 for i,flag in enumerate(np.r_[flags,False]):
  if flag and start is None:start=i
  if not flag and start is not None:
   if (i-start)*.02>=.5:intervals.append({'start_seconds':round(start*.02,2),'duration_seconds':round((i-start)*.02,2),'touches_edge':start==0 or i==n})
   start=None
 silences.append({'part':row['pass'],'quiet_intervals_at_least_half_second':intervals})
def simulate(buffer):
 start=rows[buffer-1]['ready_after_seconds'];end=start;gaps=[]
 for row in rows:
  ready=row['ready_after_seconds']
  if ready>end:gaps.append({'before_part':row['pass'],'seconds':ready-end});end=ready
  end+=row['audio_seconds']
 return {'buffered_parts':buffer,'start_after_seconds':start,'stall_seconds':sum(g['seconds'] for g in gaps),'gaps':gaps}
warm=rows[1:]
summary={'parts':len(rows),'audio_seconds':sum(r['audio_seconds'] for r in rows),'render_seconds':sum(r['render_seconds'] for r in rows),'warm_weighted_real_time_factor':sum(r['render_seconds'] for r in warm)/sum(r['audio_seconds'] for r in warm),'warm_rtf_range':[min(r['real_time_factor'] for r in warm),max(r['real_time_factor'] for r in warm)],'playback_simulations':[simulate(i) for i in (1,2,3)],'silence_analysis':silences,'all_finite':all(r['finite'] for r in rows),'max_peak':max(r['peak'] for r in rows),'gpu_visible':data['gpu_visible'],'originals_unchanged':data['originals_unchanged'],'listening_review':'Not performed by assistant; objective waveform checks only.'}
sf.write(root/'Sabrina-Nano-CPU-Long-Check.wav',np.concatenate(combined),24000,subtype='PCM_16')
(root/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
