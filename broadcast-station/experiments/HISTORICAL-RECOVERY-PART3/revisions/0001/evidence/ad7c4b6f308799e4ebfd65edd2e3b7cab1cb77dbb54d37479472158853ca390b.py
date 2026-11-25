import subprocess,json
from pathlib import Path
import numpy as np
RATE=4000
paths=['/home/kaotickj/Music/Goodneigbor Blues/Murkwater Blues.mp3','/srv/gnbmedia/murkwater_blues.mp3']
def decode(p,start):return np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-ss',str(start),'-i',p,'-t','21','-ac','1','-ar',str(RATE),'-f','f32le','-']),dtype='<f4').astype(float)
results=[]
for start in [20,80,140]:
 a,b=[decode(p,start) for p in paths];a-=a.mean();b-=b.mean();n=1<<((len(a)+len(b)-1).bit_length());c=np.fft.irfft(np.fft.rfft(a,n)*np.conj(np.fft.rfft(b,n)),n);lags=np.arange(-RATE,RATE+1);lag=int(lags[np.argmax(c[lags%n])]);aa=a[max(lag,0):min(len(a),len(b)+lag)];bb=b[max(-lag,0):min(len(b),len(a)-lag)];corr=float(np.dot(aa,bb)/np.sqrt(np.dot(aa,aa)*np.dot(bb,bb)));results.append({'start_seconds':start,'duration':21,'lag_seconds':lag/RATE,'normalized_waveform_correlation':corr})
r={'files':paths,'test':'mono4kHz waveform correlation; approximate recording identity, not bitwise equivalence','windows':results,'caveat':'Strong correlation supports same performance/encoding variant, but does not verify lyric text or word timing.'};Path('/home/kaotickj/Documents/Codex/openai-lyrics-pilot-20261116/murkwater-audio-similarity.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
