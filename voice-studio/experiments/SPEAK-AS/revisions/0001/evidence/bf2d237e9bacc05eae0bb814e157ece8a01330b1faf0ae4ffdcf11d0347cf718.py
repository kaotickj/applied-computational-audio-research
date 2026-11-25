import os,json,sys,math,re
from pathlib import Path
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B/'seed-vc'))
os.environ.update(HF_HOME=str(B/'cache/hf'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NUMBA_CACHE_DIR=str(B/'cache/numba'),MPLCONFIGDIR=str(B/'cache/matplotlib'),PYTHONDONTWRITEBYTECODE='1')
import numpy as np,librosa,soundfile as sf,torch,torchaudio
from modules.campplus.DTDNN import CAMPPlus
torch.set_num_threads(4)
model=CAMPPlus(feat_dim=80,embedding_size=192)
p=next((B/'seed-vc/checkpoints/models--funasr--campplus/snapshots').glob('*/campplus_cn_common.bin'))
model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));model.eval()
cache={}
def measure(p):
 p=Path(p)
 if str(p) in cache:return cache[str(p)]
 y,sr=librosa.load(p,sr=16000)
 f,v,prob=librosa.pyin(y,sr=sr,fmin=50,fmax=500,frame_length=1024,hop_length=160)
 ok=np.isfinite(f)&v&(prob>.3);fv=f[ok]
 rms=librosa.feature.rms(y=y,frame_length=640,hop_length=160)[0]
 with torch.no_grad():
  fb=torchaudio.compliance.kaldi.fbank(torch.from_numpy(y)[None],num_mel_bins=80,dither=0,sample_frequency=16000)
  fb=fb-fb.mean(dim=0,keepdim=True);emb=model(fb[None]).numpy()[0];emb=emb/np.linalg.norm(emb)
 d={'seconds':len(y)/sr,'f0_voiced_frames':int(ok.sum()),'f0_median_hz':float(np.median(fv)) if len(fv) else None,'f0_p10_hz':float(np.quantile(fv,.1)) if len(fv) else None,'f0_p90_hz':float(np.quantile(fv,.9)) if len(fv) else None,'f0_p10_p90_semitones':float(12*np.log2(np.quantile(fv,.9)/np.quantile(fv,.1))) if len(fv) else None,'rms':float(np.sqrt(np.mean(y*y)))}
 cache[str(p)]=(d,f,ok,rms,emb,y);return cache[str(p)]
def corr(a,b):return float(np.corrcoef(a,b)[0,1]) if len(a)>3 and np.std(a)>1e-8 and np.std(b)>1e-8 else None

N=Path(sys.argv[1]).resolve()
source=N/'source-original.wav'; ref=B/'fixtures/reference-mama-mire-10s.wav'
src=measure(source);target=measure(ref)
report={'kind':'Owner-supplied natural recording, local-only analysis','method':{'pitch':'librosa.pyin 16 kHz, frame1024, hop160, 50–500 Hz, voiced probability>0.3','similarity':'CAMPPlus conditioning encoder cosine; not an independent identity or listening verdict','alignment':'Same timestamps, no time warping. Envelope best lag also checked over ±50 ms.'},'source':src[0],'reference':target[0],'results':[]}
for mode in ['v1-f0-auto','v2-timbre-only']:
 bench=json.loads((N/mode/'benchmark.json').read_text());assert bench['status']=='completed';row=bench['runs'][0];out=measure(row['output'])
 n=min(len(src[1]),len(out[1]));mask=src[2][:n]&out[2][:n];a=12*np.log2(src[1][:n][mask]);b=12*np.log2(out[1][:n][mask]);delta=b-a
 nr=min(len(src[3]),len(out[3]));env0=np.log(src[3][:nr]+1e-5);env1=np.log(out[3][:nr]+1e-5)
 lags=[]
 for lag in range(-5,6):
  p,q=(env0[-lag:],env1[:lag]) if lag<0 else ((env0[:-lag],env1[lag:]) if lag>0 else (env0,env1));c=corr(p,q)
  if c is not None:lags.append((c,lag*.01))
 loudmask=src[3][:nr]>.003
 gain=20*np.log10((out[3][:nr][loudmask]+1e-6)/(src[3][:nr][loudmask]+1e-6))
 result={'mode':mode,'output':row['output'],'output_metrics':out[0],'duration_delta_ms':1000*(row['output_seconds']-row['source_seconds']),'pitch_common_frames':int(mask.sum()),'pitch_contour_correlation':corr(a,b),'centered_pitch_error_semitones':float(np.mean(np.abs(delta-np.median(delta)))) if len(delta) else None,'median_pitch_shift_semitones':float(np.median(delta)) if len(delta) else None,'rms_envelope_correlation':corr(env0,env1),'best_envelope_correlation_and_lag_seconds':max(lags) if lags else None,'loudness_gain_median_db':float(np.median(gain)),'loudness_gain_p10_db':float(np.quantile(gain,.1)),'loudness_gain_p90_db':float(np.quantile(gain,.9)),'campplus_target_cosine_not_independent':float(out[4]@target[4]),'campplus_source_cosine_not_independent':float(out[4]@src[4]),'raw_model_peak':bench.get('raw_model_peak'),'raw_model_samples_outside_pcm_range':bench.get('raw_model_samples_outside_pcm_range'),'elapsed_seconds':row['elapsed_seconds']}
 report['results'].append(result);print(json.dumps(result),flush=True)
(N/'natural-quality-metrics.json').write_text(json.dumps(report,indent=2))
print('NATURAL_ANALYSIS_COMPLETE',flush=True)
