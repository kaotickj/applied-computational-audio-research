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
refs={name:measure(B/'fixtures'/f'reference-{name}-10s.wav') for name in ['mama-mire','johnny-boom-boom']}
report={'method':{'pitch':'librosa.pyin 16 kHz, 1024 frame, 160 hop, 50–500 Hz; voiced probability >0.3','cadence':'RMS envelope correlation at the same timestamps, no time warping; best ±50 ms lag also recorded','speaker_similarity':'CAMPPlus cosine, the model’s conditioning encoder; not an independent perceptual identity score','limits':'Generated controls and artificial pitch shifts only. No natural microphone acceptance or subjective listening verdict. F0 is pitch, not speaker identity.'},'references':{k:v[0] for k,v in refs.items()},'sources':{},'runs':[]}
for n in ['low','normal','high','paused']:report['sources'][n]=measure(B/'fixtures'/f'source-{n}.wav')[0]
for mode in ['v1-f0-auto','v2-timbre-only']:
 bench=json.loads((B/'outputs'/mode/'benchmark.json').read_text())
 for row in bench['runs']:
  src=measure(row['source']);out=measure(row['output']);speaker='johnny-boom-boom' if 'johnny-boom-boom' in row['tag'] else 'mama-mire';ref=refs[speaker]
  n=min(len(src[1]),len(out[1]));mask=src[2][:n]&out[2][:n]
  srclog=12*np.log2(src[1][:n][mask]);outlog=12*np.log2(out[1][:n][mask]);delta=outlog-srclog
  nr=min(len(src[3]),len(out[3]));env0=np.log(src[3][:nr]+1e-5);env1=np.log(out[3][:nr]+1e-5)
  best=[]
  for lag in range(-5,6):
   a,b=(env0[-lag:],env1[:lag]) if lag<0 else ((env0[:-lag],env1[lag:]) if lag>0 else (env0,env1))
   c=corr(a,b)
   if c is not None:best.append((c,lag*.01))
  r={'mode':mode,'tag':row['tag'],'output_metrics':out[0],'duration_delta_ms':1000*(out[0]['seconds']-src[0]['seconds']),'f0_common_frames':int(mask.sum()),'f0_contour_correlation':corr(srclog,outlog),'median_pitch_shift_semitones':float(np.median(delta)) if len(delta) else None,'centered_pitch_mae_semitones':float(np.mean(np.abs(delta-np.median(delta)))) if len(delta) else None,'rms_envelope_correlation':corr(env0,env1),'best_rms_correlation_and_lag_seconds':max(best) if best else None,'campplus_cosine_target':float(out[4]@ref[4]),'campplus_cosine_source':float(out[4]@src[4]),'elapsed_seconds':row['elapsed_seconds'],'realtime_factor':row['realtime_factor']}
  if 'paused' in row['tag']:
   def contrast(y):
    first=y[:round(1.6370625*16000)];second=y[round(2.3870625*16000):round(4.024125*16000)];pause=y[round(1.70*16000):round(2.30*16000)]
    rms=lambda z:float(np.sqrt(np.mean(z*z)))
    return {'second_vs_first_db':20*np.log10((rms(second)+1e-9)/(rms(first)+1e-9)),'pause_rms':rms(pause)}
   r['paused_source']=contrast(src[5]);r['paused_output']=contrast(out[5])
  report['runs'].append(r);print(json.dumps(r),flush=True)
for name in ['low','high']:
 a=measure(B/'fixtures'/f'chatterbox-{name}.wav');report.setdefault('chatterbox_previous_control',{})[name]={**a[0],'campplus_cosine_target':float(a[4]@refs['mama-mire'][4])}
(B/'quality-metrics.json').write_text(json.dumps(report,indent=2))
print('ANALYSIS_COMPLETE',flush=True)
