"""Read exactly one PCM file inside an isolated CPU-only worker. No script input."""
import json
import os
from pathlib import Path
import resource
import runpy
import sys

def run(family):
    if any(Path(x).exists() for x in ('/dev/dri','/dev/kfd','/dev/nvidia0','/references','/home')):
        raise RuntimeError('Unexpected device or input')
    if os.environ.get('GNB_LYRICS_PROMPT') or os.environ.get('HF_HUB_OFFLINE')!='1':
        raise RuntimeError('Context or network configuration')
    sys.path.insert(0, '/site')
    if family=='W':
        sys.argv=['/worker.py','--site','/site','--model','/model','--audio','/in.wav','--output','/out/words.json']
        # Invoke the unmodified Voice Studio Captions entry point.
        try:
            runpy.run_path('/worker.py',run_name='__main__')
        except SystemExit as e:
            if e.code!=0: raise
    elif family=='Q':
        sys.path.insert(0, '/backend')
        import lyrics_pipeline as lp
        import soundfile as sf
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        if torch.version.cuda or torch.version.hip: raise RuntimeError('Expected CPU build')
        engine='qwen3-asr-0.6b'
        policy=lp.recognition_policy(engine)
        if policy['prompt'] or policy['language']!='en' or lp.model_path(engine)!=Path('/model'):
            raise RuntimeError('Unexpected recognizer policy')
        samples, sr=sf.read('/in.wav',dtype='float32')
        if sr!=16000 or samples.ndim!=1: raise ValueError('Expected mono 16 kHz')
        chunks=lp.transcribe_qwen(samples,sr,engine,lambda *args:None)
        with open('/out/words.json','x') as f: json.dump({'transcription':chunks},f)
    else: raise ValueError('Unrecognized family')
    with open('/out/usage.json','x') as f:
        json.dump({'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, f)

if __name__=='__main__': run(sys.argv[1])
