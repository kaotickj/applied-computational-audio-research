from pathlib import Path
import fcntl, json, os, resource, time
BASE=Path(__file__).resolve().parent
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(BASE/'runtime-cache/huggingface'),
                  TORCH_HOME=str(BASE/'runtime-cache/torch'),OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='6')
lock=(BASE/'inference.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
result={'cpu_load_completed':False,'inference_performed':False,'gpu_load_tested':False,
        'runtime':'/opt/gnb-reading-voice/bin/python','device_access_read_write':os.access('/dev/kfd',os.R_OK|os.W_OK),
        'scope':'offline CPU weight/config loading only, not a CPU inference fallback'}
started=time.monotonic()
try:
    import torch,transformers
    from transformers import WhisperForConditionalGeneration,WhisperProcessor
    torch.set_num_threads(6)
    path=BASE/'models/HeartTranscriptor-oss/918f88917c17489c1f8dbae0165cd1019c4d5cd3'
    model=WhisperForConditionalGeneration.from_pretrained(path,local_files_only=True,use_safetensors=True,trust_remote_code=False,torch_dtype=torch.float32)
    processor=WhisperProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    result.update(cpu_load_completed=True,torch_version=torch.__version__,transformers_version=transformers.__version__,
                  parameter_device=str(next(model.parameters()).device),parameter_dtype=str(next(model.parameters()).dtype),
                  parameter_count=sum(p.numel() for p in model.parameters()))
except Exception as e:result['error']=repr(e)
result.update(elapsed_seconds=round(time.monotonic()-started,3),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
(BASE/'extraction/heart-load-receipt.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
