"""Single-stage implementation. Only the authorized isolated child can enter."""
from collections import Counter
from dataclasses import is_dataclass,fields
from functools import wraps
from hashlib import sha256
from io import BytesIO
import json
import random

def require(condition,message):
    if not condition:raise RuntimeError(message)

def tensors(torch,x):
    if torch.is_tensor(x):yield x
    elif isinstance(x,dict):
        for v in x.values():yield from tensors(torch,v)
    elif isinstance(x,(list,tuple)):
        for v in x:yield from tensors(torch,v)
    elif is_dataclass(x) and not isinstance(x,type):
        for f in fields(x):yield from tensors(torch,getattr(x,f.name))

def digest(torch,conds):
    def canonical(x):
        if torch.is_tensor(x):
            require(str(x.device)=='cuda:0','unexpected conditioning placement')
            cpu=x.detach().contiguous().cpu()
            return {'shape':list(cpu.shape),'dtype':str(cpu.dtype),
                    'sha256':sha256(cpu.numpy().tobytes(order='C')).hexdigest()}
        if isinstance(x,dict):return {k:canonical(v) for k,v in sorted(x.items())}
        if isinstance(x,(list,tuple)):return [canonical(v) for v in x]
        if x is None or type(x) in (str,int,float,bool):return x
        raise RuntimeError('unhandled conditioning field')
    data=canonical(dict(t3=vars(conds.t3),gen=conds.gen))
    return sha256(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def instrument(torch,m,sink,stage):
    from torch.utils._python_dispatch import TorchDispatchMode
    calls=Counter()
    observed=Counter()
    active=[]
    reference={'ve_lstm','ve_proj','camp','s3_encoder','s3_quantizer'}
    render={'t3','flow','decoder'}
    required=(reference if stage!='S' else set()) | (render if stage!='build' else set())

    def inspect(label,x,mandatory=True):
        devices=tuple(str(t.device) for t in tensors(torch,x))
        if (mandatory and not devices) or any(d!='cuda:0' for d in devices):
            sink.event('placement_failure',label,devices)
            raise RuntimeError('missing or unexpected neural tensor placement')
        return devices

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            kwargs=kwargs or {}
            if not active:return func(*args,**kwargs)
            label=active[-1]
            requested=kwargs.get('device')
            if requested is not None:require(str(requested) in {'cuda','cuda:0'},'foreign device request')
            before=inspect(label,(args,kwargs),False)
            result=func(*args,**kwargs)
            after=inspect(label,result,False)
            # Per-op tensor devices alone cannot establish physical kernel dispatch.
            sink.operation(label,str(func),before,after)
            if before and after:observed[label]+=1
            return result

    def bind(obj,method,label):
        original=getattr(obj,method)
        @wraps(original)
        def checked(*a,**kw):
            require(label in required,'unexpected neural stage')
            if label=='t3':require(kw.get('max_new_tokens')==1000,'token budget changed')
            inputs=inspect(label,(a,kw))
            calls[label]+=1
            active.append(label)
            try:
                with sink.region(label,calls[label]):
                    result=original(*a,**kw)
                outputs=inspect(label,result)
                sink.event('call',label,inputs,outputs)
                return result
            finally:active.pop()
        setattr(obj,method,checked)

    for name,obj in [('t3',m.t3),('s3gen',m.s3gen),('ve',m.ve)]:
        inspect(name,list(obj.parameters()))
        sink.event('buffers',name,[(n,str(b.device)) for n,b in obj.named_buffers()])
    # Observe real vector dimensions without altering the reduction.
    def partial(module,args,out):
        sink.last_partial(out)
    m.ve.register_forward_hook(partial)
    bind(m.ve.lstm,'forward','ve_lstm')
    bind(m.ve.proj,'forward','ve_proj')
    bind(m.s3gen.speaker_encoder,'forward','camp')
    bind(m.s3gen.tokenizer.encoder,'forward','s3_encoder')
    bind(m.s3gen.tokenizer.quantizer,'encode','s3_quantizer')
    bind(m.t3,'inference','t3')
    bind(m.s3gen.flow,'inference','flow')
    bind(m.s3gen.mel2wav,'inference','decoder')
    original_wave=m.s3gen.inference
    def wave(*a,**kw):
        result=original_wave(*a,**kw)
        inspect('raw_wave',result[0])
        sink.private_raw_digest(result[0].detach())
        calls['raw_wave']+=1
        return result
    m.s3gen.inference=wave
    original_mark=m.watermarker.apply_watermark
    def mark(x,*a,**kw):
        require(calls['raw_wave']==1 and not calls['watermark'],'watermark order')
        result=original_mark(x,*a,**kw)
        calls['watermark']+=1
        return result
    m.watermarker.apply_watermark=mark
    def complete():
        require(set(observed)==required,'incomplete op coverage')
        for k in render|{'raw_wave','watermark'}:require(calls[k]==int(stage!='build'),'render count')
        if stage!='S':
            require(calls['s3_encoder']==calls['s3_quantizer']==2,'reference tokenization count')
            require(calls['camp']==1 and calls['ve_lstm']==calls['ve_proj']>=1,'speaker coverage')
        sink.require_correlated_hip_trace(required,calls)
    return Trace(),complete

def one_shot(seal):
    # Admission MUST precede all runtime imports, loading and device queries.
    seal.require_parent_lease_monitor_and_deadline()
    seal.enforce_offline_isolation_and_frozen_sources()
    stage=seal.stage
    require(stage in {'build','F','S'},'single stage only')
    if stage=='probe':
        import torch
        require(torch.version.hip and torch.cuda.is_available() and torch.cuda.device_count()==1,'HIP required')
        return seal.probe(torch)
    seal.require_c1_and_fixed_window_permissions()
    if stage=='S':seal.require_no_audio_access()
    import numpy as np
    import torch
    from chatterbox.tts import ChatterboxTTS,Conditionals
    from chatterbox_studio.rocm_fft import install_rocm_fft_compat
    from chatterbox_studio.rocm_reference_fft import install_rocm_reference_fft_compat
    require(torch.version.hip and torch.cuda.is_available() and torch.cuda.device_count()==1,'HIP required')
    require(torch.cuda.current_device()==0,'wrong HIP device')
    seal.verify_runtime_and_device(torch)
    torch.backends.cudnn.enabled=False
    def seed(n):
        random.seed(n)
        np.random.seed(n)
        torch.manual_seed(n)
        torch.cuda.manual_seed_all(n)
        require(torch.initial_seed()==n and torch.cuda.initial_seed()==n,'seed not applied')
        seal.event('seed',n)
    m=ChatterboxTTS.from_local(seal.checked_model_dir(),device='cuda:0')
    m.conds=None
    install_rocm_fft_compat(m)
    install_rocm_reference_fft_compat(m)
    trace,complete=instrument(torch,m,seal,stage)
    # No Engine.render reset, session reuse, default prompt or auto retry.
    with seal.measured_trace_context(),torch.inference_mode(),trace:
        if stage=='S':
            payload=seal.verified_readonly_preset_bytes()
            require(sha256(payload).hexdigest()==seal.expected_file_sha256,'untrusted preset')
            # Pinned Conditionals.load uses weights_only=True internally.
            m.conds=Conditionals.load(BytesIO(payload),map_location='cuda:0')
        else:
            seed(731)
            with seal.measure_extraction_and_vector_costs():
                m.prepare_conditionals(seal.authorized_window(),exaggeration=.5)
        torch.cuda.synchronize(0)
        require(m.conds is not None,'missing conditioning')
        fingerprint=digest(torch,m.conds)
        seal.record_condition_digest(fingerprint)
        if stage=='S':require(fingerprint==seal.expected_condition_digest,'restore changed fields')
        if stage=='build':
            stream=BytesIO()
            m.conds.save(stream)
            sealed=stream.getvalue()
        else:
            def forbid(*a,**kw):raise RuntimeError('extra extraction')
            m.prepare_conditionals=forbid
            seal.require_parent_lease_monitor_and_deadline()
            seed(503)
            result=m.generate('The green light is on.',audio_prompt_path=None,exaggeration=.5,
                              cfg_weight=.3,temperature=.8,repetition_penalty=1.2,min_p=.05,top_p=1.)
            torch.cuda.synchronize(0)
    complete()
    seal.require_parent_lease_monitor_and_deadline()
    if stage=='build':seal.persist_readonly(sealed,fingerprint)
    else:seal.private_watermarked_output(result,m.sr)
