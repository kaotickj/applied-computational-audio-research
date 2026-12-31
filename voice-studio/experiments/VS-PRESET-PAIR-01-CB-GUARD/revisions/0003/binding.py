"""Private live-stage binding. No device access until separate release and worker admission."""
import json,os,resource,time,wave
from io import BytesIO
from collections import Counter,defaultdict
from contextlib import contextmanager
from pathlib import Path
from wire import check,sha
from authority import authorize
from correlation import correlate,validate

class Hardware:
    def __init__(self,req,payload,parent):
        self.req,self.stage,self.parent=req,req['stage'],parent
        self.auth=req['authorization']
        authorize(self.auth,self.stage)
        self.payload=payload
        self.expected_file_sha256=self.auth.get('input_digest')
        self.expected_condition_digest=req['fingerprint']
        self.ops=defaultdict(lambda:dict(ops=0,placement=set(),names=Counter()))
        self.proof=dict(stage=self.stage,mode='hardware',events=[],extractions=0,watermarks=0)
        self.result=None
        self.active=None

    def require_parent_lease_monitor_and_deadline(self):
        check(os.getppid()==self.parent and time.monotonic_ns()<self.req['expires'],'custody')
        authorize(self.auth,self.stage)

    def enforce_offline_isolation_and_frozen_sources(self):
        check(os.environ.get('HF_HUB_OFFLINE')=='1' and os.environ.get('TRANSFORMERS_OFFLINE')=='1','offline')
        check(self.auth['input_digest']==sha(self.payload),'unapproved bytes')
        check(self.auth['expected_condition']==self.expected_condition_digest,'artifact identity')
        for name,digest in self.auth['sources'].items():
            check(sha(Path(name).read_bytes())==digest,'source changed')

    def require_c1_and_fixed_window_permissions(self):
        check(self.auth['condition']=='C1','reference')
        if self.stage in ('build','F'):check(len(self.payload)==384000,'window length')
    def require_no_audio_access(self):
        check(self.stage=='S' and self.auth['input_kind']=='preset','S scope')
    def checked_model_dir(self):
        return Path(self.auth['runtime']['weights'])
    def verify_runtime_and_device(self,torch):
        self.torch=torch
        check(str(torch.__version__)=='2.10.0+rocm7.1' and str(torch.version.hip).startswith('7.1.'),'runtime')
        check('Radeon RX 7600 XT' in torch.cuda.get_device_name(0),'card')
        check(torch.autograd.kineto_available() and torch.profiler.ProfilerActivity.CUDA in
              torch.profiler.supported_activities(),'missing HIP trace support')
        self.event('hip',str(torch.version.hip),torch.cuda.get_device_name(0))
    def event(self,*args):
        self.proof['events'].append(args)
        if args[0]=='seed':self.proof['seed']=args[1]
    def last_partial(self,t):
        self.torch.cuda.synchronize(0)
        self.partial_start=(time.monotonic_ns(),time.process_time_ns())
        self.event('partial',list(t.shape),t.numel()*t.element_size(),str(t.device))
    def operation(self,label,op,before,after):
        check(self.active is not None and self.active.startswith(label+'.'),'operator outside region')
        row=self.ops[self.active]
        row['ops']+=1
        row['names'][op]+=1
        row['placement'].update(before+after)
    @contextmanager
    def region(self,label,n):
        tag=f'{label}.{n}'
        check(not self.active and tag not in self.ops,'reentered trace')
        self.active=tag
        try:
            with self.torch.profiler.record_function('acar/'+tag):yield
        finally:self.active=None
    @contextmanager
    def measured_trace_context(self):
        t=self.torch
        activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]
        with t.profiler.profile(activities=activities,record_shapes=False,with_stack=False) as profile:
            yield
            t.cuda.synchronize(0)
        self.regions=correlate(profile.events(),self.ops)
        self.proof['operator_counts']={k:dict(v['names']) for k,v in self.ops.items()}
    @contextmanager
    def measure_extraction_and_vector_costs(self):
        self.proof['extractions']+=1
        t=self.torch
        t.cuda.synchronize(0)
        start=time.monotonic_ns()
        cpu=time.process_time_ns()
        yield
        t.cuda.synchronize(0)
        check(hasattr(self,'partial_start'),'no partial timing')
        self.proof.update(post_partial_wall_ns=time.monotonic_ns()-self.partial_start[0],
                          post_partial_cpu_ns=time.process_time_ns()-self.partial_start[1])
        self.proof.update(extract_ns=time.monotonic_ns()-start,extract_cpu_ns=time.process_time_ns()-cpu)
    def authorized_window(self):
        check(self.stage in ('build','F'),'no audio in restore')
        data=BytesIO()
        with wave.open(data,'wb') as w:
            w.setparams((1,2,24000,0,'NONE','not compressed'))
            w.writeframes(self.payload)
        data.seek(0)
        return data
    def verified_readonly_preset_bytes(self):
        self.require_no_audio_access()
        return self.payload
    def record_condition_digest(self,value):
        self.proof['conditioning']=value
    def private_raw_digest(self,t):
        self.proof['raw']=sha(t.contiguous().cpu().numpy().tobytes())
    def require_correlated_hip_trace(self,required,calls):
        self.proof.update(calls={k:calls[k] for k in required},regions=self.regions,watermarks=calls['watermark'])
        validate(self.stage,self.proof)
    def persist_readonly(self,data,fp):
        check(self.stage=='build' and self.proof['conditioning']==fp,'wrong object')
        self.result=data
    def private_watermarked_output(self,wav,sr):
        t=self.torch
        check(self.stage in ('F','S') and sr==24000 and 0<wav.numel()<=sr*30 and
              wav.ndim==2 and wav.shape[0]==1 and t.isfinite(wav).all().item() and
              wav.abs().max().item()>0,'bad watermarked output')
        self.result=wav.detach().to(dtype=t.float32).contiguous().cpu().numpy().tobytes()
        self.proof.update(format='mono-f32le',sample_rate=sr,samples=wav.numel())
    def probe(self,torch):
        self.verify_runtime_and_device(torch)
        with self.measured_trace_context():
            with self.region('probe',1):
                x=torch.arange(32,device='cuda:0',dtype=torch.float32)
                y=x.square()
                check(str(x.device)==str(y.device)=='cuda:0','probe placement')
                self.operation('probe','square',(str(x.device),),(str(y.device),))
        check(y[-1].item()==961,'probe result')
        self.require_correlated_hip_trace({'probe'},Counter(probe=1))
        self.result=b'probe-verified'
    def finish(self):
        self.require_parent_lease_monitor_and_deadline()
        self.proof.update(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          peak_allocated=self.torch.cuda.max_memory_allocated(0))
        validate(self.stage,self.proof)
        check(self.result,'no result')
        return self.result,self.proof
