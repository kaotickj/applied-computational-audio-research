"""Correlate positive-duration device events with explicit per-invocation regions."""
from wire import check
REFERENCE={'ve_lstm','ve_proj','camp','s3_encoder','s3_quantizer'}
RENDER={'t3','flow','decoder'}
def labels(stage):
    if stage=='probe':return {'probe'}
    return (REFERENCE if stage!='S' else set()) | (RENDER if stage!='build' else set())
def validate(stage,proof):
    expected=labels(stage)
    calls=proof['calls']
    check(set(calls)==expected,'stage coverage')
    for name,count in calls.items():
        check(type(count) is int and 0<count<=64,'call count')
        if name in ('s3_encoder','s3_quantizer'):check(count==2,'reference token count')
        elif name not in ('ve_lstm','ve_proj'):check(count==1,'single call required')
    check(calls.get('ve_lstm')==calls.get('ve_proj'),'partial coverage')
    keys={f'{name}.{i+1}' for name,count in calls.items() for i in range(count)}
    check(set(proof['regions'])==keys,'missing region')
    for row in proof['regions'].values():
        check(row['kernels']>0 and row['devices']==[0] and row['duration_us']>0,'hardware evidence')
        check(not row['legacy'] and row['ops']>0 and row['placement']==['cuda:0'],'execution mismatch')
    check(proof['extractions']==int(stage in ('build','F')),'unexpected reference access')
    check(proof['watermarks']==int(stage in ('F','S')),'watermark')
    if stage!='probe':check(len(bytes.fromhex(proof['conditioning']))==32,'conditioning digest')
    if stage in ('F','S'):check(len(bytes.fromhex(proof['raw']))==32 and proof['seed']==503,'render evidence')
    return True
def correlate(events,ops):
    rows={}
    device_events=set()
    for event in events:
        if str(event.device_type).split('.')[-1] in ('CUDA','HIP'):
            device_events.add((event.name,event.device_index))
    for evt in events:
        if not evt.name.startswith('acar/'):continue
        tag=evt.name[5:]
        check(tag not in rows and tag in ops,'duplicate or unknown region')
        stack=[evt]
        devices=set()
        count=0
        duration=0.
        legacy=False
        while stack:
            x=stack.pop()
            stack.extend(x.cpu_children)
            legacy |= bool(x.is_legacy)
            for k in x.kernels:
                if any(v in k.name.lower() for v in ('memcpy','memset','synchroniz','memory copy')):continue
                check((k.name,k.device) in device_events and k.device==0 and k.duration>0,'unlinked device')
                count+=1
                devices.add(k.device)
                duration+=float(k.duration)
        rows[tag]=dict(kernels=count,devices=sorted(devices),duration_us=duration,legacy=legacy,
                       ops=ops[tag]['ops'],placement=sorted(ops[tag]['placement']))
    return rows
