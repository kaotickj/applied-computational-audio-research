"""Offline event contract. Dictionaries are synthetic, never evidence of actual HIP execution."""
from copy import deepcopy

ENCODERS=('speaker_lstm','speaker_projection','campplus','speech_tokenizer')
RENDER=('t3','flow','decoder','raw_wave')
DEVICE='hip:0'

def fixture(mode):
    assert mode in ('F','S')
    stages=(ENCODERS if mode=='F' else ('restore',))+RENDER
    return dict(mode=mode, seed=503, extraction_seed=731 if mode=='F' else None,
                extract=int(mode=='F'), ref_reads=int(mode=='F'), default=False,
                artifact_checked=mode=='S', trusted_bytes=mode=='S',
                before='example', after='example', watermark='cpu-perth',
                engine='fixture-v1', voice='synthetic-1',
                vectors=(9,256,4) if mode=='F' else None,
                host=('file','resample','features','average','norm') if mode=='F' else ('file',),
                events={s:dict(parameter=DEVICE,input=DEVICE,output=DEVICE,execution=DEVICE)
                        for s in stages})

def accept(x,mode):
    """Fail closed for mismatched extraction, identity, seed, default or device fields."""
    if mode not in ('F','S') or x.get('mode')!=mode: return False
    fresh=mode=='F'
    if (x.get('seed')!=503 or x.get('extraction_seed',-1)!=(731 if fresh else None)
        or x.get('engine')!='fixture-v1' or x.get('voice')!='synthetic-1'
        or x.get('default') is not False or x.get('watermark')!='cpu-perth'
        or x.get('extract')!=int(fresh) or x.get('ref_reads')!=int(fresh)
        or x.get('artifact_checked') is not (not fresh) or x.get('trusted_bytes') is not (not fresh)
        or x.get('before')!='example' or x.get('after')!=x.get('before')): return False
    if fresh:
        if x.get('vectors')!=(9,256,4):return False
        allowed={'file','resample','features','average','norm'}
    else:
        if x.get('vectors','missing') is not None:return False
        allowed={'file'}
    if not x.get('host') or not set(x['host'])<=allowed:return False
    events=x.get('events',{})
    expected=set(RENDER)| (set(ENCODERS) if fresh else {'restore'})
    return set(events)==expected and all(e==dict(parameter=DEVICE,input=DEVICE,
        output=DEVICE,execution=DEVICE) for e in events.values())

def contracts():
    for mode in ('F','S'):
        valid=fixture(mode)
        yield mode+'-valid',mode,valid,True
        for stage in valid['events']:
            x=deepcopy(valid)
            x['events'][stage]['execution']='cpu'
            yield mode+'-host-'+stage,mode,x,False
        for key,val in [('seed',731),('default',True),('after','changed'),('voice','wrong'),
                        ('watermark','missing'),('host',('file','neural')),('extract',2)]:
            x=deepcopy(valid)
            x[key]=val
            yield mode+'-wrong-'+key,mode,x,False
        for key in ('parameter','input','output','execution'):
            x=deepcopy(valid)
            del x['events']['t3'][key]
            yield mode+'-missing-'+key,mode,x,False
    for key,val in [('ref_reads',1),('trusted_bytes',False),('artifact_checked',False)]:
        x=fixture('S')
        x[key]=val
        yield 'S-forbidden-'+key,'S',x,False
