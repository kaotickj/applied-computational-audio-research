"""Isolated worker. Descriptors only. No user command or inherited raw-reference directory."""
import os,sys,signal,time,socket
from pathlib import Path
root=Path(__file__).resolve().parent
if __name__=='__main__':
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and __debug__):sys.exit(74)
    sys.path.insert(0,str(root))
from wire import check,read,write,parse,validate,output,sha
from isolate import arm,confine
from authority import authorize
from correlation import labels,validate as check_trace

def fixture(req,payload):
    check(not {'torch','numpy','chatterbox','onnxruntime'}&sys.modules.keys(),'runtime imported')
    try:
        with open('denied-canary','rb'):pass
    except PermissionError:pass
    else:raise ValueError('filesystem not restricted')
    try:s=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    except PermissionError:pass
    else:
        s.close()
        raise ValueError('network not restricted')
    stage=req['stage']
    calls={n:(2 if n in ('s3_encoder','s3_quantizer') else 1) for n in labels(stage)}
    regions={f'{n}.{i+1}':dict(ops=1,kernels=1,devices=[0],duration_us=1.,legacy=False,placement=['cuda:0'])
             for n,count in calls.items() for i in range(count)}
    proof=dict(mode='fixture',stage=stage,calls=calls,regions=regions,extractions=int(stage in ('F','build')),
               watermarks=int(stage in ('F','S')),conditioning=sha(b'example'),raw=sha(b'dummy'),seed=503)
    if req['case']=='missing':regions.pop(next(iter(regions)))
    if req['case']=='fallback':next(iter(regions.values()))['placement']=['cpu']
    if req['case']=='reextract':proof['extractions']=1
    if req['case'] in ('cycle','critical','lost','missing_sensor'):time.sleep(.33)
    if req['case']=='linger':time.sleep(4)
    if req['case']=='fail':raise RuntimeError('injected error')
    if req['case']=='partial':os._exit(0)
    try:check_trace(stage,proof)
    except ValueError:raise SystemExit(65)
    return b'counter-'+stage.encode(),proof

def main():
    os.umask(0o077)
    parent,infd,outfd=map(int,sys.argv[1:])
    arm(parent)
    check(os.getuid()!=0 and os.getpgrp()==os.getsid(0)==os.getpid(),'session')
    req,payload=parse(read(infd))
    os.close(infd)
    validate(req,payload,parent)
    scratch=Path.cwd()/'scratch'
    common=[Path('/usr'),root]
    if req['mode']=='fixture':
        confine(common,scratch)
        data,proof=fixture(req,payload)
    else:
        auth=req['authorization']
        authorize(auth,req['stage'])
        runtime=auth['runtime']
        paths=[runtime[k] for k in ('overlay','app','site')]
        readonly=common+paths+['/etc','/sys','/proc/self','/opt/gnb-reading-voice']
        if req['stage']!='probe':readonly.append(runtime['weights'])
        confine(readonly,scratch,['/dev/null','/dev/urandom','/dev/kfd',runtime['render']])
        sys.path[1:1]=paths
        from binding import Hardware
        from direct import one_shot
        seal=Hardware(req,payload,parent)
        one_shot(seal)
        data,proof=seal.finish()
    check(os.getppid()==parent and time.monotonic_ns()<req['expires'],'late')
    raw=output(req,data,proof)
    if req['case']=='tamper':raw=raw[:-1]+bytes([raw[-1]^1])
    write(outfd,raw)
    os.close(outfd)
if __name__=='__main__':main()
