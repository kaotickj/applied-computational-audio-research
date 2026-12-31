"""Linux sealed descriptors. No caller-selected paths or executable in a request."""
import fcntl,hashlib,json,os,stat,struct
from pathlib import Path
CAP=64*1024*1024
FLAGS=fcntl.F_SEAL_SEAL|fcntl.F_SEAL_GROW|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_WRITE
def check(ok,reason):
    if not ok:raise ValueError(reason)
def sha(b):return hashlib.sha256(b).hexdigest()
def pack(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def new():
    return os.memfd_create('private-stage',os.MFD_ALLOW_SEALING|os.MFD_CLOEXEC)
def write(fd,data):
    check(0<len(data)<=CAP and os.fstat(fd).st_size==0,'envelope length')
    view=memoryview(data)
    while view:
        n=os.write(fd,view)
        check(n>0,'short write')
        view=view[n:]
    fcntl.fcntl(fd,fcntl.F_ADD_SEALS,FLAGS)
def read(fd):
    st=os.fstat(fd)
    check(stat.S_ISREG(st.st_mode) and st.st_nlink==0 and 0<st.st_size<=CAP,'not bounded')
    check(fcntl.fcntl(fd,fcntl.F_GET_SEALS)&FLAGS==FLAGS,'unsealed')
    data=os.pread(fd,st.st_size,0)
    check(len(data)==st.st_size,'short read')
    return data
def frame(meta,payload):
    head=pack(meta)
    check(len(head)<=4*1024*1024,'oversized header')
    return struct.pack('!I',len(head))+head+payload
def parse(raw):
    n=struct.unpack('!I',raw[:4])[0]
    check(0<n<=min(len(raw)-4,4*1024*1024),'bad framing')
    header=raw[4:4+n]
    meta=json.loads(header)
    check(type(meta) is dict and pack(meta)==header,'ambiguous header')
    return meta,raw[4+n:]
def validate(req,payload,parent):
    check(set(req)=={'run','parent','stage','input','fingerprint','mode','case','expires','sequence','authorization'},'request schema')
    check(type(req['parent']) is int and parent==req['parent'],'wrong parent')
    check(req['mode'] in ('fixture','hardware') and req['stage'] in ('probe','build','F','S'),'mode')
    check(req['sequence']=={'probe':0,'build':1,'F':2,'S':3}[req['stage']],'stage order')
    check(req['input']==sha(payload) and len(bytes.fromhex(req['run']))==32,'input identity')
    check((req['stage']=='probe')==(not payload),'input kind')
    check((req['stage']=='S' and len(bytes.fromhex(req['fingerprint']))==32) or
          (req['stage']!='S' and req['fingerprint']==''),'preset identity')
    check(type(req['expires']) is int and req['expires']>__import__('time').monotonic_ns(),'expired')
    if req['mode']=='fixture':check(req['authorization']=={},'unexpected release')
    else:check(req['case']=='live','invalid target')
def output(req,data,proof):
    return frame(dict(run=req['run'],stage=req['stage'],request=sha(pack(req)),digest=sha(data),proof=proof),data)
def verify(req,raw):
    meta,data=parse(raw)
    check(set(meta)=={'run','stage','request','digest','proof'},'response schema')
    check(meta['run']==req['run'] and meta['stage']==req['stage'] and meta['request']==sha(pack(req)),'reply mismatch')
    check(data and meta['digest']==sha(data),'output checksum')
    p=meta['proof']
    check(p['mode']==req['mode'] and p['stage']==req['stage'],'proof binding')
    if req['stage']=='S':check(p['conditioning']==req['fingerprint'],'restored object')
    return data,p
def commit(folder,name,b):
    check(name in {'build','F','S','probe','events','failure','stage-proof'},'unknown output')
    st=folder.lstat()
    check(stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid() and st.st_mode&0o077==0,'directory')
    dfd=os.open(folder,os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        check(os.path.samestat(st,os.fstat(dfd)),'directory changed')
        fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=dfd)
        with os.fdopen(fd,'wb') as out:
            out.write(b)
            out.flush()
            os.fsync(out.fileno())
        os.fsync(dfd)
    finally:os.close(dfd)
