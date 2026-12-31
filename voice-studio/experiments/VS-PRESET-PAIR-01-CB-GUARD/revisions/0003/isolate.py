"""Restrict this dedicated child only. Linux x86-64. Deny when unavailable."""
import ctypes as ct,os,signal,socket,struct,sys,resource
from pathlib import Path
from wire import check

def arm(parent):
    check(os.getppid()==parent and parent>1,'parent missing')
    libc=ct.CDLL(None,use_errno=True)
    check(libc.prctl(1,int(signal.SIGKILL),0,0,0)==0 and os.getppid()==parent,'parent death guard')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))

def confine(roots,scratch,devices=()):
    check(os.uname().machine=='x86_64' and sys.platform=='linux','Linux ABI')
    libc=ct.CDLL(None,use_errno=True)
    check(libc.prctl(38,1,0,0,0)==0,'no new privileges')
    lib=ct.CDLL('libseccomp.so.2')
    # Read/write/execute/create/remove/truncate/refer. Require Landlock ABI 3+.
    check(libc.syscall(444,0,0,1)>=3,'Landlock unavailable')
    bits=(1<<15)-1
    fd=libc.syscall(444,struct.pack('Q',bits),8,0)
    check(fd>=0,'ruleset')
    def allow(path,rights):
        p=os.open(path,os.O_PATH|os.O_CLOEXEC)
        try:check(libc.syscall(445,fd,1,struct.pack('=Qi',rights,p),0)==0,'path rule')
        finally:os.close(p)
    try:
        for d in roots:allow(d,13 if Path(d).is_dir() else 4)
        for d in devices:allow(d,6)
        allow(scratch,bits&~1)
        check(libc.syscall(446,fd,0)==0,'restriction')
    finally:os.close(fd)
    # Deny creation of internet sockets at the syscall boundary, before ML imports.
    ptr=ct.c_void_p
    lib.seccomp_init.restype=ptr
    ctx=ptr(lib.seccomp_init(ct.c_uint32(0x7fff0000)))
    check(ctx.value,'seccomp context')
    class Filter(ct.Structure):
        _fields_=[('arg',ct.c_uint),('op',ct.c_int),('a',ct.c_uint64),('b',ct.c_uint64)]
    try:
        nr=lib.seccomp_syscall_resolve_name(b'socket')
        check(nr>=0,'socket syscall')
        for family in (socket.AF_INET,socket.AF_INET6):
            cmp=Filter(0,4,int(family),0)
            check(lib.seccomp_rule_add_array(ctx,0x50001,nr,1,ct.byref(cmp))==0,'network rule')
        check(lib.seccomp_load(ctx)==0,'network isolation')
    finally:lib.seccomp_release(ctx)
