"""Fixture-only custodian derived from ACAR VS-MULTI-REVIEW-01-GUARD r1."""
import ctypes
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import stat
import sys
import time
import traceback

def read(p):
    return json.loads(p.read_text())
def put(p,obj):
    q=p.with_suffix(p.suffix+'.temp')
    with q.open('w') as f:
        json.dump(obj,f,indent=2,sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(q,p)
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def same(fd,p):
    st=os.fstat(fd)
    return stat.S_ISREG(st.st_mode) and os.path.samestat(st,p.lstat())
def occupied(p):
    fd=os.open(p,os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        assert same(fd,p)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
    finally:
        os.close(fd)
def state(pid):
    try:
        f=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        return f[0],int(f[1]),int(f[2]),int(f[3])
    except FileNotFoundError:
        return None
def children():
    me=str(os.getpid())
    return [int(x) for x in Path('/proc',me,'task',me,'children').read_text().split()]
def setup(paths,pins):
    assert sys.platform=='linux' and os.geteuid()!=0 and __debug__ and not children()
    for k,h in pins['code'].items():
        assert sha(Path(paths[k]))==h,k
    assert not any(x in sys.modules for x in ('controller','thermal_guard','torch','chatterbox'))
    for name in ('thermal_guard','controller'):
        src=importlib.util.spec_from_file_location(name,paths[name])
        mod=importlib.util.module_from_spec(src)
        sys.modules[name]=mod
        src.loader.exec_module(mod)
    assert (mod.PAUSE_C,mod.RESUME_C,mod.MAX_PAUSE_S)==(98,85,30)
    assert mod.CRITICAL=={'edge':110,'junction':110,'mem':108}
    libc=ctypes.CDLL(None,use_errno=True)
    # Child subreaper scope is this isolated suite process only.
    assert libc.prctl(36,1,0,0,0)==0
    return mod

def drain(folder):
    # A separate clean subreaper process has only this case's descendants.
    # Do not close the last lease descriptor while any owned child survives.
    observed=[]
    while True:
        try:
            who,status=os.waitpid(-1,os.WNOHANG)
        except ChildProcessError:
            assert not children()
            return observed
        if who:
            observed.append([who,os.waitstatus_to_exitcode(status)])
            continue
        for child in children():
            s=state(child)
            if s and s[1]==os.getpid() and s[0] not in ('Z','X'):
                try:
                    if s[2]==s[3]==child and child!=os.getpgrp():
                        os.killpg(child,signal.SIGKILL)
                    else:
                        os.kill(child,signal.SIGKILL)
                except ProcessLookupError:
                    pass
        time.sleep(.02)

