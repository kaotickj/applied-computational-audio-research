"""Non-inference only. Fixed bootstrap and isolated standard-library fixture.
No renderer, credential, user command, transcript or hardware reader is accepted.
"""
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

class Descriptor:
    """Give the pinned controller an alias of one pre-opened file description.
    Only the controller calls LOCK_EX on this description. The custodian retains
    the open description until the supervisor, leader and descendants are gone.
    """
    def __init__(self,fd,path):
        self.fd=fd
        self.path=path
        self.used=False
    def open(self,p,flags):
        assert p==self.path and flags==os.O_RDWR|os.O_NOFOLLOW
        assert not self.used and same(self.fd,p)
        self.used=True
        return os.dup(self.fd)
    def __getattr__(self,k):
        return getattr(os,k)

def bootstrap(folder,paths,lease,case):
    # The bootstrap is the installed immutable script. Neither Python import
    # root contains the application, the model, or a real implementation.
    pkg=folder/'fake'/'chatterbox_studio'
    pkg.mkdir(parents=True)
    (pkg/'__init__.py').write_bytes(b'')
    (pkg/'rocm_child.py').write_bytes(Path('fixture.py').read_bytes())
    assert sha(pkg/'rocm_child.py')==read(Path('spec.json'))['public_context']['frozen_files']['fixture.py']
    req={'kind':'fixture-only','case':case,'lease':str(lease),
         'source_root':str(pkg.parent),'overlay':str(pkg.parent),
         'parent_pid':os.getpid() if case!='wrong_parent' else -1}
    put(folder/'request.json',req)
    return [paths['python'],'-I','-S','-B','-u','-X','faulthandler',paths['bootstrap'],
            str(folder/'request.json'),str(folder/'response.json')]

def supervise(c,folder,lease,fd,case,paths,scenario):
    def cancel(sig,frame):
        raise KeyboardInterrupt('fixture cancellation')
    signal.signal(signal.SIGTERM,cancel)
    signal.signal(signal.SIGINT,cancel)
    c.os=Descriptor(fd,lease)
    command=bootstrap(folder,paths,lease,case)
    def read_sample():
        assert same(fd,lease) and occupied(lease)
        return scenario(folder,case)
    result=c._run(command,folder,read=read_sample,lock_path=lease,
                  timeout=1.25 if case=='wall' else (38 if case=='expiry' else 8),
                  env={'LC_ALL':'C.UTF-8','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
    assert c.os.used
    put(folder/'monitor.json',result)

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

def run_case(c,folder,case,paths,scenario):
    assert not children()
    lease=c.LOCK if case=='shared' else folder/'fixture.lock'
    if case!='shared':
        lease.write_bytes(b'unchanged synthetic lease\n')
    initial=lease.lstat()
    assert stat.S_ISREG(initial.st_mode)
    fd=os.open(lease,os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK)
    assert same(fd,lease)
    hold=None
    monitor=None
    observed={}
    stop=[]
    def request_stop(sig,frame):
        stop.append(sig)
    old={s:signal.signal(s,request_stop) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        if case=='busy':
            hold=os.open(lease,os.O_RDWR|os.O_NOFOLLOW)
            fcntl.flock(hold,fcntl.LOCK_EX|fcntl.LOCK_NB)
        monitor=os.fork()
        if monitor==0:
            try:
                if hold is not None: os.close(hold)
                supervise(c,folder,lease,fd,case,paths,scenario)
                os._exit(0)
            except BaseException:
                (folder/'monitor-error.private').write_text(traceback.format_exc())
                os._exit(73)
        start=time.monotonic()
        while True:
            pid,status=os.waitpid(monitor,os.WNOHANG)
            if pid:
                observed['monitor_exit']=os.waitstatus_to_exitcode(status)
                break
            if stop or time.monotonic()-start>45:
                os.kill(monitor,signal.SIGTERM)
                if time.monotonic()-start>47:
                    os.kill(monitor,signal.SIGKILL)
            time.sleep(.015)
        monitor_pid=monitor
        monitor=None
        observed['held_after_monitor']=occupied(lease)
        if (folder/'boot.json').is_file():
            info=read(folder/'boot.json')
            observed['direct']=info['leader']==info['pgid']==info['session'] and info['monitor']==monitor_pid
            observed['live_before_drain']=len(c.live_group(info['leader']))
        observed['reaped']=drain(folder)
        observed['held_after_drain']=occupied(lease)
        observed['gone']=not children() and (not (folder/'boot.json').exists() or not c.live_group(info['leader']))
        assert observed['gone'] and same(fd,lease)
    finally:
        if monitor:
            try:
                os.kill(monitor,signal.SIGKILL)
                os.waitpid(monitor,0)
            except (ChildProcessError,ProcessLookupError):
                pass
        drain(folder)
        if hold is not None: os.close(hold)
        os.close(fd)
        for s,h in old.items(): signal.signal(s,h)
    assert not stop
    observed['unchanged']=os.path.samestat(initial,lease.lstat()) and lease.stat().st_size==initial.st_size
    if case!='shared':
        observed['unchanged'] &= lease.read_bytes()==b'unchanged synthetic lease\n'
    observed['released']=not occupied(lease)
    observed['elapsed']=round(time.monotonic()-start,4)
    summary=read(folder/'monitor.json') if (folder/'monitor.json').is_file() else {}
    marker=read(folder/'response.json') if (folder/'response.json').is_file() else {}
    observed['fixture_complete']=bool(
        observed.get('direct') and observed['monitor_exit']==0 and
        summary.get('outcome')=='completed' and summary.get('returncode')==0 and
        summary.get('lock_acquired') and summary.get('cleanup_verified') and
        observed['held_after_monitor'] and observed['held_after_drain'] and
        observed['unchanged'] and observed['gone'] and observed['released'] and
        not observed.get('live_before_drain') and
        marker=={'simulation':True,'finished':True})
    put(folder/'custodian.json',observed)
    return observed
