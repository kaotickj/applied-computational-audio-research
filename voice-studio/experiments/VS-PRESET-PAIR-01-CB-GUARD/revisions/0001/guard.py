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

from dummy import arm

CASES={'F-cycle':'completed','S-cycle':'completed','F-busy':'gpu_lock_busy',
       'S-parent-mismatch':'worker_failed','F-monitor-active':'supervisor_lost',
       'S-monitor-paused':'supervisor_lost','S-orphan':'supervisor_lost',
       'F-telemetry':'interrupted_or_failed','S-critical':'thermal_hard_kill',
       'F-cancel':'cancelled','S-deadline':'pause_recovery_timeout'}

def monitor(c,folder,fd,parent):
    arm(parent)
    case=folder.name
    lock=folder/'fixture.lock'
    c.os=Descriptor(fd,lock)
    pid=os.getpid()
    worker=[sys.executable,'-E','-s','-S','-B','-u','dummy.py',str(folder),
            str(-1 if case=='S-parent-mismatch' else pid),case[0]]
    phase=0
    stopped=None
    def sample():
        nonlocal phase,stopped
        assert same(fd,lock) and occupied(lock)
        t={'edge':53.,'mem':61.,'junction':64.}
        if phase==3 or not all((folder/n).is_file() for n in ('boot.json','leader.json','member.json')):return t
        boot=read(folder/'boot.json')
        a,b=[read(folder/n) for n in ('leader.json','member.json')]
        leader,member=boot['leader'],boot['member']
        assert boot['monitor']==pid and a[:2]==[leader,leader] and b[:2]==[member,leader]
        if min(a[2],b[2])<2:return t
        if case=='F-monitor-active':
            put(folder/'fault.json',{'active':True})
            os.kill(pid,signal.SIGKILL)
        if phase==0:
            phase=1
            t['junction']=98.
        elif phase==1:
            if not all(state(p)[0]=='T' for p in (leader,member)):
                t['junction']=98.
                return t
            if stopped is None:
                stopped=(a[2],b[2])
                t['junction']=86.
                return t
            assert stopped==(a[2],b[2])
            put(folder/'fault.json',{'both_stopped':True,'counters_stable':True})
            if case in ('S-orphan','S-monitor-paused'):os.kill(pid,signal.SIGKILL)
            if case=='F-cancel':os.kill(pid,signal.SIGINT)
            if case=='F-telemetry':del t['mem']
            elif case=='S-critical':t.update(mem=108.,junction=85.)
            elif case=='S-deadline':t['junction']=86.
            else:
                t['junction']=85.
                phase=2
        elif phase==2:
            if a[2]>stopped[0] and b[2]>stopped[1]:
                put(folder/'resume.json',{'both_progressed':True})
                phase=3
                (folder/'finish').touch()
        return t
    result=c._run(worker,folder,read=sample,lock_path=lock,
                  timeout=36 if case=='S-deadline' else 6,env={'LC_ALL':'C.UTF-8'})
    assert c.os.used
    put(folder/'monitor.json',result)

def case_run(c,folder):
    assert folder.name in CASES and not children()
    case=folder.name
    folder.mkdir(mode=0o700)
    lease=folder/'fixture.lock'
    initial=b'fixture only\n'
    with lease.open('xb') as out:out.write(initial)
    fd=os.open(lease,os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK)
    assert same(fd,lease) and lease.lstat().st_nlink==1
    owner=os.getpid()
    holder=None
    pid=None
    data={}
    stop=[]
    def cancel(sig,frame):stop.append(sig)
    old={s:signal.signal(s,cancel) for s in (signal.SIGTERM,signal.SIGINT)}
    start=time.monotonic()
    try:
        if case=='F-busy':
            holder=os.open(lease,os.O_RDWR|os.O_NOFOLLOW)
            fcntl.flock(holder,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pid=os.fork()
        if pid==0:
            try:
                for s in old:signal.signal(s,signal.default_int_handler)
                if holder is not None:os.close(holder)
                monitor(c,folder,fd,owner)
                os._exit(0)
            except BaseException:
                (folder/'monitor-error.private').write_text(traceback.format_exc())
                os._exit(71)
        while True:
            p,status=os.waitpid(pid,os.WNOHANG)
            if p:break
            if stop or time.monotonic()-start>40:os.kill(pid,signal.SIGKILL)
            time.sleep(.01)
        pid=None
        code=os.waitstatus_to_exitcode(status)
        data.update(monitor_exit=code,held_after_monitor=occupied(lease))
        if code==-signal.SIGKILL and (folder/'boot.json').exists():
            boot=read(folder/'boot.json')
            leader,member=boot['leader'],boot['member']
            limit=time.monotonic()+1.
            while time.monotonic()<limit:
                z=[(state(i) or ('gone',))[0] in ('Z','X','gone') for i in (leader,member)]
                if z[0] and (z[1] or case=='S-orphan'):break
                time.sleep(.01)
            data.update(leader_died_before_cleanup=z[0],member_died_before_cleanup=z[1])
            if not z[1] and case=='S-orphan':
                s=state(member)
                assert s and s[0]=='T' and s[1]==owner and s[2]==s[3]==leader and leader!=os.getpgrp()
                data['held_with_orphan']=occupied(lease)
                os.killpg(leader,signal.SIGKILL)
                data['group_kill']=True
        reaped=drain(folder)
        data.update(held_after_cleanup=occupied(lease),adopted=len(reaped),
                    reaped_killed=sum(v==-signal.SIGKILL for _,v in reaped),
                    unchanged=same(fd,lease) and lease.read_bytes()==initial)
        data['empty']=not children() and (not (folder/'boot.json').exists()
                           or not c.live_group(read(folder/'boot.json')['leader']))
    finally:
        if pid:
            try:
                os.kill(pid,signal.SIGKILL)
                os.waitpid(pid,0)
            except (ChildProcessError,ProcessLookupError):pass
        drain(folder)
        if holder is not None:os.close(holder)
        os.close(fd)
        for s,h in old.items():signal.signal(s,h)
    if stop:raise KeyboardInterrupt
    data.update(released=not occupied(lease),wall_s=round(time.monotonic()-start,4))
    result=read(folder/'monitor.json') if (folder/'monitor.json').exists() else {}
    actual='supervisor_lost' if code==-signal.SIGKILL else result.get('outcome','missing')
    data.update(actual=actual,expected=CASES[case],pause=result.get('pause_count'),resume=result.get('resume_count'))
    ok=actual==CASES[case] and all(data[k] for k in ('held_after_monitor','held_after_cleanup','empty','released','unchanged'))
    if actual=='supervisor_lost':
        ok &= (data.get('leader_died_before_cleanup') is True and data['adopted']==2 and
               data['reaped_killed']==2 and not result and (folder/'fault.json').exists())
        if case=='S-orphan':ok &= bool(data.get('held_with_orphan') and data.get('group_kill') and not data.get('member_died_before_cleanup'))
        else:ok &= data.get('member_died_before_cleanup') is True
    else:
        ok &= code==0 and result.get('cleanup_verified') is True and result.get('lock_acquired')==(case!='F-busy')
    if case in ('F-busy','S-parent-mismatch'):
        ok &= not (folder/'boot.json').exists() and (case=='F-busy' or result.get('returncode')==41)
    elif case!='F-monitor-active':
        ok &= (folder/'fault.json').exists() and read(folder/'fault.json').get('counters_stable') is True
        if actual!='supervisor_lost':ok &= data['pause']==1 and data['resume']==int(case.endswith('cycle'))
    if case.endswith('cycle'):
        ok &= (folder/'resume.json').is_file() and read(folder/'completed.json')=={'mode':case[0],'synthetic':True}
    else:ok &= not (folder/'completed.json').exists()
    if case=='S-critical':ok &= result.get('breached_sensors')==['mem']
    if case=='F-telemetry':ok &= 'Required sensor missing' in str(result.get('error'))
    if case=='S-deadline':
        data['pause_s']=round((result.get('pause_intervals_seconds') or [0])[0],4)
        ok &= data['pause_s']>=30
    data['pass']=bool(ok)
    put(folder/'observations.json',data)
    return data
