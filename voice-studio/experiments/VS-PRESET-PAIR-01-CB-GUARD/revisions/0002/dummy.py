"""Only an owned counting fixture. No inference dependencies or live mode."""
import ctypes,fcntl,json,os,signal,sys,time
from pathlib import Path
from adapter import accept,fixture

def arm(parent):
    if os.getppid()!=parent:raise SystemExit(41)
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,int(signal.SIGKILL),0,0,0)!=0 or os.getppid()!=parent:raise SystemExit(41)

def note(p,v):
    tmp=p.with_suffix('.new')
    tmp.write_text(json.dumps(v))
    os.replace(tmp,p)

def busy(path):
    fd=os.open(path,os.O_RDWR|os.O_NOFOLLOW)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
    finally:os.close(fd)

def work():
    folder=Path(sys.argv[1])
    monitor=int(sys.argv[2])
    mode=sys.argv[3]
    arm(monitor)
    assert __debug__ and os.geteuid()!=0 and sys.flags.no_site
    assert not {'torch','chatterbox','onnxruntime','numpy'} & sys.modules.keys()
    leader=os.getpid()
    assert leader==os.getpgrp()==os.getsid(0)
    assert busy(folder/'fixture.lock') and accept(fixture(mode),mode)
    member=os.fork()
    if not member:
        # Deliberately unarmed descendant for the group cleanup challenge.
        # Otherwise set a new parent-death signal, which fork clears.
        if folder.name=='escape':os.setsid()
        else:arm(leader)
        assert os.getpgrp()==(os.getpid() if folder.name=="escape" else leader) and busy(folder/'fixture.lock')
    if member:
        note(folder/'boot.json',dict(leader=leader,member=member,monitor=monitor,mode=mode))
    deadline=time.monotonic()+45
    n=0
    while time.monotonic()<deadline:
        n+=1
        note(folder/('leader.json' if member else 'member.json'),[os.getpid(),os.getpgrp(),n])
        if (folder/'finish').exists():
            if member:
                assert os.waitpid(member,0)==(member,0)
                assert busy(folder/'fixture.lock')
                note(folder/'completed.json',{'mode':mode,'synthetic':True})
            return
        time.sleep(.015)
    raise SystemExit(42)

if __name__=='__main__':work()
