"""Single one-shot custodian. Only the fixture runner has a currently admitted scope."""
import fcntl,json,os,select,signal,socket,stat,subprocess,sys,time
from pathlib import Path
import wire
from wire import check,pack,sha
from guard import occupied,same,children,state,drain
from authority import authorize
from deadline import Gate,arm_timer
from isolate import arm
from correlation import validate as trace_ok

def monitor(c,side,parent,mode,case):
    arm(parent)
    source=c.sensor_reader() if mode=='hardware' else None
    index=0
    while True:
        if source:sample=c.checked_temperatures(source)
        else:
            sample=dict(edge=55,mem=62,junction=69)
            if case=='hot' and not index:sample['junction']=98
            if index==1 and case in ('critical','cycle','lost','missing_sensor'):sample['junction']=98
            if index==2:
                if case=='critical':sample.update(mem=108,junction=85)
                elif case=='lost':os.kill(os.getpid(),signal.SIGKILL)
                elif case=='missing_sensor':del sample['mem']
                elif case=='cycle':sample['junction']=85
        side.send(pack([time.monotonic_ns(),sample]))
        if not source:delay=.055
        else:delay=c.evaluate(sample)[1]
        if source and not delay:return
        time.sleep(delay)
        index+=1

def custody(c,folder,code,req,payload,details):
    stage=req['stage']
    live=req['mode']=='hardware'
    if live:authorize(req['authorization'],stage)
    wire.validate(req,payload,os.getpid())
    path=c.LOCK if live else folder/'fixture.lock'
    if not live:
        check(not path.exists() and path!=c.LOCK,'temporary lease')
        with path.open('xb') as f:f.write(b'dummy only')
    check(not children(),'preexisting child')
    gate=Gate(c)
    scratch=folder/'scratch'
    scratch.mkdir(mode=0o700)
    log=[]
    fd=os.open(path,os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK)
    check(same(fd,path),'invalid inode')
    w=mon=None
    owned=False
    fds=[]
    rx,tx=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    parent=os.getpid()
    signals=[]
    clocks=[]
    cancelled=[]
    old={s:signal.signal(s,lambda sig,f:cancelled.append(sig)) for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP)}
    details.update(dispatches=0,signals=signals,accepted=False)
    def send(action):
        if not w:raise ValueError('preflight hot')
        if action=='stop':arm_timer(timer,gate.deadline)
        elif time.monotonic_ns()>=gate.deadline:raise ValueError('expired resume')
        os.killpg(w.pid,signal.SIGSTOP if action=='stop' else signal.SIGCONT)
        signals.append(action)
        if action=='continue':arm_timer(timer,0)
    def launch():
        nonlocal w
        check(not cancelled and time.monotonic_ns()<req['expires'] and same(fd,path),'no admission')
        env={'LC_ALL':'C.UTF-8','HOME':str(scratch),'TMPDIR':str(scratch),
             'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PATH':'/usr/bin:/bin'}
        cmd=[sys.executable,'-I','-S','-B','-u',str(code/'entry.py'),str(parent),str(inp),str(out)]
        with (folder/'worker.private').open('xb') as stream:
            w=subprocess.Popen(cmd,start_new_session=True,pass_fds=(inp,out,fd),cwd=folder,env=env,
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
        details['dispatches']+=1
        check(os.getpgid(w.pid)==os.getsid(w.pid)==w.pid,'group')
    def event():
        ready,_,_=select.select([rx,timer,wall],[],[],.6)
        if not ready:return gate.fail('stale')
        sample=None
        if rx in ready:
            raw=rx.recv(1024,socket.MSG_DONTWAIT)
            if not raw:return gate.fail('monitor_loss')
            stamp,sample=json.loads(raw)
            if not 0<=time.monotonic_ns()-stamp<500_000_000:return gate.fail('stale')
            if clocks and stamp<=clocks[-1]:return gate.fail('replay')
            clocks.append(stamp)
            log.append([stamp,sample])
        if cancelled:return gate.fail('cancelled')
        if wall in ready:return gate.fail('wall')
        if not same(fd,path):return gate.fail('inode')
        try:return gate.event(sample,expired=timer in ready,signal=send)
        except ValueError as ex:return gate.fail(str(ex))
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        owned=True
        check(occupied(path),'unheld lease')
        if live:
            from live import idle
            details['busy_before']=idle(c,req['authorization'])
            check(0<=details['busy_before']<=100,'GPU counter invalid')
        timer=os.timerfd_create(time.CLOCK_MONOTONIC,flags=os.TFD_NONBLOCK|os.TFD_CLOEXEC)
        fds.append(timer)
        wall=os.timerfd_create(time.CLOCK_MONOTONIC,flags=os.TFD_NONBLOCK|os.TFD_CLOEXEC)
        fds.append(wall)
        arm_timer(wall,req['expires'])
        inp=wire.new()
        out=wire.new()
        fds.extend([inp,out])
        wire.write(inp,wire.frame(req,payload))
        mon=os.fork()
        if mon==0:
            try:
                rx.close()
                for f in fds+[fd]:os.close(f)
                monitor(c,tx,parent,req['mode'],req['case'])
                os._exit(0)
            except BaseException:os._exit(79)
        tx.close()
        check(event()=='hold',gate.abort or 'preflight')
        check(gate.dispatch(launch),'dispatch refused')
        while True:
            action=event()
            if gate.abort:raise ValueError(gate.abort)
            if w.poll() is not None:
                details['worker_exit']=w.returncode
                check(w.returncode==0,'trace rejected' if w.returncode==65 else 'worker rejected')
                check(not gate.deadline and not c.live_group(w.pid) and set(children())=={mon},'uncontained')
                break
            # No helper processes are allowed. Threads inside the worker are permitted.
            if set(children())!={mon,w.pid}:raise ValueError('escaped child')
            if c.live_group(w.pid) not in ([w.pid],[]):raise ValueError('extra process')
        check(not cancelled and time.monotonic_ns()<req['expires'],'late')
        incoming=wire.read(out)
        data,proof=wire.verify(req,incoming)
        trace_ok(stage,proof)
        check(not cancelled and time.monotonic_ns()<req['expires'] and same(fd,path),'late validation')
        check(not c.live_group(w.pid) and set(children())=={mon} and state(mon)[0] not in ('Z','X'),'custody lost')
        wire.commit(folder,stage,incoming)
        details['accepted']=True
        return data,proof
    except BaseException as ex:
        gate.fail(str(ex))
        raise
    finally:
        # No second worker is admitted, even after cancellation or a partial reply.
        if w and w.poll() is None:
            try:os.killpg(w.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            w.wait()
        if mon:
            try:os.kill(mon,signal.SIGKILL)
            except ProcessLookupError:pass
        if owned:
            details['held_before_reap']=occupied(path)
            drain(folder)
            details['empty']=not children() and (not w or not c.live_group(w.pid))
            details['held_after_reap']=same(fd,path) and occupied(path)
            check(details['held_after_reap'] and details['empty'],'unverified cleanup')
        rx.close()
        tx.close()
        for f in fds:os.close(f)
        os.close(fd)
        if not live:details['released']=not occupied(path)
        for sig,handler in old.items():signal.signal(sig,handler)
        wire.commit(folder,'events',pack(dict(log=log,signals=signals,abort=gate.abort)))
