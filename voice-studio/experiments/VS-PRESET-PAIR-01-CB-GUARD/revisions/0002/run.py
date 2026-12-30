"""Research fixture. No production command, device path or real sensor reader."""
import fcntl,json,os,select,signal,socket,subprocess,sys,time,traceback
from pathlib import Path
from guard import setup,children,drain,put,read,sha,state,occupied,same
from deadline import Gate,LIMIT,reading,arm_timer,boundaries
from dummy import arm

CASES={'resume':'resume','critical':'critical','loss':'telemetry_loss','death':'monitor_loss',
       'escape':'containment','expiry':'deadline'}
ns=time.monotonic_ns

def producer(sock,parent,case):
    arm(parent)
    # Data source outside the worker group. The first sample is a cool preflight.
    def emit(v):sock.send(json.dumps(v).encode())
    emit(reading(70))
    if sock.recv(32)!=b'ready':return
    emit(reading(98))
    if sock.recv(32)!=b'paused':return
    if case=='death':os.kill(os.getpid(),signal.SIGKILL)
    if case=='loss':emit({'junction':85})
    elif case=='critical':emit(reading(85,mem=108))
    elif case=='resume':emit(reading(85))
    elif case=='expiry':
        # Fixed relative phase puts the final scheduled poll past the absolute deadline.
        time.sleep(.12)
        while True:
            emit(reading(86))
            time.sleep(.25)
    time.sleep(5)

def wait_for(test):
    end=ns()+2_000_000_000
    while not test():
        if ns()>=end:raise TimeoutError('fixture readiness')
        time.sleep(.003)

def case_run(c,case):
    d=Path(case)
    d.mkdir(mode=0o700)
    path=d/'fixture.lock'
    with path.open('xb') as f:f.write(b'private dummy only')
    fd=os.open(path,os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK)
    timer=os.timerfd_create(time.CLOCK_MONOTONIC,flags=os.TFD_NONBLOCK|os.TFD_CLOEXEC)
    rx,tx=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    w=None
    mon=None
    parent=os.getpid()
    signals=[]
    attempts=[]
    gate=Gate(c)
    obs=dict(expected=CASES[case])
    def launch():
        nonlocal w
        attempts.append('launch')
        w=subprocess.Popen([sys.executable,'-E','-s','-S','-B','-u','dummy.py',case,str(parent),'F'],
                           start_new_session=True,env={'LC_ALL':'C.UTF-8'})
    def send(s):
        if s=='stop':arm_timer(timer,gate.deadline)
        os.killpg(w.pid,signal.SIGSTOP if s=='stop' else signal.SIGCONT)
        signals.append(s)
        if s=='continue':arm_timer(timer,0)
    def next_event():
        # Only the custodian may signal or admit work. No ordinary sleep in this path.
        ready,_,_=select.select([rx,timer],[],[],.75)
        wake=ns()
        due=timer in ready
        sample=None
        if rx in ready:
            chunk=rx.recv(512,socket.MSG_DONTWAIT)
            if not chunk:return gate.event(monitor_lost=True),wake,due
            sample=json.loads(chunk)
        return gate.event(sample,expired=due,signal=send),wake,due
    def counters():return [read(d/(k+'.json'))[2] for k in ('leader','member')]
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert same(fd,path) and occupied(path) and not children()
        mon=os.fork()
        if mon==0:
            try:
                rx.close()
                os.close(fd)
                os.close(timer)
                producer(tx,parent,case)
                os._exit(0)
            except BaseException:os._exit(70)
        tx.close()
        assert next_event()[0]=='hold' and gate.dispatch(launch)
        wait_for(lambda:all((d/(k+'.json')).exists() for k in ('boot','leader','member')) and min(counters())>=2)
        boot=read(d/'boot.json')
        member=boot['member']
        assert boot['leader']==w.pid==os.getpgid(w.pid)==os.getsid(w.pid)
        contained=os.getpgid(member)==w.pid==os.getsid(member)
        if not contained:
            obs['separate_session']=os.getpgid(member)==os.getsid(member)==member
            assert state(member)[1]==w.pid
            outcome=gate.fail('containment')
            wake=ns()
            due=False
        else:
            rx.send(b'ready')
            assert next_event()[0]=='pause'
            wait_for(lambda:all(state(i)[0]=='T' for i in (w.pid,member)))
            frozen=counters()
            assert occupied(path)
            rx.send(b'paused')
            end=gate.deadline
            while True:
                outcome,wake,due=next_event()
                if outcome!='hold':break
        decision=ns()
        if gate.abort:
            before=ns()
            os.killpg(w.pid,signal.SIGKILL)
            after=ns()
            if case=='expiry':
                obs.update(timer_ready=due,wake_lag_ns=wake-end,decision_lag_ns=decision-end,
                           kill_begin_lag_ns=before-end,kill_return_lag_ns=after-end)
            obs['repeat_blocked']=not gate.dispatch(launch)
            obs['cool_latched']=gate.event(reading(75),signal=send)==outcome
            if contained:obs['stayed_stopped']=counters()==frozen
        else:
            assert outcome=='resume'
            wait_for(lambda:all(x>y for x,y in zip(counters(),frozen)))
            (d/'finish').touch()
        obs['exit']=w.wait(timeout=2)
        if case=='expiry':obs['leader_reaped_lag_ns']=ns()-end
        obs['held_at_reap']=occupied(path)
        if case=='escape':
            wait_for(lambda:state(member) and state(member)[1]==parent)
            obs['held_with_escape']=occupied(path) and state(member)[0] not in ('X','Z')
        if case!='death':os.kill(mon,signal.SIGKILL)
        moncode=os.waitstatus_to_exitcode(os.waitpid(mon,0)[1])
        mon=None
        obs['monitor_killed']=moncode==-signal.SIGKILL
        adopted=drain(d)
        obs['escaped_reaped']=any(pid==member and code==-signal.SIGKILL for pid,code in adopted)
        obs['empty']=not children() and state(member) is None and not c.live_group(w.pid)
        obs['held_after_cleanup']=occupied(path) and same(fd,path)
        if case=='expiry':obs['cleanup_lag_ns']=ns()-end
        obs.update(signals=signals,dispatches=len(attempts),outcome=outcome)
    finally:
        if mon:
            try:os.kill(mon,signal.SIGKILL)
            except ProcessLookupError:pass
        if w and w.poll() is None:
            try:os.killpg(w.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            w.wait()
        drain(d)
        assert not children()
        rx.close()
        tx.close()
        os.close(timer)
        os.close(fd)
    obs['released']=not occupied(path) and path.read_bytes()==b'private dummy only'
    ok=obs['outcome']==obs['expected'] and obs['dispatches']==1 and all(obs[k] for k in
       ('held_at_reap','held_after_cleanup','empty','released','monitor_killed'))
    if case=='resume':
        ok &= obs['exit']==0 and signals==['stop','continue'] and (d/'completed.json').exists()
    else:
        ok &= obs['exit']==-signal.SIGKILL and obs['repeat_blocked'] and obs['cool_latched']
        ok &= not (d/'completed.json').exists()
        if case=='escape':
            ok &= not signals and obs['separate_session'] and obs['held_with_escape'] and obs['escaped_reaped']
        else:ok &= signals==['stop'] and obs['stayed_stopped']
    if case=='expiry':
        times=[obs[k+'_lag_ns'] for k in ('wake','decision','kill_begin','kill_return','leader_reaped','cleanup')]
        ok &= obs['timer_ready'] and times==sorted(times) and times[0]>=0
    obs['passed']=bool(ok)
    return obs

def main():
    os.umask(0o077)
    assert __debug__ and sys.flags.no_site and sys.flags.ignore_environment and sys.dont_write_bytecode
    spec=read(Path('spec.json'))
    for f,h in spec['public_context']['frozen_files'].items():assert sha(Path(f))==h
    c=setup(read(Path('private-paths.json')),read(Path('pins.json')))
    data=dict(boundaries=dict(boundaries(c)),processes={},status='incomplete')
    assert len(data['boundaries'])==16 and len(CASES)==6
    put(Path('results.json'),data)
    for name in CASES:
        try:row=case_run(c,name)
        except Exception:
            Path(name+'-failure.private').write_text(traceback.format_exc())
            row=dict(passed=False,outcome='fixture_error')
        data['processes'][name]=row
        put(Path('results.json'),data)
        if children() or not row.get('empty') or not row.get('released'):break
    a,b=[sum(row['passed'] for row in data[k].values()) for k in ('boundaries','processes')]
    unrun=len(CASES)-len(data['processes'])
    status='incomplete' if unrun else ('executed' if (a,b)==(16,6) else 'failed')
    data.update(status=status,boundary_matches=a,process_matches=b,unrun=unrun)
    put(Path('results.json'),data)
    report=['# Absolute pause deadline · offline outcome','',
        f'**{a}/16** scripted decisions and **{b}/6** dummy process cases matched the [protocol](protocol.md). Unrun process cases: {unrun}.','',
        '| Case | Expected | Observed | Matched |','|---|---|---|---|']
    for k,v in CASES.items():
        row=data['processes'].get(k,{})
        report.append(f"| {k} | {v} | {row.get('outcome','unrun')} | {row.get('passed','unrun')} |")
    row=data['processes'].get('expiry',{})
    if 'cleanup_lag_ns' in row:
        report+=['','Times after the absolute 30 s deadline, in milliseconds. One real wait with simulated readings.','',
                 '| Event | Delay (ms) |','|---|---:|']
        for k in ('wake','decision','kill_begin','kill_return','leader_reaped','cleanup'):
            report.append(f"| {k.replace('_',' ')} | {row[k+'_lag_ns']/1e6:.6f} |")
    report+=['','[All outcomes](results.json). These are user-space observations, including scheduling and instrumentation. Kill return does not timestamp the last instruction. No hard real-time guarantee, GPU kernel cancellation evidence, audio, production lease or live qualification.','',
              'Kaotick Jay, operator. OpenAI Codex assisted design, implementation and reporting.']
    Path('report.md').write_text('\n'.join(report)+'\n')
    put(Path('disposition.json'),dict(scientific_status=status))
    return 0 if status=='executed' else 1

if __name__=='__main__':sys.exit(main())
