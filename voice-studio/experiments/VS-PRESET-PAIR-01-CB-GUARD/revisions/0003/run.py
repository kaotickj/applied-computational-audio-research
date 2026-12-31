"""Single registered integration exercise. Fixtures only, no active authorization."""
import fcntl,os,sys,time,traceback,secrets,shutil
from pathlib import Path
from types import SimpleNamespace as Obj
import wire
from wire import check,pack,sha
from guard import setup,read,put,children,sha as file_sha
from supervisor import custody
from correlation import correlate,validate
from authority import authorize,APPROVED_DIGEST

# Cases and outcomes frozen before execution.
SCENARIOS={
'probe':('probe','ok'),'build':('build','ok'),'fresh':('F','ok'),'restore':('S','ok'),
'cycle':('F','ok'),'hot':('probe','preflight hot'),'critical':('F','critical'),
'lost':('F','monitor_loss'),'missing_sensor':('F','telemetry_loss'),'linger':('F','wall'),
'fail':('F','worker rejected'),'missing':('F','trace rejected'),'fallback':('build','trace rejected'),
'reextract':('S','trace rejected'),'partial':('S','not bounded'),'tamper':('S','output checksum')}
def request(stage,case,payload):
    return dict(run=secrets.token_hex(32),parent=os.getpid(),mode='fixture',stage=stage,case=case,
        sequence={'probe':0,'build':1,'F':2,'S':3}[stage],authorization={},input=sha(payload),
        fingerprint=sha(b'example') if stage=='S' else '',
        expires=time.monotonic_ns()+(900_000_000 if case=='linger' else 5_000_000_000))

def trace_test(case):
    k=Obj(name='dummy_compute',device=0,duration=1.)
    op=Obj(name='aten::example',cpu_children=[],kernels=[k],is_legacy=False,device_type='CPU')
    region=Obj(name='acar/probe.1',cpu_children=[op],kernels=[],is_legacy=False,device_type='CPU')
    ops={'probe.1':dict(ops=1,placement={'cuda:0'})}
    if case=='legacy':op.is_legacy=True
    if case=='foreign':k.device=1
    if case=='copy':k.name='MemCpy HtoD'
    if case=='zero':k.duration=0
    if case=='host':ops['probe.1']['placement']={'cpu'}
    evt=Obj(name=k.name,device_type='CUDA',device_index=k.device)
    events=[region,op] if case=='unlinked' else [region,op,evt]
    if case=='duplicate':events.append(region)
    rows=correlate(events,ops)
    validate('probe',dict(calls={'probe':1},regions=rows,watermarks=0,extractions=0))

def contracts():
    for name in ('complete','legacy','foreign','copy','zero','host','unlinked','duplicate'):
        yield 'trace-'+name,lambda n=name:trace_test(n),name=='complete'
    req=request('F','fresh',b'x')
    yield 'hardware-held',lambda:authorize({},'probe'),False
    yield 'wrong-parent',lambda:wire.validate(req,b'x',-1),False
    yield 'expired',lambda:wire.validate(dict(req,expires=0),b'x',os.getpid()),False
    yield 'extra-key',lambda:wire.validate(dict(req,extra=True),b'x',os.getpid()),False
    yield 'wrong-input',lambda:wire.validate(req,b'y',os.getpid()),False
    yield 'reply-replay',lambda:wire.verify(dict(req,run='00'*32),wire.output(req,b'example',{})),False
    fd=wire.new()
    try:
        os.write(fd,b'test')
        yield 'unsealed',lambda:wire.read(fd),False
    finally:os.close(fd)
    fd=wire.new()
    try:
        wire.write(fd,b'sealed')
        yield 'sealed-rewrite',lambda:os.pwrite(fd,b'x',0),False
    finally:os.close(fd)
    d=Path('sink')
    d.mkdir(mode=0o700)
    wire.commit(d,'F',b'first')
    (d/'S').symlink_to('F')
    yield 'overwrite',lambda:wire.commit(d,'F',b'second'),False
    yield 'symlink',lambda:wire.commit(d,'S',b'second'),False
    yield 'traversal',lambda:wire.commit(d,'../escape',b'test'),False
    yield 'sink-invariant',lambda:check((d/'F').read_bytes()==b'first' and not Path('escape').exists(),'sink'),True

def main():
    os.umask(0o077)
    assert sys.flags.no_site and sys.flags.ignore_environment and sys.dont_write_bytecode
    assert __debug__ and APPROVED_DIGEST is None and not {'torch','numpy','chatterbox'}&sys.modules.keys()
    spec=read(Path('spec.json'))
    code=Path('modules').resolve()
    code.mkdir(mode=0o700)
    for f,h in spec['public_context']['frozen_files'].items():
        check(file_sha(Path(f))==h,'unfrozen')
        if f.endswith('.py') and f!='run.py':
            shutil.copyfile(f,code/f)
            (code/f).chmod(0o400)
    code.chmod(0o500)
    c=setup(read(Path('private-paths.json')),read(Path('pins.json')))
    data=dict(contracts={},processes={},status='incomplete')
    for key,fn,expected in contracts():
        accepted=True
        try:fn()
        except (ValueError,PermissionError,FileExistsError):accepted=False
        data['contracts'][key]=dict(accepted=accepted,expected=expected,passed=accepted==expected)
    check(len(data['contracts'])==20 and len(SCENARIOS)==16,'plan')
    put(Path('results.json'),data)
    preset=None
    for name,(stage,want) in SCENARIOS.items():
        folder=Path('case-'+name).resolve()
        folder.mkdir(mode=0o700)
        (folder/'denied-canary').write_bytes(b'forbidden fixture')
        payload=b'' if stage=='probe' else (preset or b'sentinel') if stage=='S' else b'example'
        req=request(stage,name,payload)
        detail={}
        try:
            result,proof=custody(c,folder,code,req,payload,detail)
            if stage=='build':preset=result
            if stage=='S':check(preset==b'counter-build' and payload==preset,'lineage')
            actual='ok'
        except Exception as ex:
            (folder/'failure.private').write_text(traceback.format_exc())
            actual=str(ex) if str(ex) in {w for _,w in SCENARIOS.values()} else 'unexpected'
        ok=actual==want and all(detail.get(k) for k in ('held_before_reap','held_after_reap','empty','released'))
        ok &= detail.get('dispatches')==int(name!='hot') and not children()
        ok &= (folder/stage).exists()==detail.get('accepted')==(want=='ok')
        if name=='cycle':ok &= detail.get('signals')==['stop','continue']
        if name in ('lost','critical','missing_sensor'):ok &= detail.get('signals')==['stop']
        row={k:detail[k] for k in ('held_before_reap','held_after_reap','empty','released','accepted','dispatches','signals','worker_exit') if k in detail}
        row.update(expected=want,observed=actual,passed=bool(ok))
        data['processes'][name]=row
        put(Path('results.json'),data)
        if not row.get('released') or not row.get('empty') or children():break
    a,b=[sum(r['passed'] for r in data[k].values()) for k in ('contracts','processes')]
    unrun=16-len(data['processes'])
    status='incomplete' if unrun else 'executed' if (a,b)==(20,16) else 'failed'
    data.update(status=status,unrun=unrun,contracts_matched=a,processes_matched=b)
    put(Path('results.json'),data)
    lines=['# Integrated one-shot guard · offline result','',
           f'**{a}/20** contract cases and **{b}/16** isolated worker cases matched [the frozen plan](protocol.md). Unrun workers: {unrun}.',
           '','| Worker | Expected | Observed | Match |','|---|---|---|---|']
    for name,(_,want) in SCENARIOS.items():
        row=data['processes'].get(name,{})
        lines.append(f"| {name} | {want} | {row.get('observed','unrun')} | {row.get('passed','unrun')} |")
    lines+=['','[Case evidence](results.json). A rejection matches only when expected. The procedure uses fabricated traces, temperatures and bytes. Real isolation syscalls and dummy workers exercise the transport and lifecycle. No neural runtime import, production lease, hardware trace, voice data or speech result. Hardware eligibility remains open.','',
            'Kaotick Jay, operator. OpenAI Codex assisted design, code and reporting.']
    Path('report.md').write_text('\n'.join(lines)+'\n')
    put(Path('disposition.json'),{'scientific_status':status})
    return 0 if status=='executed' else 1
if __name__=='__main__':sys.exit(main())
