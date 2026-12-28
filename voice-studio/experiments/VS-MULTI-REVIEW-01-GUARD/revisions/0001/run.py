"""Registered, non-inference qualification. No production mode."""
import collections
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from guard import put,read,sha,state,run_case,setup

EXPECTED={
    'busy':'gpu_lock_busy','shared':'completed','wrong_parent':'worker_failed',
    'missing':'interrupted_or_failed','changed_limit':'interrupted_or_failed',
    'pre_edge':'critical_before_launch','pre_junction':'critical_before_launch','pre_mem':'critical_before_launch',
    'cycles':'completed','hot_edge':'thermal_hard_kill','hot_junction':'thermal_hard_kill','hot_mem':'thermal_hard_kill',
    'loss':'interrupted_or_failed','cancel':'cancelled','wall':'workload_timeout',
    'nonzero':'worker_failed','partial':'completed','monitor_loss':'monitor_killed','expiry':'pause_recovery_timeout'}
SUSPEND={'cycles','hot_edge','hot_junction','hot_mem','cancel','loss','monitor_loss','expiry'}
ABSENT={'busy','wrong_parent','missing','changed_limit','pre_edge','pre_junction','pre_mem'}

class Scenario:
    def __init__(self,c):
        self.c=c
        self.stage='start'
        self.recovered=0
        self.prepared=False
    def __call__(self,f,case):
        t={'junction':65.,'edge':55.,'mem':62.}
        def note(tag,**data):
            with (f/'observations.jsonl').open('a') as log:
                log.write(json.dumps(dict(tag=tag,t=time.monotonic(),**data))+'\n')
        if not self.prepared:
            self.prepared=True
            note('admitted')
            d=f/'synthetic'
            h=d/'hwmon/hwmon0'
            h.mkdir(parents=True)
            (d/'vendor').write_text('0x1002')
            (h/'name').write_text('amdgpu')
            for n,k in enumerate(('edge','junction','mem'),1):
                if case=='missing' and k=='edge': continue
                limit={'edge':110,'junction':110,'mem':108}[k]
                if case=='changed_limit' and k=='mem':limit+=1
                for key,v in [('label',k),('crit',str(limit*1000)),('input',str(int(t[k]*1000)))]:
                    (h/f'temp{n}_{key}').write_text(v)
            assert self.c.sensor_reader(d)()==t
            if case.startswith('pre_'):
                k=case[4:]
                t[k]={'edge':110,'junction':110,'mem':108}[k]
            return t
        if self.stage=='go' or case in ABSENT: return t
        if not all((f/x).exists() for x in ['boot.json','counter.json','child.json']): return t
        b=read(f/'boot.json')
        a=read(f/'counter.json')
        z=read(f/'child.json')
        pid=b['leader']
        assert b['monitor']==os.getpid() and pid==b['pgid']==b['session']
        assert a[:2]==[pid,pid] and z[:2]==[b['child'],pid]
        if min(a[2],z[2])<2: return t
        if case=='wall': return t
        def finish():
            note('go')
            self.stage='go'
            (f/'go').touch()
        if case not in SUSPEND:
            finish()
            return t
        if self.stage=='start':
            note('below')
            self.stage='stop'
            t.update(junction=97.99,mem=98.)
        elif self.stage=='stop':
            note('trigger')
            self.stage='hold'
            t.update(junction=98.,mem=106.)
        elif self.stage in ('hold','confirm'):
            assert state(pid)==('T',os.getpid(),pid,pid)
            assert state(b['child'])==('T',pid,pid,pid)
            counters=(a[2],z[2])
            if self.stage=='hold':
                self.frozen=counters
                self.stage='confirm'
                note('stopped',counts=counters)
                t.update(junction=85.01,mem=98.)
            else:
                assert counters==self.frozen
                note('still',counts=counters)
                t.update(junction=85.)
                if case=='cycles':
                    self.stage='resumed'
                if case.startswith('hot_'):
                    k=case[4:]
                    t[k]={'edge':110,'junction':110,'mem':108}[k]
                if case=='loss': t['mem']=float('nan')
                if case=='cancel': os.kill(os.getpid(),signal.SIGTERM)
                if case=='monitor_loss': os.kill(os.getpid(),signal.SIGKILL)
                if case=='expiry':
                    t.update(junction=86.)
                    self.stage='wait'
        elif self.stage=='wait':
            t.update(junction=86.)
        elif self.stage=='resumed':
            assert a[2]>self.frozen[0] and z[2]>self.frozen[1]
            self.recovered+=1
            note('progress',counts=[a[2],z[2]])
            if self.recovered==2:finish()
            else:self.stage='stop'
        else:raise ValueError('unknown state')
        return t

def assess(f,case,o):
    def rows(p):
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    obs=rows(f/'observations.jsonl')
    trace=collections.Counter(r['tag'] for r in obs)
    run,=f.glob('gpu-run-*')
    thermal=rows(run/'telemetry.jsonl')
    events=rows(run/'pause-events.jsonl')
    m=read(f/'monitor.json') if (f/'monitor.json').exists() else {}
    measured=m.get('outcome','monitor_killed' if o['monitor_exit']==-9 else 'monitor_error')
    boot=(f/'boot.json').exists()
    response=(f/'response.json').exists() and read(f/'response.json')=={'simulation':True,'finished':True}
    expected=EXPECTED[case]
    tests={'outcome':measured==expected,'accept_only_complete':o['fixture_complete']==(case in ('shared','cycles')),'cleanup':o['gone'],'same_inode_size':o['unchanged'],
           'held_after_monitor':o['held_after_monitor'],'held_after_cleanup':o['held_after_drain'],
           'release':o['released'],'fixture_started':boot==(case not in ABSENT),
           'direct':o.get('direct') is True if boot else case in ABSENT,
           'response':response==(case in ('shared','cycles')),
           'monitor_status':o['monitor_exit']==(-9 if case=='monitor_loss' else 0)}
    if case!='monitor_loss':
        tests.update(cleanup_summary=m.get('cleanup_verified') is True,
                     admitted=m.get('lock_acquired')==(case!='busy'),
                     recorded=(run/'summary.json').exists() and read(run/'summary.json')==m)
    if case in ABSENT-{'wrong_parent'}: tests['no_pid']='pid' not in m
    if case=='busy':tests['no_read']=not thermal and not obs
    if case in ('missing','changed_limit','loss'):
        tests['sensor_rejection']={'missing':'Required sensor missing','changed_limit':'Critical limit changed',
                                   'loss':'Invalid GPU sensor reading'}[case] in str(m.get('error'))
    if case=='wrong_parent':
        tests['rejected_parent']='owning Voice Studio parent exited' in (run/'worker.log').read_text()
    if case.startswith(('hot_','pre_')): tests['critical_sensor']=m.get('breached_sensors')==[case.split('_')[1]]
    if case in SUSPEND:
        n=2 if case=='cycles' else 1
        tests['pause']=trace['stopped']==trace['still']==n and [x['event'] for x in events]==(['PAUSE','RESUME']*2 if n==2 else ['PAUSE'])
        tests['thresholds']=all(x['junction_c']==(98. if x['event']=='PAUSE' else 85.) for x in events)
        tests['polling']={.25,.1,.05}.issubset({row['poll_interval_s'] for row in thermal})
    if case=='cycles': tests['preserved_progress']=trace['progress']==2
    if case=='expiry':tests['pause_deadline']=bool(m.get('pause_intervals_seconds')) and m['pause_intervals_seconds'][0]>=30
    if case in ('hot_edge','hot_mem','hot_junction','loss','cancel','wall','expiry'):tests['hard_stop']=m.get('returncode')==-9
    if case=='monitor_loss':
        tests['outer_cleanup']=o.get('live_before_drain')==2 and len(o['reaped'])==2 and all(x[1]==-9 for x in o['reaped'])
    if case=='nonzero':tests['failed_child']=m.get('returncode')==17
    if case=='partial':tests['no_partial_accept']=not response and m.get('returncode')==0 and o.get('live_before_drain')==0
    return {'id':case,'expected':expected,'observed':measured,'pass':all(tests.values()),'checks':tests,
            'lease':'existing' if case=='shared' else 'private fixture','bootstrap_entered_fixture':boot,
            'complete_marker':response,'group_gone':o['gone'],'pause_count':sum(e['event']=='PAUSE' for e in events),
            'resume_count':sum(e['event']=='RESUME' for e in events),'samples':len(thermal),
            'pause_seconds':[round(s,4) for s in m.get('pause_intervals_seconds',[])],
            'elapsed_s':o['elapsed']}

def record(data):
    rows=data['cases']
    data['passed']=sum(x['pass'] for x in rows)
    data['failed']=[x['id'] for x in rows if not x['pass']]
    data['unrun']=[x for x in EXPECTED if not any(x==r['id'] for r in rows)]
    put(Path('results.json'),data)
    put(Path('disposition.json'),{'scientific_status':data['status'],'passed':data['passed'],'planned':len(EXPECTED)})
    lines=['# Does control reach the direct worker?', '',
           'VS-MULTI-REVIEW-01-GUARD · engineering qualification · 28 December 2026','',
           f"**{data['passed']} of {len(EXPECTED)} expected outcomes matched.** Attempted {len(rows)}. Status {data['status']}.",
           'All temperatures are simulated. Only the pinned Chatterbox bootstrap and a counting fixture ran. Zero model loads, voice inputs, renders, GPU observations or watermark operations.',
           '', '| Case | Expected controller state | Observed | Checks | Stop / resume | Wall s |',
           '|---|---|---|---|---:|---:|']
    for x in rows:
        missed=[k for k,v in x['checks'].items() if not v]
        lines.append(f"| {x['id']} | {x['expected']} | {x['observed']} | {', '.join(missed) or 'pass'} | {x.get('pause_count','–')} / {x.get('resume_count','–')} | {x.get('elapsed_s','–')} |")
    lines.extend(['','Unrun cases — '+(', '.join(data['unrun']) or 'none')+'.',''])
    for x in rows:
        if not x['pass']:continue
        if x['id']=='shared': lines.append('The fixture observed exclusion on the existing shared lease. The custodian retained it past monitor exit and through cleanup. A fresh nonblocking acquisition succeeded after closure.\n')
        if x['id']=='cycles': lines.append('Both processes stopped at each simulated 98 °C junction reading, stayed stopped at 85.01 °C and advanced their counters after each 85 °C resume.\n')
        if x['id']=='partial': lines.append('A zero-exit leader with an unfinished descendant produced controller status completed. The wrapper rejected the missing completion marker. The group was gone before lease release.\n')
        if x['id']=='monitor_loss': lines.append('The fault injector killed only its own monitoring process while both fixture processes were stopped. The separate custodian retained the lease, found both processes, killed and reaped them. No restart.\n')
        if x['id']=='expiry': lines.append(f"At a simulated 86 °C during cooling, a real {x['pause_seconds'][0]:.3f} s stop ended in timeout. This includes polling and cleanup overhead.\n")
    lines.extend(['## Scope','',
       'An expected rejection is a successful control check. Each unexpected outcome remains visible. The real installed application launcher, inference engine and any live hardware response remain unqualified by this suite. No unattended release, speech-quality, ASR or throughput conclusion follows. Simultaneous loss of the custodian, detached workers and queued device work are outside the tested scope.',
       '', 'No change to the application or shared controller. Keep live generation disabled. The prospective Multilingual V3 path uses CPU Perth by default. Extending the existing Original English exception to that watermark alone requires explicit owner approval. No CPU synthesis or reference encoding.',
       '', 'See the [frozen procedure and references](protocol.md), [case checks](results.json), [file identities](pins.json) and [reproduction entry point](run.py).',
       '', 'Kaotick Jay is accountable. Codex assisted design, implementation, analysis and writing. No new weights or paid services.'])
    Path('report.md').write_text('\n'.join(lines)+'\n')

def main():
    os.umask(0o077)
    data={'status':'incomplete','cases':[],'expected':EXPECTED,'simulation':True,
          'models_loaded':0,'audio_inputs':0,'live_renderer_enabled':False,'gpu_telemetry':'synthetic only'}
    private=Path('private').resolve()
    private.mkdir(mode=0o700)
    record(data)
    try:
        loc=read(Path('locations.json'))
        spec=read(Path('spec.json'))
        reg=read(Path(loc['registration']))
        assert reg['key']==loc['key'] and reg['spec']==spec and Path(reg['evidence_root'])==Path.cwd()
        assert not (Path(loc['registration']).parent/'finalization.json').exists()
        assert all(sha(Path(k))==v for k,v in spec['public_context']['frozen_files'].items())
        c=setup(loc,read(Path('pins.json')))
        assert sys.flags.no_site and 'torch' not in sys.modules
        for name in EXPECTED:
            f=private/name
            f.mkdir(mode=0o700)
            put(f/'begin.json',{'case':name,'at':c.utc()})
            try:
                o=run_case(c,f,name,loc,Scenario(c))
                row=assess(f,name,o)
            except Exception as exc:
                (f/'exception.private').write_text(traceback.format_exc())
                row={'id':name,'expected':EXPECTED[name],'observed':'harness_exception','pass':False,
                     'checks':{'harness':False},'error_type':type(exc).__name__}
                data['cases'].append(row)
                record(data)
                raise
            data['cases'].append(row)
            record(data)
            print(name,row['observed'],'PASS' if row['pass'] else 'UNEXPECTED',flush=True)
            if not o['gone'] or not o['unchanged'] or (not o['released'] and name!='shared'):
                raise RuntimeError('Custody not verified')
        data['status']='failed' if data['failed'] else 'executed'
    except BaseException:
        (private/'exception.private').write_text(traceback.format_exc())
        data['status']='incomplete' if data['cases'] else 'blocked'
        record(data)
        raise
    finally:
        put(private/'inventory.json',{str(p.relative_to(private)):sha(p) for p in sorted(private.rglob('*')) if p.is_file()})
    record(data)
    return 0 if data['status']=='executed' else 1

if __name__=='__main__':sys.exit(main())
