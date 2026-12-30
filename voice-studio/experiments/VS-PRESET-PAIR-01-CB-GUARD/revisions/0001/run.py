"""Registered, bounded fixture run. There is no real GPU route in this program."""
import json,os,sys,time,traceback
from pathlib import Path
from adapter import contracts,accept
from guard import CASES,case_run,read,put,sha,setup,children

def main():
    os.umask(0o077)
    assert __debug__ and sys.flags.no_site and sys.flags.ignore_environment and sys.dont_write_bytecode
    spec=read(Path('spec.json'))
    for name,h in spec['public_context']['frozen_files'].items():assert sha(Path(name))==h
    device_cases=list(contracts())
    assert len(device_cases)==40 and len({d[0] for d in device_cases})==40 and len(CASES)==11
    control=setup(read(Path('private-paths.json')),read(Path('pins.json')))
    started=time.monotonic()
    data={'contracts':{},'processes':{},'planned_contracts':40,'planned_processes':11}
    def snapshot(status):
        data.update(status=status,elapsed_s=round(time.monotonic()-started,4))
        put(Path('results.json'),data)
    snapshot('incomplete')
    for name,mode,trace,expected in device_cases:
        observed=accept(trace,mode)
        data['contracts'][name]={'expected_accept':expected,'accepted':observed,'pass':observed==expected}
    snapshot('incomplete')
    for case,expected in CASES.items():
        assert not children()
        try:row=case_run(control,Path(case))
        except Exception:
            Path(case+'-error.private').write_text(traceback.format_exc())
            row={'expected':expected,'actual':'fixture_error','pass':False}
        data['processes'][case]=row
        snapshot('incomplete')
        if children() or not row.get('empty') or not row.get('released'):break
    a=sum(int(x['pass']) for x in data['contracts'].values())
    b=sum(int(x['pass']) for x in data['processes'].values())
    data.update(contract_matches=a,process_matches=b,unrun_processes=len(CASES)-len(data['processes']))
    status='executed' if (a,b)==(40,11) else ('incomplete' if data['unrun_processes'] else 'failed')
    snapshot(status)
    lines=['# Conditioning adapter and supervisor loss · offline engineering result','',
           f"**{a}/40** simulated evidence decisions and **{b}/11** process outcomes matched the [frozen protocol](protocol.md). Unrun process cases: {data['unrun_processes']}.",
           '','| Process fixture | Expected | Observed | Check | Wall seconds |',
           '|---|---|---|---|---:|']
    for case,expected in CASES.items():
        r=data['processes'].get(case,{})
        check='pass' if r.get('pass') else ('fail' if r else 'unrun')
        lines.append(f"| {case} | {expected} | {r.get('actual','unrun')} | {check} | {r.get('wall_s','—')} |")
    lines.extend(['','[Per-case details](results.json) retain injected faults and mismatches. A matched rejection is a successful safety check. Blank pause counts on monitor loss mean the monitor could not finalize its report.',
                  '','Only dummy processes, temporary lock files, scripted temperatures and fabricated device records were used. This gives no live HIP placement, thermal, responsiveness, speech quality, preset integrity or time-saving result. No speech was produced. No production changes or live clearance.',
                  '','Kaotick Jay, accountable operator. OpenAI Codex assisted implementation, verification and reporting.'])
    Path('report.md').write_text('\n'.join(lines)+'\n')
    put(Path('disposition.json'),{'scientific_status':status})
    return 0 if status=='executed' else 1

if __name__=='__main__':sys.exit(main())
