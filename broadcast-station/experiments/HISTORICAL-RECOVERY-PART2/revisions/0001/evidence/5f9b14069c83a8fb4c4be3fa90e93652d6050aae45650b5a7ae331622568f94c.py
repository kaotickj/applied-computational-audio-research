from pathlib import Path
import datetime, fcntl, json, os, signal, subprocess, time,sys

BASE=Path(__file__).resolve().parent
attempt=sys.argv[1] if len(sys.argv)>1 else 'initial'
assert attempt in ('initial','cpu-retry-1','cpu-instrumental-1')
OUT=BASE/'extraction' if attempt=='initial' else BASE/'extraction'/attempt
OUT.mkdir(parents=True,exist_ok=True)
assert os.geteuid()==1000
assert not (OUT/'heart-cpu-test-receipt.json').exists(),'Existing one-shot receipt; do not retry'
lock=(BASE/'inference.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for process in ['llama-server','whisper-cli']:
    assert subprocess.run(['pgrep','-x',process],capture_output=True).returncode!=0,'Competing inference active'
assert subprocess.run(['pgrep','-f',r'^(/[^ ]*/)?ollama runner'],capture_output=True).returncode!=0
receipt={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'fixture_count':1,
         'fixture':'instrumental (Smoky Blues 30–60 s)' if attempt=='cpu-instrumental-1' else 'delayed-vocal (Murkwater 0–30 s)','timeout_seconds':120,'timeout_includes_load':True,
         'cpu_threads':6,'attempts':1,'automatic_retry':False,'completed':False,'timed_out':False}
env={**os.environ,'OMP_NUM_THREADS':'6','MKL_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'6','NUMEXPR_NUM_THREADS':'6'}
child=None;started=time.monotonic();samples=[]
def stop_signal(signum,frame):raise RuntimeError('Interrupted by signal '+str(signum))
for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP]:signal.signal(sig,stop_signal)
try:
    with (OUT/'heart-cpu-test.log').open('w') as log:
        child=subprocess.Popen(['/opt/gnb-reading-voice/bin/python',str(BASE/'heart_cpu_once.py'),attempt],
            stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        receipt['pid']=child.pid
        deadline=started+120
        while child.poll() is None:
            remaining=deadline-time.monotonic()
            if remaining<=0:
                receipt['timed_out']=True;receipt['kill_signal']='SIGKILL';os.killpg(child.pid,signal.SIGKILL);break
            try:
                st=dict(x.split(':',1) for x in Path(f'/proc/{child.pid}/status').read_text().splitlines() if ':' in x)
                samples.append({'t':round(time.monotonic()-started,3),'hwm_kib':int(st.get('VmHWM','0').split()[0])})
            except FileNotFoundError:pass
            try:child.wait(timeout=min(.25,remaining))
            except subprocess.TimeoutExpired:pass
        child.wait(timeout=5)
        receipt['process_exit_code']=child.returncode
except BaseException as e:receipt['error']=repr(e)
finally:
    if child and child.poll() is None:
        os.killpg(child.pid,signal.SIGKILL)
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:receipt['cleanup_error']='Child did not exit after SIGKILL'
    receipt.update(child_stopped=child is None or child.poll() is not None,
                   wall_seconds_including_load=round(time.monotonic()-started,3),
                   sampled_peak_rss_kib=max((x['hwm_kib'] for x in samples),default=0))
    output=OUT/'heart-cpu-test-output.json'
    if output.exists():
        data=json.loads(output.read_text());receipt['completed']=data.get('completed',False) and not receipt['timed_out'] and child.returncode==0
        receipt['output_path']=str(output)
    receipt['status']='completed' if receipt['completed'] else ('timed_out_incomplete' if receipt['timed_out'] else 'failed_incomplete')
    (OUT/'heart-cpu-test-resources.json').write_text(json.dumps(samples,indent=2))
    (OUT/'heart-cpu-test-receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)
