from pathlib import Path
import json,hashlib,subprocess,time,signal,os,contextlib,datetime
ROOT=Path(__file__).resolve().parent
selection=json.loads((ROOT/'selection.json').read_text());started=time.monotonic();child=None
report={'status':'running','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'tracks':[],'model_calls':0,'model_seconds':0,'max_calls':6,'max_model_seconds':1440,'threads':6,'max_parallel_jobs':1,'retries':0}
def save():
 p=ROOT/'batch-receipt.tmp';p.write_text(json.dumps(report,indent=2));p.replace(ROOT/'batch-receipt.json')
def stop():
 global child
 if child and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=8)
  except subprocess.TimeoutExpired:child.kill();child.wait(timeout=3)
def interrupted(*args):raise KeyboardInterrupt
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
try:
 for category in ['ordinary','fallout','prior_problem']:
  item=next(x for x in selection['tracks'] if x['category']==category)
  assert item['current_held_status_verified']
  assert report['model_calls']<=4 and report['model_seconds']<1440
  out=Path(item['output_directory']);request=out/'request.json'
  assert not request.exists(),'Already attempted: no automatic retry'
  data=json.loads((out/'request-prepared-not-started.json').read_text())
  assert hashlib.sha256(Path(data['source']).read_bytes()).hexdigest()==item['source_sha256']
  data['config']['timeout_seconds']=min(480,int(1440-report['model_seconds']))
  request.write_text(json.dumps(data,indent=2))
  entry={'category':category,'title':item['title'],'request':str(request),'status':'starting'};report['tracks'].append(entry);save()
  print(json.dumps({'event':'starting','title':item['title']}),flush=True)
  with (out/'controller.log').open('x') as log:
   child=subprocess.Popen([data['config']['align_python'],'-u',str(ROOT/'review_worker.py'),'--request',str(request)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
   entry['worker_pid']=child.pid;save()
   child.wait(timeout=data['config']['timeout_seconds']+12)
  receipt=json.loads((out/'receipt.json').read_text());calls=[c for c in receipt['calls'] if c['model_call']]
  assert len(calls)<=2 and all(c['stopped'] for c in calls) and receipt['workers_stopped']
  entry.update(status=receipt['status'],exit_code=child.returncode,receipt=str(out/'receipt.json'),model_calls=len(calls),model_seconds=sum(c['elapsed_seconds'] for c in calls),worker_stopped=True)
  report['model_calls']+=entry['model_calls'];report['model_seconds']+=entry['model_seconds'];save()
  print(json.dumps({'event':'finished',**entry}),flush=True);child=None
  if receipt['status']!='candidate_ready':
   report['status']='stopped_after_failure_no_retry';break
 else:report['status']='completed_private_candidates_unreviewed'
except BaseException as e:
 stop();report.update(status='stopped',error=str(e));raise
finally:
 stop();report.update(controller_seconds=time.monotonic()-started,task_owned_worker_running=False);save()
print(json.dumps(report),flush=True)
