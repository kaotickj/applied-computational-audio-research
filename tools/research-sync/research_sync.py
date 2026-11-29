#!/usr/bin/env python3
"""Plague's Research Sync. Disclosure-reviewed, one-way, immutable research submissions."""
import argparse, contextlib, datetime, fcntl, hashlib, json, os, re, shutil, sqlite3, stat, subprocess, sys, tempfile, time, tomllib
from pathlib import Path, PurePosixPath
REGISTRY={'voice-studio':(1421759542,'kaotickj/plagues-voice-studio'), 'broadcast-station':(1471026644,'kaotickj/plagues-broadcast-station-handy'), 'music-studio':(1427842480,'kaotickj/plagues-blues-singer-genie')}
SOURCE_PRIVATE={'voice-studio':False,'broadcast-station':True,'music-studio':False}
DEST='kaotickj/applied-computational-audio-research'
DEST_ID=1472274998
EXT={'.md','.txt','.json','.jsonl','.csv','.tsv','.py','.sh','.toml','.yaml','.yml','.srt','.vtt'}
SECRET=re.compile(rb'-----BEGIN (?:[A-Z ]*PRIVATE KEY)-----|(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9]{24,})|(?i:(?:password|api[_-]?key|access[_-]?token|client[_-]?secret)\s*[=:]\s*[\"\x27]?[^\s\"\x27,}]{8,})')
BLOCK=re.compile(r'(^|/)(?:\.git|\.env|credentials|secrets|cache|caches|weights|stems|node_modules)(/|$)',re.I)
BEGIN='<!-- research-sync:begin -->'; END='<!-- research-sync:end -->'
class Reject(Exception):pass
class Blocked(Exception):pass
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def checked_path(root,rel):
 p=PurePosixPath(rel)
 if any(ord(c)<32 for c in rel) or not rel or p.is_absolute() or any(x in ('..','.') for x in rel.split('/')) or '\\' in rel or '\0' in rel or str(p)!=rel:raise Reject('unsafe relative path')
 r=Path(root)
 for part in [r,*r.parents]:
  if part.is_symlink():raise Reject('symlink ancestor')
 for part in p.parts:
  r=r/part
  if r.is_symlink():raise Reject('symlink rejected')
 return r

def read_regular(path,limit=20*1024*1024):
 p=Path(path)
 for part in [p,*p.parents]:
  if part.is_symlink():raise Reject('symlink rejected')
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f:
  s=os.fstat(f.fileno())
  if not stat.S_ISREG(s.st_mode) or s.st_size>limit:raise Reject('not a bounded regular file')
  b=f.read(limit+1); after=os.fstat(f.fileno())
  if len(b)>limit or (s.st_size,s.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise Reject('file changed during read')
 return b

def atomic(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
 checked_path(path.parent,path.name)
 fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.research-sync-')
 try:
  with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
  os.replace(tmp,path)
  d=os.open(path.parent,os.O_RDONLY);os.fsync(d);os.close(d)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)

def command(args,cwd=None):
 env=os.environ.copy();env.update(GIT_TERMINAL_PROMPT='0',GIT_CONFIG_NOSYSTEM='1')
 # Never allow inherited Git routing to redirect writes.
 for k in list(env):
  if k.startswith(('GIT_DIR','GIT_WORK_TREE','GIT_INDEX_FILE','GIT_OBJECT_DIRECTORY','GIT_ALTERNATE_OBJECT','GIT_CONFIG_COUNT','GIT_CONFIG_KEY_','GIT_CONFIG_VALUE_')):env.pop(k)
 r=subprocess.run(args,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
 if r.returncode:raise Blocked('command failed: '+args[0]+' '+(args[1] if len(args)>1 else '')+' (exit '+str(r.returncode)+')')
 return r.stdout

def validate_package(root):
 m=json.loads(read_regular(Path(root)/'manifest.json',1024*1024))
 required={'schema_version','project','experiment_id','revision','scientific_status','evidence_class','source','privacy','application_update','sync_status','original_date','files'}
 if not required<=m.keys() or m['schema_version']!=1:raise Reject('manifest schema')
 if m['project'] not in REGISTRY or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',m['experiment_id']):raise Reject('project/experiment')
 if type(m['revision']) is not int or m['revision']<1:raise Reject('revision')
 if m['privacy'] not in {'private-research','public-research'} or m['sync_status']!='pending':raise Reject('privacy/sync status')
 if m['scientific_status'] not in {'proposed','executed','failed','incomplete','superseded','blocked','unknown','reproduced','independently-validated'}:raise Reject('scientific status')
 if m['evidence_class'] not in {'controlled-experiment','exploratory','subjective','engineering','retrospective','mixed','protocol'}:raise Reject('evidence class')
 src=m['source']
 if src.get('repository_id')!=REGISTRY[m['project']][0] or not re.fullmatch('[0-9a-f]{40}',src.get('commit','')):raise Reject('source identity/commit')
 if not isinstance(m['application_update'],dict) or m['application_update'].get('status') not in {'pending','verified','not-required'} or not m['application_update'].get('reason'):raise Reject('application leg')
 if m['application_update']['status']=='verified' and not re.fullmatch('[0-9a-f]{40}',m['application_update'].get('commit','')):raise Reject('application commit')
 if not isinstance(m['original_date'],str) or not m['original_date']:raise Reject('original date')
 files=m['files']
 if not isinstance(files,list) or not files or len(files)>5000:raise Reject('file list')
 total=0;seen=set();data={}
 for f in files:
  rel=f['path'];p=checked_path(root,rel)
  if rel=='manifest.json' or rel in seen or p.suffix.lower() not in EXT or BLOCK.search(rel):raise Reject('file outside allowlist')
  if not f.get('source_path') or not isinstance(f.get('source_mtime_ns'),int):raise Reject('file provenance missing')
  b=read_regular(p);total+=len(b)
  if total>100*1024*1024:raise Reject('package size')
  if '\0'.encode() in b or SECRET.search(b):raise Reject('binary or potential secret')
  try:b.decode('utf-8')
  except UnicodeError:raise Reject('non-UTF8 evidence')
  if sha(b)!=f['sha256']:raise Reject('checksum mismatch')
  seen.add(rel);data[rel]=b
 # Reject unlisted files and links, including directory links.
 actual=set()
 for d,ds,fs in os.walk(root,followlinks=False):
  for n in ds+fs:
   if (Path(d)/n).is_symlink():raise Reject('package contains symlink')
  actual.update(str((Path(d)/f).relative_to(root)) for f in fs)
 if actual!=seen|{'manifest.json'}:raise Reject('unlisted package files')
 if SECRET.search(canonical(m)):raise Reject('manifest potential secret')
 return m,data

PUBLIC_PATH = re.compile(rb'(?i)(?:/(?:home|root|Users|mnt|media|run/user|tmp|var/tmp)/|[A-Z]:[\\\\/](?:Users|Documents and Settings)[\\\\/]|file://)')
PUBLIC_ID = re.compile(r'evidence:[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')

def public_review(m,data):
 # Pattern checks are defense in depth, not a substitute for human review.
 if m['privacy']!='public-research':raise Blocked('legacy private package held locally; prepare a reviewed new revision')
 if any(not PUBLIC_ID.fullmatch(f['source_path']) for f in m['files']):raise Reject('public provenance must use opaque evidence identifiers')
 if any(PUBLIC_PATH.search(b) for b in [canonical(m),*data.values()]):raise Reject('possible private filesystem path')
 if any(Path(r).suffix.lower() not in {'.md','.txt','.json','.jsonl','.csv','.tsv'} for r in data):raise Reject('public intake limited to compact report data; review scripts separately')

class Sync:
 def __init__(self,config):
  self.cfg=tomllib.loads(read_regular(config).decode());self.root=Path(self.cfg['state_dir']);self.repo=Path(self.cfg['repository'])
  for p in (self.root,self.repo):
   if not p.is_absolute():raise Reject('absolute configured paths required')
   for q in [p,*p.parents]:
    if q.is_symlink():raise Reject('configured symlink')
  self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
  if self.root.stat().st_mode & 0o077:raise Reject('state directory must be private mode 0700')
  if any((p/'.git/HEAD').is_file() or (p/'.git').is_file() for p in [self.root,*self.root.parents]):raise Reject('outbox inside repository')
  for d in ('outbox','quarantine','receipts','plans','public-approvals'):
   checked_path(self.root,d).mkdir(exist_ok=True,mode=0o700)
  
  for name in ('lock','state.sqlite3','state.sqlite3-wal','state.sqlite3-shm','events.jsonl'):
   checked_path(self.root,name)
  self.lock=open(self.root/'lock','a');fcntl.flock(self.lock,fcntl.LOCK_EX)
  self.db=sqlite3.connect(self.root/'state.sqlite3');self.db.execute('PRAGMA synchronous=FULL')
  self.db.execute('CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY,digest TEXT UNIQUE,manifest TEXT,state TEXT,attempts INTEGER DEFAULT 0,next_retry REAL DEFAULT 0,error TEXT,receipt TEXT)');self.db.commit()
 def log(self,event,**kw):
  line=canonical(dict(time=now(),event=event,**kw))+b'\n'
  checked_path(self.root,'events.jsonl')
  if (self.root/'events.jsonl').exists() and (self.root/'events.jsonl').stat().st_size>5*1024*1024:
   checked_path(self.root,'events.previous.jsonl');os.replace(self.root/'events.jsonl',self.root/'events.previous.jsonl')
  with open(self.root/'events.jsonl','ab') as f:f.write(line)
 def git(self,*args):return command(['git','-C',str(self.repo),*args]).decode().strip()
 def identity(self):
  d=json.loads(command(['gh','api','repos/'+DEST]))
  if d.get('id')!=DEST_ID or d.get('full_name')!=DEST or d.get('private') is not False or d.get('default_branch')!='main':raise Reject('destination identity/privacy')
  urls=self.git('remote','get-url','--push','--all','origin').splitlines()
  valid={'https://github.com/'+DEST+'.git','git@github.com:'+DEST+'.git'}
  if len(urls)!=1 or urls[0] not in valid or self.git('remote','get-url','origin') not in valid:raise Reject('wrong destination remote')
  if self.git('branch','--show-current')!='main':raise Reject('wrong branch')
  if self.git('ls-files','-u'):raise Reject('unresolved conflicts')
  self.git('rev-parse','--verify','HEAD')
  return d
 def source_identity(self,m):
  name=REGISTRY[m['project']][1];d=json.loads(command(['gh','api','repos/'+name]))
  if d.get('id')!=m['source']['repository_id'] or d.get('full_name')!=name or d.get('private') is not SOURCE_PRIVATE[m['project']]:raise Reject('source remote identity')
  c=json.loads(command(['gh','api','repos/'+name+'/commits/'+m['source']['commit']]))
  if c.get('sha')!=m['source']['commit']:raise Reject('source commit unavailable')
  app=m['application_update']
  if app['status']=='verified':
   c=json.loads(command(['gh','api','repos/'+name+'/commits/'+app['commit']]))
   if c.get('sha')!=app['commit']:raise Reject('application commit unavailable')
 def require_public_approval(self,m,data):
  public_review(m,data)
  digest=sha(canonical(m))
  p=checked_path(self.root/'public-approvals',digest+'.json')
  if not p.exists():raise Blocked('public disclosure approval missing for exact manifest digest '+digest)
  approval=json.loads(read_regular(p,16384))
  if not isinstance(approval,dict) or approval.get('manifest_sha256')!=digest or approval.get('rights_reviewed') is not True or approval.get('disclosure_reviewed') is not True or not isinstance(approval.get('reviewer'),str) or not approval['reviewer'].strip():raise Reject('invalid local public disclosure approval')
 def submit(self,path):
  m,data=validate_package(path);digest=sha(canonical(m));key=m['project']+'--'+m['experiment_id']+'--'+str(m['revision'])
  old=self.db.execute('SELECT digest,state,receipt FROM jobs WHERE key=?',(key,)).fetchone()
  if old:
   if old[0]!=digest:raise Reject('immutable revision conflict')
   return dict(key=key,state=old[1],duplicate=True,receipt=json.loads(old[2]) if old[2] else None)
  self.require_public_approval(m,data)
  target=self.root/'outbox'/key
  if target.exists():
   existing,_=validate_package(target)
   if sha(canonical(existing))!=digest:raise Reject('interrupted package conflict')
  else:
   stage=Path(tempfile.mkdtemp(prefix='.incoming-',dir=self.root/'outbox'))
   for rel,b in data.items():atomic(checked_path(stage,rel),b)
   atomic(stage/'manifest.json',canonical(m));os.replace(stage,target)
  self.db.execute('INSERT INTO jobs(key,digest,manifest,state) VALUES(?,?,?,?)',(key,digest,canonical(m).decode(),'pending'));self.db.commit();self.log('submitted',key=key)
  return dict(key=key,state='pending')
 def handoff(self,key):
  path=self.repo/'handoff.md';text=read_regular(path).decode()
  if text.count(BEGIN)!=text.count(END) or text.count(BEGIN)>1:raise Reject('malformed handoff markers')
  block=BEGIN+'\n## Plague’s Research Sync\nLatest immutable submission: `'+key+'`.\nMachine-readable records: `research-sync-index/`. Remote receipts are maintained in the private local service state. Application-leg status is recorded separately in each manifest.\n'+END
  if BEGIN in text:
   a=text.index(BEGIN);b=text.index(END)
   if b<a:raise Reject('reversed handoff markers')
   text=text[:a]+block+text[b+len(END):]
  else:text=text.rstrip()+'\n\n'+block+'\n'
  return text.encode()
 def plan(self,key,m,data):
  base=f"{m['project']}/experiments/{m['experiment_id']}/revisions/{m['revision']:04d}"
  if (self.repo/base).exists():raise Reject('existing immutable revision without transaction')
  files={base+'/'+r:sha(b) for r,b in data.items()};files[base+'/manifest.json']=sha(canonical(m))
  index=dict(manifest=m,manifest_sha256=sha(canonical(m)),record_path=base,sync_status='committed-pending-remote-verification')
  additions={base+'/'+r:b for r,b in data.items()};additions[base+'/manifest.json']=canonical(m);additions['research-sync-index/'+key+'.json']=canonical(index);additions['handoff.md']=self.handoff(key)
  files.update({r:sha(b) for r,b in additions.items()})
  plan=dict(parent=self.git('rev-parse','HEAD'),files=files,base=base,commit=None)
  # Store exact planned bytes durably before touching the repository.
  for r,b in additions.items():atomic(checked_path(self.root/'plans'/key/'files',r),b)
  atomic(self.root/'plans'/key/'plan.json',canonical(plan));return plan
 def commit_plan(self,key,plan):
  head=self.git('rev-parse','HEAD')
  if head!=plan['parent']:
   if self.git('rev-parse','HEAD^')!=plan['parent'] or self.git('log','-1','--format=%s')!='research-sync: '+key:raise Blocked('unexpected local advancement')
   self.check_tree(head,plan)
   if self.git('status','--porcelain'):raise Blocked('dirty repository after recovered commit')
   return head
  dirty=set(self.git('diff','--name-only').splitlines()+self.git('diff','--cached','--name-only').splitlines()+self.git('ls-files','--others','--exclude-standard').splitlines())-{''}
  if not dirty<=set(plan['files']):raise Blocked('unrelated uncommitted work')
  for rel in dirty:
   if sha(read_regular(checked_path(self.repo,rel)))!=plan['files'][rel]:raise Blocked('transaction file altered')
  for rel,h in plan['files'].items():
   b=read_regular(checked_path(self.root/'plans'/key/'files',rel))
   if sha(b)!=h:raise Reject('plan checksum mismatch')
   atomic(checked_path(self.repo,rel),b)
  self.git('add','--',*sorted(plan['files']))
  changed=set(self.git('diff','--cached','--name-only').splitlines())
  if not changed<=set(plan['files']):raise Blocked('unexpected staged file')
  self.git('commit','-m','research-sync: '+key)
  head=self.git('rev-parse','HEAD');self.check_tree(head,plan);return head
 def check_tree(self,commit,plan):
  for rel,h in plan['files'].items():
   b=command(['git','-C',str(self.repo),'show',commit+':'+rel])
   if sha(b)!=h:raise Reject('committed tree checksum mismatch')
 def remote_verify(self,commit,plan):
  self.identity();self.git('fetch','origin','refs/heads/main:refs/remotes/origin/main')
  self.git('merge-base','--is-ancestor',commit,'refs/remotes/origin/main');self.check_tree(commit,plan)
  self.check_tree('refs/remotes/origin/main',dict(files={p:h for p,h in plan['files'].items() if p!='handoff.md'}))
  # Independent GitHub API receipt, in addition to fetched Git objects.
  c=json.loads(command(['gh','api','repos/'+DEST+'/commits/'+commit]))
  if c.get('sha')!=commit:raise Blocked('remote commit verification unavailable')
  return dict(repository_id=DEST_ID,repository=DEST,branch='main',commit=commit,remote_head=self.git('rev-parse','origin/main'),verified_at=now(),files=plan['files'])
 def process(self,key,dry=False):
  m,data=validate_package(self.root/'outbox'/key)
  row=self.db.execute('SELECT digest FROM jobs WHERE key=?',(key,)).fetchone()
  if sha(canonical(m))!=row[0]:raise Reject('queued manifest altered')
  self.require_public_approval(m,data)
  self.identity();self.source_identity(m)
  p=self.root/'plans'/key/'plan.json'
  if dry:
   if self.git('status','--porcelain'):raise Blocked('dirty repository')
   return dict(key=key,dry_run=True,files=len(data),no_commits_or_remote_writes=True)
  if p.exists():plan=json.loads(read_regular(p))
  else:
   if self.git('status','--porcelain'):raise Blocked('dirty repository')
   self.git('fetch','origin','refs/heads/main:refs/remotes/origin/main')
   self.git('merge','--ff-only','origin/main')
   if self.git('rev-parse','HEAD')!=self.git('rev-parse','origin/main'):raise Blocked('unowned local commits')
   plan=self.plan(key,m,data)
  commit=self.commit_plan(key,plan);plan['commit']=commit;atomic(p,canonical(plan))
  self.db.execute("UPDATE jobs SET state='committed' WHERE key=?",(key,));self.db.commit()
  self.require_public_approval(m,data)
  self.identity();self.check_tree(commit,plan)
  self.git('fetch','origin','refs/heads/main:refs/remotes/origin/main')
  remote=self.git('rev-parse','origin/main')
  if remote!=commit and remote!=plan['parent']:raise Blocked('remote advancement; reconcile without publishing unrelated commits')
  self.git('push','origin',commit+':refs/heads/main')
  receipt=self.remote_verify(commit,plan);receipt.update(key=key,manifest_sha256=row[0],source=m['source'],application_update=m['application_update'])
  atomic(self.root/'receipts'/(key+'.json'),canonical(receipt))
  self.db.execute("UPDATE jobs SET state='verified',receipt=?,error=NULL WHERE key=?",(canonical(receipt).decode(),key));self.db.commit();self.log('verified',key=key,commit=commit)
  return receipt
 def run(self,dry=False):
  rows=self.db.execute("SELECT key,attempts FROM jobs WHERE state IN ('pending','blocked','committed') AND next_retry<=? ORDER BY key",(time.time(),)).fetchall();results=[]
  # No pending jobs: no Git or network calls.
  for key,n in rows:
   try:results.append(self.process(key,dry))
   except (Reject,Blocked,OSError,ValueError,KeyError,subprocess.TimeoutExpired) as e:
    state='quarantined' if isinstance(e,Reject) else 'blocked';error=str(e)
    if not dry:
     self.db.execute('UPDATE jobs SET state=?,attempts=?,next_retry=?,error=? WHERE key=?',(state,n+1,time.time()+min(3600,300*2**min(n,4)) if n<4 else 1e20,error,key));self.db.commit()
     if state=='quarantined':atomic(self.root/'quarantine'/(key+'.json'),canonical(dict(key=key,error=error,time=now())))
     self.log(state,key=key,error=error)
    results.append(dict(key=key,state=state,error=error))
  return results
 def accounting(self):
  return [dict(key=r['key'],academic_leg=r['state'],application_leg=r['application_update']) for r in self.report()]
 def report(self):
  return [dict(zip(('key','state','attempts','next_retry','error','application_update'),r[:-1]+(json.loads(r[-1])['application_update'],))) for r in self.db.execute('SELECT key,state,attempts,next_retry,error,manifest FROM jobs ORDER BY key')]

def main():
 os.umask(0o077)
 if os.geteuid()==0:
  print('Refuse root execution',file=sys.stderr);return 1
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',default=str(Path(os.environ.get('XDG_CONFIG_HOME',str(Path.home()/'.config')))/'plague-research-sync/config.toml'))
 sub=ap.add_subparsers(dest='cmd',required=True)
 for name in ('status','submit','validate','run','verify','retry','doctor','report','quarantine','poll','remote-status','accounting'):
  p=sub.add_parser(name)
  if name=='submit':p.add_argument('package')
  if name=='run':
   p.add_argument('--dry-run',action='store_true')
   p.add_argument('--remote',action='store_true')
  if name=='retry':p.add_argument('key')
 args=ap.parse_args()
 if args.cmd=='run' and args.dry_run and args.remote:
  ap.error('--remote changes the intake queue; incompatible with --dry-run')
 try:
  s=Sync(args.config)
  if args.cmd=='accounting':result=s.accounting()
  elif args.cmd=='submit':result=s.submit(args.package)
  elif args.cmd=='run':
   if args.remote:
    import distributed_intake as di
    result=di.poll(s)+s.run()
   else:
    result=s.run(args.dry_run)
  elif args.cmd=='poll':
   import distributed_intake as di
   result=di.poll(s)
  elif args.cmd=='remote-status':
   import distributed_intake as di
   result=di.status(s)
  elif args.cmd in ('status','report','quarantine'):result=[r for r in s.report() if args.cmd!='quarantine' or r['state']=='quarantined']
  elif args.cmd=='doctor':result=dict(destination=s.identity(),head=s.git('rev-parse','HEAD'),clean=not bool(s.git('status','--porcelain')),state=str(s.root),repository=str(s.repo))
  elif args.cmd=='validate':
   result=[]
   for r in s.report():
    m,data=validate_package(s.root/'outbox'/r['key']);result.append(dict(key=r['key'],valid=True,files=len(data)))
  elif args.cmd=='retry':
   s.db.execute("UPDATE jobs SET state='pending',attempts=0,next_retry=0 WHERE key=? AND state IN ('blocked','committed')",(args.key,));s.db.commit();result=s.report()
  elif args.cmd=='verify':
   result=[]
   for key,rec in s.db.execute("SELECT key,receipt FROM jobs WHERE state='verified'").fetchall():
    r=json.loads(rec);p=json.loads(read_regular(s.root/'plans'/key/'plan.json'));result.append(s.remote_verify(r['commit'],p))
  print(json.dumps(result,indent=2));return 1 if isinstance(result,list) and any(isinstance(r,dict) and r.get('state') in ('blocked','quarantined','rejected') for r in result) else 0
 except (Reject,Blocked,OSError,ValueError,KeyError,subprocess.TimeoutExpired) as e:
  print(json.dumps(dict(error=str(e))),file=sys.stderr);return 1
if __name__=='__main__':sys.exit(main())
