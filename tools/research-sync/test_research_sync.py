import contextlib,importlib.util,json,os,sqlite3,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import research_sync as rs
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir='/tmp');self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name);self.remote=self.p/'remote.git';self.repo=self.p/'repo';self.state=self.p/'state'
  self.git('init','--bare',str(self.remote));self.git('clone',str(self.remote),str(self.repo));self.git('-C',str(self.repo),'checkout','-b','main');self.git('-C',str(self.repo),'config','user.email','test@example.invalid');self.git('-C',str(self.repo),'config','user.name','Test')
  (self.repo/'handoff.md').write_text('Manual research content must survive.\n');self.git('-C',str(self.repo),'add','handoff.md');self.git('-C',str(self.repo),'commit','-m','initial');self.git('-C',str(self.repo),'push','origin','main')
  self.cfg=self.p/'config.toml';self.cfg.write_text('state_dir = '+json.dumps(str(self.state))+'\nrepository = '+json.dumps(str(self.repo)))
  self.s=rs.Sync(self.cfg);self.addCleanup(self.s.db.close);self.addCleanup(self.s.lock.close)
  self.pkg=self.p/'package';self.pkg.mkdir();(self.pkg/'result.json').write_text('{"result":"synthetic only"}')
  self.m=dict(schema_version=1,project='voice-studio',experiment_id='TEST',revision=1,scientific_status='failed',evidence_class='engineering',source=dict(repository_id=1421759542,commit='a'*40),privacy='public-research',application_update=dict(status='pending',reason='synthetic fixture'),sync_status='pending',original_date='unknown (synthetic fixture)',files=[dict(path='result.json',sha256=rs.sha((self.pkg/'result.json').read_bytes()),source_path='evidence:synthetic-result',source_mtime_ns=1)])
  self.save();self.real=rs.command
 def git(self,*args):return subprocess.check_output(['git',*args],stderr=subprocess.DEVNULL).decode().strip()
 def save(self):
  b=rs.canonical(self.m);(self.pkg/'manifest.json').write_bytes(b)
 def fake(self,args,cwd=None):
  if args[0]=='gh':
   route=args[-1]
   if '/commits/' in route:return rs.canonical(dict(sha=route.rsplit('/',1)[1]))
   name=route.removeprefix('repos/');return rs.canonical(dict(id=rs.DEST_ID if name==rs.DEST else 1421759542,full_name=name,private=False,default_branch='main'))
  if args[0]=='git' and 'get-url' in args:return ('https://github.com/'+rs.DEST+'.git\n').encode()
  return self.real(args,cwd)
 def runok(self):
  with patch.object(rs,'command',side_effect=self.fake):return self.s.run()
 def test_normal_receipt_and_handoff(self):
  self.s.submit(self.pkg);r=self.runok();self.assertEqual(r[0]['repository_id'],rs.DEST_ID);self.assertEqual(self.s.report()[0]['state'],'verified');self.assertIn('Manual research content must survive.',(self.repo/'handoff.md').read_text());self.assertEqual(self.git('--git-dir',str(self.remote),'rev-parse','main'),r[0]['commit'])
 def test_duplicate(self):
  self.s.submit(self.pkg);self.runok();head=self.git('-C',str(self.repo),'rev-parse','HEAD');self.assertTrue(self.s.submit(self.pkg)['duplicate']);self.assertEqual(self.runok(),[]);self.assertEqual(head,self.git('-C',str(self.repo),'rev-parse','HEAD'))
 def test_immutable_conflict(self):
  self.s.submit(self.pkg);self.m['scientific_status']='superseded';self.save()
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_historical_revision(self):
  self.s.submit(self.pkg);self.runok();self.m['revision']=2;self.m['scientific_status']='superseded';self.save();self.s.submit(self.pkg);self.runok();self.assertEqual(len(self.s.report()),2)
 def test_altered_file(self):
  (self.pkg/'result.json').write_text('changed')
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_secret(self):
  b=b'ghp_'+b'a'*35;(self.pkg/'result.json').write_bytes(b);self.m['files'][0]['sha256']=rs.sha(b);self.save()
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_prohibited_audio(self):
  (self.pkg/'result.json').rename(self.pkg/'result.wav');self.m['files'][0]['path']='result.wav';self.save()
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_prohibited_npz(self):
  (self.pkg/'result.json').rename(self.pkg/'result.npz');self.m['files'][0]['path']='result.npz';self.save()
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_symlink(self):
  (self.pkg/'result.json').unlink();(self.pkg/'result.json').symlink_to(self.cfg)
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_traversal(self):
  self.m['files'][0]['path']='../config.toml';self.save()
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_unlisted(self):
  (self.pkg/'extra.txt').write_text('extra')
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_private_destination(self):
  def fake(args,cwd=None):
   if args[0]=='gh':return rs.canonical(dict(id=rs.DEST_ID,full_name=rs.DEST,private=True,default_branch='main'))
   return self.fake(args,cwd)
  with patch.object(rs,'command',side_effect=fake):self.assertTrue(self.s.identity()['private'])
 def test_wrong_identity(self):
  with patch.object(rs,'command',return_value=rs.canonical(dict(id=1,full_name=rs.DEST,private=True,default_branch='main'))),self.assertRaises(rs.Reject):self.s.identity()
 def test_wrong_remote(self):
  def fake(args,cwd=None):return self.fake(args,cwd) if args[0]=='gh' else self.real(args,cwd)
  with patch.object(rs,'command',side_effect=fake),self.assertRaises(rs.Reject):self.s.identity()
 def test_wrong_branch(self):
  self.git('-C',str(self.repo),'checkout','-b','wrong')
  with patch.object(rs,'command',side_effect=self.fake),self.assertRaises(rs.Reject):self.s.identity()
 def test_network_auth_unavailable(self):
  self.s.submit(self.pkg)
  with patch.object(rs,'command',side_effect=rs.Blocked('network/auth unavailable')):r=self.s.run()
  self.assertEqual(r[0]['state'],'blocked');self.assertTrue((self.state/'outbox').exists())
 def test_dry_run(self):
  self.s.submit(self.pkg);before=self.git('-C',str(self.repo),'rev-parse','HEAD');remote=self.git('--git-dir',str(self.remote),'rev-parse','main')
  with patch.object(rs,'command',side_effect=self.fake):self.s.run(True)
  self.assertEqual(before,self.git('-C',str(self.repo),'rev-parse','HEAD'));self.assertEqual(remote,self.git('--git-dir',str(self.remote),'rev-parse','main'));self.assertFalse(self.git('-C',str(self.repo),'status','--porcelain'));self.assertEqual(self.s.report()[0]['state'],'pending')
 def test_empty_no_network(self):
  with patch.object(rs,'command',side_effect=AssertionError('must not call')):self.assertEqual(self.s.run(),[])
 def test_dirty_work_preserved(self):
  (self.repo/'unrelated').write_text('keep');self.s.submit(self.pkg);self.assertEqual(self.runok()[0]['state'],'blocked');self.assertEqual((self.repo/'unrelated').read_text(),'keep')
 def test_interruption_after_commit(self):
  self.s.submit(self.pkg)
  with patch.object(rs,'command',side_effect=self.fake),patch.object(self.s,'remote_verify',side_effect=rs.Blocked('interrupted')):self.s.run()
  head=self.git('-C',str(self.repo),'rev-parse','HEAD');self.s.db.execute('UPDATE jobs SET next_retry=0');self.s.db.commit();self.runok();self.assertEqual(self.s.report()[0]['state'],'verified');self.assertEqual(head,self.git('-C',str(self.repo),'rev-parse','HEAD'))
 def test_interruption_during_files(self):
  key=self.s.submit(self.pkg)['key'];m,data=rs.validate_package(self.pkg)
  with patch.object(rs,'command',side_effect=self.fake):plan=self.s.plan(key,m,data)
  rel=next(iter(plan['files']));rs.atomic(self.repo/rel,rs.read_regular(self.state/'plans'/key/'files'/rel));self.runok();self.assertEqual(self.s.report()[0]['state'],'verified')
 def test_remote_advancement(self):
  clone=self.p/'other';self.git('clone','-b','main',str(self.remote),str(clone));self.git('-C',str(clone),'config','user.email','test@example.invalid');self.git('-C',str(clone),'config','user.name','Test');(clone/'new.txt').write_text('remote addition');self.git('-C',str(clone),'add','new.txt');self.git('-C',str(clone),'commit','-m','advance');self.git('-C',str(clone),'push','origin','main');self.s.submit(self.pkg);self.runok();self.assertEqual((self.repo/'new.txt').read_text(),'remote addition')
 def test_disk_full_retains_queue(self):
  self.s.submit(self.pkg)
  with patch.object(rs,'command',side_effect=self.fake),patch.object(rs,'atomic',side_effect=OSError(28,'No space left')):self.s.run()
  self.assertEqual(self.s.report()[0]['state'],'blocked');rs.validate_package(self.state/'outbox'/self.s.report()[0]['key'])
 def test_bounded_retries(self):
  self.s.submit(self.pkg)
  for _ in range(6):
   self.s.db.execute('UPDATE jobs SET next_retry=0');self.s.db.commit()
   with patch.object(rs,'command',side_effect=rs.Blocked('offline')):self.s.run()
  self.assertLessEqual(self.s.report()[0]['next_retry'],rs.time.time()+3600)
  self.s.db.execute('UPDATE jobs SET next_retry=0');self.s.db.commit();self.runok();self.assertEqual(self.s.report()[0]['state'],'verified')
 def test_handoff_bad_markers(self):
  (self.repo/'handoff.md').write_text(rs.BEGIN+' manual')
  with self.assertRaises(rs.Reject):self.s.handoff('test')
 def test_lock_concurrent_cli(self):
  p=subprocess.Popen(['python3',str(Path(rs.__file__)), '--config',str(self.cfg),'status'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  try:
   with self.assertRaises(subprocess.TimeoutExpired):p.communicate(timeout=.15)
  finally:p.terminate();p.communicate()
 def test_corrupt_queue_quarantined(self):
  key=self.s.submit(self.pkg)['key'];(self.state/'outbox'/key/'result.json').write_text('changed');self.runok();self.assertEqual(self.s.report()[0]['state'],'quarantined')
 def test_concurrent_duplicate_submissions(self):
  self.s.lock.close()
  args=['python3',str(Path(rs.__file__)),'--config',str(self.cfg),'submit',str(self.pkg)]
  a=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE);b=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  ao,ae=a.communicate(timeout=10);bo,be=b.communicate(timeout=10)
  self.assertEqual(a.returncode,0,ae);self.assertEqual(b.returncode,0,be);self.assertEqual(len(self.s.report()),1)
 def test_divergent_remote_blocks(self):
  self.s.submit(self.pkg);realgit=self.s.git
  def block_push(*args):
   if args[0]=='push':raise rs.Blocked('connection failed before push')
   return realgit(*args)
  with patch.object(rs,'command',side_effect=self.fake),patch.object(self.s,'git',side_effect=block_push):self.s.run()
  clone=self.p/'other';self.git('clone','-b','main',str(self.remote),str(clone));self.git('-C',str(clone),'config','user.email','test@example.invalid');self.git('-C',str(clone),'config','user.name','Test')
  (clone/'conflict.txt').write_text('divergence fixture');self.git('-C',str(clone),'add','conflict.txt');self.git('-C',str(clone),'commit','-m','conflicting fixture');self.git('-C',str(clone),'push','origin','main');before=self.git('--git-dir',str(self.remote),'rev-parse','main')
  self.s.db.execute('UPDATE jobs SET next_retry=0');self.s.db.commit();self.runok();self.assertEqual(self.s.report()[0]['state'],'blocked');self.assertEqual(before,self.git('--git-dir',str(self.remote),'rev-parse','main'))
 def test_state_symlink_rejected(self):
  (self.state/'events.jsonl').symlink_to(self.cfg)
  with self.assertRaises(rs.Reject):rs.Sync(self.cfg)
 def test_source_id_rejected(self):
  self.m['source']['repository_id']=1429312720;self.save()
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_public_report_without_approval(self):
  self.s.submit(self.pkg);self.runok();self.assertEqual(self.s.report()[0]['state'],'verified')
 def test_legacy_private_queued_but_not_published(self):
  self.m['privacy']='private-research';self.save()
  self.s.submit(self.pkg)
  before=self.git('--git-dir',str(self.remote),'rev-parse','main')
  self.assertEqual(self.runok()[0]['state'],'blocked')
  self.assertEqual(before,self.git('--git-dir',str(self.remote),'rev-parse','main'))
 def test_private_report_private_destination(self):
  self.m['privacy']='private-research';self.save();self.s.submit(self.pkg)
  def fake(args,cwd=None):
   if args==['gh','api','repos/'+rs.DEST]:return rs.canonical(dict(id=rs.DEST_ID,full_name=rs.DEST,private=True,default_branch='main'))
   return self.fake(args,cwd)
  with patch.object(rs,'command',side_effect=fake):self.s.run()
  self.assertEqual(self.s.report()[0]['state'],'verified')
 def test_private_path_in_report(self):
  b=b'{"path":"/home/example/private.wav"}';(self.pkg/'result.json').write_bytes(b);self.m['files'][0]['sha256']=rs.sha(b);self.save()
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_private_provenance(self):
  self.m['files'][0]['source_path']='/home/example/result.json';self.save()
  with self.assertRaises(rs.Reject):self.s.submit(self.pkg)
 def test_public_reproduction_script(self):
  p=self.pkg/'reproduce.py';p.write_text('print("synthetic reproduction")')
  self.m['files'].append(dict(path=p.name,sha256=rs.sha(p.read_bytes()),source_path='evidence:reproduction',source_mtime_ns=1));self.save()
  self.s.submit(self.pkg);self.runok();self.assertEqual(self.s.report()[0]['state'],'verified')
 def test_legacy_exhausted_retry_resumes(self):
  self.s.submit(self.pkg);self.s.db.execute('UPDATE jobs SET next_retry=1e20,attempts=5');self.s.db.commit()
  self.runok();self.assertEqual(self.s.report()[0]['state'],'verified')
if __name__=='__main__':unittest.main(verbosity=2)
