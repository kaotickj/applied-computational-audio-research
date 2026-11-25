"""Read-only two-pass production identity benchmark using a private temporary cache."""
from pathlib import Path
import json,subprocess
BASE=Path(__file__).resolve().parent.parent
remote=r"""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,tempfile,time
root=Path('/home/goodneighborblues/releases/grand-opening-20261019')
helper=Path('/home/kaotickj/Documents/Codex/2026-10-22/goodneighbor-plague-cms/work/gnb-cms/app/lyrics_site_scope.php')
plan=Path('/root/gnb-catalog-site-plans/20261022T114806Z/plan.json')
assert hashlib.sha256(plan.read_bytes()).hexdigest()=='2bbe9b05fbaba2f93ef42d71530ac4bd68155c422c861266428b80c9ac58f6aa'
lyric=root/'private/lyrics'
def snapshot():
 groups={}
 for label,paths in [('media',[lyric/'media.json']),('automation',[lyric/'automation.json']),('jobs',sorted((lyric/'jobs').rglob('*')))]:
  rows={}
  for path in paths:
   if path.is_file() and not path.is_symlink():rows[str(path.relative_to(lyric))]=hashlib.sha256(path.read_bytes()).hexdigest()
  groups[label]={'files':len(rows),'sha256':hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
 return groups
cache=Path(tempfile.mkdtemp(prefix='gnb-lyric-scope-benchmark-',dir='/tmp'));os.chmod(cache,0o700)
before=snapshot();started=time.monotonic();result={}
php=r'''<?php
declare(strict_types=1);
require HELPER;
try{
 $root=ROOT;
 $config=require $root.'/private/config.php';
 $db=new PDO('mysql:unix_socket=/run/mysqld/mysqld.sock;dbname='.$config['db_name'],'root','',[PDO::ATTR_ERRMODE=>PDO::ERRMODE_EXCEPTION,PDO::ATTR_DEFAULT_FETCH_MODE=>PDO::FETCH_ASSOC]);unset($config);
 $plan=json_decode((string)file_get_contents(PLAN),true,512,JSON_THROW_ON_ERROR);$byId=[];
 foreach($plan['assignments'] as $row){$id=(int)$row['track_id'];if(isset($byId[$id])||!in_array($row['catalog_site'],['goodneighbor','plague'],true))throw new RuntimeException('Invalid verified plan');$byId[$id]=$row;}
 if(count($byId)!==155)throw new RuntimeException('Unexpected assignment count');
 $catalog=$db->query("SELECT t.id,t.slug,a.object_key,a.sha256,a.bytes FROM tracks t JOIN track_assets a ON a.track_id=t.id AND a.kind='master' ORDER BY t.id")->fetchAll();$owners=['goodneighbor'=>0,'plague'=>0];
 foreach($catalog as &$asset){$row=$byId[(int)$asset['id']]??null;if(!$row||$row['slug']!==$asset['slug']||!hash_equals($row['master_sha256'],$asset['sha256']))throw new RuntimeException('Catalog changed after verified plan');$asset['catalog_site']=$row['catalog_site'];$owners[$asset['catalog_site']]++;}unset($asset);
 if(count($catalog)!==155||$owners!==['goodneighbor'=>110,'plague'=>45])throw new RuntimeException('Unexpected verified catalog counts');
 $media=json_decode((string)file_get_contents($root.'/private/lyrics/media.json'),true,512,JSON_THROW_ON_ERROR);
 $runs=[];$prior=null;
 foreach(['cold_packet_cache','warm_packet_cache'] as $label){
  $start=hrtime(true);$map=gnb_lyrics_site_map($media,$catalog,$root.'/private/masters',CACHE);$seconds=(hrtime(true)-$start)/1e9;
  $counts=['goodneighbor'=>0,'plague'=>0,'shared'=>0,'unknown'=>0];foreach($map as $owner)$counts[$owner]++;
  $runs[$label]=['seconds'=>round($seconds,4),'counts'=>$counts];
  if($prior!==null&&$map!==$prior)throw new RuntimeException('Two-pass association mismatch');$prior=$map;
 }
 echo json_encode(['status'=>'completed','catalog'=>$owners,'lyric_records'=>count($media),'runs'=>$runs,'two_pass_maps_equal'=>true],JSON_THROW_ON_ERROR);
}catch(Throwable $error){echo json_encode(['status'=>'failed','error_class'=>get_class($error)],JSON_THROW_ON_ERROR);exit(1);}
'''
for key,value in {'HELPER':str(helper),'ROOT':str(root),'PLAN':str(plan),'CACHE':str(cache)}.items():php=php.replace(key,json.dumps(value))
try:
 proc=subprocess.run(['/usr/bin/timeout','--kill-after=2s','85s','php'],input=php,text=True,capture_output=True,timeout=90)
 if proc.returncode==0:result=json.loads(proc.stdout)
 elif proc.returncode in (124,137):result={'status':'guard_timeout','timeout_seconds':85}
 else:result={'status':'failed','exit_code':proc.returncode,'error_output_suppressed':True}
except subprocess.TimeoutExpired:result={'status':'guard_timeout','timeout_seconds':90}
finally:
 after=snapshot();result['wall_seconds']=round(time.monotonic()-started,4);result['preservation']={label:{'before':before[label],'after':after[label],'unchanged':before[label]==after[label]} for label in before};result['production_artifacts_unchanged']=before==after;result['candidate_sha256']=hashlib.sha256(helper.read_bytes()).hexdigest();result['fingerprint_cache_files']=len(list(cache.glob('*.json')));shutil.rmtree(cache);result['own_temporary_cache_removed']=not cache.exists();print(json.dumps(result,indent=2))
"""
ssh=['ssh','-F','/dev/null','-b','10.0.2.16','-i','/home/kaotickj/.ssh/gnb_codex_root','-o','HostKeyAlias=server.goodneighborblues.com','-o','UserKnownHostsFile=/home/kaotickj/.ssh/gnb_codex_known_hosts','-o','IdentitiesOnly=yes','-o','BatchMode=yes','root@10.0.2.16','python3 -']
process=subprocess.run(ssh,input=remote,text=True,capture_output=True,timeout=110)
if process.returncode:raise SystemExit('Read-only benchmark SSH failed; raw error suppressed.')
result=json.loads(process.stdout)
(BASE/'outputs/lyrics-scope-latency.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
