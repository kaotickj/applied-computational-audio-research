from pathlib import Path
import hashlib,json,os,shutil,tempfile,fcntl
E=Path(__file__).resolve().parent; B=E.parent; T=B.parent/'seed-voice-trials'
assert json.loads((E/'release-validation.json').read_text())['status']=='passed'
p=Path.home()/'.local/share/PlaguedAI/apps/voice-studio/speak_as.json'
old=json.loads(p.read_text());assert isinstance(old,dict)
added={k:str(v) for k,v in dict(seed_python=T/'.venv/bin/python',seed_repo=T/'seed-vc',seed_cache=T/'cache',seed_manifest=T/'model-manifest.json').items()}
assert all(k not in old or old[k]==v for k,v in added.items()), 'Existing Seed configuration differs; do not overwrite it.'
def digest(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
baseline=json.loads((T/'preservation-before.json').read_text())
checks={k:digest(k)==v for k,v in baseline['files'].items() if '/src/chatterbox_studio/' not in k}
current_preserved = {k:digest(k) for k in baseline['files'] if k != str(p) and '/src/chatterbox_studio/' not in k}
installed=Path('/usr/lib/plagues-voice-studio/PlaguesVoiceStudio030Experimental')
assert digest(installed)=='b8f471a345c04d39125ff481e1ec84be4a28da0a3b20a419de51985120462375'
source=T/'natural-tests/6109c30f000219bb/source-original.wav';reference=Path.home()/'.local/share/PlaguedAI/voices/Mama_Mire_DJ_Approved.wav'
assert digest(source)=='6109c30f000219bbf8fedfced0390f44a1a1c4dab7d55ec6f5e9537aaa050b5d'
assert digest(reference)=='4695331110efbc044a846db2a76a2382851bea9fc17a114dc09e89a6cd477347'
shutil.copy2(p,B/'checkpoint/speak_as.before-seed-activation.json')
new=dict(old,**added)
with tempfile.NamedTemporaryFile('w',dir=p.parent,prefix='speak-as-seed-',delete=False) as f:
 f.write(json.dumps(new,indent=2)+'\n');temporary=Path(f.name)
try:
 temporary.chmod(p.stat().st_mode & 0o777)
 os.replace(temporary,p)
finally:temporary.unlink(missing_ok=True)
assert all(json.loads(p.read_text())[k]==v for k,v in old.items())
for name,expected in current_preserved.items():
 assert digest(name)==expected,name
gpu={k:Path(k).read_text()==v for k,v in baseline['gpu_settings'].items()}
with open('/run/lock/gnb-ai-gpu.lock','r+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 fcntl.flock(lock,fcntl.LOCK_UN)
report=dict(status='passed',added_config_fields=list(added),original_config_fields_unchanged=True,settings_and_voices_unchanged_during_activation=True,older_trial_baseline_comparison=checks,installed_binary_unchanged=True,source_and_reference_unchanged=True,gpu_setting_readbacks_unchanged=gpu,gpu_lock_released=True,config_sha256=digest(p))
(E/'configuration-preservation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
