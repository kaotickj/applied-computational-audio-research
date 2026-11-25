from pathlib import Path
import hashlib,json,subprocess,tarfile,platform
R=Path('/home/kaotickj/git/plagues-voice-studio-linux-bethesda'); E=Path(__file__).resolve().parent
D=R/'dist/speak-as-seed-v1-20261111'; A=D/'PlaguesVoiceStudio030Experimental'
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for name in ('frozen-runtime','frozen-ui','frozen-source','final-packaged-worker-results'):
 assert json.loads((E/(name+'.json')).read_text())['status']=='passed',name
assert '896 passed, 3 skipped' in (E/'full-tests.txt').read_text()
files=sorted(set(subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard'],cwd=R,text=True).splitlines()))
assert all(not p.startswith(('dist/','build/','.venv')) for p in files)
source_hash={p:digest(R/p) for p in files if (R/p).is_file()}
manifest=dict(feature='Speak As Seed-VC V1 F0-auto integration',base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),uncommitted_local_build=True,source_sha256=source_hash,primary_workflow='Direct audio conversion, fixed Seed V1 F0-auto profile; Chatterbox and IndexTTS alternatives retained',profile=dict(f0_condition=True,auto_f0_adjust=True,length_adjust=1.0,semi_tone_shift=0,diffusion_steps=30,inference_cfg_rate=.7,random_seed=1709,reference_seconds=10),external_runtime='Separately configured Python 3.11 / Torch 2.8.0+ROCm6.4; source and models not bundled',external_source_commit='51383efd921027683c89e5348211d93ff12ac2a8',tests=dict(pytest='896 passed, 3 skipped, 17 subtests passed',frozen_source_checks=119,frozen_runtime='passed',frozen_ui='passed; no real audio',main_window_record_convert_replay_save_cancel='passed with simulated capture and local real GPU conversion',packaged_natural_conversion='passed; prepared-reference output matches reviewed trial exactly',live_microphone_tested=False,audible_hardware_playback_tested=False),limits=['Maximum captured take: 20 seconds','CPU path and other platforms are not empirically qualified for Seed','Timing, dynamics, words and voice identity are not guaranteed exact','Cold loading and new shapes can take minutes; no real-time claim'],gpu_limits_added=False,private_audio_bundled=False,automatic_downloads=False)
(A/'SPEAK-AS-BUILD.json').write_text(json.dumps(manifest,indent=2)+'\n')
archive=D/'PlaguesVoiceStudio-RC4-SpeakAs-SeedV1-source.tar.gz'
with tarfile.open(archive,'w:gz',dereference=False) as t:
 for name in files:
  if (R/name).is_file():t.add(R/name,arcname='voice-studio/'+name,recursive=False)
 t.add(A/'SPEAK-AS-BUILD.json',arcname='voice-studio/SPEAK-AS-BUILD.json')
with tarfile.open(archive,'r:gz') as t:
 for name,expected in source_hash.items():
  assert hashlib.sha256(t.extractfile('voice-studio/'+name).read()).hexdigest()==expected,name
(D/'SOURCE-SHA256SUMS.txt').write_text(digest(archive)+'  '+archive.name+'\n')
(E/'source-archive-check.json').write_text(json.dumps(dict(status='passed',files=len(source_hash),archive_sha256=digest(archive)),indent=2)+'\n')
print('Source archive verified:',len(source_hash),'files',flush=True)
