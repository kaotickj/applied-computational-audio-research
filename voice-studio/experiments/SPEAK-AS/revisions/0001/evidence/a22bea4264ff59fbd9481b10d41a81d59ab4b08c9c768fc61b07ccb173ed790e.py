from pathlib import Path
import hashlib,json,shutil,subprocess
B=Path(__file__).resolve().parent; F=B/'fixtures'; F.mkdir(exist_ok=True)
E=Path('/home/kaotickj/Documents/Codex/2026-11-03/task-8/evidence')
inputs={
 'source-low.wav':E/'target-register-20261111/rubber-source--6.wav',
 'source-normal.wav':E/'target-register-20261111/source-+0.wav',
 'source-high.wav':E/'target-register-20261111/rubber-source-+6.wav',
 'source-paused.wav':E/'performance-recording-20261111/paused-source.wav',
 'chatterbox-low.wav':E/'target-register-20261111/rubber-raw-direct--6.wav',
 'chatterbox-high.wav':E/'target-register-20261111/rubber-raw-direct-+6.wav',
}
manifest={'kind':'Previously authorized generated fixtures, not a natural human take. Low/high use formant-preserving +/-6 semitone changes.','files':[]}
for name,p in inputs.items():
 d=F/name
 if not d.exists():shutil.copyfile(p,d)
 assert p.read_bytes()==d.read_bytes()
 manifest['files'].append({'file':name,'original':str(p),'sha256':hashlib.sha256(d.read_bytes()).hexdigest()})
ref=Path('/home/kaotickj/.local/share/PlaguedAI/voices/Mama_Mire_DJ_Approved.wav')
d=F/'reference-mama-mire-10s.wav'
if not d.exists():subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-i',str(ref),'-t','10','-ac','1','-ar','44100','-c:a','pcm_s16le',str(d)],check=True)
manifest['reference']={'original':str(ref),'original_sha256':hashlib.sha256(ref.read_bytes()).hexdigest(),'trial':str(d),'sha256':hashlib.sha256(d.read_bytes()).hexdigest(),'processing':'first 10 seconds, mono PCM16 44100 Hz; shared unchanged by both Seed modes'}
(B/'fixture-manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
