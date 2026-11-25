import json,hashlib,subprocess,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;rows=[];refs=[]
h=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
def add(ident,source,start,end,lines,scope):
 out=P/(ident+'.wav');subprocess.run(['ffmpeg','-v','error','-i',str(source),'-ss',str(start),'-t',str(end-start),'-ar','44100','-ac','2','-c:a','pcm_s16le',str(out)],check=True)
 rows.append({'id':ident,'audio':str(out),'sha256':h(out),'language':'English','duration':end-start,'source':str(source.resolve()),'source_sha256':h(source),'start':start,'end':end,'scope':scope})
 refs.append({'id':ident,'lines':lines,'scope':scope})
for line in (R/'intro-validation/metadata.jsonl').read_text().splitlines():
 d=json.loads(line)
 if not any(x in d['file_name'] for x in ['Wordsmith','Pure_Mids']):continue
 lines=[x for x in d['lines'] if x['start']>=90 and x['end']<=120]
 add('wordsmith' if 'Wordsmith' in d['file_name'] else 'puremids',R/'intro-validation'/Path(d['file_name']).name,lines[0]['start'],lines[-1]['end'],lines,'fresh recognition passage; earlier disjoint0-75s timing experiment on same song')
obs=json.loads((R/'owner-labeled-validation/owner-observations.json').read_text())[2]
add('guitar',Path(obs['source']),obs['start'],obs['end'],[],'owner-confirmed guitar-only historical negative')
x=json.loads((R/'overlap-words/validation-manifest.json').read_text())[0]
ref=json.loads((R/'overlap-words/evaluation-only.json').read_text())[0]
add('repeat',Path(x['original']),x['start'],x['end'],ref['lines'],'historical Keep On repeated-line regression, not fresh holdout')
(P/'manifest.json').write_text(json.dumps(rows,indent=2));(P/'evaluation-only.json').write_text(json.dumps(refs,indent=2))
shutil.copyfile(R/'selective-recovery/separate.py',P/'separate.py');shutil.copyfile(R/'selective-recovery/recognize.py',P/'recognize.py');shutil.copyfile(R/'sung-gate/gates.py',P/'gates.py')
(P/'POLICY.txt').write_text('Frozen before inference. Novel independent acoustic-only wav2vec2 ASR BASE960H greedy CTC: argmax emissions, collapse consecutive IDs then discard blank, separator to spaces. Original mix only; no prompt, LM, reference, forced alignment or word-choice list. Safe existing checkpoint loader. Save emissions/token IDs. Compare with unchanged Qwen1.7B float32 deterministic English, context empty,max512, original mix, established conservative gate using Demucs/Silero. Fresh passages selected first complete annotation lines wholly in90-120s for Wordsmith and PureMids; neither previously decoded in these intervals; earlier first75s timing tested same songs so not song-disjoint. Keep On repeat and owner guitar separate regressions. References used only crop boundary selection and post-decoding scoring, never runners. No retuning, retries or oracle selection. Report S/D/I, per-line deletion/substitution counts, wholly deleted line flags, inserted words, cues/audio duration; edit counts are correction proxy not measured human minutes.\n')
print([(r['id'],r['duration']) for r in rows])
