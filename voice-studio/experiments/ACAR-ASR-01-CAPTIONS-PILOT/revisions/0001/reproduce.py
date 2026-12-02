#!/usr/bin/env python3
"""Run the pinned installed Captions workers on a reference-free audio view."""
import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, '/plugin')
import captions_core as core
import captions_export as export

ROOT = Path('/input')
OUT = Path('/output')
MANIFEST = Path('/manifest/sample.json')
WORKER = Path('/plugin/captions_worker.py')
ALIGN = Path('/plugin/captions_alignment.py')
FAST_SITE = Path.home()/'Recovery-Batch-3/opt/gnb-lyrics/lib/python3.13/site-packages'
FAST_MODEL = Path('/srv/ai/models/transcription/small.en')
CTC_SITE = Path('/ctc_site')
CTC_SOURCE = Path('/ctc_source')
CTC_MODEL = Path('/ctc_model')
MAX_WALL_SECONDS = 3600
EXPECTED_MANIFEST_SHA256 = '522310f2694176a9492b84698d6d338a352d63befce7d38277668d75c75fa83b'
EXPECTED_MODEL_SHA256 = '62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a'
EXPECTED_ALIGNER_SHA256 = '488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d'
EXPECTED_PLUGIN_SET_SHA256 = '40cf97f0d7ddc4b2b0c8e0c9d46da1acdbfd387980a2048961042001a5f2fcc1'


def write_once(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def samples():
    data = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if data.get('assignment') != 'ACAR-ASR-01':
        raise ValueError('Wrong manifest assignment.')
    total = 0.0
    rows = []
    for split in ('test-clean', 'test-other'):
        items = data['splits'][split]['utterances']
        if len(items) != 100:
            raise ValueError(f'{split}: expected exactly 100 utterances.')
        ids = set()
        for item in items:
            ident = item['id']
            if not ident.replace('-', '').isdigit() or ident in ids:
                raise ValueError('Invalid or duplicate utterance ID.')
            ids.add(ident)
            path = ROOT / split / (ident + '.flac')
            if not path.is_file() or sha(path) != item['audio_sha256']:
                raise ValueError(f'Audio identity failed for {split}/{ident}.')
            total += item['duration_seconds']
            rows.append((split, ident, path))
    if total > 3600:
        raise ValueError('Audio duration exceeds 60 minutes.')
    return rows, total


def preflight():
    if sha(MANIFEST) != EXPECTED_MANIFEST_SHA256:
        raise ValueError('Selected audio manifest changed.')
    rows, seconds = samples()
    required = [WORKER, ALIGN, FAST_SITE/'faster_whisper', FAST_MODEL/'model.bin', FAST_MODEL/'tokenizer.json', CTC_SITE/'torch', CTC_SOURCE/'gnb_player/extraction_backend/lyrics_pipeline.py', CTC_MODEL]
    if not all(path.exists() for path in required):
        raise ValueError('Pinned local runtime path is unavailable in the isolated view.')
    forbidden = [Path('/references'), Path.home()/'Documents', Path('/root')]
    if any(path.exists() for path in forbidden):
        raise ValueError('A forbidden root is visible to the recognition process.')
    if Path('/input').resolve() == Path('/output').resolve():
        raise ValueError('Input and output must be separate.')
    if core.fast_runtime() is None or core.ctc_runtime() is None:
        raise ValueError('Installed captions runtime did not resolve the pinned CPU recognizer and aligner.')
    plugin_files=sorted(p for p in Path('/plugin').iterdir() if p.is_file())
    plugin_manifest=''.join(f'{p.name} {sha(p)}\n' for p in plugin_files)
    plugin_hash=hashlib.sha256(plugin_manifest.encode()).hexdigest()
    model_hash,aligner_hash=sha(FAST_MODEL/'model.bin'),sha(CTC_MODEL)
    if (plugin_hash,model_hash,aligner_hash)!=(EXPECTED_PLUGIN_SET_SHA256,EXPECTED_MODEL_SHA256,EXPECTED_ALIGNER_SHA256):
        raise ValueError('Pinned plugin or model identity changed.')
    with tempfile.TemporaryDirectory(prefix='acar-asr01-preflight-', dir='/tmp') as temp:
        audio = rows[0][2]
        wav = Path(temp)/'decode.wav'
        code, detail = command(['ffmpeg', *core.ffmpeg_args(audio, wav)], 30)
        if code or core.audio_duration(wav) <= 0:
            raise ValueError('Isolated FFmpeg decode failed: ' + detail[:200])
    return {'status':'preflight_ok','samples':len(rows),'audio_seconds':round(seconds,3),'references_visible':False,
            'plugin_set_sha256':plugin_hash,'model_sha256':model_hash,'aligner_sha256':aligner_hash}


def command(args, seconds, cwd=None):
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=seconds,
                            env={**os.environ, 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                                 'CUDA_VISIBLE_DEVICES':'','HIP_VISIBLE_DEVICES':'','ROCR_VISIBLE_DEVICES':''})
    return result.returncode, result.stderr[-4000:]


def one(split, ident, path, remaining):
    result = export.build_captions(path)
    cues = result['cues']
    return {'status':'ok','timing':result['timing'],'text_origin':result['text_origin'],
            'review_required':result['review_required'],'draft':result['draft'],
            'audio_sha256':result['audio_sha256'],'duration_ms':result['duration_ms'],
            'final_srt':core.srt_text(cues,result['duration_ms']),
            'final_text':' '.join(c.text for c in cues)}


def run():
    check = preflight()
    write_once(OUT/'preflight.json', check)
    rows, _ = samples()
    started = time.monotonic()
    counts = {'ok':0,'failed':0}
    split_metrics = {s:{'attempted':0,'ok':0,'failed':0,'wall_seconds':0.0} for s in ('test-clean','test-other')}
    for split, ident, path in rows:
        remaining = MAX_WALL_SECONDS - (time.monotonic()-started)
        if remaining <= 0:
            status = 'incomplete'
            break
        begin = time.monotonic()
        try:
            result = one(split, ident, path, remaining)
        except (OSError, ValueError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            result = {'status':'failed','stage':'runner','detail':type(exc).__name__ + ': ' + str(exc)[:1000]}
        result.update(split=split,id=ident,elapsed_seconds=round(time.monotonic()-begin,3))
        write_once(OUT/'predictions'/split/(ident+'.json'), result)
        counts[result['status']] += 1
        split_metrics[split]['attempted'] += 1
        split_metrics[split][result['status']] += 1
        split_metrics[split]['wall_seconds'] = round(split_metrics[split]['wall_seconds']+result['elapsed_seconds'],3)
    else:
        status = 'executed'
    if counts['failed'] and status == 'executed':
        status = 'failed'
    summary = {'scientific_status':status,'attempted':sum(counts.values()),'counts':counts,
               'splits':split_metrics,
               'wall_seconds':round(time.monotonic()-started,3),'peak_child_rss_kib':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
               'cpu_user_seconds':round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime,3),
               'cpu_system_seconds':round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,3),
               'python':platform.python_version(),'platform':platform.platform(),'gpu_used':False}
    write_once(OUT/'status.json', summary)
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    try:
        if args.preflight:
            print(json.dumps(preflight()))
        else:
            raise SystemExit(run())
    except (OSError, ValueError) as exc:
        print(json.dumps({'status':'blocked','error':str(exc)}))
        raise SystemExit(2)
