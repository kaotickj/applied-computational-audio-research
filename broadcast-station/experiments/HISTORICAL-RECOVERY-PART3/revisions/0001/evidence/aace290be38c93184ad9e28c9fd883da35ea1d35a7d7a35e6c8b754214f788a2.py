"""Read saved evidence and hash files; no models, media decoding or mutations outside this checkpoint."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path('/home/kaotickj/Documents/Codex/2026-10-28/task-2')
OUT = Path(__file__).parent
EXP = BASE / 'lyrics-experiment-20261029'
PILOT = EXP / 'held-three-track-pilot-20261030T030745Z'
LIVE = BASE / 'live-radio-diagnostic-20261029/next-quality-pilot'
DATA = Path('/home/kaotickj/Documents/Codex/builds/goodneighbor-broadcast-player/user-data-plague-radio')
MEDIA = DATA.parent / 'media-packs/goodneighbor/music'

def file_record(path):
    path = Path(path)
    result = {'path': str(path), 'exists': path.is_file()}
    if path.is_file():
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
                h.update(block)
        result.update(bytes=path.stat().st_size, sha256=h.hexdigest(), resolved=str(path.resolve()))
    return result

def app_ref(digest):
    return DATA / 'lyrics-cache/lyrics' / (digest + '.json')

rows = [
 ('Murkwater Blues', '/srv/gnbmedia/murkwater_blues.mp3', '35a15d4d1dcf4f052d7cb45243bb4adaaae99eca3c2af2b17b7665bdef738236', LIVE / 'alignment-only/full-song-20261029T221804Z/owner-corrections-v2-20261029T225555Z/corrected-accepted-timing-data.json', 'Full-song owner-listening-accepted text and displayed timing; manual corrections, manual 12.5s opening crop, grouped timings, approximate instrumental exclusions. Not automatic success or independent word-time gold.'),
 ('I Got Mole Rats in My Basement', '/srv/gnbmedia/igotmoleratsinmybasement.mp3', '605084edbd7c78e6c5f2c15c2bf99c20bc25b6deb6ac70b2c8e9d0cc236c4490', EXP / 'mole-rats-approved-publication-20261030T035919Z/corrected-candidate.json', 'Full-song owner accepted words/timing; seven more rats -> mole rats corrections preserve native spans/flags. Published and verified Oct30; no live endpoint request in this assessment.'),
 ('One More Shot — MacCready’s Story', MEDIA / 'goodneighborblues-0042-one-more-shot-maccready-s-story.mp3', '55bc045a48bca7b2e7ab47028e6ea3aca187074b0b20654f8e99badec54aecee', app_ref('55bc045a48bca7b2e7ab47028e6ea3aca187074b0b20654f8e99badec54aecee'), 'Owner reports extraction/alignment went very well; current approved app artifact includes later a creed -> MacCready edit and alignment. Distinct song from Goodbye. Owner-reviewed reference, not raw uncorrected model output.'),
 ('Under the Lights of Diamond City', MEDIA / 'goodneighborblues-0035-under-the-lights-of-diamond-city.mp3', 'f356da79ffa0237a44182ca37a67781ca3fb614df610aafb2e63dc40d89dc387', app_ref('f356da79ffa0237a44182ca37a67781ca3fb614df610aafb2e63dc40d89dc387'), 'Owner explicitly described flawless extraction; current local approved record exists. No separate verbal full-timing verdict or independent manual word boundaries. Distinct from Diamond City Blues.'),
 ('One More Shot of Goodbye', '/srv/gnbmedia/onemoreshotofgoodbye.mp3', '098cd509aa024f7cd29dbc1d8d7b55dbd509d2e1e3fad3bfd2d5f242326ed6c1', LIVE / 'mixed-evaluation-20261030T000624Z/owner-onset-v2-20261030T003051Z/corrected-review-data.json', 'Only original 0–60s owner accepted, after stray tend removal and Bartender start18.57s. Artifact also contains other mixed tracks; extract the matching track only. Never substitute this excerpt for full song.'),
 ('Green Glow in the Sky', '/srv/gnbmedia/greenglowinthesky.mp3', '697a215faf3942bc70874b390d5f0261ad19a7179f0fe202b7795481bf77e2e7', EXP / 'green-glow-heart-20261030T021826Z/KOREAN-HOLD-DIAGNOSIS.json', 'Failure evidence, NOT reference lyrics: forced-English Heart still Korean repetition, mm/oh holds, and nonrepetitive promotional tail escaped guard. Old thank-you strings are separate Whisper output. Vocal/nonvocal regions and true lyrics need owner annotation.'),
 ('Nuka-Cola Woman', '/srv/gnbmedia/nuka-cola_woman.mp3', 'efdcfed5c7dffa8e398c3e36179f559fb712908a55226115e42d23c3334c88bb', PILOT / 'prior_problem/candidate.json', 'Owner rejected irrelevant biography. No trustworthy reference text. Zero automatic repetition holds despite bad output; 142 flagged words. Unpublished.'),
 ('Payday Blues', '/srv/gnbmedia/payday_blues.mp3', '97fc1a9ca4f63106af534c916c4efede286787f809e5073c8525a38b4d14d62c', PILOT / 'ordinary/candidate.json', 'Owner accepts words but opening displayed in instrumental intro several seconds early. Exact vocal onset unknown. Candidate usable as lexical reference subject to freezing; timing NOT gold, no global shift. Unpublished.'),
 ('Smoky Blues', '/srv/gnbmedia/smoky_blues.mp3', 'e5e014bad717ce99e74e8140c1e670bee83fe2b8e224b0a8772b5b03527144fb', LIVE / 'run-20261029T200720Z/receipt.json', 'Owner-confirmed instrumental: original30–60s Heart82 oh tokens; separated HTDemucs+Vulkan Whisper Thank you. Empty lexical reference valid for instrumental negative, not a vocal-detector success.'),
 ('When the Saxophone Cries', '/srv/gnbmedia/when_the_saxophone_cries.mp3', '4dac67cdb0bd4e4ebb2f748a61ed0fa9d95694e9d548da9bb0892071cc7345c7', LIVE / 'mixed-evaluation-20261030T000624Z/instrumental/heart/heart-cpu-test-output.json', 'Owner-confirmed instrumental: original30–60s Heart51 oh tokens. Blank review display resulted from supplied instrumental designation, not successful automatic recognition/rejection.')
]
corpus = []
for title, audio, expected, reference, status in rows:
    source = file_record(audio)
    source['matches_previously_recorded_hash'] = source.get('sha256') == expected
    artifact = file_record(reference)
    corpus.append({'title': title, 'audio': source, 'reference_or_evidence': artifact, 'scope_and_limitations': status})

# Approval is checked using the same pure document validation as Studio, without saving.
sys.dont_write_bytecode = True
sys.path.insert(0, '/home/kaotickj/Recovered-Projects-20261027/broadcast/src')
try:
    from gnb_player.lyrics import LyricsDocument
    from gnb_player.lyric_review import is_approved, document_revision
    for entry in corpus:
        path = Path(entry['reference_or_evidence']['path'])
        if path.parent == DATA / 'lyrics-cache/lyrics':
            doc = LyricsDocument.from_dict(json.loads(path.read_text()))
            entry['current_local_approval_valid'] = is_approved(doc, entry['audio']['sha256'])
            entry['document_revision'] = document_revision(doc)
            entry['decoded_duration_seconds'] = doc.duration
            entry['word_objects'] = sum(len(c.words) for c in doc.segments)
            entry['cues'] = len(doc.segments)
except Exception as e:
    corpus.append({'approval_validation_error': type(e).__name__ + ': ' + str(e)})

qwen = []
for model in sorted(Path('/srv/ai/models/transcription').glob('qwen*')):
    cfg = json.loads((model / 'config.json').read_text())
    qwen.append({'path': str(model), 'status': 'model files present; not loaded or inferred during assessment; exact download revision and prior load/quality-test status not established', 'architecture': cfg.get('architectures'), 'declared_dtype': cfg.get('thinker_config', {}).get('dtype'), 'config': file_record(model / 'config.json'), 'weight_files': [{'path': str(p), 'bytes': p.stat().st_size} for p in model.glob('*.safetensors')], 'publisher_digest_verified_now': False})

result = {'recorded_utc': datetime.now(timezone.utc).isoformat(), 'mode': 'read-only assessment; no model calls', 'corpus': corpus, 'additional_installed_models': qwen}
(OUT / 'reference-corpus.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'source_hash_checks': {e['title']: e['audio']['matches_previously_recorded_hash'] for e in corpus if 'title' in e}, 'missing_evidence_paths': [e['reference_or_evidence']['path'] for e in corpus if 'title' in e and not e['reference_or_evidence']['exists']], 'approval': [{k: e[k] for k in ['title','current_local_approval_valid','document_revision','word_objects','cues'] if k in e} for e in corpus if 'current_local_approval_valid' in e], 'errors': [e for e in corpus if 'approval_validation_error' in e], 'output': str(OUT / 'reference-corpus.json')}, indent=2))
