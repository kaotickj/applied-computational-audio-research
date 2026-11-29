#!/usr/bin/env python3
"""Dictionary-only frontend qualification and private Fallout candidate construction.
AI assistance: ChatGPT. No audio, lyrics, model weights, or inference.
Run under the existing research-experiment wrapper, not directly.
"""
import csv, hashlib, itertools, json, re, shutil, sys, unicodedata, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

REV = '74790861f652b15e4ac49015a90074ad62a27690'
BASE = 'https://raw.githubusercontent.com/cmusphinx/cmudict/' + REV + '/'
BLOBS = {'cmudict.dict':'2c0411740cce3e2026a80b90b650d5f6a7258164',
         'cmudict.phones':'f02d34711061230f862dfc2c2bee8a15ebbc9622',
         'cmudict.symbols':'e08dc94488b13186d6823fd65ae7f6708505670b',
         'LICENSE':'81a0ae8ec00962d2ccce9f93c1dcb17d3cb57abb',
         'README':'ea3110304364dd45905fc3c5fb6d94bbb3544d6c'}
VOCAB_SHA = 'f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164'
EXPORT_SHA = 'b6b642d5d45ba2b8e8410dcfd4731f3968d52b17b3e53249877280d112031456'
PHONES = set('aa ae ah ao aw ay b ch d dh eh er ey f g hh ih iy jh k l m n ng ow oy p r s sh t th uh uw v w y z zh'.split())
MASTER = set('Fallout4.esm DLCRobot.esm DLCworkshop01.esm DLCCoast.esm DLCworkshop02.esm DLCworkshop03.esm DLCNukaWorld.esm'.split())
HOME = Path.home()
DEST = Path('/srv/ai/models/pronunciation/cmudict')

def sha(b): return hashlib.sha256(b).hexdigest()
def write(path, data): path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True)+'\n', encoding='utf-8')
def norm(s): return unicodedata.normalize('NFKC',s).casefold().replace('’', "'")
def toks(s): return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*'?",norm(s))
def coverage_toks(s): return re.findall(r"[a-z]+(?:'[a-z]+)*",norm(s))
def phone(p): return re.sub(r'[012]$', '', p.casefold())
def compatible(p): return bool(p) and set(p) <= PHONES

def load_dictionary(raw):
    d=defaultdict(list); rejected=0
    for line in raw.decode('utf-8').splitlines():
        line=line.split(' #',1)[0].strip()
        if not line or line.startswith(';;;'): continue
        fields=line.split(); word=re.sub(r'\(\d+\)$','',fields[0]).casefold()
        ph=tuple(phone(p) for p in fields[1:])
        if not compatible(ph): rejected+=1; continue
        if ph not in d[word]: d[word].append(ph)
    return dict(d),rejected

def resolve(text,d):
    if any(c in text for c in '[]'):
        return {'blocked':'unparsed annotation', 'alignment_permitted':False,'occurrences':[]}
    occurrences=[{'index':i,'word':w,'alternatives':d.get(w,[])} for i,w in enumerate(toks(text))]
    return {'alignment_permitted':bool(occurrences) and all(o['alternatives'] for o in occurrences),'occurrences':occurrences}

def compounds(w,d):
    # Two components, each at least three letters; reject ambiguous splits.
    # This is a proposal, NOT an authoritative pronunciation.
    if not w.isalpha(): return None
    splits=[(w[:i],w[i:]) for i in range(3,len(w)-2) if w[:i] in d and w[i:] in d]
    if len(splits)!=1: return None
    a,b=splits[0]
    alternatives=sorted(set(x+y for x,y in itertools.product(d[a],d[b])))
    if len(alternatives)>32: return None
    return {'components':[a,b], 'alternatives':alternatives,'status':'generated_unvalidated','method':'unique_two_component_cmudict_split'}

def main():
    out=Path.cwd(); shutil.copyfile(Path(__file__).resolve(),out/'reproduce.py') if Path(__file__).resolve()!=out/'reproduce.py' else None
    source=HOME/'AgentShared/research/fallout-lexicon/fallout4-vocabulary.tsv'
    vocab=HOME/'Land of Misfit Models/SOFA-combined/vocab.yaml'
    assert sha(source.read_bytes())==EXPORT_SHA, 'Export differs from inspected original'
    assert sha(vocab.read_bytes())==VOCAB_SHA, 'SOFA vocabulary differs from qualified original'
    stage=out/'private-cmudict'; stage.mkdir(exist_ok=False)
    hashes={}
    for name,expected in BLOBS.items():
        import base64
        previous = HOME / (
            'AgentShared/research/'
            'gnb-sing-11b-prep03-k5Rvrara/private-cmudict'
        )
        existing = previous / name

        if existing.is_file():
            data = existing.read_bytes()
            origin = 'revision_1_verified_stage'

        else:
            url = (
                'https://api.github.com/repos/'
                'cmusphinx/cmudict/git/blobs/' + expected
            )
            request = urllib.request.Request(
                url,
                headers={
                    'Accept': 'application/vnd.github+json',
                    'User-Agent': 'Pronunciation-Research'
                }
            )
            with urllib.request.urlopen(request, timeout=60) as r:
                blob = json.load(r)

            assert blob['sha'] == expected
            assert blob['encoding'] == 'base64'

            data = base64.b64decode(blob['content'])
            origin = 'pinned_git_blob_api'
        actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        assert actual==expected, f'Git blob mismatch: {name}'
        (stage/name).write_bytes(data)
        hashes[name]={'git_blob':actual,'sha256':sha(data),'bytes':len(data),'origin':origin}
    actual_phones={line.split()[0].casefold() for line in (stage/'cmudict.phones').read_text().splitlines() if line.strip()}
    assert actual_phones==PHONES, 'Phone inventory mismatch'
    d,rejected=load_dictionary((stage/'cmudict.dict').read_bytes())
    fixtures={'ordinary':'the quiet street','repeat':'go go go','contractions':"don't can't won't I'm",'dialect':"ain't gonna wanna",'curly':'don’t I’m','elision':"singin' walkin'",'ambiguity':'read lead wind','mixed':'go zqxvplmtestword go','unknown':'zqxvplmtestword','number':'one 42 two','annotation':'[GANG: "go go"]'}
    tests={k:resolve(v,d) for k,v in fixtures.items()}
    assert all(tests[k]['alignment_permitted'] for k in ('ordinary','repeat','contractions','curly','ambiguity'))
    assert [o['index'] for o in tests['repeat']['occurrences']]==[0,1,2]
    assert tests['curly']['occurrences'][0]['alternatives']==tests['contractions']['occurrences'][0]['alternatives']
    assert all(not tests[k]['alignment_permitted'] for k in ('mixed','unknown','number','annotation'))
    assert [o['index'] for o in tests['mixed']['occurrences']]==[0,1,2]
    assert not tests['mixed']['occurrences'][1]['alternatives']
    assert all(len(o['alternatives'])>1 for o in tests['ambiguity']['occurrences'])
    with source.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==13112 and {r['Plugin'] for r in rows}==MASTER
    scopes={'all':rows,'exploratory_filtered':[r for r in rows if r['Signature'] not in {'QUST','BOOK','TERM'}]}
    results={}; private={}
    for name,subset in scopes.items():
        count=Counter(w for r in subset for w in coverage_toks(r['DisplayName']))
        missing={w:n for w,n in count.items() if w not in d}
        candidates={w:c for w in sorted(missing) if (c:=compounds(w,d)) is not None}
        for w,c in candidates.items(): c['occurrences']=missing[w]
        unresolved={w:n for w,n in missing.items() if w not in candidates}
        results[name]={'rows':len(subset),'types':len(count),'occurrences':sum(count.values()),'dictionary_types':len(count)-len(missing),'dictionary_occurrences':sum(count.values())-sum(missing.values()),'compound_candidate_types':len(candidates),'compound_candidate_occurrences':sum(missing[w] for w in candidates),'remaining_without_candidate_types':len(unresolved),'remaining_without_candidate_occurrences':sum(unresolved.values()),'validated_domain_pronunciations':0}
        private[name]={'compound_candidates':candidates,'unresolved':unresolved,'dictionary_covered':{w:{'occurrences':n,'alternatives':d[w],'status':'general_dictionary_not_domain_validated'} for w,n in sorted(count.items()) if w in d}}
    provenance=defaultdict(list)
    for r in rows:
        for w in sorted(set(coverage_toks(r['DisplayName']))):
            provenance[w].append({'plugin':r['Plugin'],'signature':r['Signature'],'form_id':r['FormID'],'display_name':r['DisplayName']})
    write(out/'private-domain-candidates.json',{'scopes':private,'provenance':dict(provenance),'export_sha256':EXPORT_SHA,'dictionary_sha256':hashes['cmudict.dict']['sha256'],'status':'unvalidated_private_candidates_only'})
    write(out/'results.json',{'experiment':'GNB-SING-11B-PREP-03','upstream_commit':REV,'dictionary_files':hashes,'vocab_sha256':VOCAB_SHA,'lexical_phones':len(PHONES),'dictionary_entries':len(d),'rejected_dictionary_rows':rejected,'fixtures':tests,'coverage':results,'method':'NFKC casefold; alphabetic coverage tokens, hyphen split, digits omitted; unique two-component dictionary decomposition, min 3 letters per component; no acceptance as validated pronunciation','limitations':'Game record names are not lyric frequency; internal labels remain; no acoustic or pronunciation correctness evaluation; bracketed text blocked, not parsed; no neural G2P; no holdouts','audio_inference':False,'model_load':False,'production_changes':False,'python':sys.version,'ai_assistance':'ChatGPT'})
    write(out/'status.json',{'scientific_status':'executed'})
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
