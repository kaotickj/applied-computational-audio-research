#!/usr/bin/env python3
"""Score published ASR predictions on the frozen ACAR-ASR-01 200 IDs.

Use the pinned leaderboard English normalizer and jiwer. This script performs no
recognition or model loading. Private per-ID content is never a public file.
"""
import argparse
import collections
import hashlib
import importlib.metadata as metadata
import json
import random
import sys
from pathlib import Path

MANIFEST_SHA = '522310f2694176a9492b84698d6d338a352d63befce7d38277668d75c75fa83b'
GPU_FREEZE = 'a0546a1768c8dc51fb0c3b71f48148ff8cd3cec43ddb9c12df77675e1496e243'
NORMALIZER_REV = 'cea6c491699709041dcc16da057133857c439ff9'
NORMALIZER_SHA = {'normalizer.py':'49110dd122205f5205cf286dde5ee1a27d55da1633c3034329c3f9bc806ca303','english_abbreviations.py':'52997cc963e0bd6568d15554ad8d5fb0759f20f361483632a22f90d2d0e07db1'}
FILE_SHA = {
 'ark-clean':'c2f84ab5dd8bc712c954875dd33b12cc05134c9f9327ebe69fa251a91eb39adc',
 'ark-other':'9dc4d726a10bfec253e86080456f5bcd0ef879542226ba21b935923b169ef9de',
 'cohere-clean':'0f7a35460b419e22f9096178976215469c0106835c6e4e2ca2f31ad373f98698',
 'cohere-other':'6858ff8bff59d8e97fd4521f87fd779d35a8758e6e3aeaa93c3c66b9b043eabb',
 'qwen-clean':'912bd050b6356eca4e90f8f570d4d8d49a5f4362cf65043fbcdd20f9b3539b19',
 'qwen-other':'70c8c79687b8878007de5bf1dc4e3ac4866c8f6fc2a006b89d4505fc5ba08805'
}
MODELS = ('cohere','qwen','ark')
SPLITS = ('test-clean','test-other')

def require(ok, reason):
    if not ok: raise ValueError(reason)

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def write_new(path,value):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,ensure_ascii=False);stream.write('\n')

def setup(a):
    require(sha(a.manifest)==MANIFEST_SHA,'Frozen manifest mismatch')
    manifest=read(a.manifest)
    selected={s:{r['id']:r for r in manifest['splits'][s]['utterances']} for s in SPLITS}
    require(all(len(selected[s])==100 for s in SPLITS),'Wrong selection count')
    gpu=read(a.gpu_score)
    require(len(gpu)==200,'Frozen GPU per-ID score count mismatch')
    baseline={(x['split'],x['id']):x for x in gpu}
    require(len(baseline)==200 and set(baseline)=={(s,i) for s in SPLITS for i in selected[s]},'Frozen GPU ID mismatch')
    require(sum(x['S'] for x in gpu)==71 and sum(x['D'] for x in gpu)==7 and sum(x['I'] for x in gpu)==7 and sum(x['N'] for x in gpu)==4093,'GPU published score totals mismatch')
    refs={}
    for path in a.references.rglob('*.trans.txt'):
        split=next((s for s in SPLITS if s in path.parts),None)
        if not split: continue
        for line in path.read_text(encoding='utf-8').splitlines():
            ident,sep,text=line.partition(' ')
            if ident in selected[split]:
                key=(split,ident)
                require(sep and key not in refs,'Duplicate or malformed reference')
                refs[key]=text
    require(set(refs)==set(baseline),'Reference coverage mismatch')
    receipt=read(a.scorer_receipt)
    require(receipt['revision']==NORMALIZER_REV and receipt['synthetic_fixtures_passed']==5,'Scorer receipt mismatch')
    for name,digest in NORMALIZER_SHA.items(): require(sha(a.normalizer_dir/name)==digest,'Normalizer source mismatch')
    for name in ('jiwer','rapidfuzz','regex'): require(metadata.version(name)==receipt[name],'Scorer dependency mismatch')
    sys.path.insert(0,str(a.normalizer_dir.parent))
    from acar_normalizer.normalizer import EnglishTextNormalizer
    import jiwer
    normalizer=EnglishTextNormalizer()
    return selected,baseline,refs,normalizer,jiwer,receipt

def aggregate(rows):
    sums={k:sum(x[k] for x in rows) for k in ('S','D','I','N')}
    sums['utterances']=len(rows); sums['wer']=(sums['S']+sums['D']+sums['I'])/sums['N'];sums['accuracy_1_minus_wer']=1-sums['wer']
    return sums

def paired_interval(rows):
    groups=collections.defaultdict(list)
    for r in rows: groups[(r['split'],r['speaker'])].append(r)
    strata=collections.defaultdict(list)
    for (split,_),members in groups.items(): strata[split].append((aggregate([m['external'] for m in members]),aggregate([m['gpu'] for m in members])))
    rng=random.Random(51001);draws=[]
    for _ in range(2000):
        sampled=[pair for split in sorted(strata) for pair in rng.choices(strata[split],k=len(strata[split]))]
        ex_n=sum(x['N'] for x,_ in sampled);gpu_n=sum(y['N'] for _,y in sampled)
        ex_err=sum(x['S']+x['D']+x['I'] for x,_ in sampled);gpu_err=sum(y['S']+y['D']+y['I'] for _,y in sampled)
        draws.append(ex_err/ex_n-gpu_err/gpu_n)
    draws.sort();return [draws[49],draws[1949]],len(groups)

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--references',type=Path,required=True);p.add_argument('--published',type=Path,required=True);p.add_argument('--gpu-score',type=Path,required=True);p.add_argument('--scorer-receipt',type=Path,required=True);p.add_argument('--normalizer-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    selected,baseline,refs,normalizer,jiwer,receipt=setup(a)
    externals={};metadata_rows=[]
    for model in MODELS:
        for split in SPLITS:
            suffix=split.removeprefix('test-');key=model+'-'+suffix;path=a.published/(key+'.jsonl')
            require(sha(path)==FILE_SHA[key],'Public prediction file mismatch: '+key)
            rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x]
            by=collections.defaultdict(list)
            for row in rows: by[row['audio_filepath']].append(row)
            require(all(len(by[i])==1 for i in selected[split]),'Missing or duplicate selected prediction: '+key)
            for ident,item in selected[split].items():
                row=by[ident];row=row[0]
                require(row['text'].casefold().split()==refs[(split,ident)].casefold().split(),'Reference wording mismatch: '+key+'/'+ident)
                require(isinstance(row['pred_text'],str),'Missing prediction text')
                externals[(model,split,ident)]=row
                delta=abs(float(row['duration'])-float(item['duration_seconds']))
                if delta>0.1: metadata_rows.append({'model':model,'split':split,'id':ident,'duration_delta_seconds':round(delta,3)})
    if a.check_only:
        print(json.dumps({'status':'preflight_ok','matched_per_model':200,'frozen_gpu_ids':200,'reference_wording_matches':True,'duration_metadata_differences_gt_100ms':metadata_rows}))
        return
    details=[]
    for model in MODELS:
        for split in SPLITS:
            for ident in selected[split]:
                ref=normalizer(refs[(split,ident)]);hyp=normalizer(externals[(model,split,ident)]['pred_text'])
                require(bool(ref.strip()),'Empty normalized reference')
                m=jiwer.process_words(ref,hyp);n=m.hits+m.substitutions+m.deletions
                prior=baseline[(split,ident)]
                require(n==prior['N'],'Normalized denominator differs from frozen GPU scorer')
                details.append({'model':model,'split':split,'id':ident,'speaker':selected[split][ident]['speaker'],'external':{'S':m.substitutions,'D':m.deletions,'I':m.insertions,'N':n},'gpu':{k:prior[k] for k in ('S','D','I','N')},'normalized_reference':ref,'normalized_prediction':hyp})
    write_new(a.out/'private-per-id-pairs.json',details)
    report={'scientific_status':'executed','scope':'matched 200-ID subset only; published external predictions versus locally frozen GPU baseline','gpu_prediction_freeze_sha256':GPU_FREEZE,'normalizer_revision':NORMALIZER_REV,'scorer_versions':{x:receipt[x] for x in ('jiwer','rapidfuzz','regex')},'public_prediction_file_sha256':FILE_SHA,'duration_metadata_differences_gt_100ms':metadata_rows,'model_revision_identity':'unverified from JSONL; artifact files pinned by SHA-256','speed_comparison':'not valid across different published hardware and local run','unsupported_content':'not independently adjudicated','timing_accuracy':'not scored','splits':{},'pooled':{}}
    for model in MODELS:
        for label in (*SPLITS,'pooled'):
            group=[r for r in details if r['model']==model and (label=='pooled' or r['split']==label)]
            external=aggregate([r['external'] for r in group]);gpu=aggregate([r['gpu'] for r in group]);interval,clusters=paired_interval(group)
            result={'published_prediction':external,'frozen_gpu':gpu,'delta_wer_published_minus_gpu':external['wer']-gpu['wer'],'paired_speaker_cluster_95pct_delta_wer':interval,'speaker_clusters':clusters,'coverage':1.0}
            (report['pooled'] if label=='pooled' else report['splits'].setdefault(label,{}))[model]=result
    write_new(a.out/'status.json',report)
    print(json.dumps({'scientific_status':'executed','models':list(MODELS),'matched_ids_each':200,'status_file':'status.json'}))
if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(json.dumps({'scientific_status':'failed','error':type(exc).__name__+': '+str(exc)}),file=sys.stderr)
        raise
