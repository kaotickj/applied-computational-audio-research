"""Frozen-cache span localization; no audio/model execution. AI assistance: ChatGPT."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

MODELS = ('sofa', 'alternate', 'falcon')

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

def checked(item):
    p = Path(item['path'])
    if sha(p) != item['sha256']:
        raise ValueError('Frozen input identity mismatch: '+p.name)
    return p

def domains(clock, start, end, predicted_start, predicted_end):
    ref = (clock >= start) & (clock < end)
    pred = (clock >= predicted_start) & (clock < predicted_end)
    return {'missed': ref & ~pred, 'covered': ref & pred, 'spill': pred & ~ref}

def measure(ranks, k, mask, classes):
    a = ranks[mask]
    top = a[:, k] == 1
    # Conservative ranks count tied competitors ahead, inherited unchanged.
    winners = a == 1
    return {'frames': len(a), 'target_top1': int(top.sum()),
            'no_unique_winner': int((winners.sum(axis=1) != 1).sum()),
            'competing_winners': {c: int(winners[:, j].sum()) for j,c in enumerate(classes) if j != k and winners[:,j].any()}}

def main(config):
    cfg = read(config)
    frozen = {k: checked(v) for k,v in cfg['inputs'].items()}
    rows = read(frozen['scored'])
    refs = {r['recording']: r for r in read(frozen['references'])}
    paths = read(frozen['paths'])
    classes = read(frozen['mapping'])['comparison_classes']
    assert len(rows) == 1846
    output = []
    for name in cfg['recordings']:
        with np.load(frozen['features_'+name], allow_pickle=False) as archive:
            z = {k: archive[k] for k in archive.files}
        path = paths[name]
        hard = path['profiles']['combined_repair']
        ac = z['alternate_clock']; sm=z['matched_sofa']; fm=z['matched_falcon']
        ranks = [z['sofa_rank'][sm],z['alternate_rank'],z['falcon_rank'][fm]]
        for row in (r for r in rows if r['recording'] == name):
            i = row['occurrence']-1
            ref = refs[name]['lexical_references'][i]
            assert ref['occurrence'] == i+1 and ref['label'] == row['phone'] == path['sequence'][i]
            assert ref['scoring_eligible']
            start,end = float(ref['start_seconds']),float(ref['end_seconds'])
            ps = path['origin'] + int(hard['starts'][i])*path['dt']
            pe = path['origin'] + int(hard['ends'][i])*path['dt']
            assert end > start and pe >= ps
            k = classes.index(row['comparison_class'])
            item = {key: row[key] for key in ('recording','occurrence','phone','sustained','severe','joint_success','repeated_adjacent','merged_adjacent')}
            item['native'] = {}
            for model in MODELS:
                masks = domains(z[model+'_clock'],start,end,ps,pe)
                item['native'][model] = {d:measure(z[model+'_rank'],k,m,classes) for d,m in masks.items()}
            # Preserve the original 2C-5 reference-interval matched exclusion.
            masks = domains(ac,start,end,ps,pe)
            same_ref = ((z['sofa_clock'][sm]>=start)&(z['sofa_clock'][sm]<end)&(z['falcon_clock'][fm]>=start)&(z['falcon_clock'][fm]<end))
            item['matched'] = {}
            for domain,mask in masks.items():
                valid = mask & z['matched_valid']
                # Spill has no target reference interval; report separately, never pooled with reference frames.
                if domain != 'spill': valid &= same_ref
                sub = {model:measure(r,k,valid,classes) for model,r in zip(MODELS,ranks)}
                top = [r[valid,k] == 1 for r in ranks]
                sub['falcon_only'] = int((top[2]&~top[0]&~top[1]).sum())
                sub['frames'] = int(valid.sum())
                sub['excluded'] = int(mask.sum()-valid.sum())
                item['matched'][domain] = sub
            assert sum(item['matched'][d]['frames'] for d in ('missed','covered')) == row['matched_frames']
            output.append(item)
        save('private-localization.json',output)
    cohorts = {
        'severe_sustained':lambda r:r['sustained'] and r['severe'],
        'nonsevere_failed_sustained':lambda r:r['sustained'] and not r['severe'] and not r['joint_success'],
        'successful_sustained':lambda r:r['sustained'] and r['joint_success'],
        'repeated_adjacent':lambda r:r['repeated_adjacent'],
        'all_eligible':lambda r:True}
    summary = {}
    for cohort,select in cohorts.items():
        for scope in ['all']+cfg['recordings']:
            for sensitivity in ['all_classes','exclude_aa_ao']:
                group=[r for r in output if select(r) and (scope=='all' or r['recording']==scope) and (sensitivity=='all_classes' or r['phone'] not in ('aa','ao'))]
                result={'occurrences':len(group),'domains':{}}
                for d in ('missed','covered','spill'):
                    n=sum(r['matched'][d]['frames'] for r in group)
                    hit=sum(r['matched'][d]['falcon_only'] for r in group)
                    fractions=[r['matched'][d]['falcon_only']/r['matched'][d]['frames'] for r in group if r['matched'][d]['frames']]
                    result['domains'][d]={'matched_frames':n,'falcon_only_frames':hit,'frame_weighted_fraction':hit/n if n else None,'occurrence_mean_fraction':float(np.mean(fractions)) if fractions else None,'occurrences_with_frames':len(fractions),'zero_coverage_occurrences':len(group)-len(fractions),'excluded_frames':sum(r['matched'][d]['excluded'] for r in group)}
                summary['/'.join((cohort,scope,sensitivity))]=result
    assert summary['severe_sustained/all/all_classes']['occurrences']==12
    assert summary['nonsevere_failed_sustained/all/all_classes']['occurrences']==16
    assert summary['successful_sustained/all/all_classes']['occurrences']==59
    save('results.json',{'experiment':'GNB-SING-19F-2C-6A','complete':True,'diagnostic_only':True,'new_inference':False,'predictions_changed':False,'private_results_sha256':sha('private-localization.json'),'summary':summary,'limitations':['Exposed development cohort; descriptive, reference-informed audit, not a decoder or blind recognition.','Native per-model counts retained privately; cross-engine comparison uses matched denominators.','Spill support is target-label counterevidence relative to frozen reference intervals, not a claim of physical silence.','Boundary endpoint audit and independent singer/song validation remain separate.'],'ai_assistance':'ChatGPT'})
    save('status.json',{'scientific_status':'executed'})

if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except BaseException:
        save('status.json',{'scientific_status':'failed'})
        raise
