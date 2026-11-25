#!/usr/bin/env python3
"""Replay 32D/32E1 and 32F from saved signal and acoustic evidence; no inference."""
import json, sys
from pathlib import Path
from collections import Counter
d=Path(sys.argv[1]) if len(sys.argv)>1 else Path("pbs-evidence-32f")
def load(name): return json.loads((d/name).read_text())
def score(signal, acoustic, labels, label_key):
    ss=load(signal); yy=load(acoustic)
    assert ss["config"]["inputs_sha256"] == yy["config"]["inputs_sha256"]
    by_id={x["id"]:x for x in yy["results"]}
    ll={x["id"]:x for x in load(labels)}
    assert len(by_id)==len(yy["results"])==len(ss["results"])
    assert set(by_id)=={x["id"] for x in ss["results"]}
    out=[]
    for x in ss["results"]:
        i=x["id"]; y=by_id[i]; lab=ll[i][label_key]
        assert lab in ("instrumental","vocal") and y["status"]=="completed"
        assert x["stem_sha256"]==y["stem_16k_sha256"]
        E=x["features"]["global_energy_ratio_db"]
        A=x["features"]["activity_fraction_30db"]
        Y=y["yamnet"]["vocal_detected"]
        assert Y==(y["yamnet"]["longest_positive_run"]>=3)
        out.append(dict(id=i,title=ll[i]["title"],label=lab,
                        energy_db=E,activity_fraction=A,yamnet_vocal=Y,
                        baseline_instrumental=(E < -6.0 or A < .75),
                        selective_veto_instrumental=(E < -6.0 or (A < .75 and not Y))))
    return out
def summarize(rows,key):
    c=Counter((x["label"],x[key]) for x in rows)
    return dict(recordings=len(rows),instrumental_correct=c["instrumental",True],
                instrumental_missed=c["instrumental",False],
                vocals_preserved=c["vocal",False],vocals_suppressed=c["vocal",True],
                accuracy=(c["instrumental",True]+c["vocal",False])/len(rows),
                mismatches=[x["id"] for x in rows if x[key]!=(x["label"]=="instrumental")])
r=score("32d-original-signal-results.json","32a-original-blind-results.json",
        "32-original-acquisition-report.json","catalog_label")
e=score("32e1-signal-results.json","32e1-yamnet-results.json",
        "32e1-selection-plan.json","label")
assert len(r)==70 and len(e)==100
summary={name:{k:summarize(rows,k) for k in ("baseline_instrumental","selective_veto_instrumental")}
         for name,rows in (("original",r),("external",e),("combined",r+e))}
f=summary["combined"]["selective_veto_instrumental"]
assert (f["instrumental_correct"],f["vocals_preserved"],f["vocals_suppressed"])==(94,70,0)
assert f["mismatches"]==["R018","R067","E007","E020","E059","E085"]
assert summary["external"]["baseline_instrumental"]["mismatches"]==["E007","E020","E051","E059","E085","E100"]
print(json.dumps(dict(summary=summary,rows=r+e,independently_audio_verified=False,
                      fresh_inference=False,production_modified=False),indent=2))
