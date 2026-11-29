import hashlib
import importlib.util
import json
import sys
from pathlib import Path

j5,j7,j8,out = map(Path,sys.argv[1:])

def load(p):
    return json.loads(Path(p).read_text())

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def save(name,data):
    (out/name).write_text(
        json.dumps(data,indent=2,allow_nan=False)+"\n"
    )

def require(ok,message):
    if not ok:
        raise RuntimeError(message)

report = {
    "experiment":"GNB-TIMING-09",
    "new_inference":False,
    "absolute_ground_truth":False,
    "production_changes":False,
    "exploratory":True,
    "recordings":[]
}

try:
    for j,commit in (
        (j5,"a5b95e5286d118f109cd692e1a2491d634f745b0"),
        (j7,"ca388a93e2020db66d2f25d00826fe9b104cefcc"),
        (j8,"0da62dd8f5267a16ac5b6e66c868dfc61487fc58")
    ):
        r=load(j/"finalization.json")

        require(
            r["commit"]==commit
            and r["outcome"]=="executed"
            and r["academic"]=="verified",
            "Unexpected source receipt"
        )

    inventory_path=j8/"package/input-inventory.json"

    require(
        sha(inventory_path)==
        "dc7089e50f21529ccf28327175f4b7dda10fc7ff5dd3114d05b639a7c94b949d",
        "Frozen inventory mismatch"
    )

    inventory=load(inventory_path)

    source7=Path(
        load(j7/"registration.json")["evidence_root"]
    )

    runner=source7/"reproduce.py"

    require(
        sha(runner)==
        "a5f3d1d2c3ee89355a31b60148fe5e2ee1f865570789e6edd2d1e76cf32ed179",
        "Runner identity mismatch"
    )

    spec=importlib.util.spec_from_file_location(
        "frozen_runner",runner
    )

    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    methods=[
        "cross_source",
        "low_confidence",
        "long_duration",
        "neighborhood",
        "any_indicator"
    ]

    pooled={
        name:{
            "labels":[],
            "flags":[],
            "start_errors":[],
            "end_errors":[]
        }
        for name in methods
    }

    def divide(a,b):
        return a/b if b else None

    def evaluate(labels,flags,starts,ends):
        tp=sum(y and f for y,f in zip(labels,flags))
        fp=sum(not y and f for y,f in zip(labels,flags))
        fn=sum(y and not f for y,f in zip(labels,flags))
        tn=sum(not y and not f for y,f in zip(labels,flags))

        return {
            "words":len(labels),
            "flagged":sum(flags),
            "unflagged":len(labels)-sum(flags),
            "flagged_fraction":
                divide(sum(flags),len(flags)),
            "true_positive":tp,
            "false_positive":fp,
            "false_negative":fn,
            "true_negative":tn,
            "precision":divide(tp,tp+fp),
            "recall":divide(tp,tp+fn),
            "specificity":divide(tn,tn+fp),
            "unflagged_start_errors":m.metrics([
                e for e,f in zip(starts,flags) if not f
            ]),
            "unflagged_end_errors":m.metrics([
                e for e,f in zip(ends,flags) if not f
            ]),
            "missed_over_1000ms":sum(
                not f and max(abs(a),abs(b))>1000
                for a,b,f in zip(starts,ends,flags)
            )
        }

    for cohort,j,expected in (
        (
            "05",j5,
            "cfbc0bcb7dd7dfc57c7c8b903372ee3d9236e423df6af83d971712803d1bb84b"
        ),
        (
            "07",j7,
            "2805c885e6201489405e654f889bae4ac8e34c508f7035a9a8a15a789f4851c3"
        )
    ):
        priorfile=j/"package/results.json"

        require(
            sha(priorfile)==expected,
            "Published results changed"
        )

        prior=load(priorfile)

        source=Path(
            load(j/"registration.json")["evidence_root"]
        )

        for row in prior["recordings"]:
            index=row["recording_id"]
            key=f"{cohort}-{index}"
            stage=source/f"recording-{index:02d}"

            data={}

            for name in (
                "mix","stem","mix-delayed","stem-delayed"
            ):
                p=stage/name/"words.json"

                require(
                    sha(p)==inventory[key][name],
                    "Prediction identity mismatch"
                )

                data[name]=load(p)

            mix,stem,mixdel,stemdel=(
                data[name] for name in (
                    "mix","stem",
                    "mix-delayed","stem-delayed"
                )
            )

            words=[w["text"] for w in stem]
            duration=row["duration_seconds"]

            require(
                len(words)==row["reference_words"]
                and hashlib.sha256(
                    " ".join(words).encode()
                ).hexdigest()==row["reference_sha256"],
                "Reference identity mismatch"
            )

            for candidate,shift in (
                (mix,0),(stem,0),
                (mixdel,2),(stemdel,2)
            ):
                m.validate(candidate,words,duration+shift)

            # Risk flags depend only on unshifted evidence.
            cross=[
                max(
                    abs(a["start"]-b["start"]),
                    abs(a["end"]-b["end"])
                )>.250
                for a,b in zip(mix,stem)
            ]

            low=[
                w["score"]<.15
                for w in stem
            ]

            long=[
                w["end"]-w["start"]>2
                for w in stem
            ]

            neighborhood=[
                any(
                    cross[k]
                    for k in range(
                        max(0,i-1),
                        min(len(words),i+2)
                    )
                    if k!=i
                )
                for i in range(len(words))
            ]

            flags={
                "cross_source":cross,
                "low_confidence":low,
                "long_duration":long,
                "neighborhood":neighborhood,
                "any_indicator":[
                    a or b or c or d
                    for a,b,c,d in zip(
                        cross,low,long,neighborhood
                    )
                ]
            }

            # Delayed evidence is used only for evaluation.
            starts=m.errors(
                stem,stemdel,edge="start",shift=2
            )

            ends=m.errors(
                stem,stemdel,edge="end",shift=2
            )

            labels=[
                max(abs(a),abs(b))>250
                for a,b in zip(starts,ends)
            ]

            result={
                "recording_id":key,
                "words":len(words),
                "offset_failure_occurrences":sum(labels),
                "strategies":{},
                "failure_details":[]
            }

            for i,y in enumerate(labels):
                if not y:
                    continue

                result["failure_details"].append({
                    "occurrence":i,
                    "start_error_ms":starts[i],
                    "end_error_ms":ends[i],
                    "stem_score":stem[i]["score"],
                    "stem_duration":
                        stem[i]["end"]-stem[i]["start"],
                    "mix_stem_start_disagreement_ms":
                        (stem[i]["start"]-mix[i]["start"])*1000,
                    "mix_stem_end_disagreement_ms":
                        (stem[i]["end"]-mix[i]["end"])*1000,
                    "indicators":{
                        name:values[i]
                        for name,values in flags.items()
                    }
                })

            for name,values in flags.items():
                result["strategies"][name]=evaluate(
                    labels,values,starts,ends
                )

                pool=pooled[name]

                pool["labels"].extend(labels)
                pool["flags"].extend(values)
                pool["start_errors"].extend(starts)
                pool["end_errors"].extend(ends)

            report["recordings"].append(result)

    report["aggregate"]={}

    for name,pool in pooled.items():
        require(
            len(pool["labels"])==1125,
            "Unexpected cohort coverage"
        )

        require(
            sum(abs(x)>250 for x in pool["start_errors"])==2
            and sum(abs(x)>250 for x in pool["end_errors"])==4,
            "Published stem failure counts not reproduced"
        )

        report["aggregate"][name]=evaluate(
            pool["labels"],
            pool["flags"],
            pool["start_errors"],
            pool["end_errors"]
        )

    save("input-inventory.json",inventory)
    report["result"]="completed"

except Exception as exc:
    report.update(
        result="incomplete",
        exception_type=type(exc).__name__
    )

    print(type(exc).__name__,str(exc),flush=True)

report["limitations"]=[
    "Previously exposed development recordings.",
    "Rare positive events limit statistical inference.",
    "Offset failures are proxy risk labels, not absolute errors.",
    "Unflagged metrics are conditional on abstention.",
    "No timing corrections applied.",
    "No production qualification established."
]

save("results.json",report)

save("status.json",{
    "scientific_status":
        "executed" if report["result"]=="completed"
        else "incomplete"
})

print(json.dumps(report,indent=2),flush=True)
