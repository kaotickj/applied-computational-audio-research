import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

journal, out = map(Path, sys.argv[1:])

def load(p):
    return json.loads(Path(p).read_text())

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, data):
    (out/name).write_text(
        json.dumps(data, indent=2, allow_nan=False)+"\n"
    )

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

report = {
    "experiment": "GNB-TIMING-06",
    "new_inference": False,
    "absolute_ground_truth": False,
    "exploratory": True,
    "production_changes": False,
    "source_experiment": "GNB-TIMING-05",
    "source_revision": 2,
    "recordings": []
}

try:
    receipt = load(journal/"finalization.json")

    require(
        receipt["commit"] ==
        "a5b95e5286d118f109cd692e1a2491d634f745b0"
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        "Unexpected source receipt"
    )

    source = Path(
        load(journal/"registration.json")["evidence_root"]
    )

    priorfile = journal/"package/results.json"
    runner = source/"reproduce.py"

    require(
        sha(priorfile) ==
        "cfbc0bcb7dd7dfc57c7c8b903372ee3d9236e423df6af83d971712803d1bb84b",
        "Published result changed"
    )

    require(
        sha(runner) ==
        "ebf9d6f3c10ff70afbf0385f69c29e4cfc3d9c96e71abceb16f3d55d8cfbec4c",
        "Original runner changed"
    )

    prior = load(priorfile)

    require(
        prior["backend"] == "AMD ROCm"
        and prior["completed_recordings"] == 3
        and prior["result"] == "completed",
        "Source cohort not complete"
    )

    spec = importlib.util.spec_from_file_location(
        "frozen_timing_runner", runner
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    inventory = {}
    evidence = {}

    for row in prior["recordings"]:
        index = row["recording_id"]
        stage = source/f"recording-{index:02d}"

        mixfile = stage/"mix.wav"
        stemmeta = load(
            stage/"separation/vocal-preparation.json"
        )

        stemfile = Path(stemmeta["wav"])

        require(
            sha(mixfile) == row["mix_sha256"]
            and sha(stemfile) == row["stem_sha256"]
            and stemmeta["device"] == "cuda:0",
            "Acoustic evidence identity mismatch"
        )

        names = [
            "mix", "stem",
            "mix-delayed", "stem-delayed"
        ]

        predictions = {}
        hashes = {}

        for name in names:
            path = stage/name/"words.json"
            predictions[name] = load(path)
            hashes[name] = sha(path)

        words = [
            w["text"] for w in predictions["mix"]
        ]

        require(
            len(words) == row["reference_words"]
            and hashlib.sha256(
                " ".join(words).encode()
            ).hexdigest() == row["reference_sha256"],
            "Reference identity mismatch"
        )

        duration = row["duration_seconds"]

        for name in names:
            module.validate(
                predictions[name], words,
                duration + (2 if "delayed" in name else 0)
            )

        a,b,c,d = (
            predictions[n] for n in names
        )

        repaired, selected, flagged = module.repair(
            a,b,words,duration
        )

        delayed, selected_delay, flagged_delay = module.repair(
            c,d,words,duration+2
        )

        require(
            repaired == load(stage/"repaired.json")
            and delayed == load(
                stage/"repaired-delayed.json"
            ),
            "Prior repair replay mismatch"
        )

        require(
            len(selected) == row["repairs"]
            and len(selected_delay) == row["delayed_repairs"],
            "Prior repair count mismatch"
        )

        inventory[str(index)] = {
            "prediction_sha256": hashes,
            "mix_sha256": row["mix_sha256"],
            "stem_sha256": row["stem_sha256"],
            "reference_sha256": row["reference_sha256"]
        }

        evidence[index] = (
            row, words, a,b,c,d,repaired,delayed
        )

    save("input-inventory.json",inventory)

    methods = [
        "original",
        "existing",
        "A_displacement",
        "B_duration",
        "C_start_agreement",
        "D_shortening",
        "E_combined"
    ]

    def describe(mix, stem, i):
        a,b = mix[i],stem[i]

        return {
            "mix_start": a["start"],
            "mix_end": a["end"],
            "stem_start": b["start"],
            "stem_end": b["end"],
            "mix_score": a["score"],
            "stem_score": b["score"],
            "boundary_displacement_ms":
                (b["end"]-a["end"])*1000,
            "start_disagreement_ms":
                (b["start"]-a["start"])*1000,
            "proposed_duration_seconds":
                b["end"]-a["start"],
            "following_gap_seconds":
                mix[i+1]["start"]-a["end"]
                if i+1<len(mix) else None
        }

    def candidate(mix, stem, words, duration, method):
        result = [dict(w) for w in mix]
        selected = []

        if method == "original":
            return result, selected

        for i,w in enumerate(mix):
            target = stem[i]["end"]
            displacement = target-w["end"]

            if abs(displacement)<=.250:
                continue

            limit = (
                mix[i+1]["start"]
                if i+1<len(mix) else duration
            )

            if not w["start"]<target<=limit:
                continue

            if method in ("A_displacement","E_combined"):
                if abs(displacement)>1:
                    continue

            if method in ("B_duration","E_combined"):
                if target-w["start"]>2:
                    continue

            if method in ("C_start_agreement","E_combined"):
                if abs(stem[i]["start"]-w["start"])>.250:
                    continue

            if method=="D_shortening":
                if displacement>=0:
                    continue

            result[i]["end"] = target
            selected.append(i)

        module.validate(result,words,duration)

        require(
            [w["start"] for w in result] ==
            [w["start"] for w in mix],
            "Word starts changed"
        )

        return result,selected

    pooled = {
        m:{"errors":[],"changes":[],"new_outliers":0,
           "repairs":0,"delayed_repairs":0}
        for m in methods
    }

    for index,data in evidence.items():
        row,words,a,b,c,d,oldrepair,olddelay = data

        duration = row["duration_seconds"]
        baseline = module.errors(a,c,shift=2)

        result = {
            "recording_id":index,
            "words":len(words),
            "strategies":{},
            "existing_regressions":[]
        }

        previous_errors = module.errors(
            oldrepair,olddelay,shift=2
        )

        for i,(old,new) in enumerate(
            zip(baseline,previous_errors)
        ):
            regression = abs(new)-abs(old)

            if regression<=80:
                continue

            result["existing_regressions"].append({
                "occurrence":i,
                "original_offset_error_ms":old,
                "repaired_offset_error_ms":new,
                "regression_ms":regression,
                "mix":describe(a,b,i),
                "delayed":describe(c,d,i),
                "mix_modified":
                    oldrepair[i]["end"]!=a[i]["end"],
                "delayed_modified":
                    olddelay[i]["end"]!=c[i]["end"]
            })

        for method in methods:
            full,selected = candidate(
                a,b,words,duration,method
            )

            delayed,selected_delay = candidate(
                c,d,words,duration+2,method
            )

            if method=="existing":
                require(
                    full==oldrepair and delayed==olddelay,
                    "Existing rule not reproduced"
                )

            offset = module.errors(full,delayed,shift=2)

            changes = [
                abs(y)-abs(x)
                for x,y in zip(baseline,offset)
            ]

            new_outliers = sum(
                abs(x)<=250<abs(y)
                for x,y in zip(baseline,offset)
            )

            result["strategies"][method] = {
                "coverage":len(full),
                "repairs":len(selected),
                "delayed_repairs":len(selected_delay),
                "mix_stem_end":module.metrics(
                    module.errors(full,b)
                ),
                "shift_end":module.metrics(offset),
                "improved":sum(x<-.001 for x in changes),
                "worsened":sum(x>.001 for x in changes),
                "worsened_over_80ms":sum(x>80 for x in changes),
                "new_over_250ms_outliers":new_outliers,
                "maximum_regression_ms":max(0,max(changes)),
                "structural_regressions":0
            }

            pooled[method]["errors"].extend(offset)
            pooled[method]["changes"].extend(changes)
            pooled[method]["new_outliers"] += new_outliers
            pooled[method]["repairs"] += len(selected)
            pooled[method]["delayed_repairs"] += len(
                selected_delay
            )

        report["recordings"].append(result)

    report["aggregate"] = {}

    for method,data in pooled.items():
        changes = data["changes"]

        report["aggregate"][method] = {
            "shift_end":module.metrics(data["errors"]),
            "repairs":data["repairs"],
            "delayed_repairs":data["delayed_repairs"],
            "improved":sum(x<-.001 for x in changes),
            "worsened":sum(x>.001 for x in changes),
            "worsened_over_80ms":sum(x>80 for x in changes),
            "new_over_250ms_outliers":data["new_outliers"],
            "maximum_regression_ms":max(0,max(changes))
        }

    require(
        report["aggregate"]["existing"]["improved"]==24
        and report["aggregate"]["existing"]["worsened"]==8,
        "Published aggregate not reproduced"
    )

    report["result"]="completed"

except Exception as exc:
    report.update(
        result="incomplete",
        exception_type=type(exc).__name__
    )

    print(type(exc).__name__,str(exc),flush=True)

report["limitations"] = [
    "Exploratory analysis of previously exposed recordings.",
    "Candidate rules chosen after observing prior failure.",
    "Offset consistency is not absolute timing accuracy.",
    "Prediction hashes captured retrospectively.",
    "Independent evaluation required before production adoption."
]

save("results.json",report)

save("status.json",{
    "scientific_status":
        "executed" if report["result"]=="completed"
        else "incomplete"
})

print(json.dumps(report,indent=2),flush=True)
