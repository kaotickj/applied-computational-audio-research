import hashlib
import importlib.util
import json
import sys
from pathlib import Path

j5,j6,j7,out = map(Path,sys.argv[1:])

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
    "experiment":"GNB-TIMING-08",
    "new_inference":False,
    "absolute_ground_truth":False,
    "production_changes":False,
    "recordings":[]
}

try:
    for j,commit in (
        (j5,"a5b95e5286d118f109cd692e1a2491d634f745b0"),
        (j6,"3a4d35acdc6392dbeecfdfa53002091a57d1fd5a"),
        (j7,"ca388a93e2020db66d2f25d00826fe9b104cefcc")
    ):
        r = load(j/"finalization.json")

        require(
            r["commit"]==commit
            and r["academic"]=="verified"
            and r["outcome"]=="executed",
            "Unexpected source receipt"
        )

    paths = {
        j5/"package/results.json":
            "cfbc0bcb7dd7dfc57c7c8b903372ee3d9236e423df6af83d971712803d1bb84b",
        j6/"package/input-inventory.json":
            "868570a6cb9385238fbde574ff53344255fad68a0994886d2285cc52f1ff10db",
        j7/"package/results.json":
            "2805c885e6201489405e654f889bae4ac8e34c508f7035a9a8a15a789f4851c3"
    }

    for p,h in paths.items():
        require(sha(p)==h,"Frozen evidence changed")

    inventory = load(j6/"package/input-inventory.json")

    source7 = Path(
        load(j7/"registration.json")["evidence_root"]
    )

    runner = source7/"reproduce.py"

    require(
        sha(runner)==
        "a5f3d1d2c3ee89355a31b60148fe5e2ee1f865570789e6edd2d1e76cf32ed179",
        "Verified runner changed"
    )

    spec = importlib.util.spec_from_file_location(
        "frozen_runner",runner
    )

    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    methods = ["full_mix","isolated_vocals","shortening"]

    pooled = {
        name:{
            "start":[],
            "end":[],
            "start_changes":[],
            "end_changes":[],
            "new_start_outliers":0,
            "new_end_outliers":0,
            "operational_seconds":0
        }
        for name in methods
    }

    frozen = {}
    seen = set()

    for cohort,j in (("05",j5),("07",j7)):
        source = Path(
            load(j/"registration.json")["evidence_root"]
        )

        prior = load(j/"package/results.json")

        require(
            prior["completed_recordings"]==3
            and prior["backend"]=="AMD ROCm",
            "Incomplete source cohort"
        )

        for row in prior["recordings"]:
            index = row["recording_id"]
            identity = row["source_sha256"]

            require(
                identity not in seen
                and row["status"]=="completed",
                "Duplicate or incomplete recording"
            )

            seen.add(identity)

            stage = source/f"recording-{index:02d}"
            key = f"{cohort}-{index}"

            hashes = (
                inventory[str(index)]["prediction_sha256"]
                if cohort=="05"
                else row["prediction_sha256"]
            )

            data = {}
            frozen[key] = {}

            for name in (
                "mix","stem","mix-delayed","stem-delayed"
            ):
                p = stage/name/"words.json"

                require(
                    sha(p)==hashes[name],
                    "Frozen prediction mismatch"
                )

                data[name] = load(p)
                frozen[key][name] = hashes[name]

            a,b,c,d = (
                data[n] for n in (
                    "mix","stem",
                    "mix-delayed","stem-delayed"
                )
            )

            duration = row["duration_seconds"]
            words = [w["text"] for w in a]

            require(
                len(words)==row["reference_words"]
                and hashlib.sha256(
                    " ".join(words).encode()
                ).hexdigest()==row["reference_sha256"],
                "Reference identity changed"
            )

            for candidate,shift in (
                (a,0),(b,0),(c,2),(d,2)
            ):
                m.validate(candidate,words,duration+shift)

            short,selected = m.shortening(
                a,b,words,duration
            )

            short_delay,selected_delay = m.shortening(
                c,d,words,duration+2
            )

            if cohort=="07":
                require(
                    short==load(stage/"shortening-mix.json")
                    and short_delay==load(
                        stage/"shortening-delayed.json"
                    ),
                    "Prior shortening result mismatch"
                )

            costs = row["alignment_seconds"]

            operational = {
                "full_mix":costs["mix"],
                "isolated_vocals":
                    row["separation_seconds"]+costs["stem"],
                "shortening":
                    row["separation_seconds"]
                    +costs["mix"]+costs["stem"]
            }

            result = {
                "recording_id":key,
                "source_sha256":identity,
                "words":len(words),
                "strategies":{}
            }

            for name,full,delayed in (
                ("full_mix",a,c),
                ("isolated_vocals",b,d),
                ("shortening",short,short_delay)
            ):
                m.validate(full,words,duration)
                m.validate(delayed,words,duration+2)

                entry = {
                    "coverage":len(full),
                    "estimated_operational_seconds":
                        operational[name],
                    "structural_regressions":0
                }

                pooled[name]["operational_seconds"] += (
                    operational[name]
                )

                for edge in ("start","end"):
                    baseline = m.errors(a,c,edge=edge,shift=2)

                    offset = m.errors(
                        full,delayed,edge=edge,shift=2
                    )

                    changes = [
                        abs(y)-abs(x)
                        for x,y in zip(baseline,offset)
                    ]

                    new_outliers = sum(
                        abs(x)<=250<abs(y)
                        for x,y in zip(baseline,offset)
                    )

                    entry[edge] = {
                        "offset_error":m.metrics(offset),
                        "improved":sum(
                            x<-.001 for x in changes
                        ),
                        "worsened":sum(
                            x>.001 for x in changes
                        ),
                        "worsened_over_80ms":sum(
                            x>80 for x in changes
                        ),
                        "new_over_250ms_outliers":
                            new_outliers,
                        "maximum_regression_ms":
                            max(0,max(changes))
                    }

                    pooled[name][edge].extend(offset)
                    pooled[name][edge+"_changes"].extend(
                        changes
                    )

                    pooled[name][
                        "new_"+edge+"_outliers"
                    ] += new_outliers

                result["strategies"][name] = entry

            report["recordings"].append(result)

    require(len(seen)==6,"Unexpected cohort size")

    report["aggregate"] = {}

    for name,data in pooled.items():
        entry = {
            "coverage":len(data["start"]),
            "estimated_operational_seconds":
                data["operational_seconds"]
        }

        require(
            len(data["start"])==len(data["end"])==1125,
            "Unexpected aggregate coverage"
        )

        for edge in ("start","end"):
            changes = data[edge+"_changes"]

            entry[edge] = {
                "offset_error":m.metrics(data[edge]),
                "improved":sum(
                    x<-.001 for x in changes
                ),
                "worsened":sum(
                    x>.001 for x in changes
                ),
                "worsened_over_80ms":sum(
                    x>80 for x in changes
                ),
                "maximum_regression_ms":
                    max(0,max(changes)),
                "new_over_250ms_outliers":
                    data["new_"+edge+"_outliers"]
            }

        report["aggregate"][name] = entry

    save("input-inventory.json",frozen)
    report["result"]="completed"

except Exception as exc:
    report.update(
        result="incomplete",
        exception_type=type(exc).__name__
    )

    print(type(exc).__name__,str(exc),flush=True)

report["limitations"] = [
    "Previously exposed development recordings.",
    "No absolute acoustic timing ground truth.",
    "Offset consistency cannot establish correctness.",
    "Operational costs estimated from existing stage durations.",
    "Existing predictions reused without new model inference.",
    "Exploratory comparison, not production qualification."
]

save("results.json",report)

save("status.json",{
    "scientific_status":
        "executed" if report["result"]=="completed"
        else "incomplete"
})

print(json.dumps(report,indent=2),flush=True)
