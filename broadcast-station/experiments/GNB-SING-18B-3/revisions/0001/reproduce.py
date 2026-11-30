import gc
import hashlib
import json
import subprocess
import sys
import time
import traceback

from pathlib import Path

import numpy as np

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

PROFILES = (
    "sofa_acoustic",
    "sofa_uniform",
    "alternate_acoustic",
    "alternate_uniform"
)

EXPECTED = (
    "JLEE_05",
    "JTAN_07",
    "KENN_04",
    "MCUR_10"
)

VOWELS = {
    "aa","ae","ah","ao","aw","ay",
    "eh","er","ey","ih","iy","ow",
    "oy","uh","uw"
}

RESULT = {
    "experiment":"GNB-SING-18B-3",
    "revision":1,
    "complete":False,
    "gpu_required":True,
    "gpu_used":False,
    "cpu_posterior_fallback":False,
    "new_acoustic_inference":False,
    "new_downloads":False,
    "production_changes":False,
    "fitted_offsets":False,
    "fitted_fusion_weights":False,
    "reference_timestamp_access_before_prediction_freeze":False,
    "research_only_corpus":True,
    "commercial_license_required":False,
    "noncommercial_operational_compatibility_required":True,
    "benchmark_class":
        "Previously exposed natural development corpus",
    "ai_assistance":"ChatGPT"
}

def require(ok,message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def save(name,value):
    path = OUT/name
    tmp = path.with_suffix(path.suffix+".tmp")

    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        )+"\n"
    )

    tmp.replace(path)

def verified(path,digest):
    require(
        sha(path)==digest,
        "Frozen checksum mismatch: "+Path(path).name
    )

    return path

def journal(exp):
    return (
        ROOT/"experiment-journals"
        /f"broadcast-station--{exp}--1"
    )

def package(exp):
    j = journal(exp)
    receipt = read(j/"finalization.json")

    require(
        receipt["academic"]=="verified"
        and receipt["publication"]=="published_verified"
        and receipt["outcome"]=="executed",
        "Unqualified source experiment"
    )

    p = j/"package"

    for row in read(p/"manifest.json")["files"]:
        verified(p/row["path"],row["sha256"])

    return p

def private(exp):
    return Path(
        read(journal(exp)/"registration.json")[
            "evidence_root"
        ]
    )

def sources():
    p17 = package("GNB-SING-17D")
    p18 = package("GNB-SING-18A")

    local17 = private("GNB-SING-17D")
    local18 = private("GNB-SING-18A")

    pilot = read(p17/"natural-pilot-freeze.json")
    acoustic = read(p18/"emission-freeze.json")

    require(
        pilot["pilot_frozen"]
        and pilot["eligible_lexical_occurrences"]==1846
        and pilot["lexical_occurrences"]==1852,
        "Natural pilot not qualified"
    )

    require(
        acoustic["gpu_execution"]
        and acoustic["recordings"]==4
        and not acoustic["references_opened_before_freeze"],
        "Acoustic freeze unqualified"
    )

    inputs = read(verified(
        local17/"private-inference-inputs.json",
        pilot["private_inference_manifest_sha256"]
    ))

    mapping = read(verified(
        p17/"natural-phone-mapping.json",
        pilot["phonetic_mapping_sha256"]
    ))

    sofa = {
        r["recording"]:r
        for r in read(verified(
            p18/"sofa-emission-inventory.json",
            acoustic["sofa_inventory_sha256"]
        ))
    }

    alternate = {
        r["recording"]:r
        for r in read(verified(
            p18/"alternate-emission-inventory.json",
            acoustic["alternate_inventory_sha256"]
        ))
    }

    require(
        tuple(r["recording"] for r in inputs)==EXPECTED,
        "Natural cohort changed"
    )

    require(
        sum(
            len(r["lexical_sequence"])
            for r in inputs
        )==1852,
        "Lexical occurrence inventory changed"
    )

    RESULT["citation"] = read(p17/"results.json")["citation"]

    return (
        inputs,mapping,pilot,
        sofa,alternate,local17,local18
    )

def log_softmax(raw):
    x = raw.astype(np.float64,copy=True)
    x -= x.max(axis=1,keepdims=True)
    x -= np.log(np.exp(x).sum(axis=1,keepdims=True))
    return x

def validate(fit):
    require(fit is not None,"Infeasible pronunciation lattice")

    entry = fit["entry"]
    exit = fit["exit"]

    require(
        np.isfinite(entry).all()
        and np.isfinite(exit).all()
        and (entry>=0).all()
        and (exit>=0).all(),
        "Invalid posterior probabilities"
    )

    require(
        fit["normalization_residual"]<=1e-6,
        "Posterior normalization failed"
    )

    require(
        np.max(np.abs(entry[:,-1]))<=1e-12
        and np.max(np.abs(exit[:,0]))<=1e-12,
        "Impossible boundary mass"
    )

    e = np.cumsum(entry,axis=1)
    x = np.cumsum(exit,axis=1)

    violation = max(
        0.0,
        float(np.max(x-e)),
        float(np.max(e[1:]-x[:-1]))
        if len(e)>1 else 0.0
    )

    require(
        violation<=1e-6,
        "Occurrence order violated"
    )

    return violation

def gpu_worker():
    import torch
    import gpu_lattice

    require(
        torch.version.hip
        and torch.cuda.is_available(),
        "ROCm GPU unavailable"
    )

    (
        inputs,mapping,pilot,
        sofa,alternate,local17,local18
    ) = sources()

    phones = mapping["lexical_mapping"]

    posterior_dir = OUT/"private-posteriors"
    posterior_dir.mkdir()

    inventory = []

    for item in inputs:
        recording = item["recording"]

        sequence = [
            r["phone"]
            for r in item["lexical_sequence"]
        ]

        require(
            item["audio_sha256"]
            ==sofa[recording]["audio_sha256"]
            ==alternate[recording]["audio_sha256"],
            "Acoustic identity mismatch"
        )

        for engine,record,blank,choices in (
            (
                "sofa",
                sofa[recording],
                0,
                [
                    [(phones[p]["sofa_id"],)]
                    for p in sequence
                ]
            ),
            (
                "alternate",
                alternate[recording],
                mapping["alternate_ctc_blank_id"],
                [
                    sorted({
                        tuple(option["ids"])
                        for option in phones[p][
                            "alternate_candidates"
                        ]
                    })
                    for p in sequence
                ]
            )
        ):
            directory = (
                "private-sofa-emissions"
                if engine=="sofa"
                else "private-alternate-emissions"
            )

            emission_path = verified(
                local18/directory/(recording+".npz"),
                record["emission_sha256"]
            )

            with np.load(
                emission_path,
                allow_pickle=False
            ) as data:
                logits = data[
                    "ctc_logits"
                    if engine=="sofa"
                    else "logits"
                ].copy()

            require(
                logits.shape[0]==record["frames"],
                "Frozen acoustic frame count changed"
            )

            logp = log_softmax(logits)

            for mode in ("acoustic","uniform"):
                profile = engine+"_"+mode

                matrix = (
                    logp if mode=="acoustic"
                    else np.zeros_like(logp)
                )

                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                print(
                    recording,
                    profile,
                    f"frames={len(matrix)}",
                    f"occurrences={len(sequence)}",
                    flush=True
                )

                fit = gpu_lattice.posterior(
                    matrix,choices,blank
                )

                violation = validate(fit)

                path = (
                    posterior_dir
                    /f"{recording}-{profile}.npz"
                )

                np.savez_compressed(
                    path,
                    entry=fit["entry"],
                    exit=fit["exit"]
                )

                row = {
                    "recording":recording,
                    "profile":profile,
                    "source_emission_sha256":
                        record["emission_sha256"],
                    "posterior_sha256":sha(path),
                    "occurrences":len(sequence),
                    "frames":fit["frames"],
                    "states":fit["states"],
                    "edges":fit["edges"],
                    "frame_period_seconds":
                        record["frame_period_seconds"],
                    "first_frame_center_seconds":
                        record["first_frame_center_seconds"],
                    "log_partition":
                        fit["log_partition"],
                    "normalization_residual":
                        fit["normalization_residual"],
                    "maximum_order_violation":
                        violation,
                    "gpu_seconds":
                        fit["elapsed_seconds"],
                    "peak_gpu_allocated_bytes":
                        torch.cuda.max_memory_allocated(),
                    "device":"cuda",
                    "precision":"float64"
                }

                inventory.append(row)

                save("posterior-inventory.json",inventory)

                print(
                    json.dumps(row),
                    flush=True
                )

                del fit,matrix

                gc.collect()
                torch.cuda.empty_cache()

            del logits,logp

    require(
        len(inventory)==16,
        "Incomplete posterior profile inventory"
    )

    require(
        sum(r["occurrences"] for r in inventory)==7408,
        "Posterior occurrence count mismatch"
    )

    save("prediction-freeze.json",{
        "inventory_sha256":
            sha(OUT/"posterior-inventory.json"),
        "protocol_sha256":
            sha(OUT/"boundary-protocol.json"),
        "profiles":list(PROFILES),
        "recordings":4,
        "posterior_packages":16,
        "occurrence_distributions":7408,
        "reference_timestamps_opened":False,
        "gpu_execution":True
    })

    print("=== NATURAL POSTERIORS FROZEN ===",flush=True)

def quantile(pmf,clock,q):
    p = pmf/pmf.sum()

    cdf = np.cumsum(p)
    cdf[-1] = 1.0

    i = np.searchsorted(cdf,q,side="left")

    return float(clock[min(int(i),len(clock)-1)])

def boundary_metrics(pmf,clock,reference):
    p = pmf/pmf.sum()

    median = quantile(p,clock,.5)
    low = quantile(p,clock,.05)
    high = quantile(p,clock,.95)

    positive = p[p>0]

    return {
        "median_seconds":median,
        "signed_error_ms":
            1000*(median-reference),
        "absolute_error_ms":
            1000*abs(median-reference),
        "central_90_width_ms":
            1000*(high-low),
        "reference_inside_90":
            low<=reference<=high,
        "reference_50ms_mass":
            float(p[np.abs(clock-reference)<=.050].sum()),
        "reference_100ms_mass":
            float(p[np.abs(clock-reference)<=.100].sum()),
        "entropy_nats":
            float(-np.sum(positive*np.log(positive)))
    }

def summarize(rows):
    if not rows:
        return None

    result = {"occurrences":len(rows)}

    for kind in ("entry","exit"):
        errors = np.asarray([
            r[kind]["absolute_error_ms"]
            for r in rows
        ])

        signed = np.asarray([
            r[kind]["signed_error_ms"]
            for r in rows
        ])

        result[kind] = {
            "mae_ms":float(errors.mean()),
            "median_absolute_error_ms":
                float(np.median(errors)),
            "p95_absolute_error_ms":
                float(np.percentile(errors,95)),
            "signed_bias_ms":
                float(signed.mean()),
            "mean_90_interval_width_ms":
                float(np.mean([
                    r[kind]["central_90_width_ms"]
                    for r in rows
                ])),
            "coverage_90_percent":
                100*float(np.mean([
                    r[kind]["reference_inside_90"]
                    for r in rows
                ])),
            "mean_reference_50ms_mass":
                float(np.mean([
                    r[kind]["reference_50ms_mass"]
                    for r in rows
                ])),
            "mean_reference_100ms_mass":
                float(np.mean([
                    r[kind]["reference_100ms_mass"]
                    for r in rows
                ]))
        }

        for tolerance in (25,50,100,200):
            result[kind][f"within_{tolerance}ms"] = (
                int((errors<=tolerance).sum())
            )

            result[kind][f"within_{tolerance}ms_percent"] = (
                100*float((errors<=tolerance).mean())
            )

    duration = np.asarray([
        r["duration_error_ms"]
        for r in rows
    ])

    result["duration"] = {
        "mae_ms":
            float(np.abs(duration).mean()),
        "signed_bias_ms":
            float(duration.mean()),
        "p95_absolute_error_ms":
            float(np.percentile(np.abs(duration),95))
    }

    result["joint_within_100ms_percent"] = (
        100*float(np.mean([
            r["entry"]["absolute_error_ms"]<=100
            and r["exit"]["absolute_error_ms"]<=100
            for r in rows
        ]))
    )

    return result

def paired(rows):
    index = {
        (
            r["recording"],
            r["occurrence"],
            r["profile"]
        ):r
        for r in rows
    }

    identities = sorted({
        (r["recording"],r["occurrence"])
        for r in rows
    })

    result = {}

    for first,second in (
        ("sofa_acoustic","sofa_uniform"),
        ("alternate_acoustic","alternate_uniform"),
        ("alternate_acoustic","sofa_acoustic")
    ):
        comparison = {}

        for kind in ("entry","exit"):
            delta = np.asarray([
                index[(name,i,first)][kind]["absolute_error_ms"]
                -index[(name,i,second)][kind]["absolute_error_ms"]
                for name,i in identities
            ])

            comparison[kind] = {
                "occurrences":len(delta),
                "mae_difference_ms":
                    float(delta.mean()),
                "improved":
                    int((delta < -1e-6).sum()),
                "worsened":
                    int((delta > 1e-6).sum()),
                "tied":
                    int((np.abs(delta)<=1e-6).sum())
            }

        result[first+"_vs_"+second] = comparison

    return result

def score():
    (
        inputs,mapping,pilot,
        sofa,alternate,local17,local18
    ) = sources()

    freeze = read(OUT/"prediction-freeze.json")

    require(
        freeze["posterior_packages"]==16
        and freeze["gpu_execution"]
        and not freeze["reference_timestamps_opened"],
        "Prediction freeze incomplete"
    )

    inventory = read(verified(
        OUT/"posterior-inventory.json",
        freeze["inventory_sha256"]
    ))

    verified(
        OUT/"boundary-protocol.json",
        freeze["protocol_sha256"]
    )

    # First scoring timestamp access by this experiment.
    references = read(verified(
        local17/"private-scoring-references.json",
        pilot["private_reference_manifest_sha256"]
    ))

    ref_index = {
        r["recording"]:r
        for r in references
    }

    input_index = {
        r["recording"]:r
        for r in inputs
    }

    rows = []

    for item in inventory:
        name = item["recording"]
        profile = item["profile"]

        refs = ref_index[name]["lexical_references"]

        sequence = [
            x["phone"]
            for x in input_index[name]["lexical_sequence"]
        ]

        require(
            sequence==[r["label"] for r in refs],
            "Reference occurrence identity mismatch"
        )

        path = verified(
            OUT/"private-posteriors"
            /f"{name}-{profile}.npz",
            item["posterior_sha256"]
        )

        with np.load(path,allow_pickle=False) as data:
            entry = data["entry"].copy()
            exit = data["exit"].copy()

        T = item["frames"]
        dt = item["frame_period_seconds"]
        center = item["first_frame_center_seconds"]

        require(
            entry.shape==exit.shape==(len(refs),T+1),
            "Posterior array shape mismatch"
        )

        # Preserve the inherited native center convention.
        #
        # Entry at index k denotes first lexical frame k.
        # Exit at index k denotes departure before frame k.
        #
        # The terminal exit is extrapolated by one
        # frame step. This is a CTC transition proxy,
        # not a separately established physical offset.

        clock = center+np.arange(T+1)*dt

        for i,reference in enumerate(refs):
            if not reference["scoring_eligible"]:
                continue

            start = float(reference["start_seconds"])
            end = float(reference["end_seconds"])

            onset = boundary_metrics(
                entry[i],clock,start
            )

            offset = boundary_metrics(
                exit[i],clock,end
            )

            predicted_duration = (
                offset["median_seconds"]
                -onset["median_seconds"]
            )

            require(
                predicted_duration>=-1e-10,
                "Negative posterior median duration"
            )

            duration = end-start
            phone = reference["label"]

            rows.append({
                "recording":name,
                "occurrence":reference["occurrence"],
                "profile":profile,
                "phone":phone,
                "entry":onset,
                "exit":offset,
                "duration_error_ms":
                    1000*(predicted_duration-duration),
                "duration_group":(
                    "under_100ms"
                    if duration<.1 else
                    "100_to_300ms"
                    if duration<.3 else
                    "300_to_1000ms"
                    if duration<1 else
                    "at_least_1000ms"
                ),
                "sustained_vowel":
                    phone in VOWELS and duration>=1,
                "repeated_adjacent_phone":(
                    (i>0 and sequence[i-1]==phone)
                    or (
                        i+1<len(sequence)
                        and sequence[i+1]==phone
                    )
                )
            })

        del entry,exit

    require(
        len(rows)==1846*4,
        "Scoring occurrence accounting mismatch"
    )

    overall = {}

    for profile in PROFILES:
        subset = [
            r for r in rows
            if r["profile"]==profile
        ]

        require(
            len(subset)==1846,
            "Incomplete profile scoring"
        )

        overall[profile] = summarize(subset)

    aggregate = {
        "overall":overall,
        "paired":paired(rows),
        "by_recording":{},
        "by_phone":{},
        "by_duration_group":{},
        "sustained_vowels":{},
        "repeated_adjacent_phones":{}
    }

    for profile in PROFILES:
        subset = [
            r for r in rows
            if r["profile"]==profile
        ]

        for key in (
            "recording","phone","duration_group"
        ):
            aggregate["by_"+key][profile] = {
                value:summarize([
                    r for r in subset
                    if r[key]==value
                ])
                for value in sorted({
                    r[key] for r in subset
                })
            }

        aggregate["sustained_vowels"][profile] = summarize([
            r for r in subset
            if r["sustained_vowel"]
        ])

        aggregate["repeated_adjacent_phones"][profile] = summarize([
            r for r in subset
            if r["repeated_adjacent_phone"]
        ])

    # Ordered corpus-derived occurrence data stays private.
    save("private-boundary-metrics.json",rows)

    save("natural-boundary-summary.json",aggregate)

    return aggregate

def main():
    started = time.monotonic()

    save("results.json",RESULT)

    sources()

    controller = (
        Path.home()/"AgentShared/gpu/controller.py"
    )

    require(
        sha(controller)==
        "0904f0da6baf6ffce6c0241c5d9f043"
        "64d723133e823317a0fc6887d6195ac2f",
        "GPU controller changed"
    )

    require(
        sha(OUT/"gpu_lattice.py")==
        "9fcbd0395dca38f7978a0a7d08706e9bf"
        "df576cb8f4c44237b49b9c7e50242a5",
        "Qualified GPU lattice changed"
    )

    save("boundary-protocol.json",{
        "profiles":list(PROFILES),
        "precision":"float64",
        "device":"ROCm GPU",
        "cpu_fallback":False,
        "pronunciation_prior":
            "Equal independent prior across deduplicated options",
        "occurrence_identity_preserved":True,
        "uniform_emission_control":
            "Zero log-score for every class and frame",
        "boundary_estimator":
            "Marginal posterior median",
        "clock_policy":
            "Native frame centers, terminal index extrapolated one frame",
        "boundary_semantics":
            "CTC first-token entry and last-token exit proxies",
        "duration_estimator":
            "Difference of marginal boundary medians",
        "duration_posterior_jointly_inferred":False,
        "known_text_alignment":True,
        "blind_transcription":False,
        "reference_timestamp_access_before_freeze":False,
        "tolerances_ms":[25,50,100,200],
        "fitted_offsets":False,
        "fitted_fusion_weights":False,
        "gpu_lattice_sha256":
            sha(OUT/"gpu_lattice.py"),
        "lattice_sha256":
            sha(OUT/"lattice.py")
    })

    command = [
        "/usr/bin/python3",
        str(controller),
        "--evidence-root",
        str(OUT/"private-gpu-controller"),
        "--",
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--gpu-worker"
    ]

    completed = subprocess.run(command)

    RESULT["gpu_controller_exit_code"] = completed.returncode

    require(
        completed.returncode==0,
        "Guarded GPU posterior execution unsuccessful"
    )

    freeze_sha = sha(OUT/"prediction-freeze.json")

    RESULT["gpu_used"] = True

    metrics = score()

    require(
        sha(OUT/"prediction-freeze.json")==freeze_sha,
        "Prediction freeze changed during scoring"
    )

    RESULT.update({
        "complete":True,
        "recordings":4,
        "posterior_packages":16,
        "target_occurrences":1852,
        "scored_occurrences_per_profile":1846,
        "scored_profile_occurrences":7384,
        "overall":metrics["overall"],
        "paired":metrics["paired"],
        "sustained_vowels":metrics["sustained_vowels"],
        "repeated_adjacent_phones":
            metrics["repeated_adjacent_phones"],
        "elapsed_seconds":
            time.monotonic()-started,
        "limitations":[
            "Previously exposed natural development corpus.",
            "CTC entry and exit are transition proxies, not proven physical boundaries.",
            "Duration is calculated from marginal medians rather than a joint duration posterior.",
            "Uniform controls retain sequence and pronunciation constraints.",
            "Known-text alignment is not blind lyric recognition.",
            "No fitted fusion or production promotion."
        ]
    })

    save("results.json",RESULT)

    save("status.json",{
        "scientific_status":"executed"
    })

    print(json.dumps(RESULT,indent=2))

if __name__=="__main__":
    if "--gpu-worker" in sys.argv:
        gpu_worker()

    else:
        try:
            main()

        except BaseException as exc:
            RESULT["complete"] = False
            RESULT["error_type"] = type(exc).__name__

            save("results.json",RESULT)

            save("status.json",{
                "scientific_status":"failed"
            })

            (OUT/"private-error.log").write_text(
                traceback.format_exc()
            )

            raise
