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

BASE = "sofa_occupancy_silence"

PROFILES = (
    "local_acoustic_control",
    "combined_repair",
    "constant_preservation",
    "acoustic_preservation",
    "strong_acoustic_preservation"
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
    "experiment":"GNB-SING-19C-2",
    "revision":1,
    "complete":False,
    "gpu_required":True,
    "gpu_used":False,
    "cpu_decoder_fallback":False,
    "new_acoustic_inference":False,
    "production_changes":False,
    "fitted_thresholds":False,
    "fitted_offsets":False,
    "fitted_fusion_weights":False,
    "research_only_corpus":True,
    "benchmark_class":
        "Previously exposed natural development corpus",
    "ai_assistance":"ChatGPT"
}

def require(ok,message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(
        Path(path).read_text()
    )

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f,"sha256"
        ).hexdigest()

def save(name,value):
    path = OUT/name

    tmp = path.with_suffix(
        path.suffix+".tmp"
    )

    tmp.write_text(
        json.dumps(
            value,indent=2,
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

    r = read(j/"finalization.json")

    require(
        r["academic"]=="verified"
        and r["publication"]=="published_verified"
        and r["outcome"]=="executed",
        "Unverified parent"
    )

    p = j/"package"

    for row in read(p/"manifest.json")["files"]:
        verified(
            p/row["path"],
            row["sha256"]
        )

    return p

def private(exp):
    return Path(
        read(
            journal(exp)/"registration.json"
        )["evidence_root"]
    )

def sources():
    p17 = package("GNB-SING-17D")
    p18 = package("GNB-SING-18A")
    p18b = package("GNB-SING-18B-3")
    p19 = package("GNB-SING-19A-3")
    pdiag = package("GNB-SING-19B-1")

    l17 = private("GNB-SING-17D")
    l18 = private("GNB-SING-18A")
    l18b = private("GNB-SING-18B-3")
    l19 = private("GNB-SING-19A-3")
    ldiag = private("GNB-SING-19B-1")

    pilot = read(
        p17/"natural-pilot-freeze.json"
    )

    ef = read(
        p18/"emission-freeze.json"
    )

    pf = read(
        p18b/"prediction-freeze.json"
    )

    of = read(
        p19/"prediction-freeze.json"
    )

    df = read(
        pdiag/"diagnostic-freeze.json"
    )

    inputs = read(verified(
        l17/"private-inference-inputs.json",
        pilot["private_inference_manifest_sha256"]
    ))

    mapping = read(verified(
        p17/"natural-phone-mapping.json",
        pilot["phonetic_mapping_sha256"]
    ))

    emissions = {
        r["recording"]:r
        for r in read(verified(
            p18/"sofa-emission-inventory.json",
            ef["sofa_inventory_sha256"]
        ))
    }

    posteriors = {
        (r["recording"],r["profile"]):r
        for r in read(verified(
            p18b/"posterior-inventory.json",
            pf["inventory_sha256"]
        ))
    }

    occupancy = {
        (r["recording"],r["profile"]):r
        for r in read(verified(
            p19/"occupancy-inventory.json",
            of["inventory_sha256"]
        ))
    }

    features = read(verified(
        ldiag/"private-diagnostic-features.json",
        df["features_sha256"]
    ))

    require(
        len(features)==1852,
        "Diagnostic feature count changed"
    )

    require(
        not df["reference_metrics_opened"],
        "Diagnostic freeze isolation mismatch"
    )

    require(
        tuple(
            x["recording"] for x in inputs
        )==EXPECTED,
        "Natural cohort changed"
    )

    require(
        sum(
            len(x["lexical_sequence"])
            for x in inputs
        )==1852,
        "Target occurrence count changed"
    )

    return {
        "inputs":inputs,
        "mapping":mapping,
        "emissions":emissions,
        "posteriors":posteriors,
        "occupancy":occupancy,
        "features":features,
        "pilot":pilot,
        "local17":l17,
        "local18":l18,
        "local18b":l18b,
        "local19":l19,
        "package19":p19,
        "citation":read(p17/"results.json")["citation"]
    }

def normalize(raw):
    x = raw.astype(
        np.float64,copy=True
    )

    require(
        np.isfinite(x).all(),
        "Invalid acoustic logits"
    )

    x -= x.max(
        axis=1,keepdims=True
    )

    return x-np.log(
        np.exp(x).sum(
            axis=1,keepdims=True
        )
    )

def baseline(src,name):
    record = src["occupancy"][
        (name,BASE)
    ]

    path = verified(
        src["local19"]
        /"private-occupancy-paths"
        /f"{name}-{BASE}.npz",
        record["path_sha256"]
    )

    with np.load(
        path,allow_pickle=False
    ) as data:
        return (
            record,
            data["starts"].copy(),
            data["ends"].copy(),
            data["frame_labels"].copy()
        )

def regions(flags,starts,ends,T):
    """
    Expand flagged runs by one occurrence.

    Merge touching or overlapping expanded runs.
    Keep surrounding lexical intervals fixed.
    """

    N = len(flags)

    intervals = []

    for i,flag in enumerate(flags):
        if not flag:
            continue

        a = max(0,i-1)
        b = min(N,i+2)

        if intervals and a<=intervals[-1][1]:
            intervals[-1][1] = max(
                intervals[-1][1],b
            )

        else:
            intervals.append([a,b])

    result = []

    for a,b in intervals:
        left = int(
            ends[a-1]
            if a else 0
        )

        right = int(
            starts[b]
            if b<N else T
        )

        require(
            right>left,
            "Invalid repair window"
        )

        require(
            left<=starts[a]
            and right>=ends[b-1],
            "Baseline not contained in window"
        )

        result.append({
            "first_index":a,
            "end_index":b,
            "left_frame":left,
            "right_frame":right,
            "selected_occurrences":
                int(sum(flags[a:b])),
            "occurrences":b-a,
            "frames":right-left,
            "within_qualified_scope":
                b-a<=48 and right-left<=24000
        })

    for a,b in zip(
        result[:-1],result[1:]
    ):
        require(
            a["right_frame"]<=b["left_frame"],
            "Overlapping repair windows"
        )

    return result

def alternate_bonus(
    pmf,clock,native_clock
):
    """
    Project alternate CTC entry evidence onto
    the native SOFA onset clock.

    Piecewise-linear interpolation is an
    exploratory transition preference, not
    calibrated physical-boundary probability.

    Unit log-score weight; floor at 1e-6 of
    the original posterior peak.
    """

    require(
        np.isfinite(pmf).all()
        and (pmf>=0).all()
        and pmf.sum()>0,
        "Invalid alternate entry posterior"
    )

    peak = float(pmf.max())

    projected = np.interp(
        native_clock,
        clock,
        pmf,
        left=0.0,
        right=0.0
    )

    relative = projected/peak

    return np.log(
        np.maximum(
            relative,1e-6
        )
    )

def gpu_worker():
    import torch
    import local_repair

    require(
        torch.version.hip
        and torch.cuda.is_available(),
        "ROCm required"
    )

    src = sources()

    folder = OUT/"private-repair-paths"
    folder.mkdir()

    parent_package = package("GNB-SING-19B-3")
    parent_local = private("GNB-SING-19B-3")

    parent_freeze = read(
        parent_package/"prediction-freeze.json"
    )

    parent_inventory = {
        (r["recording"],r["profile"]):r
        for r in read(verified(
            parent_package/"repair-inventory.json",
            parent_freeze["inventory_sha256"]
        ))
    }

    require(
        len(parent_inventory)==16
        and parent_freeze["paths"]==16,
        "Invalid frozen combined control"
    )

    manifest = []
    private_regions = []
    window_metrics = []

    for item in src["inputs"]:
        name = item["recording"]

        sequence = [
            r["phone"]
            for r in item["lexical_sequence"]
        ]

        target = [
            src["mapping"]["lexical_mapping"][p]["sofa_id"]
            for p in sequence
        ]

        record,starts,ends,labels = baseline(
            src,name
        )

        T = record["frames"]

        N = len(sequence)

        require(
            len(starts)==len(ends)==N,
            "Baseline occurrence mismatch"
        )

        require(
            len(labels)==T,
            "Baseline frame mismatch"
        )

        feature_rows = sorted(
            [
                r for r in src["features"]
                if r["recording"]==name
            ],
            key=lambda r:r["occurrence"]
        )

        require(
            len(feature_rows)==N,
            "Diagnostic identity mismatch"
        )

        for i,r in enumerate(feature_rows):
            require(
                r["occurrence"]==i+1
                and r["phone"]==sequence[i]
                and r["predicted_frames"]
                    ==int(ends[i]-starts[i]),
                "Frozen feature mismatch"
            )

        flags = [
            r["flags"][
                "collapse_or_ctc_disagreement"
            ]
            for r in feature_rows
        ]

        windows = regions(
            flags,starts,ends,T
        )

        for window in windows:
            private_regions.append(
                dict(window,recording=name)
            )

        emission = src["emissions"][name]

        require(
            emission["emission_sha256"]
            ==record["source_emission_sha256"],
            "Acoustic source mismatch"
        )

        path = verified(
            src["local18"]
            /"private-sofa-emissions"
            /(name+".npz"),
            emission["emission_sha256"]
        )

        with np.load(
            path,allow_pickle=False
        ) as data:
            acoustic = normalize(
                data["frame_logits"]
            )

        require(
            acoustic.shape==(T,40),
            "Invalid acoustic shape"
        )

        alternate = src["posteriors"][
            (name,"alternate_acoustic")
        ]

        path = verified(
            src["local18b"]
            /"private-posteriors"
            /f"{name}-alternate_acoustic.npz",
            alternate["posterior_sha256"]
        )

        with np.load(
            path,allow_pickle=False
        ) as data:
            entry = data["entry"].copy()

        require(
            entry.shape==(
                N,alternate["frames"]+1
            ),
            "Alternate posterior shape mismatch"
        )

        alternate_clock = (
            alternate["first_frame_center_seconds"]
            +np.arange(
                alternate["frames"]+1
            )*alternate["frame_period_seconds"]
        )

        dt = record["frame_period_seconds"]

        # Entry preference uses native frame edges.
        # Alternate event coordinates preserve the
        # original frozen CTC convention.

        origin = (
            record["first_frame_center_seconds"]
            -dt/2
        )

        for profile in PROFILES:
            candidate_starts = starts.copy()
            candidate_ends = ends.copy()
            candidate_labels = labels.copy()

            mutable = np.zeros(
                N,dtype=bool
            )

            mutable_frames = np.zeros(
                T,dtype=bool
            )

            completed = 0
            skipped = 0

            profile_started = time.monotonic()

            torch.cuda.reset_peak_memory_stats()

            for w in windows:
                a = w["first_index"]
                b = w["end_index"]
                left = w["left_frame"]
                right = w["right_frame"]

                if not w["within_qualified_scope"]:
                    skipped += 1
                    continue

                original_raw = acoustic[left:right]
                raw = original_raw.copy()
                original_labels = labels[left:right]
                lexical = original_labels!=0

                target_margin = (
                    original_raw[
                        np.arange(len(raw)),
                        original_labels
                    ]
                    -original_raw[:,0]
                )

                positive_margin = (
                    np.maximum(target_margin,0.0)
                    *lexical
                )

                penalty = np.zeros(
                    len(raw),dtype=np.float64
                )

                if profile=="constant_preservation":
                    penalty = lexical.astype(np.float64)

                elif profile=="acoustic_preservation":
                    penalty = positive_margin

                elif profile=="strong_acoustic_preservation":
                    penalty = 2.0*positive_margin

                require(
                    np.isfinite(penalty).all()
                    and (penalty>=0).all()
                    and (penalty[~lexical]==0).all(),
                    "Invalid preservation penalty"
                )

                raw[:,0] -= penalty

                minimum = [
                    2 if (
                        profile!="local_acoustic_control"
                        and ends[i]-starts[i]==1
                    )
                    else 1
                    for i in range(a,b)
                ]

                if sum(minimum)>len(raw):
                    skipped += 1

                    window_metrics.append({
                        "recording":name,
                        "profile":profile,
                        "status":"infeasible_minimum",
                        "occurrences":b-a,
                        "frames":right-left
                    })

                    continue

                if profile!="local_acoustic_control":
                    native_clock = (
                        origin
                        +np.arange(
                            left,right
                        )*dt
                    )

                    bonus = np.stack([
                        alternate_bonus(
                            entry[i],
                            alternate_clock,
                            native_clock
                        )
                        for i in range(a,b)
                    ])

                else:
                    bonus = np.zeros(
                        (b-a,right-left),
                        dtype=np.float64
                    )

                fit = local_repair.decode(
                    raw,
                    target[a:b],
                    onset_bonus=bonus,
                    minimum_frames=minimum
                )

                require(
                    fit is not None,
                    "Unexpected infeasible repair"
                )

                require(
                    fit["objective_residual"]<=1e-8,
                    "Repair score residual"
                )

                fit_labels = np.zeros(
                    right-left,
                    dtype=np.int16
                )

                for k,(s,e) in enumerate(
                    fit["segments"]
                ):
                    require(
                        e-s>=minimum[k],
                        "Minimum occupancy violation"
                    )

                    fit_labels[s:e] = target[a+k]

                original_acoustic = float(
                    original_raw[
                        np.arange(len(raw)),
                        labels[left:right]
                    ].sum()
                )

                candidate_acoustic = float(
                    original_raw[
                        np.arange(len(raw)),
                        fit_labels
                    ].sum()
                )

                # Original global path must remain
                # locally optimal under its own
                # unchanged acoustic objective.

                require(
                    candidate_acoustic
                    <=original_acoustic+1e-7,
                    "Unexpected improvement over global acoustic optimum"
                )

                if profile=="local_acoustic_control":
                    require(
                        abs(
                            candidate_acoustic
                            -original_acoustic
                        )<=1e-7,
                        "Local acoustic objective changed"
                    )

                    # Preserve original path on ties.
                    # Record any tie-dependent local
                    # boundary differences separately.

                    tie_changes = sum(
                        left+s!=starts[a+k]
                        or left+e!=ends[a+k]
                        for k,(s,e) in enumerate(
                            fit["segments"]
                        )
                    )

                else:
                    tie_changes = 0

                    for k,(s,e) in enumerate(
                        fit["segments"]
                    ):
                        candidate_starts[a+k] = left+s
                        candidate_ends[a+k] = left+e

                    candidate_labels[left:right] = (
                        fit_labels
                    )

                mutable[a:b] = True
                mutable_frames[left:right] = True

                completed += 1

                window_metrics.append({
                    "recording":name,
                    "profile":profile,
                    "status":"executed",
                    "occurrences":b-a,
                    "frames":right-left,
                    "objective_residual":
                        fit["objective_residual"],
                    "acoustic_score_difference":
                        candidate_acoustic-original_acoustic,
                    "applied_silence_penalty":
                        float(penalty[fit_labels==0].sum()),
                    "new_silence_frames":
                        int((lexical&(fit_labels==0)).sum()),
                    "acoustic_control_tie_changes":
                        int(tie_changes)
                })

                del fit,bonus

            require(
                (
                    candidate_ends
                    >candidate_starts
                ).all(),
                "Mandatory lexical occupancy lost"
            )

            require(
                (
                    candidate_starts[1:]
                    >=candidate_ends[:-1]
                ).all(),
                "Overlapping candidate occurrences"
            )

            require(
                np.array_equal(
                    candidate_starts[~mutable],
                    starts[~mutable]
                )
                and np.array_equal(
                    candidate_ends[~mutable],
                    ends[~mutable]
                ),
                "Outside-region boundary modification"
            )

            require(
                np.array_equal(
                    candidate_labels[~mutable_frames],
                    labels[~mutable_frames]
                ),
                "Outside-region frame modification"
            )

            for i,p in enumerate(target):
                require(
                    (
                        candidate_labels[
                            candidate_starts[i]:
                            candidate_ends[i]
                        ]==p
                    ).all(),
                    "Candidate phone identity mismatch"
                )

            # Every non-silence frame must be
            # accounted for by one lexical occurrence.

            require(
                int(
                    (
                        candidate_ends
                        -candidate_starts
                    ).sum()
                )
                ==int(
                    (
                        candidate_labels!=0
                    ).sum()
                ),
                "Candidate frame accounting mismatch"
            )

            changed = (
                (candidate_starts!=starts)
                | (candidate_ends!=ends)
            )

            if profile=="combined_repair":
                expected = parent_inventory[
                    (name,"combined_repair")
                ]

                previous_path = verified(
                    parent_local/"private-repair-paths"
                    /f"{name}-combined_repair.npz",
                    expected["path_sha256"]
                )

                arrays = {
                    "starts":candidate_starts,
                    "ends":candidate_ends,
                    "frame_labels":candidate_labels,
                    "mutable":mutable,
                    "mutable_frames":mutable_frames
                }

                with np.load(
                    previous_path,allow_pickle=False
                ) as previous:
                    for field,value in arrays.items():
                        require(
                            np.array_equal(previous[field],value),
                            "Combined control mismatch: "
                            +name+" "+field
                        )

            artifact = (
                folder
                /f"{name}-{profile}.npz"
            )

            np.savez_compressed(
                artifact,
                starts=candidate_starts,
                ends=candidate_ends,
                frame_labels=candidate_labels,
                mutable=mutable,
                mutable_frames=mutable_frames
            )

            row = {
                "recording":name,
                "profile":profile,
                "path_sha256":sha(artifact),
                "baseline_sha256":
                    record["path_sha256"],
                "occurrences":N,
                "initial_flags":int(sum(flags)),
                "repair_regions":len(windows),
                "completed_regions":completed,
                "skipped_regions":skipped,
                "mutable_occurrences":
                    int(mutable.sum()),
                "changed_occurrences":
                    int(changed.sum()),
                "outside_region_changes":0,
                "one_frame_occurrences":
                    int(
                        (
                            candidate_ends
                            -candidate_starts==1
                        ).sum()
                    ),
                "silence_frames":
                    int(
                        (
                            candidate_labels==0
                        ).sum()
                    ),
                "gpu_profile_seconds":
                    time.monotonic()-profile_started,
                "peak_gpu_allocated_bytes":
                    torch.cuda.max_memory_allocated()
            }

            manifest.append(row)

            save(
                "repair-inventory.json",
                manifest
            )

            save(
                "private-window-metrics.json",
                window_metrics
            )

            print(
                json.dumps(row),
                flush=True
            )

            gc.collect()
            torch.cuda.empty_cache()

        del acoustic,entry

    require(
        len(manifest)==20,
        "Incomplete repair profile inventory"
    )

    save(
        "private-repair-regions.json",
        private_regions
    )

    executed = [
        r for r in window_metrics
        if r["status"]=="executed"
    ]

    require(
        len(executed)>0,
        "No repair windows executed"
    )

    save("repair-region-summary.json",{
        "regions":len(private_regions),
        "qualified_regions":sum(
            r["within_qualified_scope"]
            for r in private_regions
        ),
        "maximum_region_frames":max(
            r["frames"]
            for r in private_regions
        ),
        "maximum_region_occurrences":max(
            r["occurrences"]
            for r in private_regions
        ),
        "executed_profile_windows":len(executed),
        "maximum_objective_residual":max(
            r["objective_residual"]
            for r in executed
        ),
        "acoustic_control_tie_changes":sum(
            r["acoustic_control_tie_changes"]
            for r in executed
        ),
        "outside_region_changes":0
    })

    save("prediction-freeze.json",{
        "inventory_sha256":
            sha(OUT/"repair-inventory.json"),
        "region_summary_sha256":
            sha(OUT/"repair-region-summary.json"),
        "private_region_sha256":
            sha(OUT/"private-repair-regions.json"),
        "private_window_metrics_sha256":
            sha(OUT/"private-window-metrics.json"),
        "protocol_sha256":
            sha(OUT/"repair-protocol.json"),
        "recordings":4,
        "profiles":list(PROFILES),
        "paths":20,
        "combined_control_exactly_reproduced":True,
        "reference_timestamps_opened":False,
        "gpu_execution":True
    })

    print(
        "=== REPAIR PREDICTIONS FROZEN ===",
        flush=True
    )

def summarize(rows):
    if not rows:
        return None

    result = {
        "occurrences":len(rows),
        "one_frame_occurrences":sum(
            r["predicted_frames"]==1
            for r in rows
        ),
        "joint_within_100ms_percent":
            100*float(np.mean([
                r["joint_success"]
                for r in rows
            ])),
        "severe_failures_500ms":sum(
            r["severe"]
            for r in rows
        )
    }

    for field in (
        "entry","exit","duration"
    ):
        err = np.asarray([
            r[field+"_error_ms"]
            for r in rows
        ])

        result[field] = {
            "mae_ms":
                float(np.abs(err).mean()),
            "median_absolute_error_ms":
                float(np.median(np.abs(err))),
            "p95_absolute_error_ms":
                float(np.percentile(np.abs(err),95)),
            "signed_bias_ms":
                float(err.mean())
        }

    return result

def occurrence_metrics(
    starts,ends,refs,origin,dt,sequence
):
    rows = []

    for i,ref in enumerate(refs):
        require(
            ref["occurrence"]==i+1
            and ref["label"]==sequence[i],
            "Reference occurrence identity mismatch"
        )

        if not ref["scoring_eligible"]:
            continue

        a = float(ref["start_seconds"])
        b = float(ref["end_seconds"])

        pstart = origin+int(starts[i])*dt
        pend = origin+int(ends[i])*dt

        entry = 1000*(pstart-a)
        exit = 1000*(pend-b)
        duration = 1000*((pend-pstart)-(b-a))

        rows.append({
            "occurrence":i+1,
            "phone":sequence[i],
            "entry_error_ms":entry,
            "exit_error_ms":exit,
            "duration_error_ms":duration,
            "predicted_frames":
                int(ends[i]-starts[i]),
            "joint_success":
                abs(entry)<=100 and abs(exit)<=100,
            "severe":
                abs(entry)>500 or abs(exit)>500,
            "sustained_vowel":
                sequence[i] in VOWELS and b-a>=1,
            "repeated_adjacent_phone":(
                (
                    i>0
                    and sequence[i-1]==sequence[i]
                )
                or (
                    i+1<len(sequence)
                    and sequence[i+1]==sequence[i]
                )
            )
        })

    return rows

def structure(
    labels,record,reference
):
    T = len(labels)

    centers = (
        record["first_frame_center_seconds"]
        +np.arange(T)
        *record["frame_period_seconds"]
    )

    truth = np.full(
        T,-1,dtype=np.int16
    )

    conflicts = np.zeros(
        T,dtype=bool
    )

    def mask(r):
        return (
            (
                centers>=float(
                    r["start_seconds"]
                )
            )
            & (
                centers<float(
                    r["end_seconds"]
                )
            )
        )

    def mark(r,category):
        m = mask(r)

        conflicts[:] |= (
            m & (truth!=-1)
        )

        truth[m] = category

    for r in reference["lexical_references"]:
        if r["scoring_eligible"]:
            mark(r,1)

    for r in reference["silence_references"]:
        mark(r,0)

    for r in reference["lexical_references"]:
        if not r["scoring_eligible"]:
            conflicts[:] |= mask(r)

    valid = (
        (truth>=0)&~conflicts
    )

    lexical = valid&(truth==1)
    silence = valid&(truth==0)

    predicted = labels==0

    return {
        "scored_frames":int(valid.sum()),
        "true_silence_frames":
            int((silence&predicted).sum()),
        "false_lexical_frames":
            int((silence&~predicted).sum()),
        "false_silence_frames":
            int((lexical&predicted).sum()),
        "true_lexical_frames":
            int((lexical&~predicted).sum())
    }

def score():
    src = sources()

    freeze = read(
        OUT/"prediction-freeze.json"
    )

    require(
        freeze["paths"]==20
        and freeze["combined_control_exactly_reproduced"]
        and freeze["gpu_execution"]
        and not freeze["reference_timestamps_opened"],
        "Incomplete prediction freeze"
    )

    inventory = read(verified(
        OUT/"repair-inventory.json",
        freeze["inventory_sha256"]
    ))

    verified(
        OUT/"repair-protocol.json",
        freeze["protocol_sha256"]
    )

    verified(
        OUT/"repair-region-summary.json",
        freeze["region_summary_sha256"]
    )

    verified(
        OUT/"private-repair-regions.json",
        freeze["private_region_sha256"]
    )

    verified(
        OUT/"private-window-metrics.json",
        freeze["private_window_metrics_sha256"]
    )

    for r in inventory:
        verified(
            OUT/"private-repair-paths"
            /(
                r["recording"]
                +"-"+r["profile"]+".npz"
            ),
            r["path_sha256"]
        )

    # First reference timestamp access.

    refs = {
        r["recording"]:r
        for r in read(verified(
            src["local17"]
            /"private-scoring-references.json",
            src["pilot"][
                "private_reference_manifest_sha256"
            ]
        ))
    }

    all_rows = {
        p:[]
        for p in ("baseline",)+PROFILES
    }

    structural = {
        p:[]
        for p in ("baseline",)+PROFILES
    }

    for item in src["inputs"]:
        name = item["recording"]

        sequence = [
            r["phone"]
            for r in item["lexical_sequence"]
        ]

        record,starts,ends,labels = baseline(
            src,name
        )

        reference = refs[name]

        dt = record["frame_period_seconds"]

        origin = (
            record["first_frame_center_seconds"]
            -dt/2
        )

        base = occurrence_metrics(
            starts,ends,
            reference["lexical_references"],
            origin,dt,sequence
        )

        base_index = {
            r["occurrence"]:r
            for r in base
        }

        for r in base:
            r["recording"] = name

        all_rows["baseline"].extend(base)

        structural["baseline"].append(
            structure(
                labels,record,reference
            )
        )

        for profile in PROFILES:
            path = (
                OUT/"private-repair-paths"
                /f"{name}-{profile}.npz"
            )

            with np.load(
                path,allow_pickle=False
            ) as data:
                a = data["starts"].copy()
                b = data["ends"].copy()
                y = data["frame_labels"].copy()
                mutable = data["mutable"].copy()

            rows = occurrence_metrics(
                a,b,
                reference["lexical_references"],
                origin,dt,sequence
            )

            for r in rows:
                i = r["occurrence"]-1

                old = base_index[i+1]

                r["recording"] = name

                r["changed"] = bool(
                    a[i]!=starts[i]
                    or b[i]!=ends[i]
                )

                r["mutable"] = bool(mutable[i])

                r["recovered"] = (
                    not old["joint_success"]
                    and r["joint_success"]
                )

                r["regressed"] = (
                    old["joint_success"]
                    and not r["joint_success"]
                )

                r["severe_recovered"] = (
                    old["severe"]
                    and not r["severe"]
                )

                r["new_severe_failure"] = (
                    not old["severe"]
                    and r["severe"]
                )

                require(
                    r["mutable"] or not r["changed"],
                    "Unexpected outside-region change"
                )

            all_rows[profile].extend(rows)

            structural[profile].append(
                structure(y,record,reference)
            )

    for profile,rows in all_rows.items():
        require(
            len(rows)==1846,
            "Scored occurrence count mismatch"
        )

    original = summarize(
        all_rows["baseline"]
    )

    previous = read(
        src["package19"]/"results.json"
    )["overall"][BASE]

    for field in (
        "entry","exit","duration"
    ):
        require(
            abs(
                original[field]["mae_ms"]
                -previous[field]["mae_ms"]
            )<=1e-6,
            "Baseline aggregate reproduction failed"
        )

    require(
        original["one_frame_occurrences"]==139
        and original["severe_failures_500ms"]==61,
        "Baseline diagnostic reproduction failed"
    )

    aggregate = {
        "overall":{},
        "sustained_vowels":{},
        "repeated_adjacent_phones":{},
        "by_recording":{},
        "by_phone":{},
        "paired_changes":{},
        "structural_occupancy":{}
    }

    for profile,rows in all_rows.items():
        aggregate["overall"][profile] = (
            summarize(rows)
        )

        aggregate["sustained_vowels"][profile] = (
            summarize([
                r for r in rows
                if r["sustained_vowel"]
            ])
        )

        require(
            aggregate["sustained_vowels"][
                profile
            ]["occurrences"]==87,
            "Sustained cohort mismatch"
        )

        aggregate[
            "repeated_adjacent_phones"
        ][profile] = summarize([
            r for r in rows
            if r["repeated_adjacent_phone"]
        ])

        for key in (
            "recording","phone"
        ):
            aggregate["by_"+key][profile] = {
                value:summarize([
                    r for r in rows
                    if r[key]==value
                ])
                for value in sorted({
                    r[key] for r in rows
                })
            }

        metrics = structural[profile]

        total = {
            k:sum(r[k] for r in metrics)
            for k in metrics[0]
        }

        def ratio(a,b):
            return 100*a/b if b else None

        total["silence_precision_percent"] = ratio(
            total["true_silence_frames"],
            total["true_silence_frames"]
            +total["false_silence_frames"]
        )

        total["silence_recall_percent"] = ratio(
            total["true_silence_frames"],
            total["true_silence_frames"]
            +total["false_lexical_frames"]
        )

        aggregate[
            "structural_occupancy"
        ][profile] = total

        if profile=="baseline":
            continue

        recovered = sum(
            r["recovered"] for r in rows
        )

        regressed = sum(
            r["regressed"] for r in rows
        )

        aggregate["paired_changes"][profile] = {
            "mutable_scored_occurrences":
                sum(r["mutable"] for r in rows),
            "changed_scored_occurrences":
                sum(r["changed"] for r in rows),
            "recovered_joint_failures":recovered,
            "new_joint_failures":regressed,
            "net_joint_successes":
                recovered-regressed,
            "recovered_severe_failures":sum(
                r["severe_recovered"]
                for r in rows
            ),
            "new_severe_failures":sum(
                r["new_severe_failure"]
                for r in rows
            ),
            "outside_region_changes":0
        }

    require(
        aggregate["paired_changes"][
            "local_acoustic_control"
        ]["changed_scored_occurrences"]==0,
        "Acoustic control changed frozen baseline"
    )

    require(
        aggregate["structural_occupancy"][
            "baseline"
        ]["false_silence_frames"]==162,
        "Baseline structural scoring mismatch"
    )

    require(
        aggregate["structural_occupancy"][
            "baseline"
        ]["false_lexical_frames"]==3491,
        "Baseline silence scoring mismatch"
    )

    combined = {
        (r["recording"],r["occurrence"]):r
        for r in all_rows["combined_repair"]
    }

    control = aggregate[
        "structural_occupancy"
    ]["combined_repair"]

    require(
        control["false_silence_frames"]==648
        and control["false_lexical_frames"]==3425,
        "Combined structural control mismatch"
    )

    require(
        aggregate["paired_changes"]["combined_repair"][
            "net_joint_successes"
        ]==55,
        "Combined timing control mismatch"
    )

    aggregate["paired_vs_combined"] = {}

    for profile in PROFILES:
        if profile in (
            "local_acoustic_control",
            "combined_repair"
        ):
            continue

        recovered = regressed = 0
        severe_recovered = severe_regressed = 0

        for row in all_rows[profile]:
            old = combined[
                (row["recording"],row["occurrence"])
            ]

            recovered += int(
                not old["joint_success"]
                and row["joint_success"]
            )

            regressed += int(
                old["joint_success"]
                and not row["joint_success"]
            )

            severe_recovered += int(
                old["severe"] and not row["severe"]
            )

            severe_regressed += int(
                not old["severe"] and row["severe"]
            )

        structural = aggregate[
            "structural_occupancy"
        ][profile]

        aggregate["paired_vs_combined"][profile] = {
            "recovered_joint_failures":recovered,
            "new_joint_failures":regressed,
            "net_joint_successes":recovered-regressed,
            "recovered_severe_failures":severe_recovered,
            "new_severe_failures":severe_regressed,
            "false_silence_frame_reduction":
                control["false_silence_frames"]
                -structural["false_silence_frames"],
            "false_lexical_frame_reduction":
                control["false_lexical_frames"]
                -structural["false_lexical_frames"]
        }

    save(
        "private-scored-repair-metrics.json",
        all_rows
    )

    save(
        "natural-repair-summary.json",
        aggregate
    )

    return aggregate

def main():
    started = time.monotonic()

    save("results.json",RESULT)

    q = read(
        OUT/"private-qualification.json"
    )

    require(
        q["complete"]
        and q["oracle_comparisons"]==216
        and q["maximum_oracle_residual"]==0
        and q["local_optimality_comparisons"]==20,
        "Repair qualification incomplete"
    )

    verified(
        OUT/"local_repair.py",
        q["local_repair_sha256"]
    )

    verified(
        OUT/"qualify.py",
        q["qualification_sha256"]
    )

    save("decoder-qualification.json",{
        "oracle_comparisons":216,
        "feasible_cases":162,
        "impossible_cases":54,
        "maximum_oracle_residual":0,
        "baseline_equivalence":6,
        "local_optimality_comparisons":20,
        "maximum_local_objective_residual":
            q["maximum_local_objective_residual"],
        "entry_bonus_control_passed":True,
        "minimum_occupancy_control_passed":True,
        "maximum_qualified_window_frames":24000,
        "maximum_qualified_window_occurrences":48,
        "local_repair_sha256":
            q["local_repair_sha256"],
        "qualification_sha256":
            q["qualification_sha256"]
    })

    save("repair-protocol.json",{
        "baseline":"GNB-SING-19A-3",
        "diagnostic_source":"GNB-SING-19B-1",
        "source_profile":BASE,
        "profiles":list(PROFILES),
        "selection_flag":
            "collapse_or_ctc_disagreement",
        "context_occurrences_each_side":1,
        "merge_overlapping_or_touching_regions":True,
        "fixed_outside_intervals":True,
        "maximum_window_frames":24000,
        "maximum_window_occurrences":48,
        "oversized_windows":
            "Skip; preserve original predictions",
        "minimum_constraint":
            "Two frames for originally single-frame "
            "occurrences in selected regions only",
        "maximum_phone_duration":None,
        "silence_diagnostic_source":"GNB-SING-19C-1",
        "silence_penalty_profiles":{
            "local_acoustic_control":"zero",
            "combined_repair":"zero",
            "constant_preservation":
                "1.0 per original lexical frame",
            "acoustic_preservation":
                "positive original phone-to-silence margin",
            "strong_acoustic_preservation":
                "2.0 times positive original phone-to-silence margin"
        },
        "penalty_applied_to":"silence emission only",
        "original_silence_penalized":False,
        "lexical_emissions_modified":False,
        "penalty_fitting":False,
        "entry_bonus_source":"alternate_acoustic",
        "entry_bonus_weight":1.0,
        "entry_bonus_floor_relative_to_peak":1e-6,
        "entry_bonus_projection":
            "Linear interpolation of frozen event mass",
        "entry_bonus_semantics":
            "Relative log transition preference; "
            "not calibrated physical-boundary probability",
        "acoustic_control":
            "Exact local objective verification; "
            "retain original path on ties",
        "infeasible_constraints":
            "Preserve original region and report",
        "primary_clock":"Native SOFA frame edges",
        "reference_access_before_freeze":False,
        "parameter_fitting":False,
        "production_changes":False
    })

    src = sources()

    RESULT["citation"] = src["citation"]

    controller = (
        Path.home()/"AgentShared/gpu/controller.py"
    )

    verified(
        controller,
        "0904f0da6baf6ffce6c0241c5d9f043"
        "64d723133e823317a0fc6887d6195ac2f"
    )

    run = subprocess.run([
        "/usr/bin/python3",
        str(controller),
        "--evidence-root",
        str(OUT/"private-controller"),
        "--",
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--gpu-worker"
    ])

    RESULT["gpu_controller_exit_code"] = (
        run.returncode
    )

    require(
        run.returncode==0,
        "Guarded repair execution failed"
    )

    RESULT["gpu_used"] = True

    freeze_sha = sha(
        OUT/"prediction-freeze.json"
    )

    metrics = score()

    require(
        sha(OUT/"prediction-freeze.json")
        ==freeze_sha,
        "Prediction freeze modified"
    )

    RESULT.update({
        "complete":True,
        "recordings":4,
        "candidate_paths":20,
        "combined_control_exactly_reproduced":True,
        "paired_vs_combined":metrics["paired_vs_combined"],
        "scored_occurrences_per_profile":1846,
        "overall":metrics["overall"],
        "sustained_vowels":
            metrics["sustained_vowels"],
        "repeated_adjacent_phones":
            metrics["repeated_adjacent_phones"],
        "paired_changes":
            metrics["paired_changes"],
        "structural_occupancy":
            metrics["structural_occupancy"],
        "repair_regions":read(
            OUT/"repair-region-summary.json"
        ),
        "elapsed_seconds":
            time.monotonic()-started,
        "limitations":[
            "Previously exposed development corpus.",
            "Diagnostic region selection is imperfect.",
            "Fixed neighbouring boundaries may contain errors.",
            "CTC entry bonus is not calibrated physical timing.",
            "Unit bonus weight is exploratory.",
            "Silence preservation penalties are exploratory.",
            "Baseline lexical occupancy is not ground truth.",
            "Preservation may retain original false lexical frames.",
            "Two-frame minimum is not a phonetic duration model.",
            "Oversized or infeasible windows retain baseline.",
            "No production promotion or independent holdout claim."
        ]
    })

    save("results.json",RESULT)

    save("status.json",{
        "scientific_status":"executed"
    })

    print(
        json.dumps(RESULT,indent=2),
        flush=True
    )

if __name__=="__main__":
    if "--gpu-worker" in sys.argv:
        gpu_worker()

    else:
        try:
            main()

        except BaseException as exc:
            RESULT["complete"] = False

            RESULT["error_type"] = (
                type(exc).__name__
            )

            save("results.json",RESULT)

            save("status.json",{
                "scientific_status":"failed"
            })

            (OUT/"private-error.log").write_text(
                traceback.format_exc()
            )

            raise
