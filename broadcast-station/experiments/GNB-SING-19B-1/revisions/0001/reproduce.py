import hashlib
import json
import time
import traceback

from pathlib import Path

import numpy as np

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

PROFILE = "sofa_occupancy_silence"

EXPECTED = (
    "JLEE_05",
    "JTAN_07",
    "KENN_04",
    "MCUR_10"
)

RESULT = {
    "experiment":"GNB-SING-19B-1",
    "revision":1,
    "complete":False,
    "diagnostic_only":True,
    "new_acoustic_inference":False,
    "new_decoder_execution":False,
    "prediction_changes":False,
    "fitted_thresholds":False,
    "fitted_offsets":False,
    "fitted_fusion_weights":False,
    "production_changes":False,
    "gpu_required":False,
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

    receipt = read(
        j/"finalization.json"
    )

    require(
        receipt["academic"]=="verified"
        and receipt["publication"]=="published_verified"
        and receipt["outcome"]=="executed",
        "Unverified parent experiment"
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

    local17 = private("GNB-SING-17D")
    local18 = private("GNB-SING-18A")
    local18b = private("GNB-SING-18B-3")
    local19 = private("GNB-SING-19A-3")

    pilot = read(
        p17/"natural-pilot-freeze.json"
    )

    acoustic = read(
        p18/"emission-freeze.json"
    )

    posterior = read(
        p18b/"prediction-freeze.json"
    )

    occupancy = read(
        p19/"prediction-freeze.json"
    )

    require(
        pilot["lexical_occurrences"]==1852
        and pilot["eligible_lexical_occurrences"]==1846,
        "Natural target cohort changed"
    )

    inputs = read(verified(
        local17/"private-inference-inputs.json",
        pilot["private_inference_manifest_sha256"]
    ))

    mapping = read(verified(
        p17/"natural-phone-mapping.json",
        pilot["phonetic_mapping_sha256"]
    ))

    emission_inventory = {
        r["recording"]:r
        for r in read(verified(
            p18/"sofa-emission-inventory.json",
            acoustic["sofa_inventory_sha256"]
        ))
    }

    posterior_inventory = {
        (r["recording"],r["profile"]):r
        for r in read(verified(
            p18b/"posterior-inventory.json",
            posterior["inventory_sha256"]
        ))
    }

    occupancy_inventory = {
        (r["recording"],r["profile"]):r
        for r in read(verified(
            p19/"occupancy-inventory.json",
            occupancy["inventory_sha256"]
        ))
    }

    require(
        len(posterior_inventory)==16,
        "Incomplete CTC posterior inventory"
    )

    require(
        len(occupancy_inventory)==12,
        "Incomplete occupancy inventory"
    )

    require(
        tuple(
            r["recording"] for r in inputs
        )==EXPECTED,
        "Recording cohort changed"
    )

    RESULT["citation"] = read(
        p17/"results.json"
    )["citation"]

    return {
        "inputs":inputs,
        "mapping":mapping,
        "emissions":emission_inventory,
        "posteriors":posterior_inventory,
        "occupancy":occupancy_inventory,
        "local17":local17,
        "local18":local18,
        "local18b":local18b,
        "local19":local19,
        "pilot":pilot,
        "package19":p19
    }

def posterior_features(
    pmf,clock,boundary
):
    total = float(pmf.sum())

    require(
        total>0
        and np.isfinite(total),
        "Invalid frozen posterior"
    )

    p = pmf/total

    cdf = np.cumsum(p)
    cdf[-1] = 1.0

    def quantile(q):
        k = int(
            np.searchsorted(
                cdf,q,side="left"
            )
        )

        return float(
            clock[min(k,len(clock)-1)]
        )

    median = quantile(.5)

    return {
        "median_seconds":median,
        "disagreement_ms":
            1000*abs(median-boundary),
        "mass_within_100ms":
            float(
                p[
                    np.abs(clock-boundary)<=.1
                ].sum()
            ),
        "central_90_width_ms":
            1000*(quantile(.95)-quantile(.05))
    }

def extract_features():
    src = sources()

    rows = []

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

        occ = src["occupancy"][
            (name,PROFILE)
        ]

        acoustic = src["emissions"][name]

        require(
            occ["source_emission_sha256"]
            ==acoustic["emission_sha256"],
            "Occupancy acoustic provenance mismatch"
        )

        path = verified(
            src["local19"]
            /"private-occupancy-paths"
            /f"{name}-{PROFILE}.npz",
            occ["path_sha256"]
        )

        with np.load(
            path,allow_pickle=False
        ) as data:
            starts = data["starts"].copy()
            ends = data["ends"].copy()
            labels = data["frame_labels"].copy()

        raw_path = verified(
            src["local18"]
            /"private-sofa-emissions"
            /(name+".npz"),
            acoustic["emission_sha256"]
        )

        with np.load(
            raw_path,
            allow_pickle=False
        ) as data:
            logits = data[
                "frame_logits"
            ].astype(np.float64)

        require(
            logits.shape==(occ["frames"],40),
            "Unexpected acoustic dimensions"
        )

        require(
            np.isfinite(logits).all(),
            "Invalid frozen acoustic scores"
        )

        require(
            len(starts)==len(ends)==len(sequence),
            "Occurrence identity mismatch"
        )

        require(
            (ends>starts).all(),
            "Missing lexical occupancy"
        )

        require(
            (starts[1:]>=ends[:-1]).all(),
            "Overlapping lexical occupancy"
        )

        best = np.argmax(
            logits,axis=1
        )

        dt = occ["frame_period_seconds"]
        center = occ[
            "first_frame_center_seconds"
        ]

        edge_origin = center-dt/2

        # Use the same CTC frame-center convention
        # as the frozen 18B-3 scoring protocol.

        engine_data = {}

        for engine in (
            "sofa_acoustic",
            "alternate_acoustic"
        ):
            record = src["posteriors"][
                (name,engine)
            ]

            path = verified(
                src["local18b"]
                /"private-posteriors"
                /f"{name}-{engine}.npz",
                record["posterior_sha256"]
            )

            with np.load(
                path,
                allow_pickle=False
            ) as data:
                entry = data["entry"].copy()

            require(
                entry.shape==(
                    len(sequence),
                    record["frames"]+1
                ),
                "CTC occurrence identity mismatch"
            )

            clock = (
                record["first_frame_center_seconds"]
                +np.arange(
                    record["frames"]+1
                )*record["frame_period_seconds"]
            )

            engine_data[engine] = (
                entry,clock
            )

        recording_rows = []

        for i,phone in enumerate(sequence):
            a = int(starts[i])
            b = int(ends[i])

            pstart = edge_origin+a*dt

            scores = logits[a:b]

            label = target[i]

            target_scores = scores[:,label]

            competitors = scores.copy()
            competitors[:,label] = -np.inf

            margin = (
                target_scores
                -competitors.max(axis=1)
            )

            ctc = {}

            for engine,(entry,clock) in (
                engine_data.items()
            ):
                ctc[engine] = posterior_features(
                    entry[i],clock,pstart
                )

            row = {
                "recording":name,
                "occurrence":
                    item["lexical_sequence"][i][
                        "occurrence"
                    ],
                "phone":phone,
                "predicted_frames":b-a,
                "predicted_duration_ms":
                    1000*(b-a)*dt,
                "target_top1_fraction":
                    float(
                        (
                            best[a:b]==label
                        ).mean()
                    ),
                "mean_target_logit_margin":
                    float(margin.mean()),
                "negative_margin_fraction":
                    float((margin<0).mean()),
                "silence_top1_fraction":
                    float(
                        (best[a:b]==0).mean()
                    ),
                "previous_nonlexical_gap_ms":(
                    1000*(
                        a-int(ends[i-1])
                    )*dt
                    if i else 1000*a*dt
                ),
                "next_nonlexical_gap_ms":(
                    1000*(
                        int(starts[i+1])-b
                    )*dt
                    if i+1<len(sequence)
                    else 1000*(len(labels)-b)*dt
                ),
                "repeated_adjacent_phone":(
                    (
                        i>0
                        and sequence[i-1]==phone
                    )
                    or (
                        i+1<len(sequence)
                        and sequence[i+1]==phone
                    )
                ),
                "ctc":ctc,
                "ctc_engine_disagreement_ms":
                    1000*abs(
                        ctc["sofa_acoustic"][
                            "median_seconds"
                        ]
                        -ctc["alternate_acoustic"][
                            "median_seconds"
                        ]
                    )
            }

            # Fixed diagnostic conditions, not fitted
            # operating thresholds or repair rules.

            row["flags"] = {
                "single_frame":
                    b-a==1,
                "at_most_10ms":
                    row["predicted_duration_ms"]<=10,
                "at_most_25ms":
                    row["predicted_duration_ms"]<=25,
                "target_top1_below_half":
                    row["target_top1_fraction"]<.5,
                "negative_mean_margin":
                    row["mean_target_logit_margin"]<0,
                "sofa_ctc_disagreement_100ms":
                    ctc["sofa_acoustic"][
                        "disagreement_ms"
                    ]>100,
                "alternate_ctc_disagreement_100ms":
                    ctc["alternate_acoustic"][
                        "disagreement_ms"
                    ]>100,
                "both_ctc_disagree_100ms":
                    all(
                        d["disagreement_ms"]>100
                        for d in ctc.values()
                    ),
                "ctc_engines_disagree_100ms":
                    row["ctc_engine_disagreement_ms"]>100,
                "alternate_ctc_low_boundary_mass":
                    ctc["alternate_acoustic"][
                        "mass_within_100ms"
                    ]<.1,
                "sofa_ctc_low_boundary_mass":
                    ctc["sofa_acoustic"][
                        "mass_within_100ms"
                    ]<.1
            }

            recording_rows.append(row)

        # Determine neighbouring single-frame collapse
        # using predictions only.

        for i,row in enumerate(recording_rows):
            neighbors = (
                recording_rows[max(0,i-1):i]
                +recording_rows[i+1:i+2]
            )

            row["flags"][
                "adjacent_single_frame"
            ] = any(
                x["flags"]["single_frame"]
                for x in neighbors
            )

            row["flags"][
                "collapse_or_ctc_disagreement"
            ] = (
                row["flags"]["single_frame"]
                or row["flags"][
                    "both_ctc_disagree_100ms"
                ]
            )

        rows.extend(recording_rows)

        del engine_data,logits

        print(
            name,
            len(recording_rows),
            "reference-free features extracted",
            flush=True
        )

    require(
        len(rows)==1852,
        "Incomplete feature inventory"
    )

    save(
        "private-diagnostic-features.json",
        rows
    )

    save("diagnostic-freeze.json",{
        "features_sha256":
            sha(
                OUT/
                "private-diagnostic-features.json"
            ),
        "protocol_sha256":
            sha(OUT/"diagnostic-protocol.json"),
        "occurrences":1852,
        "recordings":4,
        "reference_metrics_opened":False,
        "predictions_changed":False
    })

    print(
        "=== REFERENCE-FREE DIAGNOSTICS FROZEN ===",
        flush=True
    )

def detection(rows,flag,outcome):
    predicted = np.asarray([
        r["flags"][flag]
        for r in rows
    ],dtype=bool)

    actual = np.asarray([
        r["outcomes"][outcome]
        for r in rows
    ],dtype=bool)

    tp = int(
        (predicted & actual).sum()
    )

    fp = int(
        (predicted & ~actual).sum()
    )

    tn = int(
        (~predicted & ~actual).sum()
    )

    fn = int(
        (~predicted & actual).sum()
    )

    def ratio(a,b):
        return a/b if b else None

    return {
        "occurrences":len(rows),
        "flagged":tp+fp,
        "actual_failures":tp+fn,
        "true_positive":tp,
        "false_positive":fp,
        "true_negative":tn,
        "false_negative":fn,
        "flag_rate":
            ratio(tp+fp,len(rows)),
        "precision":
            ratio(tp,tp+fp),
        "recall":
            ratio(tp,tp+fn),
        "specificity":
            ratio(tn,tn+fp),
        "negative_predictive_value":
            ratio(tn,tn+fn),
        "f1":
            ratio(2*tp,2*tp+fp+fn)
    }

def summarize(rows):
    if not rows:
        return None

    return {
        "occurrences":len(rows),
        "single_frame_occurrences":
            sum(
                r["flags"]["single_frame"]
                for r in rows
            ),
        "joint_failures_100ms":
            sum(
                r["outcomes"]["joint_failure_100ms"]
                for r in rows
            ),
        "severe_failures_500ms":
            sum(
                r["outcomes"]["severe_failure_500ms"]
                for r in rows
            ),
        "entry_mae_ms":
            float(np.mean([
                abs(r["entry_error_ms"])
                for r in rows
            ])),
        "exit_mae_ms":
            float(np.mean([
                abs(r["exit_error_ms"])
                for r in rows
            ])),
        "duration_mae_ms":
            float(np.mean([
                abs(r["duration_error_ms"])
                for r in rows
            ]))
    }

def score():
    src = sources()

    freeze = read(
        OUT/"diagnostic-freeze.json"
    )

    require(
        freeze["occurrences"]==1852
        and not freeze["reference_metrics_opened"],
        "Invalid diagnostic freeze"
    )

    features = read(verified(
        OUT/"private-diagnostic-features.json",
        freeze["features_sha256"]
    ))

    verified(
        OUT/"diagnostic-protocol.json",
        freeze["protocol_sha256"]
    )

    # First access to reference-derived scoring
    # outcomes in this diagnostic.

    scoring_path = (
        src["local19"]
        /"private-occurrence-metrics.json"
    )

    metrics_sha = sha(scoring_path)

    metrics = [
        r for r in read(scoring_path)
        if r["profile"]==PROFILE
    ]

    require(
        len(metrics)==1846,
        "Parent scoring cohort changed"
    )

    index = {
        (
            r["recording"],
            r["occurrence"]
        ):r
        for r in metrics
    }

    require(
        len(index)==1846,
        "Duplicate scoring identity"
    )

    # Independently reproduce parent scoring
    # from the frozen occupancy intervals and
    # authoritative parent references.
    #
    # The private metrics file was not a public
    # manifest member, so verify its contents
    # rather than claiming a prior immutable hash.

    references = read(verified(
        src["local17"]
        /"private-scoring-references.json",
        src["pilot"][
            "private_reference_manifest_sha256"
        ]
    ))

    ref_index = {
        (
            recording["recording"],
            r["occurrence"]
        ):r
        for recording in references
        for r in recording["lexical_references"]
        if r["scoring_eligible"]
    }

    require(
        set(ref_index)==set(index),
        "Parent scoring mask mismatch"
    )

    for name in EXPECTED:
        occ = src["occupancy"][
            (name,PROFILE)
        ]

        path = verified(
            src["local19"]
            /"private-occupancy-paths"
            /f"{name}-{PROFILE}.npz",
            occ["path_sha256"]
        )

        with np.load(
            path,allow_pickle=False
        ) as data:
            starts = data["starts"].copy()
            ends = data["ends"].copy()

        dt = occ["frame_period_seconds"]

        origin = (
            occ["first_frame_center_seconds"]
            -dt/2
        )

        for key,r in index.items():
            if key[0]!=name:
                continue

            reference = ref_index[key]

            i = key[1]-1

            start = float(
                reference["start_seconds"]
            )

            end = float(
                reference["end_seconds"]
            )

            pstart = origin+int(starts[i])*dt
            pend = origin+int(ends[i])*dt

            expected = {
                "entry_error_ms":
                    1000*(pstart-start),
                "exit_error_ms":
                    1000*(pend-end),
                "duration_error_ms":
                    1000*((pend-pstart)-(end-start))
            }

            for field,value in expected.items():
                require(
                    abs(r[field]-value)<=1e-6,
                    "Parent private scoring mismatch"
                )

            require(
                r["predicted_frames"]
                ==int(ends[i]-starts[i]),
                "Parent duration identity mismatch"
            )

    rows = []

    for feature in features:
        key = (
            feature["recording"],
            feature["occurrence"]
        )

        if key not in index:
            continue

        metric = index[key]

        require(
            metric["phone"]==feature["phone"],
            "Diagnostic occurrence mismatch"
        )

        require(
            metric["predicted_frames"]
            ==feature["predicted_frames"],
            "Diagnostic duration mismatch"
        )

        row = dict(feature)

        for field in (
            "entry_error_ms",
            "exit_error_ms",
            "duration_error_ms",
            "sustained_vowel"
        ):
            row[field] = metric[field]

        entry = abs(row["entry_error_ms"])
        exit = abs(row["exit_error_ms"])
        duration = abs(row["duration_error_ms"])

        row["outcomes"] = {
            "entry_failure_100ms":
                entry>100,
            "exit_failure_100ms":
                exit>100,
            "joint_failure_100ms":
                entry>100 or exit>100,
            "duration_failure_100ms":
                duration>100,
            "severe_failure_500ms":
                entry>500 or exit>500,
            "extreme_failure_1000ms":
                entry>1000 or exit>1000
        }

        rows.append(row)

    require(
        len(rows)==1846,
        "Diagnostic scoring count mismatch"
    )

    baseline = summarize(rows)

    parent = read(
        src["package19"]/"results.json"
    )["overall"][PROFILE]

    for field,kind in (
        ("entry_mae_ms","entry"),
        ("exit_mae_ms","exit"),
        ("duration_mae_ms","duration")
    ):
        require(
            abs(
                baseline[field]
                -parent[kind]["mae_ms"]
            )<=1e-6,
            "Published aggregate reproduction failed"
        )

    require(
        baseline["single_frame_occurrences"]==139,
        "Single-frame baseline changed"
    )

    flags = sorted(
        rows[0]["flags"]
    )

    outcomes = sorted(
        rows[0]["outcomes"]
    )

    detection_table = {
        flag:{
            outcome:detection(
                rows,flag,outcome
            )
            for outcome in outcomes
        }
        for flag in flags
    }

    sustained = [
        r for r in rows
        if r["sustained_vowel"]
    ]

    require(
        len(sustained)==87,
        "Sustained vowel cohort changed"
    )

    single = [
        r for r in rows
        if r["flags"]["single_frame"]
    ]

    severe = [
        r for r in rows
        if r["outcomes"]["severe_failure_500ms"]
    ]

    # Determine whether failures cluster across
    # adjacent lexical occurrences, not merely
    # among occurrences with similar phone labels.

    clusters = []

    for name in EXPECTED:
        current = []

        ordered = sorted(
            [
                r for r in rows
                if r["recording"]==name
            ],
            key=lambda r:r["occurrence"]
        )

        for row in ordered:
            failed = row["outcomes"][
                "joint_failure_100ms"
            ]

            adjacent = (
                not current
                or row["occurrence"]
                ==current[-1]["occurrence"]+1
            )

            if current and (
                not failed or not adjacent
            ):
                clusters.append(current)
                current = []

            if failed:
                current.append(row)

        if current:
            clusters.append(current)

    lengths = [
        len(c) for c in clusters
    ]

    # Aggregate only: do not publish ordered
    # occurrence identities or timestamps.

    cluster_summary = {
        "clusters":len(clusters),
        "failed_occurrences":sum(lengths),
        "isolated_failures":
            sum(n==1 for n in lengths),
        "failures_in_multiphone_clusters":
            sum(n for n in lengths if n>1),
        "maximum_cluster_length":
            max(lengths,default=0),
        "clusters_of_at_least_five":
            sum(n>=5 for n in lengths)
    }

    require(
        cluster_summary["failed_occurrences"]
        ==baseline["joint_failures_100ms"],
        "Failure cluster accounting mismatch"
    )

    result = {
        "baseline":baseline,
        "single_frame_subset":
            summarize(single),
        "non_single_frame_subset":
            summarize([
                r for r in rows
                if not r["flags"]["single_frame"]
            ]),
        "severe_failure_subset":
            summarize(severe),
        "sustained_vowels":
            summarize(sustained),
        "sustained_vowel_single_frame_subset":
            summarize([
                r for r in sustained
                if r["flags"]["single_frame"]
            ]),
        "failure_clusters":
            cluster_summary,
        "diagnostic_detection":
            detection_table,
        "sustained_vowel_detection":{
            flag:detection(
                sustained,
                flag,
                "joint_failure_100ms"
            )
            for flag in flags
        },
        "by_recording":{
            name:summarize([
                r for r in rows
                if r["recording"]==name
            ])
            for name in EXPECTED
        },
        "by_phone":{
            phone:summarize([
                r for r in rows
                if r["phone"]==phone
            ])
            for phone in sorted({
                r["phone"] for r in rows
            })
        },
        "parent_private_metrics_reproduced":True,
        "parent_private_metrics_sha256":
            metrics_sha
    }

    save(
        "private-scored-diagnostics.json",
        rows
    )

    save(
        "diagnostic-summary.json",
        result
    )

    return result

def main():
    started = time.monotonic()

    save("results.json",RESULT)

    save("diagnostic-protocol.json",{
        "source_profile":PROFILE,
        "diagnostic_only":True,
        "feature_generation":
            "Frozen predictions and acoustic evidence",
        "fixed_duration_flags_ms":[10,25],
        "fixed_ctc_disagreement_ms":100,
        "fixed_ctc_local_mass_threshold":.1,
        "fixed_top1_fraction_threshold":.5,
        "evaluation_error_tolerances_ms":[
            100,500,1000
        ],
        "threshold_selection":
            "Prespecified exploratory diagnostic conditions",
        "reference_metrics_access_before_freeze":
            False,
        "threshold_fitting":False,
        "prediction_changes":False,
        "ctc_semantics":
            "Event evidence, not physical occupancy",
        "engine_independence":
            "Alternate model distinct; SOFA CTC and "
            "SOFA frame emissions share an acoustic model",
        "calibration_claimed":False,
        "repair_policy_selected":False,
        "new_inference":False
    })

    extract_features()

    freeze_sha = sha(
        OUT/"diagnostic-freeze.json"
    )

    metrics = score()

    require(
        sha(
            OUT/"diagnostic-freeze.json"
        )==freeze_sha,
        "Diagnostic freeze changed"
    )

    RESULT.update({
        "complete":True,
        "recordings":4,
        "frozen_feature_occurrences":1852,
        "scored_occurrences":1846,
        "baseline":metrics["baseline"],
        "single_frame_subset":
            metrics["single_frame_subset"],
        "non_single_frame_subset":
            metrics["non_single_frame_subset"],
        "sustained_vowels":
            metrics["sustained_vowels"],
        "sustained_vowel_single_frame_subset":
            metrics[
                "sustained_vowel_single_frame_subset"
            ],
        "failure_clusters":
            metrics["failure_clusters"],
        "joint_failure_detection":{
            flag:row["joint_failure_100ms"]
            for flag,row in metrics[
                "diagnostic_detection"
            ].items()
        },
        "severe_failure_detection":{
            flag:row["severe_failure_500ms"]
            for flag,row in metrics[
                "diagnostic_detection"
            ].items()
        },
        "parent_private_metrics_reproduced":True,
        "elapsed_seconds":
            time.monotonic()-started,
        "limitations":[
            "Exploratory diagnostics on exposed development data.",
            "Flags are not validated confidence or repair policies.",
            "SOFA frame and SOFA CTC outputs share model provenance.",
            "CTC disagreement does not establish physical-boundary error.",
            "Adjacent error clustering does not establish causal mechanism.",
            "No new decoder or corrected predictions."
        ]
    })

    save("results.json",RESULT)

    save("status.json",{
        "scientific_status":"executed"
    })

    print(json.dumps(
        RESULT,indent=2
    ))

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
