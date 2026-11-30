import hashlib
import json
import runpy
import time
import traceback

from pathlib import Path

import numpy as np

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

PROFILES = (
    "local_acoustic_control",
    "alternate_ctc_assisted",
    "local_minimum_occupancy",
    "combined_repair"
)

RESULT = {
    "experiment":"GNB-SING-19C-1",
    "revision":1,
    "complete":False,
    "diagnostic_only":True,
    "gpu_required":False,
    "new_acoustic_inference":False,
    "new_decoder_execution":False,
    "prediction_changes":False,
    "fitted_thresholds":False,
    "production_changes":False,
    "research_only_corpus":True,
    "benchmark_class":
        "Previously exposed natural development corpus",
    "ai_assistance":"ChatGPT"
}

def read(path):
    return json.loads(Path(path).read_text())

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

def require(ok,message):
    if not ok:
        raise RuntimeError(message)

def verified(path,digest):
    require(
        sha(path)==digest,
        "Checksum mismatch: "+Path(path).name
    )

    return path

def parent():
    j = (
        ROOT/"experiment-journals"
        /"broadcast-station--GNB-SING-19B-3--1"
    )

    receipt = read(j/"finalization.json")

    require(
        receipt["commit"]==
            "473ad7099c2f9b3061c8e0c7ba274749bd9b08a8"
        and receipt["academic"]=="verified"
        and receipt["publication"]=="published_verified"
        and receipt["outcome"]=="executed",
        "Unverified repair parent"
    )

    p = j/"package"

    for row in read(p/"manifest.json")["files"]:
        verified(
            p/row["path"],
            row["sha256"]
        )

    # Import the exact registered implementation
    # without executing its main function.

    module = runpy.run_path(
        str(p/"reproduce.py"),
        run_name="registered_repair_parent"
    )

    src = module["sources"]()

    local = Path(
        read(j/"registration.json")["evidence_root"]
    )

    freeze = read(p/"prediction-freeze.json")

    inventory = read(verified(
        p/"repair-inventory.json",
        freeze["inventory_sha256"]
    ))

    require(
        len(inventory)==16
        and freeze["paths"]==16
        and not freeze["reference_timestamps_opened"],
        "Incomplete repair freeze"
    )

    index = {
        (r["recording"],r["profile"]):r
        for r in inventory
    }

    require(
        len(index)==16,
        "Duplicate repair predictions"
    )

    return module,src,p,local,index

def run_lengths(mask):
    edges = np.diff(
        np.r_[False,mask,False].astype(np.int8)
    )

    return (
        np.flatnonzero(edges==-1)
        -np.flatnonzero(edges==1)
    )

def quantiles(values):
    if not len(values):
        return None

    return {
        "mean":float(np.mean(values)),
        "median":float(np.median(values)),
        "p05":float(np.percentile(values,5)),
        "p95":float(np.percentile(values,95))
    }

def extract():
    module,src,p,local,index = parent()

    directory = OUT/"private-silence-features"
    directory.mkdir()

    inventory = []

    for item in src["inputs"]:
        name = item["recording"]

        record,bs,be,base = module["baseline"](
            src,name
        )

        T = len(base)
        N = len(bs)

        dt = record["frame_period_seconds"]

        origin = (
            record["first_frame_center_seconds"]
            -dt/2
        )

        source = src["emissions"][name]

        path = verified(
            src["local18"]
            /"private-sofa-emissions"
            /f"{name}.npz",
            source["emission_sha256"]
        )

        with np.load(
            path,allow_pickle=False
        ) as z:
            logits = z[
                "frame_logits"
            ].astype(np.float64)

        require(
            logits.shape==(T,40)
            and np.isfinite(logits).all(),
            "Invalid acoustic evidence"
        )

        # Map every original lexical frame to its
        # occurrence, not just its phoneme class.

        owner = np.full(
            T,-1,dtype=np.int32
        )

        for i,(a,b) in enumerate(zip(bs,be)):
            require(
                (owner[a:b]==-1).all(),
                "Overlapping baseline occurrences"
            )

            owner[a:b] = i

        require(
            np.array_equal(
                owner>=0,base!=0
            ),
            "Baseline ownership mismatch"
        )

        features = sorted(
            [
                r for r in src["features"]
                if r["recording"]==name
            ],
            key=lambda r:r["occurrence"]
        )

        require(
            len(features)==N
            and all(
                r["occurrence"]==i+1
                for i,r in enumerate(features)
            ),
            "Diagnostic identity mismatch"
        )

        alternate_median = np.asarray([
            r["ctc"]["alternate_acoustic"][
                "median_seconds"
            ]
            for r in features
        ])

        best = logits.argmax(axis=1)

        for profile in PROFILES:
            record_index = index[(name,profile)]

            path = verified(
                local/"private-repair-paths"
                /f"{name}-{profile}.npz",
                record_index["path_sha256"]
            )

            with np.load(
                path,allow_pickle=False
            ) as z:
                cs = z["starts"].copy()
                ce = z["ends"].copy()
                candidate = z["frame_labels"].copy()

            require(
                len(cs)==len(ce)==N
                and len(candidate)==T,
                "Candidate identity mismatch"
            )

            added_mask = (
                (base!=0)&(candidate==0)
            )

            removed_mask = (
                (base==0)&(candidate!=0)
            )

            added = np.flatnonzero(added_mask)
            removed = np.flatnonzero(removed_mask)

            original_owner = owner[added]

            require(
                (original_owner>=0).all(),
                "Introduced silence lacks owner"
            )

            # Geometric relation to the same
            # occurrence's repaired interval.

            delayed_entry = (
                added<cs[original_owner]
            )

            early_exit = (
                added>=ce[original_owner]
            )

            require(
                (
                    delayed_entry.astype(int)
                    +early_exit.astype(int)==1
                ).all(),
                "Invalid introduced-silence geometry"
            )

            # Identify the next repaired onset.
            # Trailing silence has no next onset.

            next_phone = np.searchsorted(
                cs,added,side="right"
            )

            next_valid = next_phone<N

            toward_ctc = np.zeros(
                len(added),dtype=bool
            )

            delayed_next = np.zeros(
                len(added),dtype=bool
            )

            if next_valid.any():
                idx = next_phone[next_valid]

                old = origin+bs[idx]*dt
                new = origin+cs[idx]*dt
                target = alternate_median[idx]

                toward_ctc[next_valid] = (
                    np.abs(new-target)
                    <np.abs(old-target)
                )

                delayed_next[next_valid] = (
                    cs[idx]>bs[idx]
                )

            # Reference-independent acoustic
            # support for preserving lexical frames.

            target_margin = (
                logits[added,base[added]]
                -logits[added,0]
            )

            any_lexical_margin = (
                logits[added,1:].max(axis=1)
                -logits[added,0]
            )

            artifact = (
                directory/f"{name}-{profile}.npz"
            )

            np.savez_compressed(
                artifact,
                added_frames=added,
                removed_frames=removed,
                baseline_owner=original_owner,
                baseline_phone=base[added],
                delayed_entry=delayed_entry,
                early_exit=early_exit,
                next_valid=next_valid,
                next_onset_toward_ctc=toward_ctc,
                next_onset_delayed=delayed_next,
                target_margin=target_margin,
                any_lexical_margin=any_lexical_margin,
                lexical_top1=best[added]!=0
            )

            lengths = run_lengths(added_mask)

            inventory.append({
                "recording":name,
                "profile":profile,
                "artifact_sha256":sha(artifact),
                "source_prediction_sha256":
                    record_index["path_sha256"],
                "introduced_silence_frames":
                    len(added),
                "removed_silence_frames":
                    len(removed),
                "introduced_silence_runs":
                    len(lengths),
                "maximum_introduced_run_frames":
                    int(lengths.max())
                    if len(lengths) else 0,
                "frame_period_seconds":dt
            })

        print(
            name,
            "reference-free silence transitions extracted",
            flush=True
        )

    require(
        len(inventory)==16,
        "Incomplete feature inventory"
    )

    save("silence-feature-inventory.json",inventory)

    save("diagnostic-freeze.json",{
        "inventory_sha256":
            sha(OUT/"silence-feature-inventory.json"),
        "protocol_sha256":
            sha(OUT/"diagnostic-protocol.json"),
        "packages":16,
        "reference_timestamps_opened":False,
        "predictions_changed":False
    })

    print(
        "=== SILENCE DIAGNOSTICS FROZEN ===",
        flush=True
    )

def reference_classes(record,reference,T):
    centers = (
        record["first_frame_center_seconds"]
        +np.arange(T)*record["frame_period_seconds"]
    )

    truth = np.full(
        T,-1,dtype=np.int8
    )

    conflicts = np.zeros(
        T,dtype=bool
    )

    def mask(r):
        return (
            (centers>=float(r["start_seconds"]))
            &(centers<float(r["end_seconds"]))
        )

    def mark(r,category):
        m = mask(r)

        conflicts[:] |= (
            m&(truth!=-1)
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

    truth[conflicts] = -1

    return truth

def detection(flag,actual):
    tp = int((flag&actual).sum())
    fp = int((flag&~actual).sum())
    fn = int((~flag&actual).sum())

    def ratio(a,b):
        return a/b if b else None

    return {
        "flagged_frames":tp+fp,
        "true_positive":tp,
        "false_positive":fp,
        "false_negative":fn,
        "precision":ratio(tp,tp+fp),
        "recall":ratio(tp,tp+fn)
    }

def score():
    module,src,p,local,index = parent()

    freeze = read(OUT/"diagnostic-freeze.json")

    require(
        freeze["packages"]==16
        and not freeze["reference_timestamps_opened"],
        "Diagnostic freeze incomplete"
    )

    inventory = read(verified(
        OUT/"silence-feature-inventory.json",
        freeze["inventory_sha256"]
    ))

    verified(
        OUT/"diagnostic-protocol.json",
        freeze["protocol_sha256"]
    )

    for r in inventory:
        verified(
            OUT/"private-silence-features"
            /(
                r["recording"]
                +"-"+r["profile"]+".npz"
            ),
            r["artifact_sha256"]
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

    previous = read(p/"results.json")

    fields = (
        "introduced_silence_frames",
        "removed_silence_frames",
        "new_false_silence",
        "corrected_false_silence",
        "new_true_silence",
        "lost_true_silence",
        "unscored_introduced_silence",
        "unscored_removed_silence",
        "new_false_silence_delayed_entry",
        "new_false_silence_early_exit",
        "new_false_silence_next_onset_toward_ctc",
        "new_false_silence_next_onset_delayed",
        "scored_frames"
    )

    totals = {
        profile:{key:0 for key in fields}
        for profile in PROFILES
    }

    by_recording = {
        profile:{} for profile in PROFILES
    }

    pooled = {
        profile:[] for profile in PROFILES
    }

    base_totals = {
        "false_silence_frames":0,
        "false_lexical_frames":0
    }

    for item in src["inputs"]:
        name = item["recording"]

        record,bs,be,base = module["baseline"](
            src,name
        )

        truth = reference_classes(
            record,refs[name],len(base)
        )

        base_false_silence = int(
            ((base==0)&(truth==1)).sum()
        )

        base_false_lexical = int(
            ((base!=0)&(truth==0)).sum()
        )

        base_totals[
            "false_silence_frames"
        ] += base_false_silence

        base_totals[
            "false_lexical_frames"
        ] += base_false_lexical

        for profile in PROFILES:
            path = (
                OUT/"private-silence-features"
                /f"{name}-{profile}.npz"
            )

            with np.load(
                path,allow_pickle=False
            ) as z:
                data = {
                    key:z[key].copy()
                    for key in z.files
                }

            added = data["added_frames"]
            removed = data["removed_frames"]

            a = truth[added]
            r = truth[removed]

            bad = a==1
            valid = a>=0

            row = {
                "introduced_silence_frames":
                    len(added),
                "removed_silence_frames":
                    len(removed),
                "new_false_silence":
                    int(bad.sum()),
                "corrected_false_silence":
                    int((r==1).sum()),
                "new_true_silence":
                    int((a==0).sum()),
                "lost_true_silence":
                    int((r==0).sum()),
                "unscored_introduced_silence":
                    int((a<0).sum()),
                "unscored_removed_silence":
                    int((r<0).sum()),
                "new_false_silence_delayed_entry":
                    int(
                        (bad&data["delayed_entry"]).sum()
                    ),
                "new_false_silence_early_exit":
                    int(
                        (bad&data["early_exit"]).sum()
                    ),
                "new_false_silence_next_onset_toward_ctc":
                    int(
                        (
                            bad&data[
                                "next_onset_toward_ctc"
                            ]
                        ).sum()
                    ),
                "new_false_silence_next_onset_delayed":
                    int(
                        (
                            bad&data[
                                "next_onset_delayed"
                            ]
                        ).sum()
                    ),
                "scored_frames":
                    int((truth>=0).sum())
            }

            require(
                row["new_false_silence"]==
                    row["new_false_silence_delayed_entry"]
                    +row["new_false_silence_early_exit"],
                "False silence geometry accounting mismatch"
            )

            row["net_false_silence_change"] = (
                row["new_false_silence"]
                -row["corrected_false_silence"]
            )

            row["net_false_lexical_change"] = (
                row["lost_true_silence"]
                -row["new_true_silence"]
            )

            by_recording[profile][name] = row

            for key in fields:
                totals[profile][key] += row[key]

            # Score only explicitly annotated
            # introduced-silence frames.

            pooled[profile].append({
                "actual":bad[valid],
                "target_margin":
                    data["target_margin"][valid],
                "any_lexical_margin":
                    data["any_lexical_margin"][valid],
                "lexical_top1":
                    data["lexical_top1"][valid],
                "next_onset_toward_ctc":
                    data["next_onset_toward_ctc"][valid],
                "next_onset_delayed":
                    data["next_onset_delayed"][valid]
            })

    require(
        base_totals["false_silence_frames"]==162
        and base_totals["false_lexical_frames"]==3491,
        "Baseline structural reproduction failed"
    )

    diagnostics = {}

    for profile,row in totals.items():
        row["net_false_silence_change"] = (
            row["new_false_silence"]
            -row["corrected_false_silence"]
        )

        row["net_false_lexical_change"] = (
            row["lost_true_silence"]
            -row["new_true_silence"]
        )

        row["reconstructed_false_silence"] = (
            base_totals["false_silence_frames"]
            +row["net_false_silence_change"]
        )

        row["reconstructed_false_lexical"] = (
            base_totals["false_lexical_frames"]
            +row["net_false_lexical_change"]
        )

        expected = previous[
            "structural_occupancy"
        ][profile]

        require(
            row["reconstructed_false_silence"]
            ==expected["false_silence_frames"],
            "False silence accounting mismatch"
        )

        require(
            row["reconstructed_false_lexical"]
            ==expected["false_lexical_frames"],
            "False lexical accounting mismatch"
        )

        require(
            row["scored_frames"]
            ==expected["scored_frames"],
            "Scored frame accounting mismatch"
        )

        data = {
            key:np.concatenate([
                r[key] for r in pooled[profile]
            ])
            for key in pooled[profile][0]
        }

        actual = data["actual"]

        flags = {
            "baseline_phone_beats_silence":
                data["target_margin"]>0,
            "baseline_phone_margin_above_2":
                data["target_margin"]>2,
            "any_lexical_class_beats_silence":
                data["any_lexical_margin"]>0,
            "lexical_top1":
                data["lexical_top1"],
            "next_onset_moves_toward_ctc":
                data["next_onset_toward_ctc"],
            "next_onset_delayed":
                data["next_onset_delayed"],
            "delayed_next_onset_toward_ctc":
                data["next_onset_delayed"]
                &data["next_onset_toward_ctc"]
        }

        diagnostics[profile] = {
            "evaluated_introduced_silence_frames":
                len(actual),
            "acoustic_guard_candidates":{
                key:detection(flag,actual)
                for key,flag in flags.items()
            },
            "false_silence_target_margin":
                quantiles(
                    data["target_margin"][actual]
                ),
            "correct_silence_target_margin":
                quantiles(
                    data["target_margin"][~actual]
                )
        }

    require(
        totals["combined_repair"][
            "net_false_silence_change"
        ]==486,
        "Combined repair regression not reproduced"
    )

    result = {
        "baseline":base_totals,
        "profile_transitions":totals,
        "by_recording":by_recording,
        "diagnostic_detection":diagnostics,
        "all_parent_structural_counts_reproduced":True
    }

    save("silence-diagnostic-summary.json",result)

    return result

def main():
    started = time.monotonic()

    save("results.json",RESULT)

    save("diagnostic-protocol.json",{
        "baseline":"GNB-SING-19A-3",
        "repair_parent":"GNB-SING-19B-3",
        "profiles":list(PROFILES),
        "diagnostic_only":True,
        "introduced_silence":
            "Baseline lexical frame becomes silence",
        "removed_silence":
            "Baseline silence frame becomes lexical",
        "geometry":
            "Compare against repaired interval of "
            "the original lexical occurrence",
        "acoustic_support":
            "Frozen SOFA target and lexical logits "
            "relative to explicit silence logit",
        "fixed_margin_thresholds":[0,2],
        "onset_comparison":
            "Next repaired onset distance from frozen "
            "alternate CTC median",
        "threshold_fitting":False,
        "reference_access_before_feature_freeze":False,
        "reference_scoring":
            "Explicit annotated frame centers; "
            "masked, overlapping and unannotated frames excluded",
        "causal_mechanism_claimed":False,
        "guard_policy_validated":False,
        "prediction_changes":False
    })

    module,src,p,local,index = parent()

    RESULT["citation"] = src["citation"]

    extract()

    freeze_sha = sha(
        OUT/"diagnostic-freeze.json"
    )

    result = score()

    require(
        sha(OUT/"diagnostic-freeze.json")==freeze_sha,
        "Diagnostic freeze modified"
    )

    RESULT.update({
        "complete":True,
        "recordings":4,
        "feature_packages":16,
        "baseline":result["baseline"],
        "profile_transitions":
            result["profile_transitions"],
        "diagnostic_detection":
            result["diagnostic_detection"],
        "all_parent_structural_counts_reproduced":True,
        "elapsed_seconds":
            time.monotonic()-started,
        "limitations":[
            "Exploratory exposed development cohort.",
            "Geometric association is not causal proof.",
            "Frame-level diagnostic precision is not "
            "independent occurrence-level validation.",
            "Adjacent acoustic frames are correlated.",
            "Preserving a baseline lexical frame may "
            "also preserve an original alignment error.",
            "No candidate guard has been executed.",
            "No production changes."
        ]
    })

    save("results.json",RESULT)

    save("status.json",{
        "scientific_status":"executed"
    })

    print(json.dumps(RESULT,indent=2))

if __name__=="__main__":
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
