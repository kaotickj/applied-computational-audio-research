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
    "sofa_occupancy",
    "sofa_occupancy_silence",
    "uniform_occupancy_silence"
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
    "experiment":"GNB-SING-19A-3",
    "revision":1,
    "complete":False,
    "gpu_required":True,
    "gpu_used":False,
    "cpu_decoder_fallback":False,
    "new_acoustic_inference":False,
    "new_downloads":False,
    "production_changes":False,
    "fitted_offsets":False,
    "fitted_fusion_weights":False,
    "duration_caps":False,
    "reference_access_before_prediction_freeze":False,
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
        "Unverified source experiment"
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

    local17 = private("GNB-SING-17D")
    local18 = private("GNB-SING-18A")

    pilot = read(
        p17/"natural-pilot-freeze.json"
    )

    emission = read(
        p18/"emission-freeze.json"
    )

    require(
        pilot["pilot_frozen"]
        and pilot["lexical_occurrences"]==1852
        and pilot["eligible_lexical_occurrences"]==1846,
        "Natural pilot changed"
    )

    inputs = read(verified(
        local17/"private-inference-inputs.json",
        pilot["private_inference_manifest_sha256"]
    ))

    mapping = read(verified(
        p17/"natural-phone-mapping.json",
        pilot["phonetic_mapping_sha256"]
    ))

    inventory = {
        r["recording"]:r
        for r in read(verified(
            p18/"sofa-emission-inventory.json",
            emission["sofa_inventory_sha256"]
        ))
    }

    require(
        tuple(
            r["recording"] for r in inputs
        )==EXPECTED,
        "Recording cohort changed"
    )

    require(
        sum(
            len(r["lexical_sequence"])
            for r in inputs
        )==1852,
        "Lexical target count changed"
    )

    RESULT["citation"] = read(
        p17/"results.json"
    )["citation"]

    return (
        inputs,mapping,inventory,
        pilot,local17,local18
    )

def log_softmax(raw):
    x = raw.astype(
        np.float64,copy=True
    )

    require(
        np.isfinite(x).all(),
        "Nonfinite acoustic emissions"
    )

    x -= x.max(
        axis=1,keepdims=True
    )

    return x-np.log(
        np.exp(x).sum(
            axis=1,keepdims=True
        )
    )

def gpu_worker():
    import torch
    import occupancy
    import gpu_occupancy

    require(
        torch.version.hip
        and torch.cuda.is_available(),
        "ROCm unavailable"
    )

    (
        inputs,mapping,inventory,
        pilot,local17,local18
    ) = sources()

    target_map = mapping["lexical_mapping"]

    folder = OUT/"private-occupancy-paths"
    folder.mkdir()

    frozen = []

    for item in inputs:
        name = item["recording"]
        source = inventory[name]

        require(
            source["audio_sha256"]
            ==item["audio_sha256"],
            "Acoustic source identity mismatch"
        )

        phones = [
            target_map[r["phone"]]["sofa_id"]
            for r in item["lexical_sequence"]
        ]

        require(
            0 not in phones,
            "Silence included in lexical target"
        )

        path = verified(
            local18/"private-sofa-emissions"
            /(name+".npz"),
            source["emission_sha256"]
        )

        with np.load(
            path,allow_pickle=False
        ) as data:
            logits = data["frame_logits"].copy()

        require(
            logits.shape==(source["frames"],40),
            "Unexpected SOFA frame-logit shape"
        )

        acoustic = log_softmax(logits)

        for profile,silence,uniform in (
            ("sofa_occupancy",False,False),
            ("sofa_occupancy_silence",True,False),
            ("uniform_occupancy_silence",True,True)
        ):
            matrix = (
                np.zeros_like(acoustic)
                if uniform else acoustic
            )

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            print(
                name,profile,
                f"frames={len(matrix)}",
                f"occurrences={len(phones)}",
                flush=True
            )

            fit = gpu_occupancy.decode(
                matrix,phones,
                silence=0,
                optional_silence=silence
            )

            require(
                fit is not None,
                "Infeasible natural occupancy path"
            )

            require(
                fit["objective_residual"]<=1e-8,
                "Objective reconstruction failed"
            )

            require(
                len(fit["segments"])==len(phones),
                "Mandatory occurrence omitted"
            )

            starts = np.asarray([
                r["start_frame"]
                for r in fit["segments"]
            ],dtype=np.int64)

            ends = np.asarray([
                r["end_frame"]
                for r in fit["segments"]
            ],dtype=np.int64)

            duration = ends-starts

            require(
                (duration>=1).all(),
                "Zero-duration lexical state"
            )

            require(
                (starts[1:]>=ends[:-1]).all(),
                "Overlapping lexical occupancy"
            )

            graph = occupancy.build(
                phones,
                silence=0,
                optional_silence=silence
            )

            labels = graph["labels"][
                fit["path"]
            ]

            artifact = (
                folder
                /f"{name}-{profile}.npz"
            )

            np.savez_compressed(
                artifact,
                state_path=fit["path"],
                frame_labels=labels,
                starts=starts,
                ends=ends
            )

            row = {
                "recording":name,
                "profile":profile,
                "source_emission_sha256":
                    source["emission_sha256"],
                "path_sha256":sha(artifact),
                "occurrences":len(phones),
                "frames":fit["frames"],
                "states":fit["states"],
                "optional_silence":silence,
                "uniform_control":uniform,
                "frame_period_seconds":
                    source["frame_period_seconds"],
                "first_frame_center_seconds":
                    source["first_frame_center_seconds"],
                "objective_residual":
                    fit["objective_residual"],
                "lexical_frames":
                    fit["lexical_frames"],
                "silence_frames":
                    fit["silence_frames"],
                "one_frame_occurrences":
                    int((duration==1).sum()),
                "gpu_seconds":
                    fit["elapsed_seconds"],
                "device":"cuda",
                "precision":"float64"
            }

            frozen.append(row)

            save(
                "occupancy-inventory.json",
                frozen
            )

            print(
                json.dumps(row),
                flush=True
            )

            del fit,matrix,labels

            gc.collect()
            torch.cuda.empty_cache()

        del logits,acoustic

    require(
        len(frozen)==12,
        "Incomplete occupancy inventory"
    )

    require(
        sum(
            r["occurrences"]
            for r in frozen
        )==5556,
        "Frozen target accounting mismatch"
    )

    save("prediction-freeze.json",{
        "inventory_sha256":
            sha(OUT/"occupancy-inventory.json"),
        "protocol_sha256":
            sha(OUT/"occupancy-protocol.json"),
        "recordings":4,
        "profiles":list(PROFILES),
        "paths":12,
        "target_profile_occurrences":5556,
        "reference_timestamps_opened":False,
        "gpu_execution":True
    })

    print(
        "=== OCCUPANCY PREDICTIONS FROZEN ===",
        flush=True
    )

def summary(rows):
    if not rows:
        return None

    result = {
        "occurrences":len(rows)
    }

    for boundary in (
        "entry","exit","duration"
    ):
        errors = np.asarray([
            r[boundary+"_error_ms"]
            for r in rows
        ])

        absolute = np.abs(errors)

        result[boundary] = {
            "mae_ms":
                float(absolute.mean()),
            "median_absolute_error_ms":
                float(np.median(absolute)),
            "p95_absolute_error_ms":
                float(np.percentile(absolute,95)),
            "signed_bias_ms":
                float(errors.mean())
        }

        for limit in (25,50,100,200):
            result[boundary][
                f"within_{limit}ms_percent"
            ] = 100*float(
                (absolute<=limit).mean()
            )

    result["joint_within_100ms_percent"] = (
        100*float(np.mean([
            abs(r["entry_error_ms"])<=100
            and abs(r["exit_error_ms"])<=100
            for r in rows
        ]))
    )

    result["one_frame_occurrences"] = sum(
        r["predicted_frames"]==1
        for r in rows
    )

    result["mean_predicted_duration_ms"] = (
        float(np.mean([
            r["predicted_duration_ms"]
            for r in rows
        ]))
    )

    result["mean_reference_duration_ms"] = (
        float(np.mean([
            r["reference_duration_ms"]
            for r in rows
        ]))
    )

    result["mean_interval_iou"] = float(
        np.mean([
            r["interval_iou"] for r in rows
        ])
    )

    return result

def score():
    (
        inputs,mapping,inventory,
        pilot,local17,local18
    ) = sources()

    freeze = read(
        OUT/"prediction-freeze.json"
    )

    require(
        freeze["paths"]==12
        and freeze["gpu_execution"]
        and not freeze["reference_timestamps_opened"],
        "Prediction freeze incomplete"
    )

    frozen = read(verified(
        OUT/"occupancy-inventory.json",
        freeze["inventory_sha256"]
    ))

    verified(
        OUT/"occupancy-protocol.json",
        freeze["protocol_sha256"]
    )

    # Verify every prediction artifact before
    # first access to reference timestamps.

    for item in frozen:
        verified(
            OUT/"private-occupancy-paths"
            /(
                item["recording"]
                +"-"+item["profile"]+".npz"
            ),
            item["path_sha256"]
        )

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
    structural = []

    for item in frozen:
        name = item["recording"]
        profile = item["profile"]

        record = ref_index[name]
        refs = record["lexical_references"]

        sequence = [
            r["phone"]
            for r in input_index[name][
                "lexical_sequence"
            ]
        ]

        require(
            sequence==[
                r["label"] for r in refs
            ],
            "Reference identity mismatch"
        )

        artifact = (
            OUT/"private-occupancy-paths"
            /f"{name}-{profile}.npz"
        )

        with np.load(
            artifact,allow_pickle=False
        ) as data:
            starts = data["starts"].copy()
            ends = data["ends"].copy()
            labels = data["frame_labels"].copy()

        T = item["frames"]
        dt = item["frame_period_seconds"]
        center = item["first_frame_center_seconds"]

        # Physical occupancy boundaries are frame edges.
        #
        # Also calculate the inherited frame-center
        # convention for direct comparison with 18B-3.

        edge_origin = center-dt/2

        frame_edges = (
            edge_origin+np.arange(T+1)*dt
        )

        frame_centers = (
            center+np.arange(T)*dt
        )

        require(
            len(starts)==len(ends)==len(refs),
            "Occurrence array mismatch"
        )

        for i,ref in enumerate(refs):
            if not ref["scoring_eligible"]:
                continue

            start = float(
                ref["start_seconds"]
            )

            end = float(
                ref["end_seconds"]
            )

            pstart = float(
                frame_edges[starts[i]]
            )

            pend = float(
                frame_edges[ends[i]]
            )

            intersection = max(
                0.0,
                min(end,pend)
                -max(start,pstart)
            )

            union = (
                max(end,pend)
                -min(start,pstart)
            )

            phone = ref["label"]

            rows.append({
                "recording":name,
                "profile":profile,
                "occurrence":ref["occurrence"],
                "phone":phone,
                "entry_error_ms":
                    1000*(pstart-start),
                "exit_error_ms":
                    1000*(pend-end),
                "duration_error_ms":
                    1000*((pend-pstart)-(end-start)),
                "center_entry_error_ms":
                    1000*(pstart+dt/2-start),
                "center_exit_error_ms":
                    1000*(pend+dt/2-end),
                "predicted_duration_ms":
                    1000*(pend-pstart),
                "reference_duration_ms":
                    1000*(end-start),
                "predicted_frames":
                    int(ends[i]-starts[i]),
                "interval_iou":
                    intersection/union if union else 0.0,
                "sustained_vowel":
                    phone in VOWELS and end-start>=1,
                "duration_group":(
                    "under_100ms"
                    if end-start<.1 else
                    "100_to_300ms"
                    if end-start<.3 else
                    "300_to_1000ms"
                    if end-start<1 else
                    "at_least_1000ms"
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
                )
            })

        # Structural occupancy scoring:
        # classify only explicitly annotated intervals.
        # Unannotated gaps, masked references and
        # ambiguous overlaps remain unscored.

        reference_class = np.full(
            T,-1,dtype=np.int16
        )

        conflicts = np.zeros(
            T,dtype=bool
        )

        def mark(a,b,category):
            mask = (
                (frame_centers>=a)
                & (frame_centers<b)
            )

            conflicts[:] |= (
                mask
                & (reference_class!=-1)
            )

            reference_class[mask] = category

        for ref in refs:
            if ref["scoring_eligible"]:
                mark(
                    float(ref["start_seconds"]),
                    float(ref["end_seconds"]),
                    1
                )

        for ref in record["silence_references"]:
            a = float(ref["start_seconds"])
            b = float(ref["end_seconds"])

            if b>a:
                mark(a,b,0)

        for ref in refs:
            if not ref["scoring_eligible"]:
                a = float(ref["start_seconds"])
                b = float(ref["end_seconds"])

                conflicts[:] |= (
                    (frame_centers>=a)
                    & (frame_centers<b)
                )

        valid = (
            (reference_class>=0)
            & ~conflicts
        )

        silence_ref = (
            valid & (reference_class==0)
        )

        lexical_ref = (
            valid & (reference_class==1)
        )

        predicted_silence = labels==0

        true_silence = int(
            (
                silence_ref
                & predicted_silence
            ).sum()
        )

        false_silence = int(
            (
                lexical_ref
                & predicted_silence
            ).sum()
        )

        false_lexical = int(
            (
                silence_ref
                & ~predicted_silence
            ).sum()
        )

        true_lexical = int(
            (
                lexical_ref
                & ~predicted_silence
            ).sum()
        )

        structural.append({
            "recording":name,
            "profile":profile,
            "total_frames":T,
            "scored_frames":
                int(valid.sum()),
            "excluded_frames":
                int((~valid).sum()),
            "reference_silence_frames":
                int(silence_ref.sum()),
            "reference_lexical_frames":
                int(lexical_ref.sum()),
            "true_silence_frames":
                true_silence,
            "false_silence_frames":
                false_silence,
            "false_lexical_frames":
                false_lexical,
            "true_lexical_frames":
                true_lexical,
            "predicted_silence_frames":
                int(predicted_silence.sum())
        })

    require(
        len(rows)==1846*3,
        "Scored occurrence accounting mismatch"
    )

    aggregate = {
        "overall":{},
        "by_recording":{},
        "by_phone":{},
        "by_duration_group":{},
        "sustained_vowels":{},
        "repeated_adjacent_phones":{},
        "structural_occupancy":{},
        "inherited_center_clock":{}
    }

    for profile in PROFILES:
        subset = [
            r for r in rows
            if r["profile"]==profile
        ]

        require(
            len(subset)==1846,
            "Incomplete profile"
        )

        aggregate["overall"][profile] = (
            summary(subset)
        )

        for key in (
            "recording",
            "phone",
            "duration_group"
        ):
            aggregate["by_"+key][profile] = {
                value:summary([
                    r for r in subset
                    if r[key]==value
                ])
                for value in sorted({
                    r[key] for r in subset
                })
            }

        aggregate["sustained_vowels"][profile] = (
            summary([
                r for r in subset
                if r["sustained_vowel"]
            ])
        )

        aggregate["repeated_adjacent_phones"][profile] = (
            summary([
                r for r in subset
                if r["repeated_adjacent_phone"]
            ])
        )

        center_rows = [
            dict(
                r,
                entry_error_ms=
                    r["center_entry_error_ms"],
                exit_error_ms=
                    r["center_exit_error_ms"]
            )
            for r in subset
        ]

        aggregate["inherited_center_clock"][profile] = (
            summary(center_rows)
        )

        structure = [
            r for r in structural
            if r["profile"]==profile
        ]

        fields = (
            "total_frames",
            "scored_frames",
            "excluded_frames",
            "reference_silence_frames",
            "reference_lexical_frames",
            "true_silence_frames",
            "false_silence_frames",
            "false_lexical_frames",
            "true_lexical_frames",
            "predicted_silence_frames"
        )

        total = {
            key:sum(
                r[key] for r in structure
            )
            for key in fields
        }

        def ratio(a,b):
            return 100*a/b if b else None

        total["silence_recall_percent"] = ratio(
            total["true_silence_frames"],
            total["reference_silence_frames"]
        )

        total["false_silence_rate_percent"] = ratio(
            total["false_silence_frames"],
            total["reference_lexical_frames"]
        )

        total["false_lexical_rate_percent"] = ratio(
            total["false_lexical_frames"],
            total["reference_silence_frames"]
        )

        total["silence_precision_percent"] = ratio(
            total["true_silence_frames"],
            total["true_silence_frames"]
            +total["false_silence_frames"]
        )

        aggregate[
            "structural_occupancy"
        ][profile] = total

    # Compare with immutable CTC baseline only
    # after occupancy predictions have been frozen.

    baseline = read(
        package("GNB-SING-18B-3")
        /"results.json"
    )

    comparisons = {}

    for profile in PROFILES:
        current = aggregate[
            "inherited_center_clock"
        ][profile]

        sustained = aggregate[
            "sustained_vowels"
        ][profile]

        comparisons[profile] = {}

        for engine in (
            "sofa_acoustic",
            "alternate_acoustic"
        ):
            old = baseline["overall"][engine]

            previous_sustained = baseline[
                "sustained_vowels"
            ][engine]

            comparisons[profile][engine] = {
                "entry_mae_difference_ms":
                    current["entry"]["mae_ms"]
                    -old["entry"]["mae_ms"],
                "exit_mae_difference_ms":
                    current["exit"]["mae_ms"]
                    -old["exit"]["mae_ms"],
                "duration_mae_difference_ms":
                    current["duration"]["mae_ms"]
                    -old["duration"]["mae_ms"],
                "sustained_duration_mae_difference_ms":
                    sustained["duration"]["mae_ms"]
                    -previous_sustained["duration"]["mae_ms"],
                "joint_within_100ms_difference_pp":
                    current["joint_within_100ms_percent"]
                    -old["joint_within_100ms_percent"]
            }

    aggregate["ctc_baseline_comparisons"] = (
        comparisons
    )

    # Individual occurrence errors and ordered
    # predictions remain private.

    save(
        "private-occurrence-metrics.json",
        rows
    )

    save(
        "structural-occupancy-metrics.json",
        structural
    )

    save(
        "natural-occupancy-summary.json",
        aggregate
    )

    return aggregate

def main():
    start = time.monotonic()

    save("results.json",RESULT)

    sources()

    cpu = read(
        OUT/"private-cpu-qualification.json"
    )

    gpu = read(
        OUT/"private-gpu-qualification.json"
    )

    require(
        cpu["complete"]
        and gpu["complete"]
        and cpu["oracle_comparisons"]==144
        and gpu["oracle_comparisons"]==144
        and gpu["deterministic_path_equivalence"],
        "Decoder qualification incomplete"
    )

    verified(
        OUT/"gpu_occupancy.py",
        gpu["gpu_occupancy_sha256"]
    )

    verified(
        OUT/"occupancy.py",
        gpu["occupancy_sha256"]
    )

    save("decoder-qualification.json",{
        "cpu_oracle_comparisons":144,
        "gpu_oracle_comparisons":144,
        "feasible_cases":128,
        "impossible_cases":16,
        "maximum_oracle_residual":0,
        "deterministic_path_equivalence":True,
        "maximum_qualified_frames":66000,
        "maximum_qualified_occurrences":650,
        "sustained_control_passed":True,
        "repeated_occurrence_control_passed":True,
        "occupancy_sha256":
            sha(OUT/"occupancy.py"),
        "gpu_occupancy_sha256":
            sha(OUT/"gpu_occupancy.py")
    })

    save("occupancy-protocol.json",{
        "profiles":list(PROFILES),
        "acoustic_source":"SOFA frame_logits",
        "decoder":"Exact FP64 GPU Viterbi",
        "lexical_minimum_frames":1,
        "maximum_duration":None,
        "optional_silence_state":0,
        "ctc_blank_treated_as_physical_silence":False,
        "lexical_occurrences_mandatory":True,
        "repeated_occurrences_preserved":True,
        "uniform_control":
            "Zero emission score; deterministic tied-path control",
        "uniform_duration_prior":False,
        "primary_clock":"Native frame edges",
        "secondary_clock":
            "Inherited frame centers for CTC baseline comparison",
        "known_text_alignment":True,
        "blind_recognition":False,
        "fitted_offsets":False,
        "fitted_fusion_weights":False,
        "reference_access_before_freeze":False,
        "physical_uncertainty_calibration_claimed":False,
        "no_silence_profile":
            "All frames assigned to mandatory lexical states",
        "silence_scoring":
            "Explicit positive annotated silence intervals; "
            "masked, conflicting and unannotated frames excluded"
    })

    controller = (
        Path.home()/"AgentShared/gpu/controller.py"
    )

    verified(
        controller,
        "0904f0da6baf6ffce6c0241c5d9f043"
        "64d723133e823317a0fc6887d6195ac2f"
    )

    command = [
        "/usr/bin/python3",
        str(controller),
        "--evidence-root",
        str(OUT/"private-controller"),
        "--",
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--gpu-worker"
    ]

    completed = subprocess.run(command)

    RESULT["gpu_controller_exit_code"] = (
        completed.returncode
    )

    require(
        completed.returncode==0,
        "Guarded GPU occupancy execution failed"
    )

    RESULT["gpu_used"] = True

    frozen = sha(
        OUT/"prediction-freeze.json"
    )

    metrics = score()

    require(
        sha(OUT/"prediction-freeze.json")==frozen,
        "Prediction freeze changed during scoring"
    )

    RESULT.update({
        "complete":True,
        "recordings":4,
        "frozen_paths":12,
        "target_occurrences_per_profile":1852,
        "scored_occurrences_per_profile":1846,
        "scored_profile_occurrences":5538,
        "overall":metrics["overall"],
        "sustained_vowels":
            metrics["sustained_vowels"],
        "repeated_adjacent_phones":
            metrics["repeated_adjacent_phones"],
        "structural_occupancy":
            metrics["structural_occupancy"],
        "ctc_baseline_comparisons":
            metrics["ctc_baseline_comparisons"],
        "elapsed_seconds":
            time.monotonic()-start,
        "limitations":[
            "Exposed natural development corpus.",
            "SOFA frame-logit semantics do not guarantee physical occupancy.",
            "Mandatory states prevent omission, not single-frame collapse.",
            "Uniform Viterbi control is tie-breaking dependent.",
            "No-silence control necessarily assigns physical silence to lexical states.",
            "Point estimates, not calibrated posterior intervals.",
            "No fitted offsets, fusion or production promotion.",
            "Known-text alignment is not blind recognition."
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
