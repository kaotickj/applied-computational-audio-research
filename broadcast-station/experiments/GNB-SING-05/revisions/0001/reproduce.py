import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

root, model_dir, out = map(Path, sys.argv[1:])

report = {
    "experiment": "GNB-SING-05",
    "revision": 1,
    "gpu_used": False,
    "packages_installed": False,
    "models_downloaded": 0,
    "absolute_timing_validation": False,
    "production_changes": False
}

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, data):
    (out/name).write_text(
        json.dumps(data, indent=2, allow_nan=False)+"\n"
    )

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

try:
    journal = (
        root/"experiment-journals"
        /"broadcast-station--GNB-SING-01--2"
    )

    receipt = json.loads(
        (journal/"finalization.json").read_text()
    )

    require(
        receipt["commit"] ==
        "722c98e0b84e7555b7e93a8d1bff64daafce2d9c"
        and receipt["academic"] == "verified",
        "Unexpected source receipt"
    )

    source = Path(json.loads(
        (journal/"registration.json").read_text()
    )["evidence_root"])/"upstream-sofa"

    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        text=True
    ).strip()

    require(
        revision ==
        "9549c6a86d16019c817eefe4bb8183405da524cc",
        "Unexpected upstream revision"
    )

    require(
        not subprocess.check_output(
            ["git", "-C", str(source), "status",
             "--porcelain"],
            text=True
        ).strip(),
        "Upstream checkout modified"
    )

    import torch
    import torch.nn as nn
    import numpy as np
    import numba
    import yaml
    import librosa
    from einops import repeat

    require(
        not torch.cuda.is_available(),
        "GPU visibility not disabled"
    )

    report["runtime"] = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "numba": numba.__version__,
        "librosa": librosa.__version__,
        "upstream_revision": revision,
        "device": "cpu"
    }

    sys.path.insert(0, str(source))

    from modules.layer.backbone.unet import UNetBackbone
    from modules.layer.block.resnet_block import ResidualBasicBlock
    from modules.layer.scaling.stride_conv import (
        DownSampling, UpSampling
    )

    print("=== CHECKPOINT AND ARCHITECTURE ===", flush=True)

    checkpoint = model_dir/"combined.ckpt"

    require(
        sha(checkpoint) ==
        "f75a1722b06087d6152f538b8b2cab520"
        "5cb089d053cdcbc46d3e73d393fb6f8",
        "Checkpoint identity mismatch"
    )

    data = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    params = data["hyper_parameters"]
    config = params["model_config"]
    mel_config = params["melspec_config"]

    vocab = yaml.safe_load(params["vocab_text"])

    require(
        vocab == yaml.safe_load(
            (model_dir/"vocab.yaml").read_text()
        ),
        "Checkpoint vocabulary mismatch"
    )

    class SofaInference(nn.Module):
        def __init__(self):
            super().__init__()

            self.vocab = vocab
            self.melspec_config = mel_config
            self.inference_mode = "force"

            self.backbone = UNetBackbone(
                mel_config["n_mels"],
                config["hidden_dims"],
                config["hidden_dims"],
                ResidualBasicBlock,
                DownSampling,
                UpSampling,
                down_sampling_factor=
                    config["down_sampling_factor"],
                down_sampling_times=
                    config["down_sampling_times"],
                channels_scaleup_factor=
                    config["channels_scaleup_factor"]
            )

            self.head = nn.Linear(
                config["hidden_dims"],
                vocab["<vocab_size>"]+2
            )

    # Reuse exact upstream inference methods.
    # Do not import Lightning or training infrastructure.

    task_file = source/"modules/task/forced_alignment.py"
    tree = ast.parse(task_file.read_text())

    namespace = {
        "torch": torch,
        "np": np,
        "numba": numba,
        "Any": Any
    }

    forward_pass = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "forward_pass"
    )

    exec(
        compile(
            ast.Module(
                body=[forward_pass],
                type_ignores=[]
            ),
            str(task_file), "exec"
        ),
        namespace
    )

    original_class = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef)
        and n.name == "LitForcedAlignmentTask"
    )

    for name in ("forward", "_decode", "_infer_once"):
        method = next(
            n for n in original_class.body
            if isinstance(n, ast.FunctionDef)
            and n.name == name
        )

        exec(
            compile(
                ast.Module(
                    body=[method],
                    type_ignores=[]
                ),
                str(task_file), "exec"
            ),
            namespace
        )

        setattr(SofaInference, name, namespace[name])

    model = SofaInference()

    state = data["state_dict"]

    training_buffers = {
        "ph_frame_GHM_loss_fn.class_ema",
        "ph_frame_GHM_loss_fn.GD_ema",
        "pseudo_label_GHM_loss_fn.GD_stat_ema",
        "pseudo_label_GHM_loss_fn.label_stat_ema_each_class",
        "ph_edge_GHM_loss_fn.GD_stat_ema",
        "ph_edge_GHM_loss_fn.label_stat_ema_each_class",
        "ph_edge_diff_GHM_loss_fn.GD_stat_ema",
        "ph_edge_diff_GHM_loss_fn.label_stat_ema_each_class",
        "CTC_GHM_loss_fn.ema"
    }

    expected = set(model.state_dict())
    actual = set(state)

    missing = expected - actual
    unexpected = actual - expected

    report["state_comparison"] = {
        "missing_keys": sorted(missing),
        "unexpected_keys": sorted(unexpected)
    }

    require(not missing, "Missing inference weights")

    require(
        unexpected == training_buffers,
        "Unexpected state dictionary differences"
    )

    inference_state = {
        k: v for k, v in state.items()
        if k not in training_buffers
    }

    report["excluded_training_buffers"] = sorted(
        training_buffers
    )

    report["inference_tensor_count"] = len(
        inference_state
    )

    model.load_state_dict(
        inference_state,
        strict=True
    )

    del inference_state, state

    model.eval()

    report["strict_state_load"] = True
    report["parameters"] = sum(
        p.numel() for p in model.parameters()
    )

    del data

    print("=== ORIGINAL MEL FRONTEND ===", flush=True)

    spec_file = source/"modules/rmvpe/spec.py"

    spec = importlib.util.spec_from_file_location(
        "sofa_original_mel", spec_file
    )

    mel_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mel_module)

    frontend = mel_module.MelSpectrogram(
        n_mel_channels=mel_config["n_mels"],
        sampling_rate=mel_config["sample_rate"],
        win_length=mel_config["win_length"],
        hop_length=mel_config["hop_length"],
        n_fft=mel_config["n_fft"],
        mel_fmin=mel_config["fmin"],
        mel_fmax=mel_config["fmax"],
        clamp=mel_config["clamp"]
    )


    import wave

    j2 = (
        root/"experiment-journals"
        /"broadcast-station--GNB-SING-02--1"
    )

    r2 = json.loads(
        (j2/"finalization.json").read_text()
    )

    require(
        r2["commit"] ==
        "8991d4ebf0e1a76d43bc7d159322054bcc38da56"
        and r2["academic"] == "verified",
        "Unexpected fixture receipt"
    )

    fixture_report = j2/"package/results.json"

    require(
        sha(fixture_report) ==
        "058d7e19c5ae6a4f6b3f9218421fb369ff7184c3c6845554a3e35ce89df89513",
        "Fixture manifest mismatch"
    )

    manifest = json.loads(
        fixture_report.read_text()
    )

    fixture_root = Path(json.loads(
        (j2/"registration.json").read_text()
    )["evidence_root"])/"fixtures"

    require(
        len(manifest["fixtures"]) == 20,
        "Incomplete fixture cohort"
    )


    baseline_file=(
        root/"experiment-journals"
        /"broadcast-station--GNB-SING-04--1"
        /"package/predictions.json"
    )

    require(
        sha(baseline_file)==
        "7ef3c3ee37cd7681b4b3cb65881e16fe4e6d55421b13d8c31d33057543b353d4",
        "Frozen SOFA prediction mismatch"
    )

    baseline={
        r["fixture"]:r
        for r in json.loads(baseline_file.read_text())
    }

    evidence=out/"private-emissions"
    evidence.mkdir()

    captured=[]
    original_forward=model.forward

    def capture_forward(*args,**kwargs):
        result=original_forward(*args,**kwargs)
        captured.append([
            x.detach().float().cpu().numpy().copy()
            for x in result
        ])
        return result

    model.forward=capture_forward

    dt=mel_config["hop_length"]/(
        mel_config["sample_rate"]
        *mel_config["scale_factor"]
    )

    # Both alternatives have the same state sequence,
    # emission objective and optional silence states.
    # Only the explicit duration penalty differs.

    def segmental(logits,weight):
        ids=[vocab["SP"],vocab["aa"],vocab["iy"]]

        selected=logits[:,ids].astype(np.float64)
        selected-=selected.max(axis=1,keepdims=True)

        logp=selected-np.log(
            np.exp(selected).sum(axis=1,keepdims=True)
        )

        T=len(logp)

        prefix=np.vstack([
            np.zeros(3),
            np.cumsum(logp,axis=0)
        ])

        states=[0,1,0,2,0]

        dp=np.full(T+1,-np.inf)
        dp[0]=0

        back=[]

        for state in states:
            next_dp=np.full(T+1,-np.inf)
            previous=np.full(T+1,-1,dtype=np.int32)

            minimum=0 if state==0 else 1

            for stop in range(minimum,T+1):
                starts=np.arange(stop-minimum+1)

                scores=(
                    dp[starts]
                    +prefix[stop,state]
                    -prefix[starts,state]
                )

                if state!=0 and weight:
                    duration=(stop-starts)*dt

                    # Exploratory broad soft penalty.
                    # No maximum duration restriction.
                    scores-=weight*.5*(
                        np.log(duration/1.0)/1.5
                    )**2

                best=int(np.argmax(scores))

                if np.isfinite(scores[best]):
                    next_dp[stop]=scores[best]
                    previous[stop]=starts[best]

            dp=next_dp
            back.append(previous)

        require(
            np.isfinite(dp[T]),
            "No valid segmental path"
        )

        intervals=[]
        stop=T

        for state,previous in reversed(
            list(zip(states,back))
        ):
            begin=int(previous[stop])

            require(begin>=0,"Invalid backtrack")

            intervals.append([
                begin*dt,stop*dt
            ])

            stop=begin

        require(stop==0,"Incomplete frame coverage")

        intervals.reverse()

        return [
            intervals[1],
            intervals[3]
        ]

    predictions=[]
    inventory=[]

    save("predictions.json",predictions)
    save("emission-inventory.json",inventory)

    for record in manifest["fixtures"]:
        name=record["fixture"]
        audio_file=fixture_root/(name+".wav")
        ref_file=fixture_root/(name+".json")

        require(
            sha(audio_file)==record["audio_sha256"]
            and sha(ref_file)==record["reference_sha256"],
            "Fixture identity mismatch"
        )

        with wave.open(str(audio_file),"rb") as w:
            require(
                w.getframerate()==44100
                and w.getnchannels()==1
                and w.getsampwidth()==2
                and w.getnframes()==record["duration_samples"],
                "Unexpected audio format"
            )

            audio=np.frombuffer(
                w.readframes(w.getnframes()),
                dtype="<i2"
            ).astype(np.float32)/32768

        seconds=len(audio)/44100

        captured.clear()

        with torch.inference_mode():
            mel=frontend(torch.from_numpy(audio)[None])
            mel=(mel-mel.mean())/mel.std()

            mel=repeat(
                mel,
                "B C T -> B C (T N)",
                N=mel_config["scale_factor"]
            )

            ph,pt,words,wt,confidence,_,_=(
                model._infer_once(
                    mel,seconds,
                    ["SP","aa","SP","iy","SP"],
                    ["ah","ee"],
                    [-1,0,-1,1,-1],
                    False,False
                )
            )

        old=baseline[name]

        require(
            len(captured)==1
            and words.tolist()==old["words"]
            and ph.tolist()==old["phonemes"]
            and np.allclose(
                wt,old["word_intervals"],
                atol=.001,rtol=0
            )
            and np.allclose(
                pt,old["phoneme_intervals"],
                atol=.001,rtol=0
            )
            and abs(float(confidence)-old["confidence"])<=1e-5,
            "Frozen baseline replay mismatch"
        )

        frame,edge,ctc_logits=captured[0]

        T=int(
            (seconds*mel_config["scale_factor"]
             *mel_config["sample_rate"]+.5)
            /mel_config["hop_length"]
        )

        frame=frame[0,:T]
        edge=edge[0,:T]
        ctc_logits=ctc_logits[0,:T]

        require(
            all(np.isfinite(x).all() for x in
                (frame,edge,ctc_logits)),
            "Nonfinite emissions"
        )

        path=evidence/(name+".npz")

        np.savez_compressed(
            path,
            frame_logits=frame,
            edge_logits=edge,
            ctc_logits=ctc_logits
        )

        inventory.append({
            "fixture":name,
            "sha256":sha(path),
            "frames":len(frame),
            "frame_period_seconds":dt
        })

        # Decode the saved evidence, not new model outputs.
        with np.load(path,allow_pickle=False) as frozen:
            logits=frozen["frame_logits"]

            plain=segmental(logits,0)
            duration=segmental(logits,1)

        predictions.append({
            "fixture":name,
            "baseline_replay_verified":True,
            "original_sofa":old["word_intervals"],
            "segmental":plain,
            "duration_aware":duration
        })

        save("predictions.json",predictions)
        save("emission-inventory.json",inventory)

        print(name,"captured and decoded",flush=True)

    require(len(predictions)==20,"Incomplete cohort")

    report["predictions_sha256"]=sha(
        out/"predictions.json"
    )

    report["emission_inventory_sha256"]=sha(
        out/"emission-inventory.json"
    )

    # Only now use reference boundaries for scoring.

    metrics={}

    for variant in (
        "original_sofa",
        "segmental",
        "duration_aware"
    ):
        rows=[]

        for record,prediction in zip(
            manifest["fixtures"],predictions
        ):
            ref=json.loads((
                fixture_root/(record["fixture"]+".json")
            ).read_text())

            intervals=prediction[variant]

            require(
                len(intervals)==2
                and intervals[0][1]<=intervals[1][0]+1e-6,
                "Invalid occurrence structure"
            )

            for i,(segment,interval) in enumerate(
                zip(ref["segments"],intervals)
            ):
                a,b=interval

                require(
                    np.isfinite(a)
                    and np.isfinite(b)
                    and 0<=a<b<=ref["duration_samples"]/44100+.003,
                    "Invalid candidate interval"
                )

                onset=1000*(
                    a-segment["start_sample"]/44100
                )

                offset=1000*(
                    b-segment["end_sample"]/44100
                )

                rows.append({
                    "fixture":record["fixture"],
                    "occurrence":i+1,
                    "sustain_seconds":record["sustain_seconds"],
                    "gap_seconds":record["gap_seconds"],
                    "pitch":record["pitch_condition"],
                    "onset_error_ms":float(onset),
                    "offset_error_ms":float(offset),
                    "duration_error_ms":float(offset-onset)
                })

        metrics[variant]=rows

    def summarize(rows):
        result={"segments":len(rows)}

        for key in (
            "onset_error_ms",
            "offset_error_ms",
            "duration_error_ms"
        ):
            values=np.array([r[key] for r in rows])
            absolute=np.abs(values)

            result[key]={
                "signed_bias_ms":float(values.mean()),
                "mae_ms":float(absolute.mean()),
                "median_absolute_ms":float(np.median(absolute)),
                "p95_absolute_ms":float(np.percentile(absolute,95)),
                "max_absolute_ms":float(absolute.max()),
                "within_200ms":int((absolute<=200).sum()),
                "within_300ms":int((absolute<=300).sum())
            }

        return result

    comparisons={}

    for candidate in ("segmental","duration_aware"):
        reference=(
            "segmental"
            if candidate=="duration_aware"
            else "original_sofa"
        )

        changes={}

        for key in (
            "onset_error_ms",
            "offset_error_ms",
            "duration_error_ms"
        ):
            delta=np.array([
                abs(a[key])-abs(b[key])
                for a,b in zip(
                    metrics[candidate],
                    metrics[reference]
                )
            ])

            changes[key]={
                "improved":int((delta<-.001).sum()),
                "worsened":int((delta>.001).sum()),
                "unchanged":int((np.abs(delta)<=.001).sum()),
                "regressions_over_80ms":int((delta>80).sum()),
                "maximum_regression_ms":float(max(0,delta.max()))
            }

        comparisons[candidate]={
            "reference":reference,
            "changes":changes
        }

    report.update({
        "baseline_replay_verified":True,
        "fixture_count":20,
        "duration_penalty":{
            "weight":1,
            "center_seconds":1,
            "log_sigma":1.5,
            "maximum_duration":None
        },
        "decoder_variants":{
            name:{
                "coverage":len(rows)/40,
                "sustained":summarize([
                    r for r in rows if r["occurrence"]==1
                ]),
                "following":summarize([
                    r for r in rows if r["occurrence"]==2
                ]),
                "by_gap":{
                    str(g):summarize([
                        r for r in rows
                        if r["occurrence"]==1
                        and r["gap_seconds"]==g
                    ])
                    for g in [0,.25]
                }
            }
            for name,rows in metrics.items()
        },
        "paired_comparisons":comparisons,
        "natural_singing":False,
        "independent_validation":False,
        "training_performed":False,
        "ctc_blank_modified":False,
        "result":"cohort_evaluated"
    })

    save("segment-metrics.json",metrics)

except Exception as exc:
    report["result"] = "incomplete"
    report["exception_type"] = type(exc).__name__

    report["diagnostic_stage"] = (
        "inference"
        if report.get("strict_state_load")
        else "architecture_qualification"
    )

    report["diagnostic"] = str(exc).replace(
        str(Path.home()), "$HOME"
    ).replace(str(root), "$RESEARCH_ROOT")

    (out/"private-traceback.txt").write_text(
        traceback.format_exc()
    )

    traceback.print_exc()

save("results.json", report)

save("status.json", {
    "scientific_status":
        "executed"
        if report["result"] == "cohort_evaluated"
        else "incomplete"
})

print(json.dumps(report, indent=2), flush=True)
