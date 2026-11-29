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
    "experiment": "GNB-SING-04",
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

    predictions = []
    started = time.monotonic()

    for record in manifest["fixtures"]:
        name = record["fixture"]

        audio_file = fixture_root/(name+".wav")
        ref_file = fixture_root/(name+".json")

        require(
            sha(audio_file)==record["audio_sha256"]
            and sha(ref_file)==record["reference_sha256"],
            "Frozen fixture identity mismatch"
        )

        row = {"fixture": name}

        try:
            with wave.open(str(audio_file),"rb") as w:
                require(
                    w.getnchannels()==1
                    and w.getsampwidth()==2
                    and w.getframerate()==44100
                    and w.getnframes()==record["duration_samples"],
                    "Invalid audio format"
                )

                audio = np.frombuffer(
                    w.readframes(w.getnframes()),
                    dtype="<i2"
                ).astype(np.float32)/32768

            seconds = len(audio)/44100

            tick = time.monotonic()

            with torch.inference_mode():
                mel = frontend(
                    torch.from_numpy(audio)[None]
                )

                mel = (mel-mel.mean())/mel.std()

                mel = repeat(
                    mel,
                    "B C T -> B C (T N)",
                    N=mel_config["scale_factor"]
                )

                require(
                    bool(torch.isfinite(mel).all()),
                    "Invalid mel features"
                )

                # Identical input for every condition.
                # No true duration or silence-gap label supplied.
                ph, pt, words, wt, conf, _, _ = (
                    model._infer_once(
                        mel, seconds,
                        ["SP","aa","SP","iy","SP"],
                        ["ah","ee"],
                        [-1,0,-1,1,-1],
                        False,False
                    )
                )

            require(
                np.isfinite(pt).all()
                and np.isfinite(wt).all()
                and np.isfinite(conf),
                "Nonfinite predictions"
            )

            row.update({
                "phonemes":ph.tolist(),
                "phoneme_intervals":pt.tolist(),
                "words":words.tolist(),
                "word_intervals":wt.tolist(),
                "confidence":float(conf),
                "elapsed_seconds":
                    time.monotonic()-tick,
                "status":"predicted"
            })

        except Exception as exc:
            row.update(
                status="failed",
                exception_type=type(exc).__name__
            )
            traceback.print_exc()

        predictions.append(row)
        save("predictions.json", predictions)

        print(name,row["status"],flush=True)

    report["total_cohort_seconds"] = (
        time.monotonic()-started
    )

    # Freeze predictions before reading reference boundaries
    # for scoring. Never select or modify candidates by error.
    report["predictions_sha256"] = sha(
        out/"predictions.json"
    )

    metrics = []
    invalid = []

    for record, prediction in zip(
        manifest["fixtures"],predictions
    ):
        ref = json.loads((
            fixture_root/(record["fixture"]+".json")
        ).read_text())

        require(
            ref == {
                k:v for k,v in record.items()
                if k!="reference_sha256"
            },
            "Reference content mismatch"
        )

        if prediction["status"]!="predicted":
            invalid.append(record["fixture"])
            continue

        intervals = np.asarray(
            prediction["word_intervals"],
            dtype=float
        )

        if (
            prediction["words"]!=["ah","ee"]
            or prediction["phonemes"]!=["aa","iy"]
            or intervals.shape!=(2,2)
            or np.any(intervals[:,1]<=intervals[:,0])
            or np.any(intervals<0)
            or intervals[0,1]>intervals[1,0]+1e-6
            or intervals[-1,1]>
                ref["duration_samples"]/44100+.003
        ):
            invalid.append(record["fixture"])
            continue

        for i,(segment,interval) in enumerate(
            zip(ref["segments"],intervals)
        ):
            true_start=segment["start_sample"]/44100
            true_end=segment["end_sample"]/44100

            onset=1000*(interval[0]-true_start)
            offset=1000*(interval[1]-true_end)

            metrics.append({
                "fixture":record["fixture"],
                "sustain_seconds":record["sustain_seconds"],
                "pitch":record["pitch_condition"],
                "gap_seconds":record["gap_seconds"],
                "occurrence":i+1,
                "onset_error_ms":float(onset),
                "offset_error_ms":float(offset),
                "duration_error_ms":float(offset-onset),
                "predicted_duration_seconds":
                    float(interval[1]-interval[0])
            })

    def summarize(rows):
        result={"segments":len(rows)}

        for key in (
            "onset_error_ms",
            "offset_error_ms",
            "duration_error_ms"
        ):
            if not rows:
                result[key]=None
                continue

            signed=np.array([r[key] for r in rows])
            absolute=np.abs(signed)

            result[key]={
                "signed_bias_ms":float(signed.mean()),
                "mae_ms":float(absolute.mean()),
                "median_absolute_ms":
                    float(np.median(absolute)),
                "p95_absolute_ms":
                    float(np.percentile(absolute,95)),
                "max_absolute_ms":float(absolute.max()),
                "within_200ms":int((absolute<=200).sum()),
                "within_300ms":int((absolute<=300).sum())
            }

        return result

    sustained=[r for r in metrics if r["occurrence"]==1]
    following=[r for r in metrics if r["occurrence"]==2]

    report.update({
        "expected_fixtures":20,
        "expected_segments":40,
        "scored_segments":len(metrics),
        "invalid_or_failed_fixtures":invalid,
        "coverage":len(metrics)/40,
        "sustained_vowel":summarize(sustained),
        "following_vowel":summarize(following),
        "by_duration":{
            str(d):summarize([
                r for r in sustained
                if r["sustain_seconds"]==d
            ])
            for d in [.5,1,2,4,8]
        },
        "by_pitch":{
            p:summarize([
                r for r in sustained if r["pitch"]==p
            ])
            for p in ["constant","stepped"]
        },
        "by_gap":{
            str(g):summarize([
                r for r in sustained if r["gap_seconds"]==g
            ])
            for g in [0,.25]
        },
        "segment_metrics":metrics,
        "natural_singing":False,
        "reference_type":"construction-defined sample intervals",
        "result":"cohort_evaluated"
    })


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
