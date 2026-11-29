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
    "experiment": "GNB-SING-10B",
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

save("results.json", report)
save("predictions.json", [])
save("emission-inventory.json", [])
save("metrics.json", [])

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
    import itertools

    report["protocol"] = "Frozen activity robustness comparison"
    report["new_inference"] = True
    report["activity_parameters_frozen"] = True

    def verified(path, expected):
        require(
            sha(path) == expected,
            "Checksum mismatch: " + path.name
        )
        return path

    journals = root / "experiment-journals"

    j10 = journals / "broadcast-station--GNB-SING-10A--2"
    j09 = journals / "broadcast-station--GNB-SING-09--1"
    j08 = journals / "broadcast-station--GNB-SING-08--1"

    for journal_path, expected_commit in (
        (j10, "1fb383de653ada117a29a3f0e3cc0303d3b3ce5b"),
        (j09, "a14d44d45e07deb68edb6692faf4b96c24d17741"),
        (j08, "8575890bb4e358eba2f5c77618ec8d585fbbb6cb")
    ):
        receipt = json.loads(
            (journal_path / "finalization.json").read_text()
        )

        require(
            receipt["commit"] == expected_commit
            and receipt["academic"] == "verified"
            and receipt["outcome"] == "executed",
            "Parent receipt mismatch"
        )

    fixture_evidence = Path(json.loads(
        (j10 / "registration.json").read_text()
    )["evidence_root"])

    fixture_root = fixture_evidence / "fixtures"

    inputs = json.loads(verified(
        j10 / "package/inputs.json",
        "667ac926590f70f916425c1341c7f7f3158970384f221fc59faa718ab8ec6db0"
    ).read_text())

    require(len(inputs) == 94, "Incomplete cohort")

    require(
        len({r["fixture"] for r in inputs}) == 94
        and len({r["audio_sha256"] for r in inputs}) == 94,
        "Duplicate input identity"
    )

    verified(
        model_dir / "vocab.yaml",
        "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
    )

    frozen08 = verified(
        j08 / "package/reproduce.py",
        "98e6fb0c97886e15f1527d2a73b00b0866a3858ee837648e409cf8e3c9bce774"
    )

    frozen09 = verified(
        j09 / "package/reproduce.py",
        "4764ef6235116e64785a0ea6f95b5a79348d8715fb110ee80f8ec69ea959f6de"
    )

    def extract(path, name):
        tree = ast.parse(path.read_text())

        functions = [
            n for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == name
        ]

        require(
            len(functions) == 1,
            "Unexpected decoder source structure"
        )

        namespace = {
            "np": np,
            "wave": wave,
            "require": require,
            "itertools": itertools
        }

        exec(
            compile(
                ast.Module(
                    body=functions,
                    type_ignores=[]
                ),
                str(path), "exec"
            ),
            namespace
        )

        return namespace[name]

    decoder = extract(
        frozen08, "baseline_decode"
    )

    activity_function = extract(
        frozen09, "activity_contribution"
    )

    ids = [vocab[x] for x in ("SP", "aa", "iy")]

    dt = mel_config["hop_length"] / (
        mel_config["sample_rate"]
        * mel_config["scale_factor"]
    )

    evidence = out / "private-emissions"
    evidence.mkdir()

    predictions = []
    inventory = []
    metrics = []

    captured = []
    original_forward = model.forward

    def capture_forward(*args, **kwargs):
        result = original_forward(*args, **kwargs)

        captured.append([
            x.detach().float().cpu().numpy().copy()
            for x in result
        ])

        return result

    model.forward = capture_forward

    # No reference inventory access during inference.
    for index, record in enumerate(inputs, start=1):
        name = record["fixture"]

        require(
            record["phonemes"] == ["aa", "iy"],
            "Unexpected phoneme sequence"
        )

        audio_file = verified(
            fixture_root / (name + ".wav"),
            record["audio_sha256"]
        )

        with wave.open(str(audio_file), "rb") as w:
            require(
                w.getframerate() == 44100
                and w.getnchannels() == 1
                and w.getsampwidth() == 2
                and w.getnframes()
                    == record["duration_samples"],
                "Unexpected waveform format"
            )

            audio = np.frombuffer(
                w.readframes(w.getnframes()),
                dtype="<i2"
            ).astype(np.float32) / 32768

        seconds = len(audio) / 44100

        captured.clear()
        started = time.monotonic()

        with torch.inference_mode():
            mel = frontend(
                torch.from_numpy(audio)[None]
            )

            mel = (mel - mel.mean()) / mel.std()

            mel = repeat(
                mel,
                "B C T -> B C (T N)",
                N=mel_config["scale_factor"]
            )

            model._infer_once(
                mel,
                seconds,
                ["SP", "aa", "SP", "iy", "SP"],
                ["ah", "ee"],
                [-1, 0, -1, 1, -1],
                False,
                False
            )

        require(
            len(captured) == 1,
            "Unexpected forward-pass count"
        )

        frame, edge, ctc_logits = captured[0]

        T = int(
            (
                seconds * mel_config["scale_factor"]
                * mel_config["sample_rate"] + 0.5
            ) / mel_config["hop_length"]
        )

        frame = frame[0, :T]
        edge = edge[0, :T]
        ctc_logits = ctc_logits[0, :T]

        require(
            len(frame) == T
            and len(edge) == T
            and len(ctc_logits) == T,
            "Incomplete emission frames"
        )

        require(
            all(
                np.isfinite(x).all()
                for x in (frame, edge, ctc_logits)
            ),
            "Nonfinite emissions"
        )

        emission_path = evidence / (name + ".npz")

        np.savez_compressed(
            emission_path,
            frame_logits=frame,
            edge_logits=edge,
            ctc_logits=ctc_logits
        )

        inventory.append({
            "fixture": name,
            "audio_sha256": record["audio_sha256"],
            "sha256": sha(emission_path),
            "frames": T,
            "frame_period_seconds": dt,
            "elapsed_seconds":
                time.monotonic() - started
        })

        save("emission-inventory.json", inventory)

        with np.load(
            emission_path,
            allow_pickle=False
        ) as frozen:

            selected = frozen["frame_logits"][
                :, ids
            ].astype(np.float64)

        selected -= selected.max(
            axis=1, keepdims=True
        )

        logp = selected - np.log(
            np.exp(selected).sum(
                axis=1, keepdims=True
            )
        )

        activity, scale = activity_function(
            audio_file, T, dt
        )

        baseline = decoder(logp, dt)
        candidate = decoder(logp + activity, dt)

        predictions.append({
            "fixture": name,
            "baseline": baseline,
            "activity_candidate": candidate,
            "rms_scale": scale
        })

        save("predictions.json", predictions)

        print(
            f"[{index}/94] {name}: "
            "fresh emissions captured and decoded",
            flush=True
        )

    require(
        len(predictions) == len(inventory) == 94,
        "Incomplete inference cohort"
    )

    report["predictions_sha256"] = sha(
        out / "predictions.json"
    )

    report["emission_inventory_sha256"] = sha(
        out / "emission-inventory.json"
    )

    report["prediction_freeze_completed"] = True

    save("results.json", report)

    # Open reference inventories only after freeze.
    refs = json.loads(verified(
        j10 / "package/references.json",
        "20d310bb063fa00b8b74f76abc9703bb5ed44b89b9cd703adb29d934b844971c"
    ).read_text())

    aliases = json.loads(verified(
        j10 / "package/aliases.json",
        "561bf2a6aa258fc2fd434f327c1b0f52392b4002dedca1858e2a146b5c4749b4"
    ).read_text())

    require(
        len(refs) == 94 and len(aliases) == 2,
        "Reference inventory mismatch"
    )

    ref_index = {r["fixture"]: r for r in refs}
    input_index = {r["fixture"]: r for r in inputs}

    require(
        set(ref_index) == set(input_index),
        "Input/reference identity mismatch"
    )

    variants = ("baseline", "activity_candidate")

    for prediction in predictions:
        name = prediction["fixture"]
        entry = ref_index[name]

        reference = json.loads(verified(
            fixture_evidence / "references"
            / (name + ".json"),
            entry["reference_sha256"]
        ).read_text())

        require(
            reference["audio_sha256"]
                == input_index[name]["audio_sha256"]
            and len(reference["segments"]) == 2,
            "Reference provenance mismatch"
        )

        for variant in variants:
            intervals = prediction[variant]

            require(
                len(intervals) == 2
                and intervals[0][1] <= intervals[1][0],
                "Invalid predicted ordering"
            )

            for occurrence, (segment, interval) in enumerate(
                zip(reference["segments"], intervals),
                start=1
            ):
                a, b = interval

                require(
                    0 <= a < b <=
                    reference["duration_samples"] / 44100
                    + 0.003,
                    "Invalid predicted interval"
                )

                onset = 1000 * (
                    a - segment["start_sample"] / 44100
                )

                offset = 1000 * (
                    b - segment["end_sample"] / 44100
                )

                metrics.append({
                    "fixture": name,
                    "variant": variant,
                    "condition": entry["condition"],
                    "base_configuration":
                        entry["base_configuration"],
                    "occurrence": occurrence,
                    "onset_error_ms": onset,
                    "offset_error_ms": offset,
                    "duration_error_ms": offset - onset
                })

        save("metrics.json", metrics)

    keys = (
        "onset_error_ms",
        "offset_error_ms",
        "duration_error_ms"
    )

    def summarize(rows):
        result = {"n": len(rows)}

        for key in keys:
            v = np.array([r[key] for r in rows])
            a = np.abs(v)

            result[key] = {
                "bias": float(v.mean()),
                "mae": float(a.mean()),
                "median_absolute": float(np.median(a)),
                "p95_absolute": float(np.percentile(a, 95)),
                "max_absolute": float(a.max()),
                "within_20ms": int((a <= 20).sum()),
                "within_50ms": int((a <= 50).sum()),
                "within_100ms": int((a <= 100).sum())
            }

        return result

    def paired(rows):
        baseline = {
            (r["fixture"], r["occurrence"]): r
            for r in rows
            if r["variant"] == "baseline"
        }

        candidate = {
            (r["fixture"], r["occurrence"]): r
            for r in rows
            if r["variant"] == "activity_candidate"
        }

        require(
            set(baseline) == set(candidate),
            "Unmatched evaluation pairs"
        )

        result = {"n": len(baseline)}

        for key in keys:
            delta = np.array([
                abs(candidate[k][key])
                - abs(baseline[k][key])
                for k in sorted(baseline)
            ])

            result[key] = {
                "mae_change_ms": float(delta.mean()),
                "improved": int((delta < -0.001).sum()),
                "worsened": int((delta > 0.001).sum()),
                "unchanged": int(
                    (np.abs(delta) <= 0.001).sum()
                ),
                "regressions_over_20ms":
                    int((delta > 20).sum()),
                "regressions_over_80ms":
                    int((delta > 80).sum()),
                "maximum_regression_ms":
                    float(max(0, delta.max()))
            }

        return result

    groups = {}

    conditions = sorted({
        r["condition"] for r in refs
    })

    require(len(conditions) == 24, "Missing conditions")

    for variant in variants:
        rows = [
            r for r in metrics
            if r["variant"] == variant
        ]

        require(
            len(rows) == 188,
            "Incomplete occurrence coverage"
        )

        groups[variant] = {
            "all": summarize(rows),
            "by_condition": {
                condition: summarize([
                    r for r in rows
                    if r["condition"] == condition
                ])
                for condition in conditions
            }
        }

    report.update({
        "result": "cohort_evaluated",
        "fixture_count": 94,
        "occurrences_per_variant": 188,
        "condition_count": 24,
        "alias_count_excluded": 2,
        "groups": groups,
        "paired_all": paired(metrics),
        "paired_by_condition": {
            condition: paired([
                r for r in metrics
                if r["condition"] == condition
            ])
            for condition in conditions
        },
        "metrics_sha256": sha(out / "metrics.json"),
        "natural_singing": False,
        "independent_validation": False,
        "reference_type":
            "construction-defined dry source",
        "limitations": [
            "Synthetic development cohort",
            "Only two lexical phoneme identities",
            "Synthetic accompaniment and breath surrogates",
            "Reverberation scored against dry-source boundaries",
            "Known-text forced alignment, not lexical recognition",
            "No parameter tuning or production promotion"
        ]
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

if report["result"] != "cohort_evaluated":
    sys.exit(1)
