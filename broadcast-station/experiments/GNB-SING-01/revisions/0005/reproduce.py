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
    "experiment": "GNB-SING-01",
    "revision": 5,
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

    # Deterministic synthetic harmonic signal.
    # This is a compatibility smoke test, not a
    # natural singing or timing-accuracy benchmark.

    sr = mel_config["sample_rate"]
    t = np.arange(sr, dtype=np.float64)/sr

    audio = sum(
        np.sin(2*np.pi*220*k*t)/k
        for k in range(1, 9)
    )

    audio *= np.sin(np.pi*t)**2
    audio = (audio * .15).astype(np.float32)

    waveform = torch.from_numpy(audio)

    print("=== SOFA CPU INFERENCE SMOKE TEST ===", flush=True)

    started = time.monotonic()

    with torch.inference_mode():
        mel = frontend(waveform[None])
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

        phonemes, intervals, words, word_times, confidence, _, _ = (
            model._infer_once(
                mel,
                1.0,
                ["SP", "aa", "SP"],
                ["ah"],
                [-1, 0, -1],
                False,
                False
            )
        )

    elapsed = time.monotonic()-started

    require(
        words.tolist() == ["ah"],
        "Word occurrence mismatch"
    )

    require(
        np.isfinite(word_times).all()
        and np.isfinite(intervals).all()
        and np.isfinite(confidence),
        "Nonfinite inference output"
    )

    require(
        word_times.shape == (1, 2)
        and 0 <= word_times[0, 0]
        < word_times[0, 1] <= 1.003,
        "Invalid word interval"
    )

    report["smoke_test"] = {
        "synthetic_signal": True,
        "elapsed_seconds": elapsed,
        "mel_shape": list(mel.shape),
        "phonemes": phonemes.tolist(),
        "phoneme_intervals": intervals.tolist(),
        "words": words.tolist(),
        "word_intervals": word_times.tolist(),
        "confidence": float(confidence),
        "source_hashes": {
            "forced_alignment.py": sha(task_file),
            "spec.py": sha(spec_file)
        }
    }

    report["result"] = "cpu_smoke_test_passed"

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
        if report["result"] == "cpu_smoke_test_passed"
        else "incomplete"
})

print(json.dumps(report, indent=2), flush=True)
