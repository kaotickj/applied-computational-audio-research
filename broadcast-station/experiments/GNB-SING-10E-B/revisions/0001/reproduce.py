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
    "experiment": "GNB-SING-10E-B",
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

    report.update({
        "protocol": "Fresh cohort frozen decoder comparison",
        "new_inference": True,
        "candidate_parameters_frozen": True,
        "fresh_development_cohort": True,
        "independent_validation": False,
        "natural_singing": False,
        "parameter_search": False
    })

    def verified(path, digest):
        require(
            sha(path) == digest,
            "Checksum mismatch: " + path.name
        )
        return path

    def read(path):
        return json.loads(path.read_text())

    def journal(number, revision, commit):
        path = (
            root / "experiment-journals"
            / f"broadcast-station--GNB-SING-{number}--{revision}"
        )

        receipt = read(path / "finalization.json")

        require(
            receipt["commit"] == commit
            and receipt["academic"] == "verified"
            and receipt["outcome"] == "executed",
            "Parent receipt mismatch: " + number
        )

        return path, Path(
            read(path / "registration.json")["evidence_root"]
        )

    j10e, e10e = journal(
        "10E-A", 1,
        "9ec6e1a6b95eb664bf879bb579e9c11b172ec6ad"
    )

    j10d, _ = journal(
        "10D", 1,
        "ea49f1539305340c957c6228df9cfd6eeacf8119"
    )

    j10c, _ = journal(
        "10C", 1,
        "ff325626bd13400946fc7ee16705e3d96f520a57"
    )

    j08, _ = journal(
        "08", 1,
        "8575890bb4e358eba2f5c77618ec8d585fbbb6cb"
    )

    j09, _ = journal(
        "09", 1,
        "a14d44d45e07deb68edb6692faf4b96c24d17741"
    )

    inputs = read(verified(
        j10e / "package/inputs.json",
        "7d17e7762fab9c1ffb5872e85034394ffd64eeeb7e1e460fe5546ba8d8c69163"
    ))

    protocol = read(verified(
        j10d / "package/protocol.json",
        "7ab9c26e8dbf75b52b6e54c9e2feed9f0999facf80b1a046e5159d459fa7b65b"
    ))

    save("protocol.json", protocol)

    require(
        len(inputs) == 96
        and len({r["fixture"] for r in inputs}) == 96
        and len({r["audio_sha256"] for r in inputs}) == 96,
        "Incomplete or duplicate fresh cohort"
    )

    verified(
        model_dir / "vocab.yaml",
        "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
    )

    source08 = verified(
        j08 / "package/reproduce.py",
        "98e6fb0c97886e15f1527d2a73b00b0866a3858ee837648e409cf8e3c9bce774"
    )

    source09 = verified(
        j09 / "package/reproduce.py",
        "4764ef6235116e64785a0ea6f95b5a79348d8715fb110ee80f8ec69ea959f6de"
    )

    source10c = verified(
        j10c / "package/reproduce.py",
        "9904550ead81468d5996eedcfbc98a790505b759a5dc5a13e78c81a125a7015b"
    )

    source10d = verified(
        j10d / "package/reproduce.py",
        "8df9f2181d96e1ae6702bfe8551c08bcd1164f163076a39aad9009589c8aecdb"
    )

    def extract(path, names, constants=()):
        tree = ast.parse(path.read_text())

        selected = []

        found_functions = set()
        found_constants = set()

        for node in tree.body:
            if (
                isinstance(node, ast.FunctionDef)
                and node.name in names
            ):
                selected.append(node)
                found_functions.add(node.name)

            elif isinstance(node, ast.Assign):
                targets = {
                    t.id for t in node.targets
                    if isinstance(t, ast.Name)
                }

                if targets.intersection(constants):
                    require(
                        targets.issubset(constants),
                        "Unexpected constant assignment"
                    )

                    ast.literal_eval(node.value)

                    selected.append(node)
                    found_constants.update(targets)

        require(
            found_functions == set(names)
            and found_constants == set(constants),
            "Frozen source extraction mismatch"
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
                    body=selected,
                    type_ignores=[]
                ),
                str(path), "exec"
            ),
            namespace
        )

        return namespace

    decoder = extract(
        source08,
        {"baseline_decode"}
    )["baseline_decode"]

    original_activity = extract(
        source09,
        {"activity_contribution"}
    )["activity_contribution"]

    rms_profile = extract(
        source10c,
        {"rms_profile"}
    )["rms_profile"]

    frozen = extract(
        source10d,
        {
            "activity_from_rms",
            "corrections",
            "geometry"
        },
        {
            "MIDPOINT",
            "SLOPE",
            "CLIP_LOW",
            "CLIP_HIGH"
        }
    )

    require(
        frozen["MIDPOINT"]
            == protocol["activity_midpoint"]
        and frozen["SLOPE"]
            == protocol["activity_slope"]
        and [
            frozen["CLIP_LOW"],
            frozen["CLIP_HIGH"]
        ] == protocol["activity_clip"],
        "Frozen parameter mismatch"
    )

    corrections = frozen["corrections"]
    geometry = frozen["geometry"]

    variants = (
        "baseline",
        "original_activity",
        "floor_subtraction",
        "reliability_weighted"
    )

    require(
        list(variants) == protocol["variants"],
        "Variant inventory mismatch"
    )

    ids = [
        vocab[x] for x in ("SP", "aa", "iy")
    ]

    dt = mel_config["hop_length"] / (
        mel_config["sample_rate"]
        * mel_config["scale_factor"]
    )

    evidence = out / "private-emissions"
    evidence.mkdir()

    predictions = []
    inventory = []
    diagnostics = []
    metrics = []
    silence_metrics = []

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

    # Reference-bearing files remain unopened.
    for index, record in enumerate(inputs, start=1):
        name = record["fixture"]

        require(
            record["phonemes"] == ["aa", "iy"],
            "Unexpected phoneme sequence"
        )

        audio_file = verified(
            e10e / "fixtures" / (name + ".wav"),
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
        ) as data:

            selected = data["frame_logits"][
                :, ids
            ].astype(np.float64)

        selected -= selected.max(
            axis=1,
            keepdims=True
        )

        logp = selected - np.log(
            np.exp(selected).sum(
                axis=1,
                keepdims=True
            )
        )

        activity, scale = original_activity(
            audio_file, T, dt
        )

        rms, relative, unclipped, rms_scale = (
            rms_profile(audio_file, T, dt)
        )

        require(
            abs(scale - rms_scale) < 1e-10,
            "RMS profile mismatch"
        )

        rebuilt, _ = frozen["activity_from_rms"](rms)

        require(
            np.allclose(
                rebuilt,
                activity,
                atol=1e-10,
                rtol=0
            ),
            "Frozen activity score mismatch"
        )

        floor_scores, weighted_scores, details = (
            corrections(rms, activity)
        )

        candidates = {
            "baseline":
                decoder(logp, dt),

            "original_activity":
                decoder(logp + activity, dt),

            "floor_subtraction":
                decoder(logp + floor_scores, dt),

            "reliability_weighted":
                decoder(logp + weighted_scores, dt)
        }

        def equal(a, b):
            return bool(np.allclose(
                candidates[a],
                candidates[b],
                atol=1e-8,
                rtol=0
            ))

        if details["floor"] == 0:
            require(
                equal(
                    "floor_subtraction",
                    "original_activity"
                )
                and equal(
                    "reliability_weighted",
                    "original_activity"
                ),
                "Zero-floor parity failure"
            )

        if details["reliability_fallback"]:
            require(
                equal(
                    "reliability_weighted",
                    "baseline"
                ),
                "Weighted fallback parity failure"
            )

        if details["corrected_activity"]["fallback"]:
            require(
                equal(
                    "floor_subtraction",
                    "baseline"
                ),
                "Floor fallback parity failure"
            )

        geometries = {
            variant: geometry(intervals, T, dt)
            for variant, intervals in candidates.items()
        }

        predictions.append({
            "fixture": name,
            "variants": {
                variant: np.asarray(intervals).tolist()
                for variant, intervals in candidates.items()
            }
        })

        diagnostics.append({
            "fixture": name,
            "frames": T,
            "frame_period_seconds": dt,
            "correction": details,
            "geometry": geometries
        })

        save("predictions.json", predictions)
        save("diagnostics.json", diagnostics)

        print(
            f"[{index}/96] {name}: "
            "fresh emissions and four frozen decodes",
            flush=True
        )

    require(
        len(predictions)
            == len(inventory)
            == len(diagnostics)
            == 96,
        "Incomplete inference cohort"
    )

    report.update({
        "predictions_sha256":
            sha(out / "predictions.json"),
        "diagnostics_sha256":
            sha(out / "diagnostics.json"),
        "emission_inventory_sha256":
            sha(out / "emission-inventory.json"),
        "frozen_protocol_sha256":
            sha(out / "protocol.json"),
        "prediction_freeze_completed": True
    })

    save("results.json", report)

    # Reference access begins only after prediction freeze.
    refs = read(verified(
        j10e / "package/references.json",
        "151acde5f6ef0cf588fb04655578890210bcbcdeb669e74bfd2bd31ae6b7c196"
    ))

    gain_controls = read(verified(
        j10e / "package/gain-controls.json",
        "7e5abb33f706285ac0d3a8db3e7e1f64616d8a37280d8582206e3aaa659aa0fb"
    ))

    ref_index = {
        r["fixture"]: r for r in refs
    }

    input_index = {
        r["fixture"]: r for r in inputs
    }

    diag_index = {
        r["fixture"]: r for r in diagnostics
    }

    pred_index = {
        r["fixture"]: r for r in predictions
    }

    require(
        len(refs) == 96
        and len(gain_controls) == 12
        and set(ref_index)
            == set(input_index)
            == set(pred_index),
        "Reference inventory mismatch"
    )

    def overlap(a, b):
        return max(
            0.0,
            min(a[1], b[1])
                - max(a[0], b[0])
        )

    def total_overlap(a, b):
        return sum(
            overlap(x, y)
            for x in a
            for y in b
        )

    def silence_intervals(lexical, end):
        a, b = lexical[0]
        c, d = lexical[1]

        return [
            [0.0, a],
            [b, c],
            [d, end]
        ]

    def clip_intervals(intervals, end):
        return [
            [
                min(max(a, 0.0), end),
                min(max(b, 0.0), end)
            ]
            for a, b in intervals
        ]

    keys = (
        "onset_error_ms",
        "offset_error_ms",
        "duration_error_ms"
    )

    for prediction in predictions:
        name = prediction["fixture"]
        entry = ref_index[name]
        diagnostic = diag_index[name]

        ref = read(verified(
            e10e / "references" / (name + ".json"),
            entry["reference_sha256"]
        ))

        require(
            ref["audio_sha256"]
                == input_index[name]["audio_sha256"]
            and len(ref["segments"]) == 2
            and ref["duration_samples"]
                == input_index[name]["duration_samples"],
            "Reference provenance mismatch"
        )

        reference_lexical = [
            [
                s["start_sample"] / 44100,
                s["end_sample"] / 44100
            ]
            for s in ref["segments"]
        ]

        audio_end = ref["duration_samples"] / 44100

        decoded_end = (
            diagnostic["frames"]
            * diagnostic["frame_period_seconds"]
        )

        # Silence comparison uses shared decoded/audio span.
        # Endpoint errors retain their original timestamps.
        common_end = min(audio_end, decoded_end)

        require(
            abs(audio_end - decoded_end) <= dt + 1e-6,
            "Unexpected decoded-span discrepancy"
        )

        ref_lexical = clip_intervals(
            reference_lexical,
            common_end
        )

        ref_silence = silence_intervals(
            ref_lexical,
            common_end
        )

        ref_sp_duration = sum(
            b - a for a, b in ref_silence
        )

        duty = float(entry["vocal_duty_cycle"])

        require(
            abs(
                duty - ref["vocal_duty_cycle"]
            ) < 1e-12,
            "Reference duty-cycle mismatch"
        )

        duty_stratum = (
            "low"
            if duty < 0.70
            else "medium"
            if duty < 0.95
            else "high"
        )

        for variant in variants:
            intervals = prediction["variants"][variant]

            for occurrence, (
                segment, interval
            ) in enumerate(
                zip(ref["segments"], intervals),
                start=1
            ):
                a, b = interval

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
                    "vocal_duty_cycle": duty,
                    "duty_stratum": duty_stratum,
                    "occurrence": occurrence,
                    "onset_error_ms": onset,
                    "offset_error_ms": offset,
                    "duration_error_ms": offset - onset
                })

            lexical = clip_intervals(
                intervals,
                common_end
            )

            predicted_silence = silence_intervals(
                lexical,
                common_end
            )

            absorbed = total_overlap(
                ref_silence,
                lexical
            )

            false_silence = total_overlap(
                ref_lexical,
                predicted_silence
            )

            regions = {}

            for region, region_interval in zip(
                ("leading", "internal", "trailing"),
                ref_silence
            ):
                duration = (
                    region_interval[1]
                    - region_interval[0]
                )

                lost = total_overlap(
                    [region_interval],
                    lexical
                )

                regions[region] = {
                    "reference_ms": 1000 * duration,
                    "absorbed_ms": 1000 * lost,
                    "reference_present": duration > 1e-9,
                    "fully_absorbed": bool(
                        duration > 1e-9
                        and lost >= duration - 1e-9
                    )
                }

            full_geometry = diagnostic[
                "geometry"
            ][variant]["complete_collapse"]

            silence_metrics.append({
                "fixture": name,
                "variant": variant,
                "condition": entry["condition"],
                "base_configuration":
                    entry["base_configuration"],
                "duty_stratum": duty_stratum,
                "vocal_duty_cycle": duty,
                "reference_silence_ms":
                    1000 * ref_sp_duration,
                "reference_silence_absorbed_ms":
                    1000 * absorbed,
                "false_silence_inserted_ms":
                    1000 * false_silence,
                "predicted_zero_sp":
                    full_geometry,
                "erroneous_complete_collapse": bool(
                    full_geometry
                    and ref_sp_duration > 1e-9
                ),
                "legitimate_zero_sp": bool(
                    full_geometry
                    and ref_sp_duration <= 1e-9
                ),
                "regions": regions
            })

        save("metrics.json", metrics)
        save("silence-metrics.json", silence_metrics)

    require(
        len(metrics) == 768
        and len(silence_metrics) == 384,
        "Incomplete scored cohort"
    )

    def summarize(rows):
        result = {"n": len(rows)}

        for key in keys:
            v = np.array([
                r[key] for r in rows
            ])

            a = np.abs(v)

            result[key] = {
                "bias_ms": float(v.mean()),
                "mae_ms": float(a.mean()),
                "median_absolute_ms":
                    float(np.median(a)),
                "p95_absolute_ms":
                    float(np.percentile(a, 95)),
                "maximum_absolute_ms":
                    float(a.max()),
                "within_20ms":
                    int((a <= 20).sum()),
                "within_50ms":
                    int((a <= 50).sum()),
                "within_100ms":
                    int((a <= 100).sum())
            }

        return result

    def summarize_silence(rows):
        result = {
            "fixtures": len(rows),
            "erroneous_complete_collapses": sum(
                r["erroneous_complete_collapse"]
                for r in rows
            ),
            "legitimate_zero_sp": sum(
                r["legitimate_zero_sp"]
                for r in rows
            ),
            "reference_silence_ms": sum(
                r["reference_silence_ms"]
                for r in rows
            ),
            "absorbed_silence_ms": sum(
                r["reference_silence_absorbed_ms"]
                for r in rows
            ),
            "false_silence_ms": sum(
                r["false_silence_inserted_ms"]
                for r in rows
            ),
            "mean_false_silence_ms": float(np.mean([
                r["false_silence_inserted_ms"]
                for r in rows
            ])),
            "regions": {}
        }

        for region in (
            "leading",
            "internal",
            "trailing"
        ):
            items = [
                r["regions"][region]
                for r in rows
            ]

            result["regions"][region] = {
                "reference_present_count": sum(
                    x["reference_present"]
                    for x in items
                ),
                "fully_absorbed_count": sum(
                    x["fully_absorbed"]
                    for x in items
                ),
                "reference_ms": sum(
                    x["reference_ms"]
                    for x in items
                ),
                "absorbed_ms": sum(
                    x["absorbed_ms"]
                    for x in items
                )
            }

        return result

    def paired(rows, candidate, control):
        a = {
            (r["fixture"], r["occurrence"]): r
            for r in rows
            if r["variant"] == candidate
        }

        b = {
            (r["fixture"], r["occurrence"]): r
            for r in rows
            if r["variant"] == control
        }

        require(
            set(a) == set(b),
            "Unmatched evaluation pairs"
        )

        result = {"n": len(a)}

        for key in keys:
            delta = np.array([
                abs(a[k][key]) - abs(b[k][key])
                for k in sorted(a)
            ])

            result[key] = {
                "mae_change_ms":
                    float(delta.mean()),
                "improved":
                    int((delta < -0.001).sum()),
                "unchanged":
                    int((np.abs(delta) <= 0.001).sum()),
                "worsened":
                    int((delta > 0.001).sum()),
                "regressions_over_20ms":
                    int((delta > 20).sum()),
                "regressions_over_80ms":
                    int((delta > 80).sum()),
                "maximum_regression_ms":
                    float(max(0, delta.max()))
            }

        return result

    conditions = sorted({
        r["condition"] for r in refs
    })

    require(
        len(conditions) == 16,
        "Condition inventory mismatch"
    )

    groups = {}

    for variant in variants:
        rows = [
            r for r in metrics
            if r["variant"] == variant
        ]

        sp_rows = [
            r for r in silence_metrics
            if r["variant"] == variant
        ]

        require(
            len(rows) == 192
            and len(sp_rows) == 96,
            "Variant coverage mismatch"
        )

        groups[variant] = {
            "all": summarize(rows),
            "silence": summarize_silence(sp_rows),
            "by_condition": {},
            "by_base": {},
            "by_duty_stratum": {}
        }

        for field, values, destination in (
            (
                "condition",
                conditions,
                "by_condition"
            ),
            (
                "base_configuration",
                list(range(1, 7)),
                "by_base"
            ),
            (
                "duty_stratum",
                ["low", "medium", "high"],
                "by_duty_stratum"
            )
        ):
            for value in values:
                subset = [
                    r for r in rows
                    if r[field] == value
                ]

                sp_subset = [
                    r for r in sp_rows
                    if r[field] == value
                ]

                if not subset:
                    continue

                groups[variant][destination][str(value)] = {
                    "timing": summarize(subset),
                    "silence": summarize_silence(
                        sp_subset
                    )
                }

    comparisons = {}

    for candidate in variants[1:]:
        comparisons[candidate] = {}

        for control in variants:
            if control == candidate:
                continue

            comparisons[candidate][control] = {
                "all": paired(
                    metrics,
                    candidate,
                    control
                ),
                "by_condition": {
                    condition: paired(
                        [
                            r for r in metrics
                            if r["condition"] == condition
                        ],
                        candidate,
                        control
                    )
                    for condition in conditions
                },
                "by_base": {
                    str(base): paired(
                        [
                            r for r in metrics
                            if r["base_configuration"] == base
                        ],
                        candidate,
                        control
                    )
                    for base in range(1, 7)
                }
            }

    gain_results = []

    for pair in gain_controls:
        normal = pair["original"]
        attenuated = pair["attenuated"]

        for variant in variants:
            a = np.asarray(
                pred_index[normal]["variants"][variant]
            )

            b = np.asarray(
                pred_index[attenuated]["variants"][variant]
            )

            delta = np.abs(a - b) * 1000

            gain_results.append({
                "original": normal,
                "attenuated": attenuated,
                "variant": variant,
                "mean_boundary_shift_ms":
                    float(delta.mean()),
                "maximum_boundary_shift_ms":
                    float(delta.max()),
                "exact_interval_parity": bool(
                    np.allclose(
                        a,
                        b,
                        atol=1e-8,
                        rtol=0
                    )
                )
            })

    require(
        len(gain_results) == 48,
        "Gain-control evaluation mismatch"
    )

    save("gain-results.json", gain_results)

    report.update({
        "result": "cohort_evaluated",
        "fixture_count": 96,
        "condition_count": 16,
        "base_configurations": 6,
        "occurrences_per_variant": 192,
        "total_scored_intervals": 768,
        "frozen_candidate_protocol_verified": True,
        "groups": groups,
        "comparisons": comparisons,
        "fallback_counts": {
            "floor_subtraction": sum(
                d["correction"]["corrected_activity"]["fallback"]
                for d in diagnostics
            ),
            "reliability_weighted": sum(
                d["correction"]["reliability_fallback"]
                for d in diagnostics
            )
        },
        "gain_control_summary": {
            variant: {
                "pairs": 12,
                "exact_parity_pairs": sum(
                    r["exact_interval_parity"]
                    for r in gain_results
                    if r["variant"] == variant
                ),
                "mean_boundary_shift_ms": float(
                    np.mean([
                        r["mean_boundary_shift_ms"]
                        for r in gain_results
                        if r["variant"] == variant
                    ])
                ),
                "maximum_boundary_shift_ms": max(
                    r["maximum_boundary_shift_ms"]
                    for r in gain_results
                    if r["variant"] == variant
                )
            }
            for variant in variants
        },
        "metrics_sha256":
            sha(out / "metrics.json"),
        "silence_metrics_sha256":
            sha(out / "silence-metrics.json"),
        "gain_results_sha256":
            sha(out / "gain-results.json"),
        "limitations": [
            "Fresh synthetic development cohort",
            "Only six distinct base vocal configurations",
            "Related perturbations are not independent replicates",
            "Two known lexical phoneme identities",
            "No unvoiced lexical evaluation",
            "Silence comparison uses common decoded/audio span",
            "Dry-source reference boundaries",
            "No natural singing validation",
            "No lexical recognition accuracy claim",
            "No parameter tuning or production promotion"
        ]
    })

    save("results.json", report)

    save("status.json", {
        "scientific_status": "executed"
    })

except Exception as exc:
    report["result"] = "incomplete"
    report["exception_type"] = type(exc).__name__

    report["diagnostic"] = str(exc).replace(
        str(Path.home()), "$HOME"
    )

    save("results.json", report)

    save("status.json", {
        "scientific_status": "incomplete"
    })

    traceback.print_exc()

    raise

print(json.dumps(report, indent=2), flush=True)
