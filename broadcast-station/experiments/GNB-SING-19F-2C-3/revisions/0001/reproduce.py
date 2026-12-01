import ast
import hashlib
import json
import subprocess
import sys
import time
import traceback

from pathlib import Path
from types import SimpleNamespace

OUT = Path.cwd()
ROOT = Path.home() / "AgentShared/research"

EXP = "GNB-SING-19F-2C-3"
PARENT_JOB = "broadcast-station--GNB-SING-19F-2C-2--1"
SOURCE_JOB = "broadcast-station--GNB-SING-19F-2C-1--1"

STATE_SHA = "83e830ee4dd0a37e079db54f0e80aa3fea90ab4d475562542f2d8123ef75ef70"

CLASSIFIER_BLOB = "4e7cdef05a92b8b71ad4b7d5e35135b4b45456b9"
UTILS_BLOB = "e8179cf55bc10c1c622a11d58deffd93d00f29ff"

CONTROLLER_SHA = "0904f0da6baf6ffce6c0241c5d9f04364d723133e823317a0fc6887d6195ac2f"

PROTOCOL = {
    "experiment": EXP,
    "revision": 1,
    "sample_rate": 16000,
    "receptive_field_samples": 465,
    "stride_samples": 160,
    "first_center_samples": 232,
    "prediction_step": 1,
    "atol": 1e-5,
    "rtol": 1e-4,
    "seed": 19423,
    "fixtures": [
        ["silence", 465],
        ["silence", 624],
        ["silence", 625],
        ["impulse", 785],
        ["sine", 1600],
        ["sine", 16000],
        ["noise", 16000],
    ],
    "rejected_lengths": [0, 1, 464],
    "gpu_required": True,
    "cpu_neural_fallback": False,
    "dense_decoder": False,
    "natural_audio": False,
    "protected_holdout": False,
    "reference_input": False,
    "production_changes": False,
}

RESULT = {
    "experiment": EXP,
    "revision": 1,
    "complete": False,
    "runtime_qualified": False,
    "gpu_used": False,
    "cpu_inference": False,
    "dense_decoder_executed": False,
    "natural_singing_validated": False,
    "recognition_accuracy_established": False,
    "production_changes": False,
    "weights_publication": False,
    "research_scope": "Private noncommercial research",
    "ai_assistance": "ChatGPT",
    "references": [
        {
            "citation": (
                "Rousso, R., Cohen, E., and Keshet, J. (2026). "
                "Fully Differentiable Neural Forced Alignment "
                "via Soft Dynamic Programming."
            ),
            "url": "https://doi.org/10.48550/arXiv.2606.25460",
            "limitation": (
                "Speech-domain evidence does not establish "
                "singing-domain timing accuracy."
            ),
        },
        {
            "citation": "FALCON pinned author implementation",
            "url": (
                "https://github.com/MLSpeech/FALCON/tree/"
                "3d6e3d876ebaf2472757720d92222d55dd7410f8"
            ),
        },
        {
            "citation": "GNB-SING-19F-2C-2 revision 1",
            "url": (
                "https://github.com/kaotickj/"
                "applied-computational-audio-research/tree/"
                "9a0ff1985a0131c6be33cd375f131b4c9bb2937d/"
                "broadcast-station/experiments/"
                "GNB-SING-19F-2C-2/revisions/0001"
            ),
        },
    ],
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git_blob(path):
    data = Path(path).read_bytes()
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )

    tmp.replace(path)


def evidence(job):
    registration = read(
        ROOT / "experiment-journals" / job / "registration.json"
    )
    return Path(registration["evidence_root"])


def verified_sources():
    parent = evidence(PARENT_JOB)
    source = evidence(SOURCE_JOB) / "private-upstream-source"

    archive = parent / "private-falcon-state.npz"
    inventory = parent / "tensor-inventory.json"
    config = parent / "primitive-configuration.json"

    require(
        sha(archive) == STATE_SHA,
        "State archive mismatch",
    )

    require(
        archive.stat().st_size == 115778818,
        "State archive size mismatch",
    )

    require(
        sha(inventory) ==
        "8aba4269c5ff7ab380a340fa7a8ea13a8949e56f82d80017c4ff009cea6e206f",
        "Tensor inventory mismatch",
    )

    require(
        sha(config) ==
        "0f2a8b7b81039d6df90967595adccf11436677aa02b1a54db38ddf7673201d4b",
        "Primitive configuration mismatch",
    )

    classifier = source / "next_frame_classifier.py"
    utils = source / "utils.py"

    require(
        git_blob(classifier) == CLASSIFIER_BLOB,
        "Pinned classifier source mismatch",
    )

    require(
        git_blob(utils) == UTILS_BLOB,
        "Pinned utility source mismatch",
    )

    return archive, inventory, config, classifier, utils


def validate_input_length(n):
    require(
        n >= PROTOCOL["receptive_field_samples"],
        "Input shorter than convolution receptive field",
    )


def gpu_worker():
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    require(
        bool(torch.version.hip),
        "Not ROCm-enabled PyTorch",
    )

    require(
        torch.cuda.is_available(),
        "ROCm accelerator unavailable",
    )

    device = torch.device("cuda:0")

    archive, inventory_path, config_path, classifier, utils = (
        verified_sources()
    )

    config = read(config_path)

    expected = {
        "z_dim": 256,
        "latent_dim": 0,
        "z_proj": 64,
        "z_proj_linear": True,
        "z_proj_dropout": 0,
        "pred_steps": 1,
        "pred_offset": 0,
        "cosine_coef": 1.0,
        "num_classes": 39,
    }

    require(
        config == expected,
        "Unexpected primitive configuration",
    )

    # Select only audited architecture definitions.
    # No training or dense-decoder imports.

    tree = ast.parse(classifier.read_text())
    utility_tree = ast.parse(utils.read_text())

    classes = [
        n for n in tree.body
        if isinstance(n, ast.ClassDef)
        and n.name == "NextFrameClassifier"
    ]

    require(len(classes) == 1, "Classifier ambiguity")

    model_class = classes[0]

    model_class.body = [
        n for n in model_class.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"__init__", "score"}
    ]

    require(
        {n.name for n in model_class.body} ==
        {"__init__", "score"},
        "Required methods unavailable",
    )

    utility_nodes = [
        n for n in utility_tree.body
        if (
            isinstance(n, ast.ClassDef)
            and n.name == "LambdaLayer"
        ) or (
            isinstance(n, ast.FunctionDef)
            and n.name == "get_timit_61_phoneme_mappings"
        )
    ]

    require(
        len(utility_nodes) == 2,
        "Utility selection failed",
    )

    namespace = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "__name__": "qualified_falcon",
    }

    selected = ast.Module(
        body=utility_nodes + [model_class],
        type_ignores=[],
    )

    exec(
        compile(
            ast.fix_missing_locations(selected),
            "<verified-falcon-architecture>",
            "exec",
        ),
        namespace,
    )

    model = namespace["NextFrameClassifier"](
        SimpleNamespace(**config)
    )

    inventory = read(inventory_path)
    indexed = {item["name"]: item for item in inventory}

    require(
        len(indexed) == len(inventory) == 71,
        "Incorrect tensor inventory",
    )

    state = {}

    with np.load(archive, allow_pickle=False) as data:
        require(
            set(data.files) == set(indexed),
            "Archive tensor names differ",
        )

        for name, item in indexed.items():
            arr = np.array(data[name], copy=True)

            require(
                list(arr.shape) == item["shape"],
                "Tensor shape mismatch",
            )

            require(
                str(arr.dtype) == item["dtype"],
                "Tensor dtype mismatch",
            )

            require(
                hashlib.sha256(
                    arr.tobytes(order="C")
                ).hexdigest() == item["sha256"],
                "Individual tensor hash mismatch",
            )

            if arr.dtype.kind == "f":
                require(
                    np.isfinite(arr).all(),
                    "Nonfinite state tensor",
                )

            state[name] = torch.from_numpy(arr)

    model_state = model.state_dict()

    require(
        set(model_state) == set(state),
        "Architecture state keys differ",
    )

    for name, tensor in state.items():
        require(
            tensor.shape == model_state[name].shape,
            "Architecture shape mismatch",
        )

        require(
            tensor.dtype == model_state[name].dtype,
            "Architecture dtype mismatch",
        )

    loaded = model.load_state_dict(state, strict=True)

    require(
        not loaded.missing_keys
        and not loaded.unexpected_keys,
        "Strict state loading failed",
    )

    model = model.to(device).eval()

    require(
        all(
            x.device.type == "cuda"
            for x in model.parameters()
        ),
        "Parameter placement mismatch",
    )

    require(
        all(
            x.device.type == "cuda"
            for x in model.buffers()
        ),
        "Buffer placement mismatch",
    )

    del state
    del model_state

    phones = [
        model.idx_to_phoneme[i]
        for i in range(39)
    ]

    expected_phones = (
        "ao ae ah aw er ay b sil ch d dh dx eh el m en ng ey "
        "f g hh ih iy jh k v w y z sh t r s th uh uw oy ow p"
    ).split()

    require(
        phones == expected_phones,
        "Classifier class order mismatch",
    )

    print("ROCm device:", torch.cuda.get_device_name(device))
    print("PyTorch:", torch.__version__)
    print("HIP:", torch.version.hip)
    print("STRICT STATE LOAD VERIFIED: 71 tensors")

    rng = np.random.default_rng(PROTOCOL["seed"])

    def make_signal(kind, n):
        if kind == "silence":
            return np.zeros(n, dtype=np.float32)

        if kind == "impulse":
            signal = np.zeros(n, dtype=np.float32)
            signal[n // 2] = 0.8
            return signal

        if kind == "sine":
            t = np.arange(n, dtype=np.float64) / 16000
            return (
                0.3 * np.sin(2 * np.pi * 220 * t)
            ).astype(np.float32)

        if kind == "noise":
            return rng.normal(
                0, 0.05, n
            ).astype(np.float32)

        raise RuntimeError("Unknown fixture")

    def head_only(signal):
        validate_input_length(signal.shape[-1])

        z = model.enc(signal.unsqueeze(1))
        z = F.normalize(z, dim=-1)

        contextual, _ = model.bi_lstm(z)

        logits = model.fc(contextual)

        similarities = model.score(
            z[:, :-1],
            z[:, 1:],
        )

        return z, contextual, logits, similarities

    def close(actual, expected):
        torch.testing.assert_close(
            actual,
            expected,
            atol=PROTOCOL["atol"],
            rtol=PROTOCOL["rtol"],
        )

    rejected = []

    with torch.inference_mode():
        for n in PROTOCOL["rejected_lengths"]:
            try:
                head_only(
                    torch.zeros(
                        (1, n),
                        dtype=torch.float32,
                        device=device,
                    )
                )
            except RuntimeError as exc:
                require(
                    str(exc) ==
                    "Input shorter than convolution receptive field",
                    "Unexpected rejection reason",
                )
                rejected.append(n)
            else:
                raise RuntimeError("Short input not rejected")

    torch.cuda.reset_peak_memory_stats(device)

    start = time.monotonic()

    output_dir = OUT / "private-head-outputs"
    output_dir.mkdir(exist_ok=False)

    records = []

    with torch.inference_mode():
        for index, (kind, n) in enumerate(
            PROTOCOL["fixtures"]
        ):
            signal = make_signal(kind, n)

            x = (
                torch.from_numpy(signal)
                .unsqueeze(0)
                .to(device)
            )

            z, contextual, logits, similarities = (
                head_only(x)
            )

            frames = 1 + (n - 465) // 160

            require(
                tuple(z.shape) == (1, frames, 64),
                "Latent frame geometry mismatch",
            )

            require(
                tuple(contextual.shape) == (1, frames, 1024),
                "Contextual output shape mismatch",
            )

            require(
                tuple(logits.shape) == (1, frames, 39),
                "Classifier output shape mismatch",
            )

            require(
                tuple(similarities.shape) ==
                (1, frames - 1),
                "Cosine pair geometry mismatch",
            )

            for tensor in (
                z, contextual, logits, similarities
            ):
                require(
                    tensor.device.type == "cuda",
                    "Unexpected CPU output",
                )

                require(
                    bool(torch.isfinite(tensor).all()),
                    "Nonfinite model output",
                )

            # Independent arithmetic checks.
            # These do not establish acoustic accuracy.

            reference_logits = (
                contextual @ model.fc.weight.T
                + model.fc.bias
            )

            close(logits, reference_logits)

            left = z[:, :-1]
            right = z[:, 1:]

            denominator = (
                left.norm(dim=-1).clamp_min(1e-8)
                * right.norm(dim=-1).clamp_min(1e-8)
            )

            reference_cosine = (
                (left * right).sum(dim=-1)
                / denominator
            )

            close(similarities, reference_cosine)

            repeated_z, _, repeated_logits, repeated_cosine = (
                head_only(x)
            )

            close(repeated_z, z)
            close(repeated_logits, logits)
            close(repeated_cosine, similarities)

            probabilities = torch.softmax(logits, dim=-1)

            close(
                probabilities.sum(dim=-1),
                torch.ones_like(probabilities[..., 0]),
            )

            centers = (
                232
                + np.arange(frames, dtype=np.int64) * 160
            )

            pair_midpoints = (
                312
                + np.arange(
                    frames - 1,
                    dtype=np.int64,
                ) * 160
            )

            require(
                int(centers[-1]) + 232 < n,
                "Receptive field exceeds input",
            )

            upstream_clock = (
                np.arange(frames, dtype=np.float64)
                * 161.34011627906978 / 16000
            )

            path = output_dir / f"fixture-{index:02d}.npz"

            np.savez(
                path,
                logits=logits.cpu().numpy(),
                probabilities=probabilities.cpu().numpy(),
                similarities=similarities.cpu().numpy(),
                latent=z.cpu().numpy(),
                centers_samples=centers,
                pair_midpoints_samples=pair_midpoints,
                upstream_clock_seconds=upstream_clock,
            )

            records.append({
                "fixture": index,
                "signal": kind,
                "samples": n,
                "expected_frames": frames,
                "observed_frames": logits.shape[1],
                "cosine_pairs": similarities.shape[1],
                "finite": True,
                "repeatability_passed": True,
                "arithmetic_checks_passed": True,
                "artifact_sha256": sha(path),
                "logit_repeat_max_error": float(
                    (logits - repeated_logits)
                    .abs().max()
                ),
                "cosine_repeat_max_error": (
                    float(
                        (similarities - repeated_cosine)
                        .abs().max()
                    )
                    if frames > 1 else 0.0
                ),
            })

            save("private-fixture-progress.json", records)

            print(
                f"PASS fixture={index} signal={kind} "
                f"samples={n} frames={frames}",
                flush=True,
            )

    torch.cuda.synchronize(device)

    summary = {
        "complete": True,
        "gpu_used": True,
        "strict_state_load": True,
        "state_tensors": len(indexed),
        "state_elements": sum(
            row["elements"] for row in inventory
        ),
        "class_order": phones,
        "torch_version": str(torch.__version__),
        "hip_version": str(torch.version.hip),
        "device_name": torch.cuda.get_device_name(device),
        "fixtures_passed": len(records),
        "rejected_lengths": rejected,
        "fixture_results": records,
        "peak_gpu_allocated_bytes": int(
            torch.cuda.max_memory_allocated(device)
        ),
        "elapsed_seconds": time.monotonic() - start,
        "geometry_interpretation": (
            "Native convolution geometry, not calibrated "
            "physical phoneme boundaries"
        ),
        "full_upstream_forward_parity": False,
        "dense_decoder_executed": False,
        "production_changes": False,
    }

    save("runtime-summary.json", summary)


def main():
    save("results.json", RESULT)
    save("status.json", {"scientific_status": "incomplete"})
    save("protocol.json", PROTOCOL)

    try:
        verified_sources()

        controller = (
            Path.home() / "AgentShared/gpu/controller.py"
        )

        require(
            sha(controller) == CONTROLLER_SHA,
            "GPU controller identity changed",
        )

        start = time.monotonic()

        process = subprocess.run([
            "/usr/bin/python3",
            str(controller),
            "--evidence-root",
            str(OUT / "private-controller"),
            "--",
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--gpu-worker",
        ])

        RESULT["gpu_controller_exit_code"] = (
            process.returncode
        )

        require(
            process.returncode == 0,
            "Guarded GPU worker did not complete",
        )

        summary = read(OUT / "runtime-summary.json")

        require(
            summary["complete"],
            "Incomplete GPU summary",
        )

        require(
            summary["gpu_used"],
            "GPU execution unverified",
        )

        require(
            summary["fixtures_passed"] ==
            len(PROTOCOL["fixtures"]),
            "Fixture coverage incomplete",
        )

        require(
            summary["rejected_lengths"] ==
            PROTOCOL["rejected_lengths"],
            "Invalid-input coverage incomplete",
        )

        RESULT.update(summary)

        RESULT.update({
            "runtime_qualified": True,
            "complete": True,
            "guarded_elapsed_seconds": (
                time.monotonic() - start
            ),
        })

        save("results.json", RESULT)
        save("status.json", {
            "scientific_status": "executed"
        })

        print(json.dumps(RESULT, indent=2), flush=True)

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["runtime_qualified"] = False
        RESULT["error_type"] = type(exc).__name__

        progress = OUT / "private-fixture-progress.json"

        if progress.exists():
            RESULT["completed_fixture_count"] = len(
                read(progress)
            )
            RESULT["gpu_used"] = (
                RESULT["completed_fixture_count"] > 0
            )

        save("results.json", RESULT)
        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        raise


if __name__ == "__main__":
    if "--gpu-worker" in sys.argv:
        gpu_worker()
    else:
        main()
