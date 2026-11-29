"""Read-only vocal-specific capability inventory.

AI-assisted research.
No inference, model loading, acquisition or installation.
"""

import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

root, out = map(Path, sys.argv[1:3])

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def read(path):
    return json.loads(path.read_text())

def save(name, data):
    (out / name).write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)

report = {
    "experiment": "GNB-SING-11A",
    "revision": 1,
    "inventory_only": True,
    "new_inference": False,
    "gpu_used": False,
    "model_deserialization": False,
    "models_downloaded": 0,
    "packages_installed": False,
    "production_changes": False,
    "license_acceptance": False
}

inventory = []
candidates = []
runtime = {}
private_paths = []

for name, value in (
    ("results.json", report),
    ("model-inventory.json", inventory),
    ("candidate-inventory.json", candidates),
    ("runtime.json", runtime)
):
    save(name, value)

try:
    parent = (
        root / "experiment-journals"
        / "broadcast-station--GNB-SING-10F--1"
        / "finalization.json"
    )

    receipt = read(parent)

    require(
        receipt["commit"] ==
        "9295791b29e25a4b323cc4a2ef46d652a058e345"
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        "Parent receipt mismatch"
    )

    known_assets = [
        (
            "HTDemucs",
            "model.safetensors",
            Path(
                "/srv/ai/models/transcription/"
                "htdemucs/model.safetensors"
            ),
            "35c75b75f04e59d382e338566948f4336fa07962cdeeb7e9314f016910478038"
        ),
        (
            "HTDemucs",
            "spec.json",
            Path(
                "/srv/ai/models/transcription/"
                "htdemucs/spec.json"
            ),
            "e95fad31332354a35f2f5aa5f60516739d5c94a1d4c66f0475b1a001dedae44a"
        ),
        (
            "wav2vec2 CTC",
            "checkpoint",
            Path(
                "/srv/ai/models/alignment/"
                "wav2vec2_fairseq_base_ls960_asr_ls960.pth"
            ),
            "488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d"
        ),
        (
            "SOFA-combined",
            "combined.ckpt",
            Path.home()
            / "Land of Misfit Models"
            / "SOFA-combined"
            / "combined.ckpt",
            "f75a1722b06087d6152f538b8b2cab5205cb089d053cdcbc46d3e73d393fb6f8"
        ),
        (
            "SOFA-combined",
            "vocab.yaml",
            Path.home()
            / "Land of Misfit Models"
            / "SOFA-combined"
            / "vocab.yaml",
            "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
        )
    ]

    for family, asset, path, expected in known_assets:
        item = {
            "family": family,
            "asset": asset,
            "expected_sha256": expected,
            "present": path.is_file(),
            "identity_verified": False
        }

        private_paths.append({
            "family": family,
            "asset": asset,
            "path": str(path)
        })

        if path.is_file():
            item["bytes"] = path.stat().st_size
            item["actual_sha256"] = sha(path)

            item["identity_verified"] = (
                item["actual_sha256"] == expected
            )

        inventory.append(item)

        save("model-inventory.json", inventory)

        print(
            family,
            asset,
            "verified"
            if item["identity_verified"]
            else "missing or changed",
            flush=True
        )

    def model_verified(family):
        rows = [
            r for r in inventory
            if r["family"] == family
        ]

        return bool(rows) and all(
            r["identity_verified"]
            for r in rows
        )

    architecture = {}

    if model_verified("HTDemucs"):
        directory = Path(
            "/srv/ai/models/transcription/htdemucs"
        )

        spec = read(directory / "spec.json")

        kwargs = spec.get("kwargs", {})

        architecture = {
            "spec_verified": True,
            "argument_count":
                len(spec.get("args", [])),
            "configuration_keys":
                sorted(kwargs),
            "sample_rate":
                kwargs.get("samplerate"),
            "audio_channels":
                kwargs.get("audio_channels"),
            "sources":
                kwargs.get("sources"),
            "weights_header_checked": False
        }

        # SafeTensors header inspection only.
        # No tensor data is loaded.
        weights = directory / "model.safetensors"

        with weights.open("rb") as f:
            prefix = f.read(8)

            require(
                len(prefix) == 8,
                "Invalid SafeTensors header"
            )

            header_size = struct.unpack(
                "<Q", prefix
            )[0]

            require(
                0 < header_size <= 100_000_000
                and header_size
                    <= weights.stat().st_size - 8,
                "Unexpected header size"
            )

            header = json.loads(
                f.read(header_size)
            )

        tensors = {
            k: v for k, v in header.items()
            if k != "__metadata__"
        }

        dtype_counts = {}
        parameter_count = 0

        for tensor in tensors.values():
            dtype = tensor["dtype"]

            dtype_counts[dtype] = (
                dtype_counts.get(dtype, 0) + 1
            )

            count = 1

            for dimension in tensor["shape"]:
                count *= dimension

            parameter_count += count

        architecture.update({
            "weights_header_checked": True,
            "tensor_count": len(tensors),
            "tensor_dtypes": dtype_counts,
            "stored_tensor_elements":
                parameter_count
        })

    save("separator-architecture.json", architecture)

    packages = [
        "torch",
        "torchaudio",
        "numpy",
        "soundfile",
        "safetensors",
        "demucs",
        "audio-separator",
        "onnxruntime",
        "librosa",
        "numba",
        "tensorflow",
        "tflite-runtime",
        "ai-edge-litert",
        "speechbrain",
        "pyannote.audio",
        "silero-vad",
        "transformers"
    ]

    runtime["packages"] = {}

    for package in packages:
        try:
            version = importlib.metadata.version(
                package
            )
        except importlib.metadata.PackageNotFoundError:
            version = None

        runtime["packages"][package] = {
            "distribution_present": version is not None,
            "version": version
        }

    runtime["executables"] = {
        name: shutil.which(name) is not None
        for name in (
            "ffmpeg",
            "ffprobe",
            "research-experiment"
        )
    }

    runtime["python_version"] = (
        sys.version.split()[0]
    )

    runtime["runtime_imports_tested"] = False
    runtime["gpu_execution_tested"] = False

    save("runtime.json", runtime)

    # Deliberately limited discovery scope.
    # No whole-system filesystem search.
    roots = [
        (
            "registered_model_root",
            Path("/srv/ai/models")
        ),
        (
            "preferred_local_model_root",
            Path.home() / "Land of Misfit Models"
        )
    ]

    relevant = re.compile(
        r"demucs|mdx|roformer|uvr|bs.?roformer|"
        r"mel.?band|vocal|singing|singalign|"
        r"yamnet|silero|pyannote|musicnn|"
        r"hearttranscriptor|spleeter|vad|"
        r"open.?unmix",
        re.IGNORECASE
    )

    model_suffixes = {
        ".safetensors",
        ".onnx",
        ".pt",
        ".pth",
        ".ckpt",
        ".tflite",
        ".h5",
        ".bin",
        ".gguf",
        ".npz"
    }

    seen = set()

    for scope, directory in roots:
        if not directory.is_dir():
            continue

        for current, dirs, files in os.walk(
            directory,
            followlinks=False
        ):
            path = Path(current)

            depth = len(
                path.relative_to(directory).parts
            )

            dirs[:] = [
                d for d in dirs
                if not d.startswith(".")
                and not (path / d).is_symlink()
            ]

            if depth >= 5:
                dirs[:] = []

            for filename in files:
                candidate = path / filename

                if (
                    candidate.suffix.lower()
                    not in model_suffixes
                ):
                    continue

                relative = str(
                    candidate.relative_to(directory)
                )

                if not relevant.search(relative):
                    continue

                if not candidate.is_file():
                    continue

                identity = str(
                    candidate.resolve()
                )

                if identity in seen:
                    continue

                seen.add(identity)

                candidate_id = (
                    f"candidate-{len(candidates)+1:03d}"
                )

                candidates.append({
                    "id": candidate_id,
                    "filename": filename,
                    "scope": scope,
                    "format":
                        candidate.suffix.lower(),
                    "bytes":
                        candidate.stat().st_size,
                    "identity_verified": False,
                    "runtime_qualified": False,
                    "license_qualified": False
                })

                private_paths.append({
                    "id": candidate_id,
                    "path": str(candidate)
                })

    save("candidate-inventory.json", candidates)

    # Historical application evidence is not
    # equivalent to fresh runtime qualification.
    history = {
        "separator": "HTDemucs",
        "historical_rocm_experiment":
            "GNB-TIMING-05 revision 2",
        "historical_academic_commit":
            "a5b95e5286d118f109cd692e1a2491d634f745b0",
        "historical_runtime":
            "Torch/TorchAudio 2.10.0+rocm7.1",
        "historical_separation": True,
        "fresh_runtime_test": False,
        "fresh_license_verification": False,
        "absolute_timing_accuracy_established": False
    }

    save("historical-capabilities.json", history)

    # This file is private and excluded from
    # the public research specification.
    save("private-paths.json", private_paths)

    report.update({
        "result": "inventory_completed",
        "known_assets_checked": len(inventory),
        "known_assets_verified": sum(
            r["identity_verified"]
            for r in inventory
        ),
        "htdemucs_identity_verified":
            model_verified("HTDemucs"),
        "ctc_identity_verified":
            model_verified("wav2vec2 CTC"),
        "sofa_identity_verified":
            model_verified("SOFA-combined"),
        "additional_candidate_files":
            len(candidates),
        "separator_architecture": architecture,
        "fresh_runtime_qualified": False,
        "model_license_qualified": False,
        "limitations": [
            "Inventory is restricted to two known model roots",
            "Candidate filenames do not establish capability",
            "Distribution metadata does not establish importability",
            "Historical ROCm success is not fresh qualification",
            "No checkpoint tensors loaded",
            "No license accepted or newly qualified",
            "No direct singing activity model established",
            "No absolute timing accuracy claim"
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

    raise

print(json.dumps(report, indent=2), flush=True)
