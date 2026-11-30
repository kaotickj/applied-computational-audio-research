import os
import sys
import json
import time
import hashlib
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
REV = "70a8a7d34168586dc5d028fa9666aceade177992"

MODEL = (
    Path.home()
    / ".local/share/models/music/bark-large"
    / REV
)

def save_json(name, value):
    target = OUT / name
    temp = target.with_suffix(".tmp")
    temp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )
    temp.replace(target)

if "--gpu-worker" not in sys.argv:
    controller = Path.home() / "AgentShared/gpu/controller.py"

    save_json("results.json", {
        "experiment": "MS-BARK-01",
        "experiment_revision": 2,
        "status": "awaiting_guarded_execution",
        "conditions": []
    })

    result = subprocess.run([
        "/usr/bin/python3",
        str(controller),
        "--evidence-root",
        str(OUT / "private-controller"),
        "--",
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--gpu-worker"
    ])

    if result.returncode:
        save_json("status.json", {
            "scientific_status": "failed"
        })

    sys.exit(
        result.returncode if result.returncode >= 0
        else 128 - result.returncode
    )

import numpy as np
import torch
import transformers

from scipy.io.wavfile import write
from transformers import BarkModel, BarkProcessor

PRIVATE = OUT / "private-audio"
PRIVATE.mkdir(exist_ok=True)

CONDITIONS = [
    {
        "id": "A-spoken",
        "seed": 41001,
        "prompt": (
            "The rain has stopped, and the road "
            "is quiet tonight."
        )
    },
    {
        "id": "B-singing",
        "seed": 41002,
        "prompt": (
            "♪ I left my troubles by the river, "
            "let the midnight carry them away. ♪"
        )
    },
    {
        "id": "C-instrumental",
        "seed": 41003,
        "prompt": "[music]"
    }
]

results = {
    "experiment": "MS-BARK-01",
        "experiment_revision": 2,
    "model": "suno/bark",
    "revision": REV,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "hip": torch.version.hip,
    "precision": "float32",
    "conditions": [],
    "perceptual_evaluation": "pending",
}

try:
    assert torch.version.hip, "ROCm required"
    assert torch.cuda.is_available(), "GPU unavailable"

    results["gpu"] = torch.cuda.get_device_name(0)

    properties = torch.cuda.get_device_properties(0)

    architecture = properties.gcnArchName
    bus = properties.pci_bus_id
    domain = properties.pci_domain_id
    device_id = properties.pci_device_id

    pci_address = (
        f"{domain:04x}:{bus:02x}:{device_id:02x}.0"
    )

    pci = Path("/sys/bus/pci/devices") / pci_address

    vendor = (pci / "vendor").read_text().strip()
    chipset = (pci / "device").read_text().strip()

    results["gpu_identity"] = {
        "architecture": architecture,
        "pci_address": pci_address,
        "pci_vendor": vendor,
        "pci_device": chipset,
        "vram_bytes": properties.total_memory,
    }

    assert architecture.split(":")[0] == "gfx1102"
    assert pci_address == "0000:2d:00.0"
    assert vendor == "0x1002"
    assert chipset == "0x7480"
    assert properties.total_memory == 17163091968

    save_json("results.json", results)

    device = torch.device("cuda:0")

    manifest = json.loads(
        (MODEL / "source-manifest.json").read_text()
    )

    assert manifest["revision"] == REV

    for name, metadata in manifest["files"].items():
        with (MODEL / name).open("rb") as f:
            digest = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

        assert digest == metadata["sha256"], (
            "Checkpoint integrity mismatch"
        )

    # Require restricted weights-only deserialization.
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

    processor = BarkProcessor.from_pretrained(
        str(MODEL),
        local_files_only=True,
        speaker_embeddings_dict_path=None
    )

    torch.cuda.reset_peak_memory_stats(device)

    started = time.monotonic()

    model = BarkModel.from_pretrained(
        str(MODEL),
        local_files_only=True,
        use_safetensors=False,
        weights_only=True,
        dtype=torch.float32
    ).to(device).eval()

    torch.cuda.synchronize(device)

    results["load_seconds"] = (
        time.monotonic() - started
    )

    results["parameter_count"] = sum(
        p.numel() for p in model.parameters()
    )

    assert all(
        p.device.type == "cuda"
        for p in model.parameters()
    ), "Unexpected CPU model parameters"

    rate = int(model.generation_config.sample_rate)
    assert rate == 24000

    results["sample_rate"] = rate
    results["generation_config"] = (
        model.generation_config.to_dict()
    )

    save_json("results.json", results)

    for condition in CONDITIONS:
        row = dict(condition)
        results["conditions"].append(row)

        row["status"] = "started"
        save_json("results.json", results)

        print(
            "GENERATING:", condition["id"],
            flush=True
        )

        torch.manual_seed(condition["seed"])
        torch.cuda.manual_seed_all(condition["seed"])

        inputs = processor(
            condition["prompt"],
            return_tensors="pt"
        ).to(device)

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

        started = time.monotonic()

        with torch.inference_mode():
            output = model.generate(**inputs)

        torch.cuda.synchronize(device)

        row["generation_seconds"] = (
            time.monotonic() - started
        )

        row["peak_gpu_allocated_bytes"] = (
            torch.cuda.max_memory_allocated(device)
        )

        row["peak_gpu_reserved_bytes"] = (
            torch.cuda.max_memory_reserved(device)
        )

        audio = (
            output.detach().float().cpu().numpy()
            .squeeze()
        )

        assert audio.ndim == 1
        assert audio.size > 0

        nonfinite = int(
            np.count_nonzero(~np.isfinite(audio))
        )

        row["samples"] = int(audio.size)
        row["nonfinite_samples"] = nonfinite
        row["duration_seconds"] = audio.size / rate

        target = PRIVATE / (
            condition["id"] + ".wav"
        )

        # Preserve native float waveform without clipping,
        # normalization, mastering or PCM16 conversion.
        write(target, rate, audio.astype(np.float32))

        with target.open("rb") as f:
            row["wav_sha256"] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

        if nonfinite:
            row["status"] = "invalid_nonfinite_audio"
        else:
            row["peak_absolute"] = float(
                np.max(np.abs(audio))
            )

            row["rms"] = float(
                np.sqrt(
                    np.mean(audio.astype(np.float64)**2)
                )
            )

            row["samples_at_or_above_full_scale"] = int(
                np.count_nonzero(np.abs(audio) >= 1)
            )

            row["status"] = "generated"

        save_json("results.json", results)

        print(json.dumps(row, indent=2), flush=True)

    complete = all(
        row["status"] == "generated"
        for row in results["conditions"]
    )

    results["status"] = (
        "executed" if complete else "incomplete"
    )

    save_json("results.json", results)

    save_json("status.json", {
        "scientific_status": results["status"]
    })

    print(json.dumps(results, indent=2), flush=True)

except BaseException as exc:
    results["status"] = "failed"
    results["failure_type"] = type(exc).__name__

    save_json("results.json", results)

    save_json("status.json", {
        "scientific_status": "failed"
    })

    raise
