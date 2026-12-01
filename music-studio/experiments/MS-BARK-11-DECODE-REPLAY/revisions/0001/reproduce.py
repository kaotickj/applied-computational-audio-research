import os
import sys
import json
import time
import hashlib
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
PARENT = Path(os.environ["PARENT"])

REV = "70a8a7d34168586dc5d028fa9666aceade177992"

MODEL = (
    Path.home()
    / ".local/share/models/music/bark-large"
    / REV
)

EXPECTED_PARENT = (
    "2461fbfabaad5fba4a847d00be8e1ce0d"
    "29e3a3f49fa4bbac56404f37067fd44"
)

EXPECTED_WEIGHTS = (
    "4e3d407b9b3b619da184c85786c88e5e35"
    "f90f9089303e16db696ed0be477989"
)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def save(name, value):
    target = OUT / name
    temporary = target.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    temporary.replace(target)

if "--gpu-worker" not in sys.argv:

    save("results.json", {
        "experiment": "MS-BARK-11-DECODE-REPLAY",
        "experiment_revision": 1,
        "status": "awaiting_guarded_execution",
        "conditions": []
    })

    controller = (
        Path.home()
        / "AgentShared/gpu/controller.py"
    )

    assert digest(controller) == (
        "0904f0da6baf6ffce6c0241c5d9f04364d723133e823317a0fc6887d6195ac2f"
    )

    run = subprocess.run([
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

    if run.returncode:
        save("status.json", {
            "scientific_status": "failed"
        })

    sys.exit(
        run.returncode if run.returncode >= 0
        else 128 - run.returncode
    )

import inspect
import numpy as np
import torch
import transformers
import scipy

from scipy.io.wavfile import read, write
from transformers import BarkModel

PRIVATE = OUT / "private-audio"
PRIVATE.mkdir(exist_ok=True)

results = {
    "experiment": "MS-BARK-11-DECODE-REPLAY",
    "experiment_revision": 1,
    "status": "started",
    "model": "suno/bark",
    "model_revision": REV,
    "source_results_sha256": EXPECTED_PARENT,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "hip": torch.version.hip,
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "precision": "float32",
    "sample_rate": 24000,
    "new_autoregressive_generations": 0,
    "conditions": []
}

def measure(audio):

    finite = np.isfinite(audio)

    data = {
        "samples": int(audio.size),
        "nonfinite_samples": int(
            np.count_nonzero(~finite)
        )
    }

    if audio.size and finite.all():

        data.update({
            "peak_absolute": float(
                np.max(np.abs(audio))
            ),
            "rms": float(
                np.sqrt(
                    np.mean(
                        audio.astype(np.float64) ** 2
                    )
                )
            ),
            "samples_at_or_above_full_scale": int(
                np.count_nonzero(
                    np.abs(audio) >= 1
                )
            ),
            "samples_strictly_outside_full_scale": int(
                np.count_nonzero(
                    np.abs(audio) > 1
                )
            )
        })

    return data

started = time.monotonic()

try:

    save("results.json", results)

    assert transformers.__version__ == "4.57.3"
    assert torch.__version__ == "2.10.0+rocm7.1"
    assert torch.version.hip == "7.1.25424"

    assert torch.cuda.is_available()

    properties = torch.cuda.get_device_properties(0)

    pci_address = (
        f"{properties.pci_domain_id:04x}:"
        f"{properties.pci_bus_id:02x}:"
        f"{properties.pci_device_id:02x}.0"
    )

    pci = Path("/sys/bus/pci/devices") / pci_address

    vendor = (pci / "vendor").read_text().strip()
    chipset = (pci / "device").read_text().strip()

    assert properties.gcnArchName.split(":")[0] == "gfx1102"
    assert pci_address == "0000:2d:00.0"
    assert vendor == "0x1002"
    assert chipset == "0x7480"
    assert properties.total_memory == 17163091968

    device = torch.device("cuda:0")

    results["gpu_identity"] = {
        "architecture": properties.gcnArchName,
        "pci_address": pci_address,
        "pci_vendor": vendor,
        "pci_device": chipset,
        "vram_bytes": properties.total_memory
    }

    parent_path = PARENT / "results.json"

    assert digest(parent_path) == EXPECTED_PARENT

    parent = json.loads(parent_path.read_text())

    assert parent["status"] == "executed"
    assert parent["model"] == "suno/bark"
    assert parent["revision"] == REV
    assert parent["sample_rate"] == 24000
    assert len(parent["conditions"]) == 6

    expected_ids = {
        f"phrase-{phrase}-{seed}"
        for seed in (41101, 41102, 41103)
        for phrase in ("A", "B")
    }

    assert {
        row["id"]
        for row in parent["conditions"]
    } == expected_ids

    inputs = []

    print("Verifying all frozen waveforms and fine tokens...")

    for original in parent["conditions"]:

        ident = original["id"]

        assert original["status"] == "generated"

        captures = original["captured_tokens"]

        fine_entries = [
            (index, entry)
            for index, entry in enumerate(captures)
            if entry["stage"] == "fine"
        ]

        assert len(fine_entries) == 1

        index, entry = fine_entries[0]

        assert entry["output_index"] == 0

        token_path = (
            PARENT
            / "private-tokens"
            / ident
            / f"{index:03d}-fine-0.npy"
        )

        audio_path = (
            PARENT
            / "private-audio"
            / (ident + ".wav")
        )

        assert digest(token_path) == entry["sha256"]
        assert digest(audio_path) == original["wav_sha256"]

        tokens = np.load(
            token_path,
            allow_pickle=False
        )

        rate, audio = read(audio_path)

        assert rate == 24000
        assert audio.dtype == np.float32
        assert audio.ndim == 1
        assert np.isfinite(audio).all()

        assert str(tokens.dtype) == entry["dtype"]
        assert list(tokens.shape) == entry["shape"]
        assert tokens.dtype == np.int64
        assert tokens.ndim == 3
        assert tokens.shape[:2] == (1, 8)

        assert int(tokens.min()) == entry["minimum"]
        assert int(tokens.max()) == entry["maximum"]
        assert tokens.min() >= 0
        assert tokens.max() <= 1023

        assert audio.size == original["samples"]
        assert audio.size == tokens.shape[-1] * 320

        inputs.append({
            "id": ident,
            "original": original,
            "entry": entry,
            "token_path": token_path,
            "audio_path": audio_path,
            "tokens": tokens,
            "audio": audio
        })

    results["verified_input_waveforms"] = len(inputs)
    results["verified_input_token_arrays"] = len(inputs)

    save("results.json", results)

    print("All six original controls verified.")

    manifest = json.loads(
        (MODEL / "source-manifest.json").read_text()
    )

    assert manifest["revision"] == REV

    assert (
        manifest["files"]["pytorch_model.bin"]["sha256"]
        == EXPECTED_WEIGHTS
    )

    for name, metadata in manifest["files"].items():

        assert digest(MODEL / name) == metadata["sha256"], (
            "Checkpoint integrity mismatch"
        )

    results["model_weights_sha256"] = EXPECTED_WEIGHTS
    results["verified_model_files"] = len(
        manifest["files"]
    )

    print("Loading verified model checkpoint...")

    load_started = time.monotonic()

    model = BarkModel.from_pretrained(
        str(MODEL),
        local_files_only=True,
        use_safetensors=False,
        weights_only=True,
        dtype=torch.float32
    ).to(device).eval()

    torch.cuda.synchronize(device)

    results["load_seconds"] = (
        time.monotonic() - load_started
    )

    assert all(
        p.device.type == "cuda"
        for p in model.parameters()
    )

    assert all(
        p.dtype == torch.float32
        for p in model.codec_model.parameters()
    )

    assert model.generation_config.sample_rate == 24000

    assert (
        model.generation_config.to_dict()
        == parent["generation_config"]
    )

    methods = {
        "bark_generate": model.generate,
        "semantic_generate": model.semantic.generate,
        "coarse_generate": model.coarse_acoustics.generate,
        "fine_generate": model.fine_acoustics.generate
    }

    for name, method in methods.items():

        source = inspect.getsource(method)

        actual = hashlib.sha256(
            source.encode()
        ).hexdigest()

        for row in parent["conditions"]:

            assert actual == (
                row["installed_source_hashes"][name]["sha256"]
            )

    results["original_generation_sources_verified"] = True

    source_directory = OUT / "private-source"
    source_directory.mkdir(exist_ok=True)

    decoder_methods = {
        "codec_decode": model.codec_decode,
        "quantizer_decode": model.codec_model.quantizer.decode,
        "decoder_forward": model.codec_model.decoder.forward
    }

    results["decoder_source_hashes"] = {}

    for name, method in decoder_methods.items():

        source = inspect.getsource(method)

        path = source_directory / (name + ".txt")
        path.write_text(source)

        results["decoder_source_hashes"][name] = (
            digest(path)
        )

    # Ensure the experiment cannot silently generate
    # semantic, coarse or fine acoustic tokens.

    def forbidden_generation(*args, **kwargs):
        raise RuntimeError(
            "Autoregressive generation is forbidden "
            "during decoder-only replay"
        )

    model.generate = forbidden_generation
    model.semantic.generate = forbidden_generation
    model.coarse_acoustics.generate = forbidden_generation
    model.fine_acoustics.generate = forbidden_generation

    save("results.json", results)

    for item in inputs:

        ident = item["id"]

        row = {
            "id": ident,
            "status": "started",
            "fine_tokens_sha256": item["entry"]["sha256"],
            "fine_shape": list(item["tokens"].shape),
            "original_wav_sha256":
                item["original"]["wav_sha256"],
            "original": measure(item["audio"])
        }

        results["conditions"].append(row)

        save("results.json", results)

        print(f"\n=== Decode replay: {ident} ===", flush=True)

        tokens = torch.from_numpy(
            item["tokens"].copy()
        ).to(device=device, dtype=torch.long)

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

        decode_started = time.monotonic()

        with torch.no_grad():

            output = model.codec_decode(tokens)

        torch.cuda.synchronize(device)

        row["decode_seconds"] = (
            time.monotonic() - decode_started
        )

        row["peak_gpu_allocated_bytes"] = (
            torch.cuda.max_memory_allocated(device)
        )

        row["peak_gpu_reserved_bytes"] = (
            torch.cuda.max_memory_reserved(device)
        )

        assert output.dtype == torch.float32

        replay = (
            output.detach()
            .cpu()
            .numpy()
            .squeeze()
        )

        assert replay.ndim == 1

        target = PRIVATE / (ident + "-replay.wav")

        # Preserve the native signal without mastering,
        # gain changes, clipping or PCM16 conversion.

        write(
            target,
            24000,
            replay.astype(np.float32)
        )

        row["replayed"] = measure(replay)

        row["replayed_wav_sha256"] = digest(target)

        row["waveform_hash_equal"] = (
            row["replayed_wav_sha256"]
            == row["original_wav_sha256"]
        )

        row["sample_count_equal"] = (
            replay.shape == item["audio"].shape
        )

        row["sample_count_matches_geometry"] = (
            replay.size == item["tokens"].shape[-1] * 320
        )

        if (
            row["sample_count_equal"]
            and np.isfinite(replay).all()
        ):

            before = item["audio"]

            difference = (
                replay.astype(np.float64)
                - before.astype(np.float64)
            )

            unequal = int(
                np.count_nonzero(
                    replay.view(np.uint32)
                    != before.view(np.uint32)
                )
            )

            row["bitwise_equal"] = unequal == 0

            row["unequal_samples"] = unequal

            row["maximum_absolute_difference"] = float(
                np.max(np.abs(difference))
            )

            row["rms_difference"] = float(
                np.sqrt(np.mean(difference ** 2))
            )

            row["status"] = "replayed"

        else:

            row["bitwise_equal"] = False
            row["status"] = "invalid_reconstruction"

        save("results.json", results)

        print(
            json.dumps(row, indent=2),
            flush=True
        )

        del tokens, output, replay

    print("Rechecking original evidence...")

    for item in inputs:

        assert digest(item["token_path"]) == (
            item["entry"]["sha256"]
        )

        assert digest(item["audio_path"]) == (
            item["original"]["wav_sha256"]
        )

    assert digest(parent_path) == EXPECTED_PARENT

    results["original_inputs_unchanged"] = True

    rows = results["conditions"]

    results["summary"] = {
        "attempted": len(rows),
        "valid_replays": sum(
            row["status"] == "replayed"
            for row in rows
        ),
        "bitwise_equal": sum(
            row.get("bitwise_equal", False)
            for row in rows
        ),
        "wav_hash_equal": sum(
            row.get("waveform_hash_equal", False)
            for row in rows
        ),
        "original_overrange_recordings": sum(
            row["original"].get(
                "samples_strictly_outside_full_scale", 0
            ) > 0
            for row in rows
        ),
        "replayed_overrange_recordings": sum(
            row["replayed"].get(
                "samples_strictly_outside_full_scale", 0
            ) > 0
            for row in rows
        )
    }

    results["elapsed_seconds"] = (
        time.monotonic() - started
    )

    complete = (
        len(rows) == 6
        and all(
            row["status"] == "replayed"
            for row in rows
        )
    )

    results["status"] = (
        "executed" if complete else "incomplete"
    )

    results["limitations"] = (
        "Exact replay establishes reproducibility "
        "of the existing token-to-waveform path. "
        "It does not identify a unique cause of "
        "perceptual artifacts or establish quality. "
        "No playback/export conversion or alternative "
        "decoder was evaluated."
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": results["status"]
    })

    print(
        json.dumps(results["summary"], indent=2),
        flush=True
    )

except BaseException as exc:

    results["status"] = "failed"
    results["failure_type"] = type(exc).__name__

    save("results.json", results)

    save("status.json", {
        "scientific_status": "failed"
    })

    raise
