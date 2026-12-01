import os
import sys
import json
import time
import types
import hashlib
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent

VOCOS = Path(os.environ["VOCOS"])
SOURCE = Path(os.environ["SOURCE"])
PARENT = Path(os.environ["PARENT"])

BARK = (
    Path.home()
    / ".local/share/models/music/bark-large"
    / "70a8a7d34168586dc5d028fa9666aceade177992"
)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def save(name, value):

    target = OUT / name
    temp = target.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    temp.replace(target)

if "--gpu-worker" not in sys.argv:

    save("results.json", {
        "experiment": "MS-BARK-VOCOS-RUNTIME",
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
import yaml

from torch import nn
from torch.nn import functional as F
from scipy.io.wavfile import write
from transformers import BarkConfig
from transformers.models.encodec.modeling_encodec import (
    EncodecResidualVectorQuantizer
)

results = {
    "experiment": "MS-BARK-VOCOS-RUNTIME",
    "experiment_revision": 1,
    "status": "started",
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "hip": torch.version.hip,
    "precision": "float32",
    "conditions": [],
    "new_autoregressive_generations": 0,
    "frozen_song_reconstructions": 0
}

PRIVATE = OUT / "private-audio"
PRIVATE.mkdir(exist_ok=True)

started = time.monotonic()

try:

    save("results.json", results)

    assert torch.__version__ == "2.10.0+rocm7.1"
    assert transformers.__version__ == "4.57.3"
    assert torch.version.hip == "7.1.25424"

    assert torch.cuda.is_available()

    props = torch.cuda.get_device_properties(0)

    pci_address = (
        f"{props.pci_domain_id:04x}:"
        f"{props.pci_bus_id:02x}:"
        f"{props.pci_device_id:02x}.0"
    )

    pci = Path("/sys/bus/pci/devices") / pci_address

    vendor = (pci / "vendor").read_text().strip()
    chipset = (pci / "device").read_text().strip()

    assert props.gcnArchName.split(":")[0] == "gfx1102"
    assert pci_address == "0000:2d:00.0"
    assert vendor == "0x1002"
    assert chipset == "0x7480"
    assert props.total_memory == 17163091968

    device = torch.device("cuda:0")

    results["gpu_identity"] = {
        "architecture": props.gcnArchName,
        "pci_address": pci_address,
        "pci_vendor": vendor,
        "pci_device": chipset,
        "vram_bytes": props.total_memory
    }

    assert digest(PARENT / "results.json") == (
        "cd4ce4665cd617e669847f0ef221c8dd2f058aedd901d5a27c2947f8aa0189dd"
    )

    parent = json.loads(
        (PARENT / "results.json").read_text()
    )

    assert parent["status"] == "executed"
    assert parent["summary"][
        "codebook_compatibility_qualified"
    ]

    manifest = json.loads(
        (OUT / "vocos-code-manifest.json").read_text()
    )

    assert manifest["revision"] == (
        "eb39abfc42c1dee4854d9b10d44dd7d4fd3b0e53"
    )

    for name, record in manifest["files"].items():

        path = SOURCE / name

        assert digest(path) == record["sha256"]

        data = path.read_bytes()

        actual_blob = hashlib.sha1(
            f"blob {len(data)}\0".encode() + data
        ).hexdigest()

        assert actual_blob == record["git_blob_sha1"]

    assert digest(VOCOS / "pytorch_model.bin") == (
        "23a2069d616c02ad5cf1332f458be05ff4d5b2ff477bffbe882d370d6b244067"
    )

    assert digest(VOCOS / "config.yaml") == (
        "43b8b45282e8eeb424e29937badf7b92743dfb68b78299fcbbf64c880f971cb2"
    )

    assert digest(BARK / "pytorch_model.bin") == (
        "4e3d407b9b3b619da184c85786c88e5e35f90f9089303e16db696ed0be477989"
    )

    results["source_and_checkpoint_integrity"] = True

    # Import unmodified upstream decoder components.
    # Avoid upstream package initialization and the
    # EnCodec feature extractor's pretrained constructor.
    # No modifications to the shared Python environment.

    assert "vocos" not in sys.modules

    package = types.ModuleType("vocos")
    package.__path__ = [
        str(SOURCE / "vocos")
    ]
    package.__package__ = "vocos"

    sys.modules["vocos"] = package

    from vocos.models import VocosBackbone
    from vocos.heads import ISTFTHead

    assert Path(
        inspect.getfile(VocosBackbone)
    ).resolve() == (
        SOURCE / "vocos/models.py"
    ).resolve()

    assert Path(
        inspect.getfile(ISTFTHead)
    ).resolve() == (
        SOURCE / "vocos/heads.py"
    ).resolve()

    config = yaml.safe_load(
        (VOCOS / "config.yaml").read_text()
    )

    assert config == parent["vocos_config"]

    assert config["backbone"]["class_path"] == (
        "vocos.models.VocosBackbone"
    )

    assert config["head"]["class_path"] == (
        "vocos.heads.ISTFTHead"
    )

    state = torch.load(
        VOCOS / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True
    )

    assert all(
        isinstance(v, torch.Tensor)
        for v in state.values()
    )

    class DecoderOnly(nn.Module):

        def __init__(self):

            super().__init__()

            self.feature_extractor = nn.Module()

            self.feature_extractor.register_parameter(
                "codebook_weights",
                nn.Parameter(
                    torch.zeros(
                        16 * 1024,
                        128,
                        dtype=torch.float32
                    ),
                    requires_grad=False
                )
            )

            self.backbone = VocosBackbone(
                **config["backbone"]["init_args"]
            )

            self.head = ISTFTHead(
                **config["head"]["init_args"]
            )

        def features(self, codes):

            # Adapted from Hubert Siuzdak and Vocos
            # contributors, pretrained.py:117,
            # exact upstream revision recorded above.
            # Codes: [8, batch, frames].

            offsets = (
                torch.arange(
                    codes.shape[0],
                    device=codes.device
                ) * 1024
            )

            indices = (
                codes + offsets[:, None, None]
            )

            embeddings = F.embedding(
                indices,
                self.feature_extractor.codebook_weights
            )

            features = (
                embeddings.sum(dim=0)
                .transpose(1, 2)
            )

            return features, embeddings

        def decode(self, features):

            bandwidth = torch.tensor(
                [2],
                dtype=torch.long,
                device=features.device
            )

            return self.head(
                self.backbone(
                    features,
                    bandwidth_id=bandwidth
                )
            )

    decoder = DecoderOnly()

    assert set(decoder.state_dict()) == set(state)

    loaded = decoder.load_state_dict(
        state,
        strict=True
    )

    assert not loaded.missing_keys
    assert not loaded.unexpected_keys

    for name, value in decoder.state_dict().items():

        assert torch.equal(value, state[name])

    results["strict_checkpoint_load"] = True
    results["loaded_checkpoint_tensors"] = len(state)

    del state

    decoder = decoder.to(device).eval()

    for parameter in decoder.parameters():
        parameter.requires_grad_(False)

    assert all(
        p.device == device
        and p.dtype == torch.float32
        for p in decoder.parameters()
    )

    # Independently instantiate the existing EnCodec
    # residual quantizer, not its audio decoder.

    bark_config = BarkConfig.from_pretrained(
        str(BARK),
        local_files_only=True
    )

    quantizer = EncodecResidualVectorQuantizer(
        bark_config.codec_config
    )

    bark_state = torch.load(
        BARK / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
        mmap=True
    )

    prefix = "codec_model.quantizer."

    quantizer_state = {
        key[len(prefix):]: value
        for key, value in bark_state.items()
        if key.startswith(prefix)
    }

    assert (
        set(quantizer_state)
        == set(quantizer.state_dict())
    )

    quantizer.load_state_dict(
        quantizer_state,
        strict=True
    )

    del bark_state, quantizer_state

    quantizer = quantizer.to(device).eval()

    source_hash = hashlib.sha256(
        inspect.getsource(
            quantizer.decode
        ).encode()
    ).hexdigest()

    assert source_hash == (
        "3948eafaebcef27949de29fac2f88f8a1e8e29b235bbe398527a66d3bead5d15"
    )

    results["reference_quantizer_source_sha256"] = (
        source_hash
    )

    results["strict_reference_quantizer_load"] = True

    weights = (
        decoder.feature_extractor.codebook_weights
    )

    for index in range(8):

        actual = quantizer.layers[
            index
        ].codebook.embed

        candidate = weights[
            index * 1024:
            (index + 1) * 1024
        ]

        assert torch.equal(actual, candidate)

    results["gpu_codebook_matches"] = 8

    save("results.json", results)

    rng = np.random.default_rng(4112001)

    for frames in (8, 281, 432, 1121):

        row = {
            "frames": frames,
            "expected_samples": frames * 320,
            "status": "started"
        }

        results["conditions"].append(row)

        save("results.json", results)

        array = rng.integers(
            0,
            1024,
            size=(8, 1, frames),
            dtype=np.int64
        )

        row["synthetic_tokens_sha256"] = (
            hashlib.sha256(
                array.tobytes()
            ).hexdigest()
        )

        codes = torch.from_numpy(
            array
        ).to(device)

        print(
            f"=== Synthetic decoder test: {frames} frames ===",
            flush=True
        )

        with torch.no_grad():

            reference = quantizer.decode(codes)

            features, embeddings = (
                decoder.features(codes)
            )

            assert reference.shape == (
                1, 128, frames
            )

            assert features.shape == reference.shape

            difference = (
                reference - features
            ).abs()

            magnitude = (
                embeddings.abs()
                .sum(dim=0)
                .transpose(1, 2)
            )

            tolerance = (
                16
                * torch.finfo(torch.float32).eps
                * magnitude
                + 1e-7
            )

            row["feature_bitwise_equal"] = (
                bool(torch.equal(reference, features))
            )

            row["feature_maximum_absolute_difference"] = (
                float(difference.max().item())
            )

            row["feature_tolerance_pass"] = (
                bool((difference <= tolerance).all())
            )

            assert row["feature_tolerance_pass"]

            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

            t0 = time.monotonic()

            output1 = decoder.decode(features)

            torch.cuda.synchronize(device)

            row["decode_seconds"] = (
                time.monotonic() - t0
            )

            output2 = decoder.decode(features)

            torch.cuda.synchronize(device)

        assert output1.device == device
        assert output2.device == device

        assert output1.dtype == torch.float32
        assert output2.dtype == torch.float32

        assert output1.shape == (
            1, frames * 320
        )

        assert output2.shape == output1.shape

        assert torch.isfinite(output1).all()
        assert torch.isfinite(output2).all()

        first = (
            output1.detach()
            .cpu()
            .numpy()[0]
        )

        second = (
            output2.detach()
            .cpu()
            .numpy()[0]
        )

        residual = (
            first.astype(np.float64)
            - second.astype(np.float64)
        )

        row["repeat_bitwise_equal"] = bool(
            np.array_equal(
                first.view(np.uint32),
                second.view(np.uint32)
            )
        )

        row["repeat_maximum_absolute_difference"] = (
            float(np.max(np.abs(residual)))
        )

        row["repeat_rms_difference"] = float(
            np.sqrt(np.mean(residual ** 2))
        )

        row["samples"] = int(first.size)

        row["peak_absolute"] = float(
            np.max(np.abs(first))
        )

        row["rms"] = float(
            np.sqrt(
                np.mean(first.astype(np.float64) ** 2)
            )
        )

        row["samples_outside_full_scale"] = int(
            np.count_nonzero(
                np.abs(first) > 1
            )
        )

        row["nonfinite_samples"] = 0

        row["peak_gpu_allocated_bytes"] = (
            torch.cuda.max_memory_allocated(device)
        )

        row["peak_gpu_reserved_bytes"] = (
            torch.cuda.max_memory_reserved(device)
        )

        for index, audio in enumerate(
            (first, second),
            1
        ):

            path = PRIVATE / (
                f"synthetic-{frames}-replay-{index}.wav"
            )

            write(path, 24000, audio)

            row[f"waveform_{index}_sha256"] = (
                digest(path)
            )

        row["status"] = "reconstructed"

        save("results.json", results)

        print(
            json.dumps(row, indent=2),
            flush=True
        )

        del (
            codes,
            reference,
            features,
            embeddings,
            output1,
            output2
        )

    rows = results["conditions"]

    repeat_exact = sum(
        row["repeat_bitwise_equal"]
        for row in rows
    )

    results["summary"] = {
        "synthetic_cases": len(rows),
        "successful_cases": sum(
            row["status"] == "reconstructed"
            for row in rows
        ),
        "feature_compatibility_passes": sum(
            row["feature_tolerance_pass"]
            for row in rows
        ),
        "bitwise_repeatability_passes":
            repeat_exact,
        "waveform_reconstructions": len(rows) * 2,
        "runtime_qualified": (
            len(rows) == 4
            and repeat_exact == 4
        ),
        "requires_repeatability_review": (
            repeat_exact != 4
        ),
        "new_autoregressive_generations": 0
    }

    results["elapsed_seconds"] = (
        time.monotonic() - started
    )

    results["status"] = "executed"

    results["limitations"] = (
        "Synthetic decoder runtime qualification only. "
        "Synthetic codes are not representative music. "
        "No existing song tokens were decoded. "
        "No perceptual benefit or production acceptance "
        "is established."
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": "executed"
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
