import os
import json
import time
import hashlib
from pathlib import Path

import numpy as np
import torch
import yaml

OUT = Path(__file__).resolve().parent

VOCOS = Path(os.environ["VOCOS"])

ROOT = (
    Path.home()
    / "AgentShared/research/music-studio"
)

BARK_REV = (
    "70a8a7d34168586dc5d028fa9666aceade177992"
)

BARK = (
    Path.home()
    / ".local/share/models/music/bark-large"
    / BARK_REV
)

EXPECTED_BARK = (
    "4e3d407b9b3b619da184c85786c88e5e35"
    "f90f9089303e16db696ed0be477989"
)

EXPECTED_CONTROL = (
    "2461fbfabaad5fba4a847d00be8e1ce0d"
    "29e3a3f49fa4bbac56404f37067fd44"
)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def tensor_digest(tensor):

    data = (
        tensor.detach()
        .cpu()
        .contiguous()
        .numpy()
        .tobytes()
    )

    return hashlib.sha256(data).hexdigest()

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

results = {
    "experiment": "MS-BARK-VOCOS-PREP",
    "experiment_revision": 1,
    "status": "started",
    "torch": torch.__version__,
    "numpy": np.__version__,
    "backend": "CPU",
    "new_generations": 0,
    "decoder_inference": False,
    "codebooks": [],
    "frozen_inputs": []
}

started = time.monotonic()

try:

    save("results.json", results)

    assert torch.__version__ == "2.10.0+rocm7.1"

    assert not torch.cuda.is_available()

    manifest = json.loads(
        (VOCOS / "source-manifest.json").read_text()
    )

    assert manifest["revision"] == (
        "8853c58dec981b99fa1ff39bd31243443939d351"
    )

    assert manifest["declared_license"] == "mit"

    for name, metadata in manifest["files"].items():

        assert digest(
            VOCOS / name
        ) == metadata["sha256"]

    results["vocos_manifest"] = manifest

    bark_manifest = json.loads(
        (BARK / "source-manifest.json").read_text()
    )

    assert bark_manifest["revision"] == BARK_REV

    assert (
        bark_manifest["files"][
            "pytorch_model.bin"
        ]["sha256"] == EXPECTED_BARK
    )

    for name, metadata in bark_manifest["files"].items():

        assert digest(
            BARK / name
        ) == metadata["sha256"]

    results["bark_weights_sha256"] = EXPECTED_BARK

    print("Verified both model checkpoints.")

    config = yaml.safe_load(
        (VOCOS / "config.yaml").read_text()
    )

    extractor = config["feature_extractor"]

    assert extractor["class_path"] == (
        "vocos.feature_extractors.EncodecFeatures"
    )

    args = extractor["init_args"]

    assert args["encodec_model"] == "encodec_24khz"

    assert args["bandwidths"] == [
        1.5, 3.0, 6.0, 12.0
    ]

    assert args["train_codebooks"] is False

    assert config["backbone"]["init_args"][
        "input_channels"
    ] == 128

    assert config["head"]["init_args"][
        "hop_length"
    ] == 320

    assert config["head"]["init_args"][
        "padding"
    ] == "same"

    results["vocos_config"] = config

    save("results.json", results)

    # Restricted deserialization only.
    # No execution of model constructors,
    # no pretrained EnCodec downloads,
    # no decoder invocation.

    print("Loading stored Vocos tensors on CPU...")

    vocos_state = torch.load(
        VOCOS / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True
    )

    assert isinstance(vocos_state, dict)

    key = "feature_extractor.codebook_weights"

    results["vocos_checkpoint_tensor_keys"] = (
        sorted(vocos_state.keys())
    )

    assert key in vocos_state, (
        "Checkpoint has no stored codebook weights"
    )

    weights = vocos_state[key]

    assert isinstance(weights, torch.Tensor)
    assert weights.dtype == torch.float32
    assert weights.ndim == 2

    assert weights.shape[1] == 128

    assert weights.shape[0] == 16 * 1024

    assert torch.isfinite(weights).all()

    results["vocos_codebook_shape"] = (
        list(weights.shape)
    )

    results["vocos_codebook_sha256"] = (
        tensor_digest(weights)
    )

    results["vocos_state_tensor_count"] = (
        len(vocos_state)
    )

    # Memory-map the existing Bark checkpoint.
    # Do not instantiate the full generation model.

    print("Inspecting stored Bark codec tensors...")

    bark_state = torch.load(
        BARK / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
        mmap=True
    )

    assert isinstance(bark_state, dict)

    codebook_keys = sorted(
        name for name in bark_state
        if (
            name.startswith("codec_model.quantizer.")
            and name.endswith(".embed")
        )
    )

    results["bark_codebook_keys"] = codebook_keys

    save("results.json", results)

    for index in range(8):

        name = (
            f"codec_model.quantizer.layers."
            f"{index}.codebook.embed"
        )

        assert name in bark_state, (
            "Expected Bark codec tensor is absent"
        )

        original = bark_state[name]

        candidate = weights[
            index * 1024:
            (index + 1) * 1024
        ]

        assert original.dtype == torch.float32
        assert original.shape == (1024, 128)
        assert candidate.shape == original.shape

        assert torch.isfinite(original).all()
        assert torch.isfinite(candidate).all()

        difference = (
            original.to(torch.float64)
            - candidate.to(torch.float64)
        )

        row = {
            "index": index,
            "shape": list(original.shape),
            "bark_tensor_sha256":
                tensor_digest(original),
            "vocos_tensor_sha256":
                tensor_digest(candidate),
            "exact_equal": bool(
                torch.equal(original, candidate)
            ),
            "unequal_elements": int(
                torch.count_nonzero(difference).item()
            ),
            "maximum_absolute_difference": float(
                difference.abs().max().item()
            ),
            "rms_difference": float(
                difference.square().mean().sqrt().item()
            )
        }

        results["codebooks"].append(row)

        save("results.json", results)

        print(
            json.dumps(row, indent=2),
            flush=True
        )

    # Verify that the six previously captured inputs
    # remain compatible with the expected geometry.

    matches = [
        path.parent
        for path in ROOT.glob(
            "MS-BARK-11-CONTROL-*/results.json"
        )
        if digest(path) == EXPECTED_CONTROL
    ]

    assert len(matches) == 1

    controls = matches[0]

    parent = json.loads(
        (controls / "results.json").read_text()
    )

    assert parent["status"] == "executed"

    for condition in parent["conditions"]:

        entries = [
            (i, record)
            for i, record in enumerate(
                condition["captured_tokens"]
            )
            if record["stage"] == "fine"
        ]

        assert len(entries) == 1

        i, record = entries[0]

        assert record["output_index"] == 0

        path = (
            controls
            / "private-tokens"
            / condition["id"]
            / f"{i:03d}-fine-0.npy"
        )

        assert digest(path) == record["sha256"]

        tokens = np.load(
            path,
            allow_pickle=False
        )

        assert tokens.dtype == np.int64
        assert list(tokens.shape) == record["shape"]
        assert tokens.ndim == 3
        assert tokens.shape[:2] == (1, 8)
        assert tokens.min() >= 0
        assert tokens.max() <= 1023

        results["frozen_inputs"].append({
            "id": condition["id"],
            "sha256": record["sha256"],
            "shape": list(tokens.shape),
            "minimum": int(tokens.min()),
            "maximum": int(tokens.max()),
            "verified": True
        })

    assert len(results["frozen_inputs"]) == 6

    exact = sum(
        row["exact_equal"]
        for row in results["codebooks"]
    )

    qualified = (
        exact == 8
        and len(results["frozen_inputs"]) == 6
    )

    results["summary"] = {
        "codebooks_compared": 8,
        "exact_codebook_matches": exact,
        "unequal_codebooks": 8 - exact,
        "verified_frozen_inputs": 6,
        "codebook_compatibility_qualified": qualified,
        "decoder_runtime_qualified": False,
        "new_generations": 0
    }

    results["elapsed_seconds"] = (
        time.monotonic() - started
    )

    results["status"] = "executed"

    results["limitations"] = (
        "Stored acoustic codebook compatibility only. "
        "No Vocos model instantiation, feature decoding, "
        "waveform reconstruction, ROCm qualification "
        "or perceptual evaluation was performed. "
        "Declared license is not comprehensive "
        "training-data rights verification."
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
