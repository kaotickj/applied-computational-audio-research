import os
import json
import inspect
import hashlib

from pathlib import Path

import numpy as np
import torch
import transformers

from transformers import BarkModel, BarkProcessor
from transformers.models.bark.modeling_bark import (
    BarkSemanticModel,
    BarkCoarseModel,
    BarkFineModel
)

OUT = Path(__file__).resolve().parent

GEN = Path(os.environ["GEN"])
MODEL = Path(os.environ["MODEL"])

PRIVATE = OUT / "private-history"
PRIVATE.mkdir(exist_ok=False)

SPEC = json.loads(
    (OUT / "spec.json").read_text()
)

CONTEXT = SPEC["public_context"]

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def save(name, data):
    path = OUT / name
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    temp.replace(path)

def describe(array):

    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "elements": int(array.size),
        "minimum": int(array.min()),
        "maximum": int(array.max())
    }

def verify_source():

    methods = {
        "bark_generate": BarkModel.generate,
        "semantic_generate": BarkSemanticModel.generate,
        "coarse_generate": BarkCoarseModel.generate,
        "fine_generate": BarkFineModel.generate
    }

    expected = {
        "bark_generate":
            "d88b5b2b0506dc13ea7a1526c0361a72b517ee55c8e3adbe7f40f5b165e8c9c0",
        "semantic_generate":
            "3c1125566686c476f2f9980ec5d9ae2ab1883a257d74b93a0856148d234f4feb",
        "coarse_generate":
            "dd306660e4fee0e0c4c30a7b2de573c9a549f5d8041e8e7cf359b17eb9d91fc1",
        "fine_generate":
            "bba036775661de115c8e6e455278a09dea6767e8a7631dc1d00e6fe3e6e477f1"
    }

    records = {}

    for name, method in methods.items():

        source = inspect.getsource(method)

        checksum = hashlib.sha256(
            source.encode()
        ).hexdigest()

        assert checksum == expected[name], (
            f"Installed implementation changed: {name}"
        )

        (PRIVATE / (name + ".txt")).write_text(
            source
        )

        records[name] = checksum

    # Preserve the exact local processor contract.
    processor_source = inspect.getsource(
        BarkProcessor.__call__
    )

    (PRIVATE / "processor_call.txt").write_text(
        processor_source
    )

    records["processor_call"] = (
        hashlib.sha256(
            processor_source.encode()
        ).hexdigest()
    )

    # Preserve additional codebook conversion
    # implementation when present.
    flatten = getattr(
        BarkCoarseModel,
        "_flatten_codebooks",
        None
    )

    if flatten is not None:

        source = inspect.getsource(flatten)

        (PRIVATE / "flatten_codebooks.txt").write_text(
            source
        )

        records["flatten_codebooks"] = (
            hashlib.sha256(
                source.encode()
            ).hexdigest()
        )

    return records

def load_captured(row):

    directory = (
        GEN / "private-tokens" / row["id"]
    )

    arrays = {}

    for item in row["captured_tokens"]:

        assert item["output_index"] == 0

        stage = item["stage"]

        matches = list(
            directory.glob(
                f"*-{stage}-0.npy"
            )
        )

        assert len(matches) == 1, (
            row["id"], stage
        )

        path = matches[0]

        assert digest(path) == item["sha256"]

        array = np.load(
            path,
            allow_pickle=False
        )

        assert list(array.shape) == item["shape"]
        assert str(array.dtype) == item["dtype"]
        assert array.size == item["element_count"]
        assert array.dtype == np.int64

        arrays[stage] = array

    assert set(arrays) == {
        "semantic_raw",
        "semantic",
        "coarse",
        "fine"
    }

    return arrays

def build_history(row, arrays, processor):

    raw = arrays["semantic_raw"]
    semantic = arrays["semantic"]
    coarse = arrays["coarse"]
    fine = arrays["fine"]

    assert raw.ndim == 2 and raw.shape[0] == 1

    assert semantic.ndim == 2
    assert semantic.shape[0] == 1

    assert coarse.ndim == 2
    assert coarse.shape[0] == 1

    assert fine.ndim == 3
    assert fine.shape[0] == 1
    assert fine.shape[1] == 8

    # Verify raw and returned semantic relationship.

    raw_prefix_length = (
        raw.shape[1] - semantic.shape[1]
    )

    assert raw_prefix_length == 257

    assert np.array_equal(
        raw[:, raw_prefix_length:],
        semantic
    )

    # EOS is not a native semantic history token.

    semantic_sequence = semantic[0]

    eos_positions = np.flatnonzero(
        semantic_sequence == 10000
    )

    assert eos_positions.tolist() == [
        semantic_sequence.size - 1
    ]

    semantic_prompt = np.ascontiguousarray(
        semantic_sequence[:-1]
    )

    assert semantic_prompt.size > 0

    assert (
        (semantic_prompt >= 0)
        & (semantic_prompt < 10000)
    ).all()

    # Interleaved coarse sequence:
    # codebook 0: native value + 10000
    # codebook 1: native value + 11024

    flat = coarse[0]

    assert flat.size % 2 == 0

    interleaved = flat.reshape(-1, 2)

    offsets = np.array(
        [10000, 11024],
        dtype=np.int64
    )

    coarse_prompt = np.ascontiguousarray(
        (interleaved - offsets).T
    )

    assert coarse_prompt.shape[0] == 2

    assert (
        (coarse_prompt >= 0)
        & (coarse_prompt < 1024)
    ).all()

    reconstructed = (
        coarse_prompt.T + offsets
    ).reshape(-1)

    assert np.array_equal(
        reconstructed,
        flat
    )

    fine_prompt = np.ascontiguousarray(
        fine[0]
    )

    assert (
        (fine_prompt >= 0)
        & (fine_prompt < 1024)
    ).all()

    assert (
        fine_prompt.shape[1]
        == coarse_prompt.shape[1]
    )

    # Independent cross-stage validation.
    # The fine model must retain the input
    # coarse codebook values.

    assert np.array_equal(
        coarse_prompt,
        fine_prompt[:2]
    )

    frames = fine_prompt.shape[1]

    assert row["samples"] == frames * 320

    expected_frames = (
        semantic_prompt.size * 75.0 / 49.9
    )

    rate_residual = (
        frames - expected_frames
    )

    assert abs(rate_residual) <= 1.0

    history = {
        "semantic_prompt": semantic_prompt,
        "coarse_prompt": coarse_prompt,
        "fine_prompt": fine_prompt
    }

    target = (
        PRIVATE / (row["id"] + ".npz")
    )

    np.savez_compressed(
        target,
        **history
    )

    # Verify serialized history is lossless.

    with np.load(
        target,
        allow_pickle=False
    ) as restored:

        assert set(restored.files) == set(history)

        for key, value in history.items():

            assert np.array_equal(
                restored[key],
                value
            )

    # Exercise the installed processor only.
    # No model is instantiated or executed.

    encoded = processor(
        "History adapter qualification.",
        voice_preset=history,
        return_tensors="pt"
    )

    assert "history_prompt" in encoded

    processed = encoded["history_prompt"]

    assert set(processed.keys()) == set(history)

    for key, expected in history.items():

        actual = processed[key]

        assert torch.is_tensor(actual)

        assert actual.device.type == "cpu"

        actual_array = (
            actual.detach().cpu().numpy()
        )

        assert actual_array.dtype == expected.dtype

        assert np.array_equal(
            actual_array,
            expected
        ), (
            f"Processor changed history: {key}"
        )

    return {
        "id": row["id"],
        "seed": row["seed"],
        "phrase": row["phrase"],
        "history_sha256": digest(target),
        "raw_semantic_prefix_tokens": raw_prefix_length,
        "semantic_eos_removed": 1,
        "semantic": describe(semantic_prompt),
        "coarse": describe(coarse_prompt),
        "fine": describe(fine_prompt),
        "coarse_round_trip_exact": True,
        "fine_prefix_equals_coarse": True,
        "serialization_exact": True,
        "processor_conversion_exact": True,
        "semantic_codec_rate_residual_frames": float(
            rate_residual
        ),
        "duration_seconds": frames / 75.0,
        "status": "qualified_structurally"
    }

results = {
    "experiment": "MS-BARK-08-PREP",
    "revision": 1,
    "status": "started",
    "new_generations": 0,
    "model_weights_loaded": False,
    "gpu_usage": False,
    "conditions": []
}

try:

    assert transformers.__version__ == "4.57.3"

    results["versions"] = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__
    }

    results["installed_source_hashes"] = (
        verify_source()
    )

    generation_path = GEN / "results.json"

    assert digest(generation_path) == (
        CONTEXT["generation_results_sha256"]
    )

    generation = json.loads(
        generation_path.read_text()
    )

    assert generation["status"] == "executed"
    assert len(generation["conditions"]) == 6

    # Processor loads tokenizer configuration,
    # not Bark model weights.

    processor = BarkProcessor.from_pretrained(
        str(MODEL),
        local_files_only=True,
        speaker_embeddings_dict_path=None
    )

    for row in generation["conditions"]:

        print(
            "QUALIFYING:", row["id"],
            flush=True
        )

        arrays = load_captured(row)

        result = build_history(
            row,
            arrays,
            processor
        )

        results["conditions"].append(result)

        save("results.json", results)

        print(
            json.dumps(result, indent=2),
            flush=True
        )

    assert len(results["conditions"]) == 6

    results["qualified_histories"] = 6

    results["ready_for_live_conditioning_test"] = (
        True
    )

    results["status"] = "executed"

    results["interpretation"] = (
        "History structure, reversible token mapping "
        "and processor conversion qualified for "
        "the six captured token sets. "
        "Live conditioning remains untested."
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": "executed"
    })

except BaseException as exc:

    results["status"] = "failed"

    results["failure_type"] = type(exc).__name__

    results["qualified_histories"] = len(
        results["conditions"]
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": "failed"
    })

    raise
