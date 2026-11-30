import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback

from pathlib import Path

HOME = Path.home()
OUT = Path.cwd()
ROOT = HOME/"AgentShared/research"

REVISION = "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"

MODEL = (
    HOME/"Land of Misfit Models"
    /"wav2vec2-lv-60-espeak-cv-ft"
    /REVISION
)

PARENT_JOB = "broadcast-station--GNB-SING-16B-1--1"

PARENT = ROOT/"experiment-journals"/PARENT_JOB/"package"

RESULT = {
    "experiment": "GNB-SING-16B-2",
    "revision": 1,
    "complete": False,
    "model_revision": REVISION,
    "weight_identity_verified": False,
    "runtime_qualified": False,
    "frame_clock_qualified": False,
    "phonetic_inventory_audited": False,
    "phonetic_mapping_acoustically_validated": False,
    "natural_singing_accuracy_established": False,
    "downloads": False,
    "packages_installed": False,
    "natural_audio_accessed": False,
    "production_changes": False,
    "device": "cpu",
    "ai_assistance": "ChatGPT"
}

# Candidate phonetic representations.
# These are hypotheses, not acoustically validated mappings.
# Multi-token alternatives remain explicit.
CANDIDATES = {
    "aa": ["ɑ", "ɑː"],
    "ae": ["æ"],
    "ah": ["ʌ", "ə"],
    "ao": ["ɔ", "ɔː"],
    "aw": ["aʊ", "a ʊ"],
    "ay": ["aɪ", "a ɪ"],
    "b":  ["b"],
    "ch": ["tʃ", "t ʃ", "t͡ʃ"],
    "d":  ["d"],
    "dh": ["ð"],
    "eh": ["ɛ"],
    "er": ["ɝ", "ɚ", "ɜː ɹ"],
    "ey": ["eɪ", "e ɪ"],
    "f":  ["f"],
    "g":  ["ɡ", "g"],
    "hh": ["h"],
    "ih": ["ɪ"],
    "iy": ["i", "iː"],
    "jh": ["dʒ", "d ʒ", "d͡ʒ"],
    "k":  ["k"],
    "l":  ["l", "ɫ"],
    "m":  ["m"],
    "n":  ["n"],
    "ng": ["ŋ"],
    "ow": ["oʊ", "o ʊ", "əʊ", "ə ʊ"],
    "oy": ["ɔɪ", "ɔ ɪ"],
    "p":  ["p"],
    "r":  ["ɹ", "r"],
    "s":  ["s"],
    "sh": ["ʃ"],
    "t":  ["t"],
    "th": ["θ"],
    "uh": ["ʊ"],
    "uw": ["u", "uː"],
    "v":  ["v"],
    "w":  ["w"],
    "y":  ["j"],
    "z":  ["z"],
    "zh": ["ʒ"]
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def save(name, data):
    path = OUT/name
    tmp = path.with_suffix(path.suffix+".tmp")

    tmp.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )+"\n"
    )

    tmp.replace(path)

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(
            handle, "sha256"
        ).hexdigest()

def verify_assets():
    parent = json.loads(
        (PARENT/"results.json").read_text()
    )

    require(
        parent["complete"]
        and parent["weight_identity_verified"],
        "Parent model acquisition not qualified"
    )

    require(
        parent["model_revision"] == REVISION,
        "Parent model revision mismatch"
    )

    require(
        len(parent["files"]) == 7,
        "Unexpected parent asset inventory"
    )

    for asset in parent["files"]:
        path = MODEL/asset["filename"]

        require(path.is_file(), "Verified asset missing")

        require(
            path.stat().st_size == asset["bytes"],
            "Asset size changed"
        )

        require(
            digest(path) == asset["sha256"],
            "Asset checksum changed"
        )

        print(asset["filename"], "VERIFIED", flush=True)

    RESULT["weight_identity_verified"] = True
    RESULT["verified_assets"] = len(parent["files"])

    save("results.json", RESULT)

def audit_inventory(config, vocab, tokenizer):
    require(len(vocab) == 392, "Vocabulary size mismatch")

    require(
        set(vocab.values()) == set(range(392)),
        "Vocabulary ID space is not contiguous"
    )

    pad = config["pad_token_id"]

    require(
        vocab.get("<pad>") == pad,
        "CTC blank/padding identity mismatch"
    )

    special = {
        token: index
        for token, index in vocab.items()
        if token.startswith("<") and token.endswith(">")
    }

    excluded = set(special)

    for field in (
        "pad_token",
        "unk_token",
        "bos_token",
        "eos_token",
        "word_delimiter_token",
        "phone_delimiter_token"
    ):
        value = tokenizer.get(field)

        if isinstance(value, str) and value in vocab:
            excluded.add(value)

    mappings = {}

    for phone, alternatives in CANDIDATES.items():
        supported = []

        for candidate in alternatives:
            tokens = candidate.split(" ")

            if all(
                token in vocab and token not in excluded
                for token in tokens
            ):
                supported.append({
                    "ipa": candidate,
                    "tokens": tokens,
                    "ids": [vocab[token] for token in tokens]
                })

        mappings[phone] = supported

    unresolved = [
        phone
        for phone, options in mappings.items()
        if not options
    ]

    ambiguous = [
        phone
        for phone, options in mappings.items()
        if len(options) > 1
    ]

    inverse = {}

    for phone, options in mappings.items():
        for option in options:
            key = tuple(option["ids"])
            inverse.setdefault(key, set()).add(phone)

    collisions = [
        {
            "ids": list(ids),
            "arpabet_phones": sorted(phones)
        }
        for ids, phones in inverse.items()
        if len(phones) > 1
    ]

    save("phonetic-mapping.json", {
        "candidate_mappings": mappings,
        "unresolved": unresolved,
        "ambiguous": ambiguous,
        "cross_phone_collisions": collisions,
        "special_tokens": special,
        "excluded_nonlexical_tokens": sorted(excluded),
        "ctc_blank_id": pad,
        "acoustic_silence_mapping": None,
        "mapping_acoustically_validated": False,
        "mapping_policy":
            "Candidate representations only; preserve alternatives"
    })

    RESULT.update({
        "phonetic_inventory_audited": True,
        "vocabulary_size": len(vocab),
        "candidate_phone_count": len(CANDIDATES),
        "inventory_supported_phones":
            len(CANDIDATES)-len(unresolved),
        "unresolved_phones": unresolved,
        "ambiguous_phones": ambiguous,
        "cross_phone_collision_count": len(collisions),
        "ctc_blank_id": pad,
        "blank_is_acoustic_silence": False
    })

    save("results.json", RESULT)

def frame_clock(config):
    kernels = config["conv_kernel"]
    strides = config["conv_stride"]

    require(
        len(kernels) == len(strides),
        "Invalid convolutional topology"
    )

    require(
        not config.get("add_adapter", False),
        "Additional adapter clock requires separate audit"
    )

    jump = 1
    receptive = 1

    for kernel, stride in zip(kernels, strides):
        receptive += (kernel-1)*jump
        jump *= stride

    require(jump == 320, "Unexpected frame stride")

    # Valid, unpadded convolution.
    # Sample-index center uses inclusive sample support.
    center = (receptive-1)/2

    def frames(samples):
        if samples < receptive:
            return 0

        return (samples-receptive)//jump+1

    RESULT["clock"] = {
        "sample_rate": 16000,
        "convolution_kernels": kernels,
        "convolution_strides": strides,
        "stride_samples": jump,
        "stride_ms": 1000*jump/16000,
        "receptive_field_samples": receptive,
        "receptive_field_ms": 1000*receptive/16000,
        "first_frame_center_samples": center,
        "first_frame_center_ms": 1000*center/16000,
        "clock_formula":
            "center_sample = first_frame_center + frame_index * stride",
        "contextual_transformer_support_is_not_local": True,
        "clock_is_not_boundary_accuracy": True
    }

    save("results.json", RESULT)

    return frames

def ctc_semantics(blank):
    # Independent controlled test of CTC collapse.
    # This does not qualify a forced-alignment decoder.
    labels = [index for index in range(392) if index != blank]
    a, b = labels[:2]

    def collapse(path):
        merged = []

        for token in path:
            if not merged or merged[-1] != token:
                merged.append(token)

        return [
            token for token in merged
            if token != blank
        ]

    fixtures = [
        ([a, a], [a]),
        ([a, blank, a], [a, a]),
        ([blank, a, a, blank], [a]),
        ([a, blank, b, b, blank, a], [a, b, a]),
        ([blank, blank], [])
    ]

    for path, expected in fixtures:
        require(
            collapse(path) == expected,
            "CTC collapse fixture failed"
        )

    RESULT["ctc_control_fixtures_passed"] = len(fixtures)

    RESULT["repeated_occurrence_decoder_qualified"] = False

def runtime_test(frames):
    import numpy as np
    import torch
    import transformers

    from transformers import (
        Wav2Vec2ForCTC,
        Wav2Vec2FeatureExtractor
    )

    RESULT["runtime"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "hip_version": torch.version.hip
    }

    save("results.json", RESULT)

    # Loading the pinned legacy checkpoint must use
    # a runtime supporting safe weights-only loading.
    import inspect

    require(
        "weights_only" in inspect.signature(torch.load).parameters,
        "Installed Torch lacks weights-only loading"
    )

    torch.manual_seed(20261130)

    torch.use_deterministic_algorithms(True)

    started = time.monotonic()

    model, loading = Wav2Vec2ForCTC.from_pretrained(
        str(MODEL),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=False,
        weights_only=True,
        output_loading_info=True
    )

    for key in (
        "missing_keys",
        "unexpected_keys",
        "mismatched_keys",
        "error_msgs"
    ):
        require(
            not loading.get(key),
            f"Model loading discrepancy: {key}"
        )

    model = model.to("cpu").eval()

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        str(MODEL),
        local_files_only=True
    )

    RESULT["model_load_seconds"] = time.monotonic()-started

    RESULT["model_parameter_count"] = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    require(
        model.config.vocab_size == 392,
        "Loaded model vocabulary mismatch"
    )

    # Small non-lexical signals test shape and numerical
    # integrity without introducing timing references.
    fixtures = [
        ("silence", 16000),
        ("tone", 16000),
        ("noise", 16319),
        ("impulse", 16320),
        ("short_tone", 3200)
    ]

    rows = []

    rng = np.random.default_rng(20261130)

    for name, samples in fixtures:
        t = np.arange(samples, dtype=np.float64)/16000

        if name == "silence":
            signal = np.zeros(samples, dtype=np.float32)

        elif name in ("tone", "short_tone"):
            signal = (
                0.1*np.sin(2*math.pi*220*t)
            ).astype(np.float32)

        elif name == "noise":
            signal = rng.normal(
                0, 0.02, samples
            ).astype(np.float32)

        else:
            signal = np.zeros(samples, dtype=np.float32)
            signal[samples//2] = 0.5

        inputs = processor(
            signal,
            sampling_rate=16000,
            return_tensors="pt",
            padding=False
        )

        x = inputs["input_values"]

        require(
            tuple(x.shape) == (1, samples),
            "Unexpected frontend sample count"
        )

        require(
            bool(torch.isfinite(x).all()),
            "Nonfinite preprocessor output"
        )

        started = time.monotonic()

        with torch.inference_mode():
            first = model(**inputs).logits

            # Independent second invocation.
            second = model(**inputs).logits

        elapsed = time.monotonic()-started

        expected = frames(samples)

        require(
            tuple(first.shape) == (1, expected, 392),
            "Observed output clock mismatch"
        )

        require(
            first.shape == second.shape,
            "Repeated output shape mismatch"
        )

        require(
            bool(torch.isfinite(first).all())
            and bool(torch.isfinite(second).all()),
            "Nonfinite acoustic logits"
        )

        delta = float(
            torch.max(torch.abs(first-second)).item()
        )

        require(
            torch.equal(first, second),
            "Repeated CPU inference not bitwise identical"
        )

        raw = (
            first.detach().cpu()
            .contiguous().numpy()
            .astype("<f4", copy=False)
            .tobytes()
        )

        row = {
            "fixture": name,
            "input_samples": samples,
            "expected_frames": expected,
            "observed_frames": first.shape[1],
            "classes": first.shape[2],
            "all_finite": True,
            "repeat_max_absolute_difference": delta,
            "bitwise_repeatable": True,
            "logit_sha256": hashlib.sha256(raw).hexdigest(),
            "two_inferences_seconds": elapsed
        }

        rows.append(row)

        RESULT["runtime_fixtures"] = rows

        save("results.json", RESULT)

        print(json.dumps(row), flush=True)

    RESULT["runtime_qualified"] = True
    RESULT["frame_clock_qualified"] = True

def main():
    started = time.monotonic()

    save("results.json", RESULT)

    verify_assets()

    config = json.loads(
        (MODEL/"config.json").read_text()
    )

    vocab = json.loads(
        (MODEL/"vocab.json").read_text()
    )

    tokenizer = json.loads(
        (MODEL/"tokenizer_config.json").read_text()
    )

    processor = json.loads(
        (MODEL/"preprocessor_config.json").read_text()
    )

    require(
        processor["sampling_rate"] == 16000,
        "Unexpected sample rate"
    )

    audit_inventory(config, vocab, tokenizer)

    frames = frame_clock(config)

    ctc_semantics(config["pad_token_id"])

    runtime_test(frames)

    RESULT.update({
        "complete": True,
        "elapsed_seconds": time.monotonic()-started,
        "next_step": (
            "Resolve phonetic mapping ambiguities and compare "
            "independent emissions on frozen 15B fixtures"
        )
    })

    save("results.json", RESULT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== ALTERNATE FRONTEND QUALIFICATION ===")

    print(json.dumps(
        RESULT,
        indent=2,
        ensure_ascii=False
    ))

if __name__ == "__main__":
    try:
        main()

    except BaseException as exc:
        RESULT["complete"] = False

        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT/"private-error.log").write_text(
            traceback.format_exc()
        )

        raise
