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
        "experiment": "MS-BARK-08",
        "experiment_revision": 1,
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

cfg_baseline = {'max_length': 20, 'max_new_tokens': None, 'min_length': 0, 'min_new_tokens': None, 'early_stopping': False, 'max_time': None, 'stop_strings': None, 'do_sample': False, 'num_beams': 1, 'use_cache': True, 'cache_implementation': None, 'cache_config': None, 'return_legacy_cache': None, 'prefill_chunk_size': None, 'temperature': 1.0, 'top_k': 50, 'top_p': 1.0, 'min_p': None, 'typical_p': 1.0, 'epsilon_cutoff': 0.0, 'eta_cutoff': 0.0, 'repetition_penalty': 1.0, 'encoder_repetition_penalty': 1.0, 'length_penalty': 1.0, 'no_repeat_ngram_size': 0, 'bad_words_ids': None, 'renormalize_logits': False, 'forced_bos_token_id': None, 'forced_eos_token_id': None, 'remove_invalid_values': False, 'exponential_decay_length_penalty': None, 'suppress_tokens': None, 'begin_suppress_tokens': None, 'sequence_bias': None, 'token_healing': False, 'guidance_scale': None, 'watermarking_config': None, 'num_return_sequences': 1, 'output_attentions': False, 'output_hidden_states': False, 'output_scores': False, 'output_logits': None, 'return_dict_in_generate': False, 'pad_token_id': None, 'bos_token_id': None, 'eos_token_id': None, 'encoder_no_repeat_ngram_size': 0, 'decoder_start_token_id': None, 'is_assistant': False, 'num_assistant_tokens': 20, 'num_assistant_tokens_schedule': 'constant', 'assistant_confidence_threshold': 0.4, 'prompt_lookup_num_tokens': None, 'max_matching_ngram_size': None, 'assistant_early_exit': None, 'assistant_lookbehind': 10, 'target_lookbehind': 10, 'disable_compile': False, 'low_memory': None, 'penalty_alpha': None, 'dola_layers': None, 'diversity_penalty': 0.0, 'num_beam_groups': 1, 'constraints': None, 'force_words_ids': None, '_from_model_config': False, 'transformers_version': '4.57.3', 'coarse_acoustics_config': {'_from_model_config': False, 'bad_words_ids': None, 'begin_suppress_tokens': None, 'bos_token_id': None, 'coarse_infer_token': 12050, 'coarse_rate_hz': 75, 'coarse_semantic_pad_token': 12048, 'constraints': None, 'decoder_start_token_id': None, 'diversity_penalty': 0.0, 'do_sample': True, 'early_stopping': False, 'encoder_no_repeat_ngram_size': 0, 'encoder_repetition_penalty': 1.0, 'eos_token_id': None, 'epsilon_cutoff': 0.0, 'eta_cutoff': 0.0, 'exponential_decay_length_penalty': None, 'force_words_ids': None, 'forced_bos_token_id': None, 'forced_decoder_ids': None, 'forced_eos_token_id': None, 'generation_kwargs': {}, 'guidance_scale': None, 'length_penalty': 1.0, 'max_coarse_history': 630, 'max_coarse_input_length': 256, 'max_length': 20, 'max_new_tokens': None, 'max_time': None, 'min_length': 0, 'min_new_tokens': None, 'n_coarse_codebooks': 2, 'no_repeat_ngram_size': 0, 'num_beam_groups': 1, 'num_beams': 1, 'num_return_sequences': 1, 'output_attentions': False, 'output_hidden_states': False, 'output_scores': False, 'pad_token_id': None, 'penalty_alpha': None, 'remove_invalid_values': False, 'renormalize_logits': True, 'repetition_penalty': 1.0, 'return_dict_in_generate': False, 'sequence_bias': None, 'sliding_window_len': 60, 'suppress_tokens': None, 'temperature': 0.7, 'top_k': 50, 'top_p': 1.0, 'transformers_version': '4.31.0.dev0', 'typical_p': 1.0, 'use_cache': True}, 'codebook_size': 1024, 'fine_acoustics_config': {'_from_model_config': False, 'bad_words_ids': None, 'begin_suppress_tokens': None, 'bos_token_id': None, 'constraints': None, 'decoder_start_token_id': None, 'diversity_penalty': 0.0, 'do_sample': False, 'early_stopping': False, 'encoder_no_repeat_ngram_size': 0, 'encoder_repetition_penalty': 1.0, 'eos_token_id': None, 'epsilon_cutoff': 0.0, 'eta_cutoff': 0.0, 'exponential_decay_length_penalty': None, 'force_words_ids': None, 'forced_bos_token_id': None, 'forced_decoder_ids': None, 'forced_eos_token_id': None, 'generation_kwargs': {}, 'guidance_scale': None, 'length_penalty': 1.0, 'max_fine_history_length': 512, 'max_fine_input_length': 1024, 'max_length': 20, 'max_new_tokens': None, 'max_time': None, 'min_length': 0, 'min_new_tokens': None, 'n_fine_codebooks': 8, 'no_repeat_ngram_size': 0, 'num_beam_groups': 1, 'num_beams': 1, 'num_return_sequences': 1, 'output_attentions': False, 'output_hidden_states': False, 'output_scores': False, 'pad_token_id': None, 'penalty_alpha': None, 'remove_invalid_values': False, 'renormalize_logits': False, 'repetition_penalty': 1.0, 'return_dict_in_generate': False, 'sequence_bias': None, 'suppress_tokens': None, 'temperature': 0.5, 'top_k': 50, 'top_p': 1.0, 'transformers_version': '4.31.0.dev0', 'typical_p': 1.0, 'use_cache': True}, 'model_type': 'bark', 'sample_rate': 24000, 'semantic_config': {'_from_model_config': False, 'bad_words_ids': None, 'begin_suppress_tokens': None, 'bos_token_id': None, 'constraints': None, 'decoder_start_token_id': None, 'diversity_penalty': 0.0, 'do_sample': True, 'early_stopping': False, 'encoder_no_repeat_ngram_size': 0, 'encoder_repetition_penalty': 1.0, 'eos_token_id': 10000, 'epsilon_cutoff': 0.0, 'eta_cutoff': 0.0, 'exponential_decay_length_penalty': None, 'force_words_ids': None, 'forced_bos_token_id': None, 'forced_decoder_ids': None, 'forced_eos_token_id': None, 'generation_kwargs': {}, 'guidance_scale': None, 'length_penalty': 1.0, 'max_input_semantic_length': 256, 'max_length': 20, 'max_new_tokens': 768, 'max_time': None, 'min_length': 0, 'min_new_tokens': None, 'no_repeat_ngram_size': 0, 'num_beam_groups': 1, 'num_beams': 1, 'num_return_sequences': 1, 'output_attentions': False, 'output_hidden_states': False, 'output_scores': False, 'pad_token_id': None, 'penalty_alpha': None, 'remove_invalid_values': False, 'renormalize_logits': True, 'repetition_penalty': 1.0, 'return_dict_in_generate': False, 'semantic_infer_token': 129599, 'semantic_pad_token': 10000, 'semantic_rate_hz': 49.9, 'semantic_vocab_size': 10000, 'sequence_bias': None, 'suppress_tokens': None, 'temperature': 0.7, 'text_encoding_offset': 10048, 'text_pad_token': 129595, 'top_k': 50, 'top_p': 1.0, 'transformers_version': '4.31.0.dev0', 'typical_p': 1.0, 'use_cache': True}}

CONDITIONS = [{'id': 'conditioned-B-41005', 'seed': 41005, 'prompt': '♪ Let the midnight carry them away. ♪', 'generation_overrides': {'semantic_temperature': 0.7, 'coarse_temperature': 0.7, 'fine_temperature': 0.5}, 'capture_tokens': True, 'phrase': 'B', 'history_id': 'phrase-A-41005', 'history_sha256': 'a43db1bb4844ed898bda3614243e6549cddca20081532a02094b4b70e188bf1d', 'control_id': 'phrase-B-41005'}, {'id': 'conditioned-B-41006', 'seed': 41006, 'prompt': '♪ Let the midnight carry them away. ♪', 'generation_overrides': {'semantic_temperature': 0.7, 'coarse_temperature': 0.7, 'fine_temperature': 0.5}, 'capture_tokens': True, 'phrase': 'B', 'history_id': 'phrase-A-41006', 'history_sha256': '030db4866d16e0ae1bf86a88bfbdce2dfda0d2f2169874da1b248b4436c8beae', 'control_id': 'phrase-B-41006'}, {'id': 'conditioned-B-41004', 'seed': 41004, 'prompt': '♪ Let the midnight carry them away. ♪', 'generation_overrides': {'semantic_temperature': 0.7, 'coarse_temperature': 0.7, 'fine_temperature': 0.5}, 'capture_tokens': True, 'phrase': 'B', 'history_id': 'phrase-A-41004', 'history_sha256': '395d66b56b7425454eeeb8787ff98fa31bdc3afac938cea37e1d4b79c9cdb8ca', 'control_id': 'phrase-B-41004'}]


import inspect

TOKEN_ROOT = OUT / "private-tokens"
TOKEN_ROOT.mkdir(exist_ok=True)

def capture_generate(model, inputs, overrides, row):

    TOKEN_ROOT = OUT / "private-tokens" / row["id"]
    TOKEN_ROOT.mkdir(parents=True, exist_ok=False)

    captured = []
    patches = []

    eos = int(
        cfg_baseline["semantic_config"]["eos_token_id"]
    )

    def record(stage, result):

        if hasattr(result, "sequences"):
            values = [result.sequences]

        elif isinstance(result, (tuple, list)):
            values = list(result)

        else:
            values = [result]

        for index, value in enumerate(values):

            if not torch.is_tensor(value):
                continue

            array = (
                value.detach()
                .cpu()
                .numpy()
                .copy()
            )

            sequence = len(captured)

            target = TOKEN_ROOT / (
                f"{sequence:03d}-{stage}-{index}.npy"
            )

            np.save(
                target,
                array,
                allow_pickle=False
            )

            with target.open("rb") as f:
                digest = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()

            info = {
                "stage": stage,
                "output_index": index,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "element_count": int(array.size),
                "sha256": digest,
                "minimum": (
                    int(array.min())
                    if array.size
                    else None
                ),
                "maximum": (
                    int(array.max())
                    if array.size
                    else None
                )
            }

            if stage in ("semantic", "semantic_raw"):
                info["eos_token_id"] = eos

                info["eos_flat_positions"] = (
                    np.flatnonzero(
                        array.reshape(-1) == eos
                    ).tolist()
                )

                info["configured_max_new_tokens"] = (
                    cfg_baseline["semantic_config"][
                        "max_new_tokens"
                    ]
                )

            captured.append(info)

            save_json(
                row["id"] + "-capture-progress.json",
                captured
            )

    def instrument(obj, name, stage):

        original_method = getattr(obj, name)

        existed = name in obj.__dict__

        original_attribute = (
            obj.__dict__.get(name)
        )

        def wrapped(*args, **kwargs):

            bound = inspect.signature(
                original_method
            ).bind_partial(*args, **kwargs)

            stage_history = bound.arguments.get(
                "history_prompt"
            )

            assert stage_history is not None, (
                f"No history delivered to {stage}"
            )

            expected_history = inputs["history_prompt"]

            assert set(stage_history) == (
                set(expected_history)
            )

            checks = {}

            for key, expected in expected_history.items():

                actual = stage_history[key]

                assert torch.is_tensor(actual)
                assert actual.device.type == "cuda"

                same = torch.equal(
                    actual,
                    expected
                )

                assert same, (
                    f"History differs at {stage}: {key}"
                )

                checks[key] = {
                    "shape": list(actual.shape),
                    "exact": bool(same)
                }

            row["history_delivery"][
                "stage_checks"
            ].append({
                "stage": stage,
                "history": checks
            })

            result = original_method(
                *args, **kwargs
            )

            record(stage, result)

            return result

        setattr(obj, name, wrapped)

        patches.append((
            obj,
            name,
            existed,
            original_attribute
        ))

    semantic = model.semantic

    raw_owner = next(
        (
            cls for cls in type(semantic).__mro__[1:]
            if "generate" in cls.__dict__
        ),
        None
    )

    raw_method = None
    raw_patched = False

    row["installed_interfaces"] = {
        "semantic": str(
            inspect.signature(
                model.semantic.generate
            )
        ),
        "coarse": str(
            inspect.signature(
                model.coarse_acoustics.generate
            )
        ),
        "fine": str(
            inspect.signature(
                model.fine_acoustics.generate
            )
        )
    }

    source_records = {}

    for name, method in (
        ("bark_generate", model.generate),
        ("semantic_generate", semantic.generate),
        ("coarse_generate", model.coarse_acoustics.generate),
        ("fine_generate", model.fine_acoustics.generate)
    ):

        text = inspect.getsource(method)

        source_records[name] = {
            "sha256": hashlib.sha256(
                text.encode()
            ).hexdigest()
        }

        (TOKEN_ROOT / (name + ".txt")).write_text(
            text
        )

    row["installed_source_hashes"] = source_records

    expected_sources = {
        "bark_generate":
            "d88b5b2b0506dc13ea7a1526c0361a72b517ee55c8e3adbe7f40f5b165e8c9c0",
        "semantic_generate":
            "3c1125566686c476f2f9980ec5d9ae2ab1883a257d74b93a0856148d234f4feb",
        "coarse_generate":
            "dd306660e4fee0e0c4c30a7b2de573c9a549f5d8041e8e7cf359b17eb9d91fc1",
        "fine_generate":
            "bba036775661de115c8e6e455278a09dea6767e8a7631dc1d00e6fe3e6e477f1"
    }

    assert {
        name: value["sha256"]
        for name, value in source_records.items()
    } == expected_sources


    try:

        if raw_owner is not None:

            raw_method = raw_owner.__dict__["generate"]

            row["raw_semantic_owner"] = (
                raw_owner.__name__
            )

            def raw_wrapper(instance, *args, **kwargs):

                result = raw_method(
                    instance,
                    *args,
                    **kwargs
                )

                if instance is semantic:
                    record("semantic_raw", result)

                return result

            setattr(
                raw_owner,
                "generate",
                raw_wrapper
            )

            raw_patched = True

        instrument(
            model.semantic,
            "generate",
            "semantic"
        )

        instrument(
            model.coarse_acoustics,
            "generate",
            "coarse"
        )

        instrument(
            model.fine_acoustics,
            "generate",
            "fine"
        )

        output = model.generate(
            **inputs,
            **overrides
        )

    finally:

        for obj, name, existed, value in reversed(patches):

            if existed:
                setattr(obj, name, value)

            else:
                delattr(obj, name)

        if raw_patched:

            setattr(
                raw_owner,
                "generate",
                raw_method
            )

    row["captured_tokens"] = captured

    row["captured_stages"] = sorted({
        x["stage"] for x in captured
    })

    return output


results = {
    "experiment": "MS-BARK-08",
        "experiment_revision": 1,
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

    active_cfg = model.generation_config.to_dict()

    assert active_cfg == cfg_baseline, (
        "Generation configuration differs from baseline"
    )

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

        history_path = (
            Path(os.environ["PREP"])
            / "private-history"
            / (condition["history_id"] + ".npz")
        )

        with history_path.open("rb") as f:
            history_digest = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

        assert history_digest == (
            condition["history_sha256"]
        )

        processor_source_hash = hashlib.sha256(
            inspect.getsource(
                BarkProcessor.__call__
            ).encode()
        ).hexdigest()

        assert processor_source_hash == (
            "1ee100259e57908fbb8a945f9baa69dd4d"
            "47996b6c1293b96a1541db87a8e8d4"
        )

        with np.load(
            history_path,
            allow_pickle=False
        ) as archive:

            history = {
                key: archive[key].copy()
                for key in archive.files
            }

        assert set(history) == {
            "semantic_prompt",
            "coarse_prompt",
            "fine_prompt"
        }

        encoded = processor(
            condition["prompt"],
            voice_preset=history,
            return_tensors="pt"
        )

        processed_history = encoded.pop(
            "history_prompt"
        )

        assert set(processed_history) == set(history)

        for key, original_array in history.items():

            assert np.array_equal(
                processed_history[key]
                .detach()
                .cpu()
                .numpy(),
                original_array
            )

        inputs = dict(encoded.to(device))

        inputs["history_prompt"] = {
            key: value.to(
                device=device,
                dtype=torch.long
            )
            for key, value in processed_history.items()
        }

        row["history_delivery"] = {
            "source_id": condition["history_id"],
            "source_sha256": history_digest,
            "processor_conversion_exact": True,
            "supplied_shapes": {
                key: list(value.shape)
                for key, value in history.items()
            },
            "device": str(device),
            "stage_checks": []
        }

        row["configured_history_limits"] = {
            "semantic_max_input_tokens":
                cfg_baseline["semantic_config"][
                    "max_input_semantic_length"
                ],
            "coarse_max_history_tokens":
                cfg_baseline["coarse_acoustics_config"][
                    "max_coarse_history"
                ],
            "fine_max_history_frames":
                cfg_baseline["fine_acoustics_config"][
                    "max_fine_history_length"
                ]
        }

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

        started = time.monotonic()

        with torch.inference_mode():

            if condition["capture_tokens"]:

                output = capture_generate(
                    model,
                    inputs,
                    condition["generation_overrides"],
                    row
                )

            else:

                output = model.generate(
                    **inputs,
                    **condition["generation_overrides"]
                )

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

    required = {
        "semantic_raw",
        "semantic",
        "coarse",
        "fine"
    }

    assert len(results["conditions"]) == 3

    for row in results["conditions"]:

        assert row["status"] == "generated"

        assert required <= set(
            row["captured_stages"]
        )

        tokens = {
            t["stage"]: t
            for t in row["captured_tokens"]
            if t["output_index"] == 0
        }

        semantic = tokens["semantic"]
        raw = tokens["semantic_raw"]
        coarse = tokens["coarse"]
        fine = tokens["fine"]

        semantic_length = semantic["element_count"]

        eos_positions = semantic["eos_flat_positions"]

        row["stage_diagnostics"] = {
            "raw_semantic_tokens": raw["element_count"],
            "semantic_tokens": semantic_length,
            "semantic_eos_positions": eos_positions,
            "terminal_eos": (
                bool(eos_positions)
                and eos_positions[-1] == semantic_length - 1
            ),
            "semantic_non_eos_tokens": (
                semantic_length - len(eos_positions)
            ),
            "semantic_token_cap": (
                cfg_baseline["semantic_config"]["max_new_tokens"]
            ),
            "coarse_tokens": coarse["element_count"],
            "fine_shape": fine["shape"],
            "native_duration_seconds": row["duration_seconds"]
        }

        assert len(fine["shape"]) == 3
        assert fine["shape"][1] == 8

        row["stage_diagnostics"]["codec_frames"] = (
            fine["shape"][2]
        )

        assert row["samples"] == (
            fine["shape"][2] * 320
        )

    results["historical_controls"] = json.loads(
        (OUT / "spec.json").read_text()
    )["public_context"]["historical_controls"]

    controls = {
        c["seed"]: c
        for c in results["historical_controls"]
    }

    for row in results["conditions"]:

        checks = row["history_delivery"]["stage_checks"]

        assert len(checks) == 3

        assert {
            check["stage"]
            for check in checks
        } == {
            "semantic",
            "coarse",
            "fine"
        }

        control = controls[row["seed"]]

        row["matched_control_comparison"] = {
            "control_id": control["control_id"],
            "control_wav_sha256":
                control["control_wav_sha256"],
            "waveform_hash_changed": (
                row["wav_sha256"]
                != control["control_wav_sha256"]
            ),
            "control_duration_seconds":
                control["control_duration_seconds"],
            "conditioned_duration_seconds":
                row["duration_seconds"],
            "duration_difference_seconds": (
                row["duration_seconds"]
                - control["control_duration_seconds"]
            )
        }

    results["history_delivery_verified"] = True

    results["interpretation"] = (
        "Matched-seed history-conditioned generation. "
        "Exact supplied history delivery verified at "
        "semantic, coarse and fine stage entry. "
        "Configured history limits are not measurements "
        "of effective internal history consumption. "
        "Lexical adherence and musical continuity "
        "remain independently unevaluated."
    )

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
