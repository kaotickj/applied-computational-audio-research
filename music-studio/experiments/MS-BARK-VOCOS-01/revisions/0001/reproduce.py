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
        "experiment": "MS-BARK-VOCOS-01",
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
    "experiment": "MS-BARK-VOCOS-01",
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

    # The initialization above is inherited from the
    # successfully qualified MS-BARK-VOCOS-RUNTIME runner.
    # No synthetic tests or autoregressive generation
    # are repeated.

    from scipy.io.wavfile import read
    import shutil

    ROOT = (
        Path.home()
        / "AgentShared/research/music-studio"
    )

    REPLAY = Path(os.environ["REPLAY"])
    EXPORT = Path(os.environ["EXPORT"])

    expected_control = (
        "2461fbfabaad5fba4a847d00be8e1ce0d"
        "29e3a3f49fa4bbac56404f37067fd44"
    )

    expected_replay = (
        "d300c8aa5da78958657fa5743c6037321"
        "da0cfe0fed173ef37c7d36290d8f879"
    )

    expected_export = (
        "da890d30e80768aa8c50057ca34628e81"
        "b1cf59ed4e25c0d5bdbf0fc6e7b74aa"
    )

    assert digest(
        REPLAY / "results.json"
    ) == expected_replay

    assert digest(
        EXPORT / "results.json"
    ) == expected_export

    replay_results = json.loads(
        (REPLAY / "results.json").read_text()
    )

    export_results = json.loads(
        (EXPORT / "results.json").read_text()
    )

    assert replay_results["summary"][
        "bitwise_equal"
    ] == 6

    assert export_results[
        "conversion_qualification"
    ]

    ffmpeg = shutil.which("ffmpeg")

    assert ffmpeg is not None

    assert digest(Path(ffmpeg)) == (
        export_results["ffmpeg_binary_sha256"]
    )

    results["ffmpeg_version"] = (
        subprocess.check_output(
            [ffmpeg, "-version"],
            text=True
        ).splitlines()[0]
    )

    matches = [
        p.parent
        for p in ROOT.glob(
            "MS-BARK-11-CONTROL-*/results.json"
        )
        if digest(p) == expected_control
    ]

    assert len(matches) == 1

    controls = matches[0]

    control_results = json.loads(
        (controls / "results.json").read_text()
    )

    assert control_results["status"] == "executed"

    replay_index = {
        r["id"]: r
        for r in replay_results["conditions"]
    }

    expected_ids = {
        f"phrase-{phrase}-{seed}"
        for phrase in ("A", "B")
        for seed in (41101, 41102, 41103)
    }

    assert {
        r["id"]
        for r in control_results["conditions"]
    } == expected_ids

    assert set(replay_index) == expected_ids

    inputs = []

    for condition in control_results["conditions"]:

        ident = condition["id"]

        assert condition["status"] == "generated"

        entries = [
            (index, record)
            for index, record in enumerate(
                condition["captured_tokens"]
            )
            if record["stage"] == "fine"
        ]

        assert len(entries) == 1

        index, entry = entries[0]

        assert entry["output_index"] == 0

        token_path = (
            controls
            / "private-tokens"
            / ident
            / f"{index:03d}-fine-0.npy"
        )

        original_path = (
            controls
            / "private-audio"
            / (ident + ".wav")
        )

        replay_path = (
            REPLAY
            / "private-audio"
            / (ident + "-replay.wav")
        )

        assert digest(token_path) == entry["sha256"]

        expected_audio = condition["wav_sha256"]

        assert digest(original_path) == expected_audio
        assert digest(replay_path) == expected_audio

        assert replay_index[ident]["bitwise_equal"]

        assert replay_index[ident][
            "replayed_wav_sha256"
        ] == expected_audio

        tokens = np.load(
            token_path,
            allow_pickle=False
        )

        assert tokens.dtype == np.int64

        assert list(tokens.shape) == entry["shape"]

        assert tokens.shape[:2] == (1, 8)

        assert tokens.min() >= 0
        assert tokens.max() <= 1023

        rate, original = read(original_path)

        assert rate == 24000
        assert original.dtype == np.float32
        assert original.ndim == 1

        assert np.isfinite(original).all()

        assert original.size == tokens.shape[-1] * 320

        inputs.append({
            "id": ident,
            "tokens": tokens,
            "token_path": token_path,
            "token_sha256": entry["sha256"],
            "original": original,
            "original_path": original_path,
            "replay_path": replay_path,
            "original_sha256": expected_audio
        })

    assert len(inputs) == 6

    results["verified_token_arrays"] = 6
    results["verified_original_waveforms"] = 6
    results["verified_replay_waveforms"] = 6

    save("results.json", results)

    def measure(audio):

        assert audio.dtype == np.float32
        assert audio.ndim == 1
        assert np.isfinite(audio).all()

        x = audio.astype(np.float64)

        return {
            "samples": int(x.size),
            "duration_seconds": x.size / 24000,
            "peak_absolute": float(
                np.max(np.abs(x))
            ),
            "rms": float(
                np.sqrt(np.mean(x ** 2))
            ),
            "dc_mean": float(np.mean(x)),
            "samples_outside_full_scale": int(
                np.count_nonzero(np.abs(x) > 1)
            ),
            "samples_at_or_above_full_scale": int(
                np.count_nonzero(np.abs(x) >= 1)
            ),
            "nonfinite_samples": 0
        }

    audio_pairs = []

    for item in inputs:

        ident = item["id"]

        frames = item["tokens"].shape[-1]

        print(
            f"=== Vocos reconstruction: {ident} ===",
            flush=True
        )

        row = {
            "id": ident,
            "status": "started",
            "frames": int(frames),
            "fine_tokens_sha256": item["token_sha256"],
            "encodec_wav_sha256": item["original_sha256"],
            "encodec": measure(item["original"])
        }

        results["conditions"].append(row)

        save("results.json", results)

        codes = torch.from_numpy(
            item["tokens"].copy()
        ).to(device).transpose(0, 1)

        assert codes.shape == (8, 1, frames)

        with torch.no_grad():

            reference = quantizer.decode(codes)

            features, embeddings = decoder.features(
                codes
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

            row["feature_maximum_absolute_difference"] = (
                float(difference.max().item())
            )

            row["feature_tolerance_pass"] = bool(
                (difference <= tolerance).all()
            )

            assert row["feature_tolerance_pass"]

            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

            t0 = time.monotonic()

            output = decoder.decode(features)

            torch.cuda.synchronize(device)

            row["decode_seconds"] = (
                time.monotonic() - t0
            )

        assert output.device == device
        assert output.dtype == torch.float32

        assert output.shape == (
            1, frames * 320
        )

        assert torch.isfinite(output).all()

        audio = (
            output.detach()
            .cpu()
            .numpy()[0]
            .copy()
        )

        native_path = PRIVATE / (
            ident + "-vocos-native.wav"
        )

        write(native_path, 24000, audio)

        row["vocos"] = measure(audio)

        row["vocos_wav_sha256"] = digest(
            native_path
        )

        row["peak_gpu_allocated_bytes"] = (
            torch.cuda.max_memory_allocated(device)
        )

        row["peak_gpu_reserved_bytes"] = (
            torch.cuda.max_memory_reserved(device)
        )

        row["native_peak_difference"] = (
            row["vocos"]["peak_absolute"]
            - row["encodec"]["peak_absolute"]
        )

        row["native_overrange_difference"] = (
            row["vocos"]["samples_outside_full_scale"]
            - row["encodec"]["samples_outside_full_scale"]
        )

        # Descriptive waveform difference, not a
        # reconstruction-error measure against truth.

        delta = (
            audio.astype(np.float64)
            - item["original"].astype(np.float64)
        )

        row["cross_decoder_waveform_rms_difference"] = (
            float(np.sqrt(np.mean(delta ** 2)))
        )

        row["status"] = "reconstructed"

        audio_pairs.append({
            "id": ident,
            "encodec": item["original"],
            "vocos": audio,
            "vocos_path": native_path,
            "row": row
        })

        results["frozen_song_reconstructions"] = (
            len(audio_pairs)
        )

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
            output
        )

    assert len(audio_pairs) == 6

    # Prepare matched playback copies using one gain
    # across all twelve native decoder outputs.
    # Preserve the native float32 signals separately.

    playback = OUT / "private-playback"
    playback.mkdir(exist_ok=True)

    maximum = max(
        float(np.max(np.abs(pair[name])))
        for pair in audio_pairs
        for name in ("encodec", "vocos")
    )

    assert maximum > 0

    gain = min(1.0, 0.9 / maximum)

    results["common_playback_gain"] = {
        "maximum_native_peak": maximum,
        "linear_gain": gain,
        "gain_db": float(20 * np.log10(gain)),
        "target_peak": 0.9,
        "recordings": 12,
        "per_recording_normalization": False
    }

    save("results.json", results)

    for pair in audio_pairs:

        row = pair["row"]

        row["playback"] = {}

        for name in ("encodec", "vocos"):

            scaled = (
                pair[name].astype(np.float64) * gain
            ).astype(np.float32)

            source_path = playback / (
                pair["id"] + "-" + name + "-float.wav"
            )

            target = playback / (
                pair["id"] + "-" + name + "-pcm16.wav"
            )

            write(source_path, 24000, scaled)

            subprocess.run([
                ffmpeg,
                "-nostdin",
                "-v", "error",
                "-n",
                "-i", str(source_path),
                "-map", "0:a:0",
                "-ac", "1",
                "-ar", "24000",
                "-c:a", "pcm_s16le",
                str(target)
            ], check=True)

            rate, pcm = read(target)

            assert rate == 24000
            assert pcm.dtype == np.int16
            assert pcm.shape == scaled.shape

            rail_count = int(
                np.count_nonzero(
                    (pcm == 32767)
                    | (pcm == -32768)
                )
            )

            error = (
                pcm.astype(np.float64) / 32768
                - scaled.astype(np.float64)
            )

            maximum_error = float(
                np.max(np.abs(error))
            )

            row["playback"][name] = {
                "sha256": digest(target),
                "pcm_rail_samples": rail_count,
                "maximum_quantization_error":
                    maximum_error,
                "qualified": (
                    rail_count == 0
                    and maximum_error <= 1 / 32768
                )
            }

        save("results.json", results)

    # Verify all primary inputs remain unchanged.

    for item in inputs:

        assert digest(item["token_path"]) == (
            item["token_sha256"]
        )

        assert digest(item["original_path"]) == (
            item["original_sha256"]
        )

        assert digest(item["replay_path"]) == (
            item["original_sha256"]
        )

    for pair in audio_pairs:

        assert digest(pair["vocos_path"]) == (
            pair["row"]["vocos_wav_sha256"]
        )

    assert digest(
        controls / "results.json"
    ) == expected_control

    assert digest(
        REPLAY / "results.json"
    ) == expected_replay

    assert digest(
        EXPORT / "results.json"
    ) == expected_export

    results["original_inputs_unchanged"] = True

    rows = results["conditions"]

    playback_passes = sum(
        row["playback"][name]["qualified"]
        for row in rows
        for name in ("encodec", "vocos")
    )

    results["summary"] = {
        "matched_recordings": len(rows),
        "vocos_reconstructions": len(rows),
        "feature_compatibility_passes": sum(
            row["feature_tolerance_pass"]
            for row in rows
        ),
        "encodec_overrange_recordings": sum(
            row["encodec"][
                "samples_outside_full_scale"
            ] > 0
            for row in rows
        ),
        "vocos_overrange_recordings": sum(
            row["vocos"][
                "samples_outside_full_scale"
            ] > 0
            for row in rows
        ),
        "encodec_total_overrange_samples": sum(
            row["encodec"][
                "samples_outside_full_scale"
            ]
            for row in rows
        ),
        "vocos_total_overrange_samples": sum(
            row["vocos"][
                "samples_outside_full_scale"
            ]
            for row in rows
        ),
        "playback_qualification_passes":
            playback_passes,
        "playback_qualified":
            playback_passes == 12,
        "new_autoregressive_generations": 0
    }

    results["elapsed_seconds"] = (
        time.monotonic() - started
    )

    results["status"] = "executed"

    results["limitations"] = (
        "Matched decoder comparison with identical "
        "frozen acoustic tokens. Cross-decoder waveform "
        "differences are descriptive, not ground-truth "
        "reconstruction errors. No lexical recognition, "
        "perceptual acceptance, or production readiness "
        "is established by this experiment."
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
