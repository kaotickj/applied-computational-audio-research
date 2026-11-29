import os, sys, json, hashlib, time
from pathlib import Path
from collections import Counter

work = Path(sys.argv[1]).resolve()
latent_path = Path(sys.argv[2]).resolve()

sys.argv = [sys.argv[0]]

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "6")

home = Path.home()
comfy_root = home / ".local/share/music-benchmark/ComfyUI-v0.46.0"
models = home / ".local/share/models/music/minimax-music3-comfy"

sys.path.insert(0, str(comfy_root))

import comfy.options
comfy.options.enable_args_parsing()

import torch
import numpy as np
import soundfile
import nodes
import folder_paths
import comfy.model_management

from safetensors.torch import load_file

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")

expected_latent = (
    "2797cb4d7e147e9b76df67796d27b24bcf71626bd60a92d5e745a2bf32ee3041"
)

assert sha(latent_path) == expected_latent

latent = load_file(str(latent_path), device="cpu")["latent"]

assert list(latent.shape) == [1, 128, 1705]
assert latent.dtype == torch.float32
assert torch.isfinite(latent).all().item()

decoder_path = models / "vae/minimax_music3_dav.safetensors"

assert sha(decoder_path) == (
    "2a32155b769be01445fcc2a8663b910fc9e1751e18dc1c3ec528064512d9ef0c"
)

folder_paths.add_model_folder_path("vae", str(models / "vae"))

conditions = [
    ("A", 1536, 64, 2),
    ("A2", 1536, 64, 2),
    ("B", 1705, 0, 1),
    ("C", 1536, 256, 2)
]

results = []

try:
    with torch.inference_mode():
        vae = nodes.VAELoader().load_vae(
            "minimax_music3_dav.safetensors"
        )[0]

        assert vae.vae_dtype == torch.float32
        assert vae.upscale_ratio == 512
        assert vae.latent_dim == 1

        sample_rate = getattr(
            vae, "audio_sample_rate_output",
            getattr(vae, "audio_sample_rate", 44100)
        )

        assert sample_rate == 44100

        original_decode = vae.first_stage_model.decode

        for name, tile, overlap, expected_calls in conditions:
            print("Decoding condition:", name, flush=True)

            case = work / name
            case.mkdir(exist_ok=False)

            calls = []

            def instrumented_decode(x, *args, **kwargs):
                entry = {
                    "input_shape": list(x.shape),
                    "input_dtype": str(x.dtype),
                    "input_device": str(x.device),
                    "parameter_dtypes": dict(Counter(
                        str(p.dtype)
                        for p in vae.first_stage_model.parameters()
                    ))
                }

                calls.append(entry)

                save(case / "decoder-calls.json", calls)

                assert x.dtype == torch.float32

                output = original_decode(x, *args, **kwargs)

                entry["output_shape"] = list(output.shape)
                entry["output_dtype"] = str(output.dtype)

                save(case / "decoder-calls.json", calls)

                return output

            vae.first_stage_model.decode = instrumented_decode

            start = time.monotonic()

            try:
                decoded = vae.decode_tiled(
                    latent.clone(),
                    tile_x=tile,
                    tile_y=tile,
                    overlap=overlap
                )

                torch.cuda.synchronize()

                elapsed = time.monotonic() - start

            finally:
                vae.first_stage_model.decode = original_decode

            assert len(calls) == expected_calls, (
                name, "unexpected decoder invocation count", calls
            )

            assert list(decoded.shape) == [1, 872960, 2]

            waveform = decoded[0].float().cpu().numpy()

            assert np.isfinite(waveform).all()

            output_path = case / "recording.wav"

            soundfile.write(
                output_path,
                waveform,
                sample_rate,
                subtype="FLOAT"
            )

            restored, rate = soundfile.read(
                output_path,
                dtype="float32",
                always_2d=True
            )

            assert rate == sample_rate
            assert np.array_equal(restored, waveform)

            row = {
                "condition": name,
                "tile_frames": tile,
                "overlap_frames": overlap,
                "decoder_calls": calls,
                "decoder_call_count": len(calls),
                "vae_dtype": str(vae.vae_dtype),
                "comfy_output_dtype": str(decoded.dtype),
                "sample_rate": sample_rate,
                "samples_per_channel": waveform.shape[0],
                "duration_seconds":
                    waveform.shape[0] / sample_rate,
                "decode_seconds": elapsed,
                "wav_sha256": sha(output_path),
                "sample_peak": float(np.max(np.abs(waveform))),
                "near_full_scale_samples": int(
                    np.count_nonzero(np.abs(waveform) >= 0.999)
                ),
                "gpu_peak_allocated_bytes":
                    torch.cuda.max_memory_allocated(),
                "gpu_peak_reserved_bytes":
                    torch.cuda.max_memory_reserved(),
                "gpu_peak_measurement_scope":
                    "decoder process lifetime"
            }

            save(case / "result.json", row)

            results.append(row)

            save(work / "decoder-results.json", results)

            print(
                name, "completed:",
                len(calls), "decoder calls",
                flush=True
            )

            del decoded, waveform, restored

finally:
    comfy.model_management.unload_all_models()

assert sha(latent_path) == expected_latent

save(work / "decoder-summary.json", {
    "assignment": "MS-03-DECODER-COMPARISON",
    "conditions_completed": len(results),
    "latent_sha256": expected_latent,
    "latent_unchanged": True,
    "results": results,
    "new_ar_generations": 0,
    "new_diffusion_generations": 0
})
