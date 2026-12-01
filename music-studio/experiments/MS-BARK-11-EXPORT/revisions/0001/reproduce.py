import os
import json
import time
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import scipy
from scipy.io.wavfile import read, write

OUT = Path(__file__).resolve().parent
PARENT = Path(os.environ["PARENT"])

EXPECTED_PARENT = (
    "d300c8aa5da78958657fa5743c6037321"
    "da0cfe0fed173ef37c7d36290d8f879"
)

EXPECTED_CONTROL = (
    "2461fbfabaad5fba4a847d00be8e1ce0d"
    "29e3a3f49fa4bbac56404f37067fd44"
)

PRIVATE = OUT / "private-audio"
PRIVATE.mkdir(exist_ok=True)

RATE = 24000

FFMPEG = shutil.which("ffmpeg")

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def save(name, value):
    path = OUT / name
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    temporary.replace(path)

def convert(source, target):

    subprocess.run([
        FFMPEG,
        "-nostdin",
        "-v", "error",
        "-n",
        "-i", str(source),
        "-map", "0:a:0",
        "-ac", "1",
        "-ar", "24000",
        "-c:a", "pcm_s16le",
        str(target)
    ], check=True)

    rate, pcm = read(target)

    assert rate == RATE
    assert pcm.ndim == 1
    assert pcm.dtype == np.int16

    return pcm

def metrics(native, pcm):

    assert native.shape == pcm.shape

    x = native.astype(np.float64)

    y = pcm.astype(np.float64) / 32768.0

    clipped_target = np.clip(
        x,
        -1.0,
        32767.0 / 32768.0
    )

    residual = y - x
    quantization = y - clipped_target

    signal_rms = float(
        np.sqrt(np.mean(x ** 2))
    )

    error_rms = float(
        np.sqrt(np.mean(residual ** 2))
    )

    return {
        "samples": int(x.size),
        "input_peak": float(np.max(np.abs(x))),
        "input_rms": signal_rms,
        "input_outside_full_scale": int(
            np.count_nonzero(np.abs(x) > 1)
        ),
        "positive_pcm_rail_samples": int(
            np.count_nonzero(pcm == 32767)
        ),
        "negative_pcm_rail_samples": int(
            np.count_nonzero(pcm == -32768)
        ),
        "output_peak": float(np.max(np.abs(y))),
        "maximum_absolute_error": float(
            np.max(np.abs(residual))
        ),
        "rms_error": error_rms,
        "clipped_target_maximum_error": float(
            np.max(np.abs(quantization))
        ),
        "clipped_target_rms_error": float(
            np.sqrt(np.mean(quantization ** 2))
        ),
        "signal_to_error_db": (
            float(20 * np.log10(
                signal_rms / error_rms
            ))
            if signal_rms > 0 and error_rms > 0
            else None
        )
    }

results = {
    "experiment": "MS-BARK-11-EXPORT",
    "experiment_revision": 1,
    "status": "started",
    "new_generations": 0,
    "gpu_used": False,
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "conditions": []
}

started = time.monotonic()

try:

    assert FFMPEG is not None

    results["ffmpeg_version"] = (
        subprocess.check_output(
            [FFMPEG, "-version"],
            text=True
        ).splitlines()[0]
    )

    results["ffmpeg_binary_sha256"] = (
        digest(Path(FFMPEG))
    )

    save("results.json", results)

    parent_path = PARENT / "results.json"

    assert digest(parent_path) == EXPECTED_PARENT

    parent = json.loads(parent_path.read_text())

    assert parent["status"] == "executed"
    assert parent["summary"]["bitwise_equal"] == 6
    assert parent["summary"]["wav_hash_equal"] == 6

    # Locate exact original evidence independently.

    root = PARENT.parent

    matches = [
        path.parent
        for path in root.glob(
            "MS-BARK-11-CONTROL-*/results.json"
        )
        if digest(path) == EXPECTED_CONTROL
    ]

    assert len(matches) == 1

    controls = matches[0]

    inputs = []

    for row in parent["conditions"]:

        ident = row["id"]

        original_path = (
            controls
            / "private-audio"
            / (ident + ".wav")
        )

        replay_path = (
            PARENT
            / "private-audio"
            / (ident + "-replay.wav")
        )

        expected = row["original_wav_sha256"]

        assert digest(original_path) == expected
        assert digest(replay_path) == expected

        rate, audio = read(original_path)

        assert rate == RATE
        assert audio.dtype == np.float32
        assert audio.ndim == 1
        assert np.isfinite(audio).all()

        assert audio.size == row["original"]["samples"]

        inputs.append({
            "id": ident,
            "original_path": original_path,
            "replay_path": replay_path,
            "sha256": expected,
            "audio": audio
        })

    assert len(inputs) == 6

    results["verified_original_waveforms"] = 6
    results["verified_replay_waveforms"] = 6

    # Qualify actual PCM16 conversion with a
    # synthetic signed overrange and rail control.

    synthetic = np.array([
        -2.0,
        -1.5,
        -1.0,
        -0.5,
        -0.1,
        0.0,
        0.1,
        0.5,
        1.0,
        1.5,
        2.0
    ], dtype=np.float32)

    synthetic_source = (
        PRIVATE / "synthetic-float.wav"
    )

    synthetic_target = (
        PRIVATE / "synthetic-pcm16.wav"
    )

    write(synthetic_source, RATE, synthetic)

    pcm = convert(
        synthetic_source,
        synthetic_target
    )

    assert pcm.shape == synthetic.shape

    assert pcm[0] == -32768
    assert pcm[1] == -32768
    assert pcm[2] == -32768

    assert pcm[-1] == 32767
    assert pcm[-2] == 32767
    assert pcm[-3] == 32767

    assert pcm[5] == 0

    synthetic_metrics = metrics(
        synthetic, pcm
    )

    # Permit at most one PCM16 quantization step
    # against the mathematically clipped target.

    assert (
        synthetic_metrics[
            "clipped_target_maximum_error"
        ]
        <= 1.0 / 32768.0
    )

    results["synthetic_qualification"] = {
        "passed": True,
        "input_values": synthetic.tolist(),
        "pcm_values": pcm.tolist(),
        "metrics": synthetic_metrics
    }

    # Freeze one common gain using all six controls.
    # Never choose gain individually by recording.

    maximum = max(
        float(np.max(np.abs(item["audio"])))
        for item in inputs
    )

    gain = min(1.0, 0.9 / maximum)

    results["common_gain"] = {
        "original_maximum_peak": maximum,
        "linear_gain": gain,
        "gain_db": float(20 * np.log10(gain)),
        "target_peak": 0.9,
        "per_recording_normalization": False
    }

    save("results.json", results)

    print(
        "Common gain:",
        json.dumps(results["common_gain"])
    )

    for item in inputs:

        ident = item["id"]

        print(f"=== Export qualification: {ident} ===")

        direct_path = (
            PRIVATE / (ident + "-direct-pcm16.wav")
        )

        gain_float_path = (
            PRIVATE / (ident + "-common-gain-float.wav")
        )

        gain_pcm_path = (
            PRIVATE / (ident + "-common-gain-pcm16.wav")
        )

        row = {
            "id": ident,
            "status": "started",
            "source_wav_sha256": item["sha256"]
        }

        results["conditions"].append(row)

        save("results.json", results)

        direct = convert(
            item["original_path"],
            direct_path
        )

        row["direct_pcm16"] = metrics(
            item["audio"],
            direct
        )

        row["direct_pcm16_sha256"] = (
            digest(direct_path)
        )

        scaled = (
            item["audio"].astype(np.float64)
            * gain
        ).astype(np.float32)

        assert np.isfinite(scaled).all()
        assert np.max(np.abs(scaled)) <= 0.900001

        write(gain_float_path, RATE, scaled)

        gain_pcm = convert(
            gain_float_path,
            gain_pcm_path
        )

        row["common_gain_pcm16"] = metrics(
            scaled,
            gain_pcm
        )

        row["common_gain_float_sha256"] = (
            digest(gain_float_path)
        )

        row["common_gain_pcm16_sha256"] = (
            digest(gain_pcm_path)
        )

        row["gain_export_no_rail_samples"] = (
            row["common_gain_pcm16"][
                "positive_pcm_rail_samples"
            ] == 0
            and row["common_gain_pcm16"][
                "negative_pcm_rail_samples"
            ] == 0
        )

        row["gain_export_quantization_pass"] = (
            row["common_gain_pcm16"][
                "maximum_absolute_error"
            ] <= 1.0 / 32768.0
        )

        row["direct_clipped_target_pass"] = (
            row["direct_pcm16"][
                "clipped_target_maximum_error"
            ] <= 1.0 / 32768.0
        )

        row["status"] = "evaluated"

        save("results.json", results)

        print(json.dumps(row, indent=2))

    for item in inputs:

        assert digest(
            item["original_path"]
        ) == item["sha256"]

        assert digest(
            item["replay_path"]
        ) == item["sha256"]

    assert digest(parent_path) == EXPECTED_PARENT

    results["original_inputs_unchanged"] = True

    rows = results["conditions"]

    results["summary"] = {
        "recordings": len(rows),
        "direct_exports": len(rows),
        "common_gain_exports": len(rows),
        "direct_exports_with_rail_samples": sum(
            row["direct_pcm16"][
                "positive_pcm_rail_samples"
            ] + row["direct_pcm16"][
                "negative_pcm_rail_samples"
            ] > 0
            for row in rows
        ),
        "common_gain_exports_without_rail_samples": sum(
            row["gain_export_no_rail_samples"]
            for row in rows
        ),
        "direct_clipped_target_passes": sum(
            row["direct_clipped_target_pass"]
            for row in rows
        ),
        "common_gain_quantization_passes": sum(
            row["gain_export_quantization_pass"]
            for row in rows
        )
    }

    results["elapsed_seconds"] = (
        time.monotonic() - started
    )

    qualified = (
        len(rows) == 6
        and all(
            row["gain_export_no_rail_samples"]
            and row["gain_export_quantization_pass"]
            and row["direct_clipped_target_pass"]
            for row in rows
        )
    )

    results["conversion_qualification"] = qualified

    results["status"] = "executed"

    results["limitations"] = (
        "The explicit diagnostic PCM16 conversion "
        "was evaluated without resampling. "
        "This does not qualify production playback, "
        "perceived quality or decoder substitution. "
        "Gain reduction is not a repair of native "
        "generation or reconstruction artifacts."
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": "executed"
    })

    print(json.dumps({
        "summary": results["summary"],
        "conversion_qualification": qualified,
        "common_gain": results["common_gain"],
        "elapsed_seconds": results["elapsed_seconds"]
    }, indent=2))

except BaseException as exc:

    results["status"] = "failed"
    results["failure_type"] = type(exc).__name__

    save("results.json", results)

    save("status.json", {
        "scientific_status": "failed"
    })

    raise
