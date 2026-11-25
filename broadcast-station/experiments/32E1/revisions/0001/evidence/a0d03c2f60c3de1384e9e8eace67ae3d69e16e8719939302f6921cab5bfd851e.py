#!/usr/bin/env python3

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

from collections import Counter
from pathlib import Path

HOME = Path.home()

ROOT = HOME / "instrumental-validation-exp32e"

INPUTS = ROOT / "blind-catalog/inputs.json"

OUT = ROOT / "experiment-32a-gpu"
OUT.mkdir(exist_ok=True)

REPORT = OUT / "blind-results.json"

DEMUCS_PYTHON = (
    HOME / "Documents/Codex/builds"
    / "goodneighbor-broadcast-player"
    / "user-data-plague-radio/model-setup/versions"
    / "quality-5e8a362920674aab9a8d97bd63a589c5"
    / "runtime/bin/python"
)

DEMUCS_REPO = Path(
    "/srv/ai/models/transcription/htdemucs"
)

DEMUCS_MODEL = "955717e8"

CHECKPOINT = (
    DEMUCS_REPO / "955717e8-8726e21a.th"
)

YAMNET_ROOT = (
    HOME / ".local/share/lyrics-research/yamnet"
)

YAMNET_PYTHON = YAMNET_ROOT / "venv/bin/python"
YAMNET_MODEL = YAMNET_ROOT / "models/yamnet.tflite"

EXPECTED_YAMNET_HASH = (
    "4d8b4a53282dc83ef04e3e7dbc4fbc"
    "98082e34e44ed798e16c3a0cdd4c584faf"
)

ENV = os.environ.copy()

ENV.update({
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
    "PYTHONUNBUFFERED": "1"
})


def load(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)

    tmp = path.with_suffix(".tmp")

    tmp.write_text(json.dumps(
        data, indent=2,
        ensure_ascii=False,
        allow_nan=False
    ))

    tmp.replace(path)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def run(command, logfile, seconds):
    with Path(logfile).open("w") as log:
        subprocess.run([
            "timeout", "-k", "10s",
            str(seconds),
            *map(str, command)
        ], env=ENV, stdout=log,
           stderr=subprocess.STDOUT,
           check=True)


YAMNET_WORKER = r'''
import sys
import json
import wave

import numpy as np

from pathlib import Path
from ai_edge_litert.interpreter import Interpreter

model, labels_file, audio, output = sys.argv[1:]

labels = Path(labels_file).read_text(
    encoding="utf-8-sig"
).splitlines()

labels = [x.strip() for x in labels]

assert len(labels) == 521, len(labels)

speech = labels.index("Speech")
singing = labels.index("Singing")

WINDOW = 15600
STRIDE = 7680
THRESHOLD = 0.25
MIN_RUN = 3

with wave.open(audio, "rb") as w:
    assert w.getframerate() == 16000
    assert w.getnchannels() == 1
    assert w.getsampwidth() == 2

    samples = np.frombuffer(
        w.readframes(w.getnframes()),
        dtype="<i2"
    ).astype(np.float32) / 32768.0

assert len(samples) > 0

interpreter = Interpreter(
    model_path=model,
    num_threads=4
)

interpreter.allocate_tensors()

inp = interpreter.get_input_details()[0]

assert inp["dtype"] == np.float32
assert int(np.prod(inp["shape"])) == WINDOW

outputs = [
    x for x in interpreter.get_output_details()
    if int(np.prod(x["shape"])) == 521
]

assert len(outputs) == 1

out = outputs[0]

frames = []
current_run = 0
longest_run = 0
positive_windows = 0

for start in range(0, len(samples), STRIDE):
    chunk = samples[start:start + WINDOW]

    if len(chunk) < WINDOW:
        chunk = np.pad(
            chunk, (0, WINDOW-len(chunk))
        )

    interpreter.set_tensor(
        inp["index"],
        chunk.reshape(inp["shape"])
    )

    interpreter.invoke()

    scores = interpreter.get_tensor(
        out["index"]
    ).reshape(-1)

    assert np.isfinite(scores).all()

    speech_score = float(scores[speech])
    singing_score = float(scores[singing])

    score = max(speech_score, singing_score)

    positive = score >= THRESHOLD

    if positive:
        current_run += 1
        positive_windows += 1
        longest_run = max(
            longest_run, current_run
        )
    else:
        current_run = 0

    frames.append({
        "start_seconds": start / 16000,
        "speech": speech_score,
        "singing": singing_score,
        "positive": positive
    })

result = {
    "duration": len(samples) / 16000,
    "windows": len(frames),
    "positive_windows": positive_windows,
    "longest_positive_run": longest_run,
    "maximum_speech": max(
        x["speech"] for x in frames
    ),
    "maximum_singing": max(
        x["singing"] for x in frames
    ),
    "vocal_detected": longest_run >= MIN_RUN,
    "frames": frames
}

Path(output).write_text(
    json.dumps(result, indent=2)
)

print(json.dumps({
    k: v for k, v in result.items()
    if k != "frames"
}, indent=2))
'''


DEMUCS_WORKER = r'''
import random
import numpy as np
import torch

from demucs.separate import main

random.seed(320026)
np.random.seed(320026)
torch.manual_seed(320026)
torch.set_num_threads(4)

import os
from demucs.htdemucs import HTDemucs

os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

import importlib
from fractions import Fraction

try:
    scalar = importlib.import_module(
        "numpy._core.multiarray"
    ).scalar
except ImportError:
    scalar = importlib.import_module(
        "numpy.core.multiarray"
    ).scalar

allowed = [
    HTDemucs,
    Fraction,
    np.dtype,
    (scalar, "numpy.core.multiarray.scalar"),
    scalar
]

for dtype in (
    np.bool_,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.uint16, np.uint32, np.uint64,
    np.float16, np.float32, np.float64,
    np.complex64, np.complex128
):
    allowed.append(type(np.dtype(dtype)))

import wave

def save_pcm16(
    uri,
    src,
    sample_rate,
    channels_first=True,
    encoding=None,
    bits_per_sample=None,
    **kwargs
):
    if kwargs:
        raise ValueError(
            f"Unsupported WAV options: {kwargs}"
        )

    if encoding not in (None, "PCM_S"):
        raise ValueError(
            f"Unsupported encoding: {encoding}"
        )

    if bits_per_sample not in (None, 16):
        raise ValueError(
            f"Unsupported bit depth: {bits_per_sample}"
        )

    if not str(uri).lower().endswith(".wav"):
        raise ValueError("Expected WAV output")

    audio = src.detach().cpu().float()

    if not channels_first:
        audio = audio.transpose(0, 1)

    assert audio.ndim == 2
    assert torch.isfinite(audio).all()

    channels = audio.shape[0]
    frames = audio.shape[1]

    pcm = (
        audio.clamp(-1.0, 1.0)
        .mul(32768.0)
        .round()
        .clamp(-32768, 32767)
        .to(torch.int16)
        .transpose(0, 1)
        .contiguous()
        .numpy()
        .astype("<i2", copy=False)
    )

    with wave.open(str(uri), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(int(sample_rate))
        output.writeframes(pcm.tobytes())

    with wave.open(str(uri), "rb") as check:
        assert check.getnchannels() == channels
        assert check.getnframes() == frames
        assert check.getframerate() == sample_rate
        assert check.getsampwidth() == 2

    print("PASS: PCM WAV saved:", uri)

original_save = torchaudio.save

try:
    torchaudio.save = save_pcm16

    with torch.serialization.safe_globals(allowed):
        main()
finally:
    torchaudio.save = original_save
'''


def score():
    # Ground truth is accessed only during scoring.

    labels = load(
        ROOT / "provenance"
        / "catalog-benchmark-labels.json"
    )

    report = load(REPORT)

    assert report["config"]["inputs_sha256"] == (
        digest(INPUTS)
    )

    results = {
        r["id"]: r for r in report["results"]
    }

    assert len(results) == 100, (
        "Complete all blind tests before scoring"
    )

    counts = Counter()
    errors = []

    for row in labels:
        rid = row["id"]
        label = row["label"]

        result = results[rid]

        counts[label + "_total"] += 1

        prediction = result.get(
            "prediction", "undetermined"
        )

        expected = (
            "vocal_evidence"
            if label == "vocal"
            else "insufficient_vocal_evidence"
        )

        if prediction == expected:
            counts[label + "_correct"] += 1
        else:
            counts[label + "_incorrect"] += 1

            errors.append({
                "id": rid,
                "title": row["title"],
                "expected": label,
                "prediction": prediction,
                "status": result["status"]
            })

    instrumental_correct = counts[
        "instrumental_correct"
    ]

    vocal_correct = counts["vocal_correct"]

    assert counts["instrumental_total"] == 50
    assert counts["vocal_total"] == 20

    summary = {
        "experiment": "32A",
        "label_source": "LOC catalog",
        "independent_audio_verification": False,
        "instrumental_screen_correct":
            instrumental_correct,
        "instrumental_screen_total": 50,
        "instrumental_screen_rate":
            instrumental_correct / 50,
        "vocal_screen_correct": vocal_correct,
        "vocal_screen_total": 20,
        "vocal_screen_rate": vocal_correct / 20,
        "instrumental_screen_target_met":
            instrumental_correct >= 49,
        "all_vocal_controls_detected":
            vocal_correct == 20,
        "counts": dict(counts),
        "disagreements": errors,
        "blind_report_sha256": digest(REPORT),
        "final_classifier_certified": False,
        "production_modified": False
    }

    save(OUT / "scored-results.json", summary)

    print(json.dumps(summary, indent=2))


def experiment():
    inputs = load(INPUTS)

    assert len(inputs) == 100

    assert len({
        r["id"] for r in inputs
    }) == 100

    for path in (
        DEMUCS_PYTHON,
        CHECKPOINT,
        YAMNET_PYTHON,
        YAMNET_MODEL
    ):
        assert path.exists(), path

    assert digest(YAMNET_MODEL) == (
        EXPECTED_YAMNET_HASH
    ), "YAMNet checkpoint mismatch"

    label_files = sorted(
        YAMNET_ROOT.rglob("yamnet_label_list.txt")
    )

    label_files = [
        p for p in label_files
        if len(p.read_text(
            encoding="utf-8-sig"
        ).splitlines()) == 521
    ]

    assert label_files, "YAMNet labels not found"

    LABELS = label_files[0]

    config = {
        "inputs_sha256": digest(INPUTS),
        "demucs_checkpoint": str(CHECKPOINT),
        "demucs_sha256": digest(CHECKPOINT),
        "demucs_device": "cuda:0",
        "demucs_shifts": 1,
        "demucs_overlap": 0.25,
        "demucs_seed": 320026,
        "yamnet_sha256": digest(YAMNET_MODEL),
        "labels_sha256": digest(LABELS),
        "window_samples": 15600,
        "stride_samples": 7680,
        "threshold": 0.25,
        "minimum_positive_run": 3,
        "worker_sha256": digest(__file__)
    }

    if REPORT.exists():
        report = load(REPORT)

        assert report["config"] == config, (
            "Configuration changed; cannot resume"
        )
    else:
        report = {
            "experiment": "32A",
            "config": config,
            "results": []
        }

    done = {
        r["id"] for r in report["results"]
    }

    save(REPORT, report)

    for index, row in enumerate(inputs, 1):
        rid = row["id"]

        if rid in done:
            print(f"[{index}/100] {rid}: saved result")
            continue

        print(f"\n[{index}/100] {rid}")

        source = Path(row["stereo_audio"])

        folder = OUT / rid
        folder.mkdir(exist_ok=True)

        work = Path(tempfile.mkdtemp(
            prefix="attempt-",
            dir=folder
        ))

        result = {
            "id": rid,
            "status": "started",
            "prediction": "undetermined"
        }

        started = time.monotonic()

        try:
            assert digest(source) == (
                row["stereo_sha256"]
            ), "Source hash mismatch"

            print("  Separating vocals on GPU (ROCm)")

            run([
                DEMUCS_PYTHON,
                "-c", DEMUCS_WORKER,
                "-n", DEMUCS_MODEL,
                "--repo", DEMUCS_REPO,
                "--device", "cuda:0",
                "--two-stems", "vocals",
                "--shifts", "1",
                "--overlap", "0.25",
                "-j", "1",
                "-o", work / "separation",
                source
            ], work / "demucs.log", 1800)

            stems = list(
                (work / "separation").rglob(
                    "vocals.wav"
                )
            )

            assert len(stems) == 1, stems

            stem = stems[0]

            mono = work / "vocals-16k.wav"

            run([
                "ffmpeg",
                "-nostdin",
                "-v", "error",
                "-i", stem,
                "-map", "0:a:0",
                "-map_metadata", "-1",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                "-y", mono
            ], work / "ffmpeg.log", 120)

            print("  Running frozen YAMNet classifier")

            yamnet_result = work / "yamnet.json"

            run([
                YAMNET_PYTHON,
                "-c", YAMNET_WORKER,
                YAMNET_MODEL,
                LABELS,
                mono,
                yamnet_result
            ], work / "yamnet.log", 300)

            classified = load(yamnet_result)

            result.update({
                "status": "completed",
                "prediction": (
                    "vocal_evidence"
                    if classified["vocal_detected"]
                    else "insufficient_vocal_evidence"
                ),
                "source_sha256": digest(source),
                "stem_sha256": digest(stem),
                "stem_16k_sha256": digest(mono),
                "stem_path": str(stem),
                "stem_16k_path": str(mono),
                "yamnet_result": str(yamnet_result),
                "yamnet": {
                    k: v for k, v in classified.items()
                    if k != "frames"
                }
            })

        except Exception as exc:
            result.update({
                "status": "failed",
                "error": str(exc),
                "work_directory": str(work)
            })

        result["wall_seconds"] = (
            time.monotonic() - started
        )

        report["results"].append(result)

        save(REPORT, report)

        print("  Result:", result["prediction"])

        if result["status"] != "completed":
            print("  ERROR:", result.get("error"))

            # Stop after a failed first recording
            # rather than repeat a configuration fault.
            raise SystemExit(
                "Separation failure; inspect report and logs."
            )

        print("  Saved:", REPORT)

    print("\n=== BLIND TEST SUMMARY ===")

    print(json.dumps(dict(Counter(
        r["status"] for r in report["results"]
    )), indent=2))

    print("Results:", REPORT)
    print("No ground-truth labels consulted.")



import signal

DEMUCS_PYTHON = Path('/home/kaotickj/Documents/Codex/2026-11-15/task-5/gpu-review/runtime-local/bin/python')
CPU_SITE = '/home/kaotickj/Documents/Codex/builds/goodneighbor-broadcast-player/user-data-plague-radio/model-setup/versions/quality-5e8a362920674aab9a8d97bd63a589c5/runtime/lib/python3.13/site-packages'

# Retain ROCm Torch, Torchaudio and NumPy.
# Borrow missing Demucs dependencies only as a fallback.

DEMUCS_WORKER = DEMUCS_WORKER.replace(
    "from demucs.separate import main",
    "import sys\n"
    "import torchaudio\n"
    "assert torch.version.hip, 'ROCm required'\n"
    "assert torch.cuda.is_available(), 'GPU unavailable'\n"
    "sys.path.append(" + repr(CPU_SITE) + ")\n"
    "from demucs.separate import main\n"
    "print('Torch:', torch.__version__)\n"
    "print('ROCm:', torch.version.hip)\n"
    "print('GPU:', torch.cuda.get_device_name(0))\n"
)

cpu_run = run

def gpu_sensors():
    sensors = set()

    for card in Path("/sys/class/drm").glob("card*"):
        device = card / "device"
        vendor = device / "vendor"

        if not vendor.exists():
            continue

        if vendor.read_text().strip() != "0x1002":
            continue

        for hwmon in (device / "hwmon").glob("hwmon*"):
            name = hwmon / "name"

            if (
                name.exists()
                and name.read_text().strip() == "amdgpu"
            ):
                for path in hwmon.glob("temp*_input"):
                    sensors.add(path.resolve())

    if not sensors:
        raise RuntimeError("No AMD GPU temperature sensors")

    return sorted(sensors)

def temperature(sensors):
    values = [
        int(p.read_text().strip()) / 1000
        for p in sensors
    ]

    if not all(0 < t < 200 for t in values):
        raise RuntimeError("Invalid GPU sensor reading")

    return max(values)

def run(command, logfile, seconds):
    if str(command[0]) != str(DEMUCS_PYTHON):
        return cpu_run(command, logfile, seconds)

    env = ENV.copy()

    for key in (
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL"
    ):
        env.pop(key, None)

    env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

    sensors = gpu_sensors()
    peak = temperature(sensors)

    if peak >= 95:
        raise RuntimeError(
            f"GPU too warm to start: {peak} C"
        )

    paused = False
    events = []

    started = time.monotonic()

    thermal_log = Path(logfile).with_suffix(
        ".thermal.json"
    )

    with Path(logfile).open("w") as log:
        process = subprocess.Popen([
            "timeout", "-k", "10s", str(seconds),
            *map(str, command)
        ], env=env, stdout=log,
           stderr=subprocess.STDOUT,
           start_new_session=True)

        def signal_group(sig):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass

        try:
            while process.poll() is None:
                now = time.monotonic()

                if now - started >= seconds:
                    raise TimeoutError(
                        "GPU wall-clock deadline exceeded"
                    )

                current = temperature(sensors)
                peak = max(peak, current)

                if current >= 105:
                    raise RuntimeError(
                        f"GPU emergency cutoff: {current} C"
                    )

                if not paused and current >= 95:
                    signal_group(signal.SIGSTOP)
                    paused = True

                    events.append({
                        "event": "pause",
                        "temperature": current,
                        "seconds": now - started
                    })

                    print(f"  GPU paused: {current} C")

                elif paused and current <= 85:
                    signal_group(signal.SIGCONT)
                    paused = False

                    events.append({
                        "event": "resume",
                        "temperature": current,
                        "seconds": now - started
                    })

                    print(f"  GPU resumed: {current} C")

                time.sleep(0.25)

            if process.returncode:
                raise subprocess.CalledProcessError(
                    process.returncode, command
                )

        finally:
            if process.poll() is None:
                signal_group(signal.SIGKILL)
                process.wait(timeout=10)

            save(thermal_log, {
                "peak_gpu_c": peak,
                "events": events,
                "wall_seconds":
                    time.monotonic() - started,
                "returncode": process.returncode,
                "sensors": list(map(str, sensors))
            })

            print(f"  Peak GPU temperature: {peak} C")


_exp32e_original_run = run

def run(*args, **kwargs):
    try:
        return _exp32e_original_run(*args, **kwargs)
    except Exception as exc:
        raise SystemExit(
            "Experiment stopped safely: " + str(exc)
        ) from exc


def handle_termination(signum, frame):
    raise SystemExit("Experiment terminated")

signal.signal(signal.SIGTERM, handle_termination)

def gpu_preflight():
    print("=== GPU PREFLIGHT ===")

    probe = r"""
import torch
import torchaudio
import numpy
import sys

assert torch.version.hip, "Not a ROCm runtime"
assert torch.cuda.is_available(), "GPU unavailable"

print("Torch:", torch.__version__)
print("ROCm:", torch.version.hip)
print("GPU:", torch.cuda.get_device_name(0))

x = torch.ones(1024, device="cuda:0")
assert x.sum().item() == 1024
torch.cuda.synchronize()

sys.path.append(sys.argv[1])

from demucs.separate import main
import demucs

print("Demucs:", demucs.__file__)
print("PASS: ROCm GPU and Demucs import")
"""

    logfile = OUT / "gpu-preflight.log"

    try:
        run([
            DEMUCS_PYTHON, "-c", probe, CPU_SITE
        ], logfile, 120)

    finally:
        if logfile.exists():
            print(logfile.read_text())


if sys.argv[1:] == ["--score"]:
    score()
else:
    gpu_preflight()
    experiment()

