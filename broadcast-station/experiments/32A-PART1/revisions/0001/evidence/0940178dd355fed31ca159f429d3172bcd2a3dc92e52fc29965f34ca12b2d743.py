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

ROOT = HOME / "instrumental-validation-exp32"

INPUTS = ROOT / "blind-catalog/inputs.json"

OUT = ROOT / "experiment-32a"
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

with torch.serialization.safe_globals(allowed):
    main()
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

    assert len(results) == 70, (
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

    assert len(inputs) == 70

    assert len({
        r["id"] for r in inputs
    }) == 70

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
        "demucs_device": "cpu",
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
            print(f"[{index}/70] {rid}: saved result")
            continue

        print(f"\n[{index}/70] {rid}")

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

            print("  Separating vocals on CPU")

            run([
                DEMUCS_PYTHON,
                "-c", DEMUCS_WORKER,
                "-n", DEMUCS_MODEL,
                "--repo", DEMUCS_REPO,
                "--device", "cpu",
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
            if len(report["results"]) == 1:
                print("First-recording failure; inspect logs.")
                break

        print("  Saved:", REPORT)

    print("\n=== BLIND TEST SUMMARY ===")

    print(json.dumps(dict(Counter(
        r["status"] for r in report["results"]
    )), indent=2))

    print("Results:", REPORT)
    print("No ground-truth labels consulted.")


if sys.argv[1:] == ["--score"]:
    score()
else:
    experiment()

