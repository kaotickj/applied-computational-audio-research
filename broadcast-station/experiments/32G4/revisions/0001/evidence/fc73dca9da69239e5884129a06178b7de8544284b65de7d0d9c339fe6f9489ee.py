import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tokenize
import io
import wave

from pathlib import Path
from collections import Counter

import numpy as np

HOME = Path.home()
OLD = HOME / "instrumental-validation-exp32"
ROOT = HOME / "instrumental-validation-exp32g4"
OUT = ROOT / "experiment-32g4b"
OUT.mkdir(exist_ok=True)

GPU_SOURCE = HOME / "run-exp32a-gpu.py"
SIGNAL_SOURCE = HOME / "run-exp32d.py"
GPU_CLONE = OUT / "separation-runner.py"

INPUTS = ROOT / "blind/inputs.json"

EXPECTED_INPUTS = (
    "6bcf918eab170c639ae1295a9ae4a5592"
    "427f197125485f6b488fe0b16ef0de0"
)

EXPECTED_SIGNAL = (
    "3da2b120e157b13570c9317437cb16306"
    "d37badf8cc994236e0088512cd62b10"
)

SEPARATION_RESULTS = (
    ROOT / "experiment-32a-gpu/blind-results.json"
)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

def save(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )

    temporary.replace(path)

assert GPU_SOURCE.is_file(), GPU_SOURCE
assert SIGNAL_SOURCE.is_file(), SIGNAL_SOURCE
assert sha(INPUTS) == EXPECTED_INPUTS
assert sha(SIGNAL_SOURCE) == EXPECTED_SIGNAL

FROZEN = OLD / "experiment-32g/protocol-32g4.json"

assert sha(FROZEN) == (
    "5bf6d9fc297ba33aadc2259f4f0abacb5"
    "f9ddb735e5472c12a392254587dc18b"
)

frozen = read(FROZEN)

assert frozen["threshold_adjustments_permitted"] is False

inputs = read(INPUTS)

assert len(inputs) == 200
assert {r["id"] for r in inputs} == {
    f"G{i:03d}" for i in range(1, 201)
}

# Check the previously successful separation run.

previous = read(
    OLD / "experiment-32a-gpu/blind-results.json"
)

assert len(previous["results"]) == 70

assert all(
    r["status"] == "completed"
    for r in previous["results"]
)

def prepare_gpu_runner():
    assert sha(GPU_SOURCE) == (
        "81757e60e038e69d8b17caedbc06f52912"
        "a85c7bc38d156888887fa9f57c2ecb"
    ), "Original GPU runner checksum mismatch"

    assert sha(Path(
        previous["config"]["demucs_checkpoint"]
    )) == previous["config"]["demucs_sha256"], (
        "Demucs checkpoint changed"
    )

    source = GPU_SOURCE.read_text()

    # Redirect only the copied runner to the new corpus.

    source, changed = re.subn(
        r"\binstrumental-validation-exp32\b",
        "instrumental-validation-exp32g4",
        source
    )

    assert changed > 0, "Could not identify original root"

    # Adapt the original corpus-size checks.
    # Do not modify embedded model-worker strings.

    tokens = []

    for token in tokenize.generate_tokens(
        io.StringIO(source).readline
    ):
        if token.type == tokenize.NUMBER and token.string == "70":
            print(
                "Adapting corpus-size literal:",
                token.start[0],
                token.line.strip()
            )

            token = token._replace(string="200")

        tokens.append(token)

    source = tokenize.untokenize(tokens)
    tree = ast.parse(source)

    run_definitions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "run"
    ]

    assert len(run_definitions) == 2, (
        "Expected CPU and GPU run definitions"
    )

    gpu_definition = ast.unparse(run_definitions[-1])

    assert "gpu_sensors()" in gpu_definition
    assert "cpu_run(" in gpu_definition
    assert "signal.SIGSTOP" in gpu_definition
    assert "signal.SIGCONT" in gpu_definition
    assert "signal.SIGKILL" in gpu_definition

    # Stop the entire validation run on inference exceptions.
    # This prevents continuing after a thermal-monitor failure.

    guard = '''

_exp32e_original_run = run

def run(*args, **kwargs):
    try:
        return _exp32e_original_run(*args, **kwargs)
    except Exception as exc:
        raise SystemExit(
            "Experiment stopped safely: " + str(exc)
        ) from exc

'''

    lines = source.splitlines(keepends=True)
    index = run_definitions[-1].end_lineno

    source = (
        "".join(lines[:index])
        + guard
        + "".join(lines[index:])
    )

    old_failure = '''            if len(report["results"]) == 1:
                print("First-recording failure; inspect logs.")
                break'''

    new_failure = '''            raise SystemExit(
                "Separation failure; inspect report and logs."
            )'''

    assert source.count(old_failure) == 1
    source = source.replace(old_failure, new_failure)

    source = source.replace(
        "[{index}/70]", "[{index}/200]"
    )

    source = source.replace(
        'print("  Result:", result["prediction"])',
        'print("  Acoustic evidence saved")'
    )

    compile(source, str(GPU_CLONE), "exec")

    # The earlier runner expects blind-catalog/inputs.json.

    compatibility = ROOT / "blind-catalog"
    compatibility.mkdir(exist_ok=True)

    alias = compatibility / "inputs.json"

    if not alias.exists():
        shutil.copyfile(INPUTS, alias)

    assert sha(alias) == EXPECTED_INPUTS

    if GPU_CLONE.exists():
        assert GPU_CLONE.read_text() == source, (
            "Existing validation runner differs"
        )
    else:
        GPU_CLONE.write_text(source)

    return sha(GPU_CLONE)

clone_sha = prepare_gpu_runner()

protocol = {
    "experiment": "32G4B",
    "inputs_sha256": sha(INPUTS),
    "original_gpu_runner_sha256": sha(GPU_SOURCE),
    "adapted_gpu_runner_sha256": clone_sha,
    "signal_runner_sha256": sha(SIGNAL_SOURCE),
    "validation_runner_sha256": sha(__file__),
    "numpy_version": np.__version__,
    "classifier": frozen["classifier"],
    "frozen_protocol_sha256": sha(FROZEN),
    "expected_recordings": 200,
    "thermal_pause_c": 95,
    "thermal_resume_c": 85,
    "thermal_cutoff_c": 105,
    "thresholds_adjusted": False
}

manifest = OUT / "protocol.json"

if manifest.exists():
    assert read(manifest) == protocol, (
        "Frozen experimental protocol changed"
    )
else:
    save(manifest, protocol)

def load_signal_analysis():
    # Execute only the original numerical constants and
    # signal-analysis functions, not its research runner.

    tree = ast.parse(SIGNAL_SOURCE.read_text())

    constants = {
        "SR", "FRAME", "HOP", "BATCH",
        "FMIN", "FMAX", "EPS",
        "HANN", "FREQUENCIES",
        "SPECTRAL_BAND", "LAGS"
    }

    functions = {
        "audio", "frame_view", "longest_run",
        "fraction", "quantile", "median",
        "periodicity_pitch", "analyze"
    }

    selected = []
    found_constants = set()
    found_functions = set()

    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {
                t.id for t in node.targets
                if isinstance(t, ast.Name)
            }

            if names & constants:
                selected.append(node)
                found_constants.update(names)

        elif isinstance(node, ast.FunctionDef):
            if node.name in functions:
                selected.append(node)
                found_functions.add(node.name)

    assert found_constants == constants
    assert found_functions == functions

    module = ast.Module(
        body=selected,
        type_ignores=[]
    )

    namespace = {
        "np": np,
        "wave": wave,
        "Path": Path
    }

    exec(
        compile(module, str(SIGNAL_SOURCE), "exec"),
        namespace
    )

    return namespace["analyze"]

analyze = load_signal_analysis()

def frozen_classifier(features):
    return (
        features["global_energy_ratio_db"] < -6.0
        or features["activity_fraction_30db"] < 0.75
    )

def verify_development_baseline():
    # Reproduce the original classifier inputs on R001.
    # No threshold fitting or catalog-label access.

    development = read(
        OLD / "experiment-32d/blind-results.json"
    )

    old_inputs = {
        r["id"]: r
        for r in read(
            OLD / "blind-catalog/inputs.json"
        )
    }

    old_stems = {
        r["id"]: r
        for r in previous["results"]
    }

    record = next(
        r for r in development["results"]
        if r["id"] == "R001"
    )

    original = Path(old_inputs["R001"]["mono_audio"])
    stem = Path(old_stems["R001"]["stem_16k_path"])

    assert sha(original) == record["original_sha256"]
    assert sha(stem) == record["stem_sha256"]

    features, _ = analyze(original, stem)

    for name in (
        "global_energy_ratio_db",
        "activity_fraction_30db"
    ):
        assert np.isclose(
            features[name],
            record["features"][name],
            atol=1e-7,
            rtol=0
        ), f"Development baseline mismatch: {name}"

    print("Experiment 32D baseline reproduction: PASS")

def separate():
    print("\n=== GPU SEPARATION ===", flush=True)

    for item in inputs:
        assert sha(item["mono_audio"]) == item["mono_sha256"]
        assert sha(item["stereo_audio"]) == item["stereo_sha256"]

    if SEPARATION_RESULTS.exists():
        prior = read(SEPARATION_RESULTS)["results"]

        if len(prior) == 200 and all(
            r["status"] == "completed"
            for r in prior
        ):
            print("All 200 vocal stems already available")
            return

        assert not any(
            r["status"] != "completed"
            for r in prior
        ), "Existing unsuccessful separation; inspect logs"

    subprocess.run([
        "timeout", "-k", "15s", "86400s",
        "python3", "-u", str(GPU_CLONE)
    ], check=True)



def verify_runtime():
    old_signal = read(
        OLD / "experiment-32d/blind-results.json"
    )

    assert np.__version__ == (
        old_signal["config"]["numpy_version"]
    ), "NumPy version mismatch"

    cfg = previous["config"]

    expected = {
        "demucs_device": "cuda:0",
        "demucs_shifts": 1,
        "demucs_overlap": 0.25,
        "demucs_seed": 320026,
        "window_samples": 15600,
        "stride_samples": 7680,
        "threshold": 0.25,
        "minimum_positive_run": 3,
    }

    for key, value in expected.items():
        assert cfg[key] == value, key

    yamroot = HOME / ".local/share/lyrics-research/yamnet"

    assert sha(yamroot / "models/yamnet.tflite") == (
        cfg["yamnet_sha256"]
    )

    labels = [
        p for p in sorted(
            yamroot.rglob("yamnet_label_list.txt")
        )
        if len(p.read_text(
            encoding="utf-8-sig"
        ).splitlines()) == 521
    ]

    assert labels
    assert sha(labels[0]) == cfg["labels_sha256"]

    for item in inputs:
        assert sha(item["mono_audio"]) == item["mono_sha256"]
        assert sha(item["stereo_audio"]) == item["stereo_sha256"]

    print("Runtime and audio integrity: PASS")


def classify(features, arrays, yam):
    energy = features["global_energy_ratio_db"]
    activity = features["activity_fraction_30db"]

    active = arrays["reference_active"].astype(bool)
    periodic = arrays["periodic"].astype(bool)
    pitch = arrays["pitch_hz"]

    valid_pitch = (
        active & periodic
        & np.isfinite(pitch)
        & (pitch > 0)
    )

    adjacent = valid_pitch[1:] & valid_pitch[:-1]

    change = np.abs(
        12 * np.log2(
            pitch[1:][adjacent] /
            pitch[:-1][adjacent]
        )
    )

    change = change[np.isfinite(change)]

    pitch_median = (
        float(np.quantile(change, 0.5))
        if len(change) else None
    )

    windows = yam["windows"]
    positives = yam["positive_windows"]
    longest = yam["longest_positive_run"]

    assert windows > 0
    assert 0 <= longest <= positives <= windows
    assert yam["vocal_detected"] == (longest >= 3)

    coverage = positives / windows

    valid = (
        pitch_median is not None
        and np.isfinite(energy)
        and np.isfinite(activity)
        and 0 <= activity <= 1
    )

    baseline = (
        energy < -6.0
        or (
            activity < 0.75
            and not yam["vocal_detected"]
        )
    )

    additional = bool(
        valid
        and coverage < 0.02
        and pitch_median < 0.10
        and energy < -2.0
    )

    instrumental = bool(
        valid and (baseline or additional)
    )

    return {
        "energy_db": energy,
        "activity_fraction": activity,
        "yamnet_vocal": yam["vocal_detected"],
        "yamnet_positive_fraction": coverage,
        "pitch_change_median_semitones": pitch_median,
        "baseline32f": bool(valid and baseline),
        "additional_branch": additional,
        "prediction32g3": instrumental,
        "abstained": not valid,
        "prediction": (
            "instrumental_candidate"
            if instrumental
            else "retain_for_vocal_processing"
        )
    }


def summarize():
    rows = []

    for item in inputs:
        receipt = OUT / item["id"] / "result.json"

        if receipt.exists():
            rows.append(read(receipt))

    save(OUT / "blind-results.json", {
        "experiment": "32G4B",
        "config": protocol,
        "status": (
            "completed" if len(rows) == 200
            else "incomplete"
        ),
        "ground_truth_consulted": False,
        "results": rows
    })

    return rows


def extract():
    verify_runtime()
    verify_development_baseline()
    separate()

    report = read(SEPARATION_RESULTS)

    assert report["config"]["inputs_sha256"] == sha(INPUTS)
    assert report["config"]["worker_sha256"] == sha(GPU_CLONE)

    for key in (
        "demucs_sha256", "demucs_device",
        "demucs_shifts", "demucs_overlap", "demucs_seed",
        "yamnet_sha256", "labels_sha256",
        "window_samples", "stride_samples",
        "threshold", "minimum_positive_run"
    ):
        assert report["config"][key] == (
            previous["config"][key]
        ), key

    separated = {
        r["id"]: r for r in report["results"]
    }

    assert len(report["results"]) == 200
    assert set(separated) == {r["id"] for r in inputs}

    assert all(
        r["status"] == "completed"
        for r in separated.values()
    )

    print("\n=== FROZEN 32G3 CLASSIFICATION ===")

    try:
        for index, item in enumerate(inputs, 1):
            rid = item["id"]
            source = separated[rid]

            original = Path(item["mono_audio"])
            stem = Path(source["stem_16k_path"])

            assert source["source_sha256"] == (
                item["stereo_sha256"]
            )

            assert sha(original) == item["mono_sha256"]
            assert sha(stem) == source["stem_16k_sha256"]

            yam_path = Path(source["yamnet_result"])
            yam = read(yam_path)

            assert all(
                yam[k] == v
                for k, v in source["yamnet"].items()
            )

            dest = OUT / rid
            dest.mkdir(exist_ok=True)

            receipt = dest / "result.json"
            matrix = dest / "frames.npz"

            if receipt.exists():
                cached = read(receipt)

                assert cached["original_sha256"] == sha(original)
                assert cached["stem_sha256"] == sha(stem)
                assert cached["frames_sha256"] == sha(matrix)
                assert cached["yamnet_sha256"] == sha(yam_path)

                print(f"[{index}/200] {rid}: cached")
                continue

            started = time.monotonic()

            features, arrays = analyze(original, stem)
            decision = classify(features, arrays, yam)

            np.savez_compressed(matrix, **arrays)

            result = {
                "id": rid,
                "original_sha256": sha(original),
                "stem_sha256": sha(stem),
                "frames_sha256": sha(matrix),
                "yamnet_sha256": sha(yam_path),
                "features": features,
                "yamnet": source["yamnet"],
                **decision,
                "wall_seconds": time.monotonic() - started
            }

            save(receipt, result)
            summarize()

            print(
                f"[{index}/200] {rid}: evidence saved",
                flush=True
            )

    finally:
        rows = summarize()

        print("\n=== BLIND INFERENCE SUMMARY ===")
        print(f"Completed: {len(rows)}/200")
        print("Catalog labels consulted: NO")
        print("Threshold adjustment: NONE")
        print("Results:", OUT / "blind-results.json")

    assert len(rows) == 200

    print("EXPERIMENT 32G4B COMPLETE")


if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        verify_runtime()
        verify_development_baseline()
        print("32G4B PREPARATION COMPLETE")
        print("New GPU inference: NONE")
    elif not sys.argv[1:]:
        extract()
    else:
        raise SystemExit("Unsupported arguments")
