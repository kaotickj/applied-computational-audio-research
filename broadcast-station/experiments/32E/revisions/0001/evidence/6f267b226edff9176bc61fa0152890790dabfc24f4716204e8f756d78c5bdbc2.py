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
ROOT = HOME / "instrumental-validation-exp32e"
OUT = ROOT / "experiment-32e1"
OUT.mkdir(exist_ok=True)

GPU_SOURCE = HOME / "run-exp32a-gpu.py"
SIGNAL_SOURCE = HOME / "run-exp32d.py"
GPU_CLONE = OUT / "separation-runner.py"

INPUTS = ROOT / "blind/inputs.json"

EXPECTED_INPUTS = (
    "32e010f947ac5ccc0b1c69d32341be874"
    "066fd1bf3ce47ccef9b888193824dc5"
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

inputs = read(INPUTS)

assert len(inputs) == 100
assert {r["id"] for r in inputs} == {
    f"E{i:03d}" for i in range(1, 101)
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
        "instrumental-validation-exp32e",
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

            token = token._replace(string="100")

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
        "[{index}/70]", "[{index}/100]"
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
    "experiment": "32E1",
    "inputs_sha256": sha(INPUTS),
    "original_gpu_runner_sha256": sha(GPU_SOURCE),
    "adapted_gpu_runner_sha256": clone_sha,
    "signal_runner_sha256": sha(SIGNAL_SOURCE),
    "validation_runner_sha256": sha(__file__),
    "numpy_version": np.__version__,
    "classifier": {
        "global_energy_ratio_db_below": -6.0,
        "activity_fraction_30db_below": 0.75,
        "operator": "OR"
    },
    "expected_recordings": 100,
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

        if len(prior) == 100 and all(
            r["status"] == "completed"
            for r in prior
        ):
            print("All 100 vocal stems already available")
            return

        assert not any(
            r["status"] != "completed"
            for r in prior
        ), "Existing unsuccessful separation; inspect logs"

    subprocess.run([
        "timeout", "-k", "15s", "86400s",
        "python3", "-u", str(GPU_CLONE)
    ], check=True)

def summarize():
    rows = []

    for item in inputs:
        path = OUT / item["id"] / "result.json"

        if path.exists():
            rows.append(read(path))

    save(OUT / "blind-results.json", {
        "experiment": "32E1",
        "config": protocol,
        "results": rows,
        "summary": dict(Counter(
            r["prediction"] for r in rows
        ))
    })

    return rows

def extract():
    verify_development_baseline()
    separate()

    report = read(SEPARATION_RESULTS)

    separated = {
        r["id"]: r
        for r in report["results"]
    }

    assert len(separated) == 100
    assert set(separated) == {
        r["id"] for r in inputs
    }

    assert all(
        r["status"] == "completed"
        for r in separated.values()
    )

    print("\n=== FROZEN SIGNAL CLASSIFICATION ===")

    try:
        for index, item in enumerate(inputs, 1):
            rid = item["id"]
            source = separated[rid]

            assert source["source_sha256"] == (
                item["stereo_sha256"]
            )

            original = Path(item["mono_audio"])
            stem = Path(source["stem_16k_path"])

            assert sha(original) == item["mono_sha256"]
            assert sha(stem) == source["stem_16k_sha256"]

            dest = OUT / rid
            dest.mkdir(exist_ok=True)

            receipt = dest / "result.json"
            matrix = dest / "frames.npz"

            if receipt.exists():
                cached = read(receipt)

                assert cached["original_sha256"] == sha(original)
                assert cached["stem_sha256"] == sha(stem)
                assert cached["frames_sha256"] == sha(matrix)

                print(f"[{index}/100] {rid}: cached")
                continue

            started = time.monotonic()

            features, arrays = analyze(original, stem)

            instrumental = frozen_classifier(features)

            prediction = (
                "instrumental_candidate"
                if instrumental
                else "retain_for_vocal_processing"
            )

            np.savez_compressed(matrix, **arrays)

            result = {
                "id": rid,
                "original_sha256": sha(original),
                "stem_sha256": sha(stem),
                "frames_sha256": sha(matrix),
                "features": features,
                "prediction": prediction,
                "energy_condition": (
                    features["global_energy_ratio_db"] < -6.0
                ),
                "activity_condition": (
                    features["activity_fraction_30db"] < 0.75
                ),
                "wall_seconds": (
                    time.monotonic() - started
                )
            }

            save(receipt, result)

            print(
                f"[{index}/100] {rid}: {prediction}",
                "energy =",
                round(features["global_energy_ratio_db"], 3),
                "dB; activity =",
                round(features["activity_fraction_30db"] * 100, 2),
                "%",
                flush=True
            )

            summarize()

    finally:
        rows = summarize()

        print("\n=== BLIND VALIDATION SUMMARY ===")
        print(f"Completed: {len(rows)}/100")

        print(json.dumps(dict(Counter(
            r["prediction"] for r in rows
        )), indent=2))

        print("Catalog labels not used for classification.")

def score():
    blind = read(OUT / "blind-results.json")
    rows = blind["results"]

    assert blind["config"] == protocol
    assert len(rows) == 100
    assert len({r["id"] for r in rows}) == 100

    acquisition = read(
        ROOT / "provenance/acquisition-report.json"
    )

    catalog = {
        r["id"]: r for r in acquisition
    }

    assert len(catalog) == 100
    assert set(catalog) == {r["id"] for r in rows}

    assert Counter(
        r["label"] for r in acquisition
    ) == {
        "instrumental": 50,
        "vocal": 50
    }

    matrix = {
        "instrumental_as_instrumental": 0,
        "instrumental_retained": 0,
        "vocal_as_instrumental": 0,
        "vocal_retained": 0
    }

    details = []
    errors = []

    for row in rows:
        reference = catalog[row["id"]]

        assert row["original_sha256"] == (
            reference["mono_sha256"]
        )

        instrumental = frozen_classifier(row["features"])

        prediction = (
            "instrumental_candidate"
            if instrumental
            else "retain_for_vocal_processing"
        )

        assert prediction == row["prediction"]

        label = reference["label"]

        if label == "instrumental":
            key = (
                "instrumental_as_instrumental"
                if instrumental
                else "instrumental_retained"
            )
        else:
            key = (
                "vocal_as_instrumental"
                if instrumental
                else "vocal_retained"
            )

        matrix[key] += 1

        detail = {
            "id": row["id"],
            "title": reference["title"],
            "catalog_label": label,
            "language": reference.get("language"),
            "description": reference.get("description"),
            "prediction": prediction,
            "global_energy_ratio_db":
                row["features"]["global_energy_ratio_db"],
            "activity_fraction_30db":
                row["features"]["activity_fraction_30db"],
            "energy_condition": row["energy_condition"],
            "activity_condition": row["activity_condition"],
            "correct": instrumental == (
                label == "instrumental"
            )
        }

        details.append(detail)

        if not detail["correct"]:
            errors.append(detail)

    correct_i = matrix["instrumental_as_instrumental"]
    correct_v = matrix["vocal_retained"]
    lost_v = matrix["vocal_as_instrumental"]

    scored = {
        "experiment": "32E1",
        "blind_results_sha256": sha(
            OUT / "blind-results.json"
        ),
        "acquisition_sha256": sha(
            ROOT / "provenance/acquisition-report.json"
        ),
        "config": protocol,
        "confusion_matrix": matrix,
        "instrumental_detection": correct_i / 50,
        "vocal_preservation": correct_v / 50,
        "overall_accuracy": (correct_i + correct_v) / 100,
        "vocal_losses": lost_v,
        "numerical_acceptance": (
            correct_i >= 49 and lost_v == 0
        ),
        "labels_independently_audio_verified": False,
        "modern_music_validation_completed": False,
        "production_approval": False,
        "errors": errors,
        "details": details
    }

    save(OUT / "scored-results.json", scored)

    print("\n=== INDEPENDENT VALIDATION RESULTS ===")

    print(json.dumps(matrix, indent=2))

    print(f"Instrumental detection: {correct_i}/50")
    print(f"Vocal preservation: {correct_v}/50")
    print(f"Incorrect vocal suppression: {lost_v}/50")

    print(
        "Numerical acceptance:",
        "PASS" if scored["numerical_acceptance"] else "FAIL"
    )

    print("\nMisclassified recordings:")

    for row in errors:
        print(
            row["id"],
            row["title"],
            row["catalog_label"],
            row["prediction"]
        )

    print("\nNo threshold adjustment performed.")

if __name__ == "__main__":
    if sys.argv[1:] == ["--score"]:
        score()
    elif not sys.argv[1:]:
        extract()
    else:
        raise SystemExit("Unsupported arguments")
