import ast
import hashlib
import json
import os
import re
import signal
import subprocess
import tempfile
import time

from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher

HOME = Path.home()
ROOT = HOME / "instrumental-validation-exp32"
OUT = ROOT / "experiment-32b"
OUT.mkdir(exist_ok=True)

PREVIOUS = ROOT / "experiment-32a-gpu/blind-results.json"
INPUTS = ROOT / "blind-catalog/inputs.json"

HANDY = HOME / ".local/bin/handy"

MODEL_ID = (
    "handy-computer/cohere-transcribe-03-2026-gguf/"
    "cohere-transcribe-03-2026-Q8_0.gguf"
)

SETTINGS = (
    HOME / ".local/share/com.pais.handy/settings_store.json"
)

YROOT = HOME / ".local/share/lyrics-research/yamnet"
YPYTHON = YROOT / "venv/bin/python"
YMODEL = YROOT / "models/yamnet.tflite"
YLABELS = YROOT / "models/yamnet_label_list.txt"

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
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)

# Reuse the original acoustic worker without executing
# the Experiment 32A runner.
tree = ast.parse(
    (HOME / "run-exp32a.py").read_text()
)

workers = [
    ast.literal_eval(node.value)
    for node in tree.body
    if isinstance(node, ast.Assign)
    and any(
        isinstance(t, ast.Name)
        and t.id == "YAMNET_WORKER"
        for t in node.targets
    )
]

assert len(workers) == 1
YWORKER = workers[0]

previous = read(PREVIOUS)
config32a = previous["config"]

assert len(previous["results"]) == 70
assert all(
    r["status"] == "completed"
    for r in previous["results"]
)

assert sha(INPUTS) == config32a["inputs_sha256"]
assert sha(YMODEL) == config32a["yamnet_sha256"]
assert sha(YLABELS) == config32a["labels_sha256"]

assert config32a["threshold"] == 0.25
assert config32a["minimum_positive_run"] == 3
assert config32a["window_samples"] == 15600
assert config32a["stride_samples"] == 7680

inputs = read(INPUTS)

assert isinstance(inputs, list)
assert len(inputs) == 70

old = {
    r["id"]: r
    for r in previous["results"]
}

assert len(old) == 70
assert set(old) == {r["id"] for r in inputs}

# Verify that the requested Cohere model is selected.
def verify_settings():
    settings = read(SETTINGS)
    serialized = json.dumps(settings).lower()

    if MODEL_ID.split("/")[-1].lower() not in serialized:
        raise RuntimeError(
            "Select Cohere Transcribe Q8_0 in Handy first."
        )

verify_settings()

frozen = {
    "experiment": "32B",
    "inputs_sha256": sha(INPUTS),
    "experiment32a_sha256": sha(PREVIOUS),
    "script_sha256": sha(__file__),
    "yamnet_sha256": sha(YMODEL),
    "labels_sha256": sha(YLABELS),
    "cohere_model": MODEL_ID,
    "required_backend": "Vulkan0",
    "minimum_consistency_words": 5,
    "minimum_similarity": 0.60,
    "thermal_pause": 95,
    "thermal_resume": 85,
    "thermal_cutoff": 105,
    "ground_truth_consulted": False
}

manifest = OUT / "protocol.json"

if manifest.exists():
    assert read(manifest) == frozen, (
        "Frozen experimental configuration changed"
    )
else:
    save(manifest, frozen)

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
                sensors.update(
                    p.resolve()
                    for p in hwmon.glob("temp*_input")
                )

    if not sensors:
        raise RuntimeError("GPU sensors unavailable")

    return sorted(sensors)

def temperature(sensors):
    values = [
        int(p.read_text().strip()) / 1000
        for p in sensors
    ]

    if not all(0 < t < 200 for t in values):
        raise RuntimeError("Invalid temperature reading")

    return max(values)

def run_gpu(command, directory, limit=300):
    sensors = gpu_sensors()
    peak = temperature(sensors)

    if peak >= 95:
        raise RuntimeError("GPU too warm to begin inference")

    events = []
    paused = False
    started = time.monotonic()

    with (
        (directory / "stdout.log").open("w") as stdout,
        (directory / "stderr.log").open("w") as stderr
    ):
        p = subprocess.Popen(
            [
                "timeout", "--foreground",
                "-k", "5s", str(limit),
                *map(str, command)
            ],
            stdout=stdout,
            stderr=stderr,
            start_new_session=True
        )

        try:
            while p.poll() is None:
                elapsed = time.monotonic() - started
                current = temperature(sensors)
                peak = max(peak, current)

                if current >= 105:
                    raise RuntimeError(
                        f"Emergency GPU cutoff: {current} C"
                    )

                if elapsed >= limit:
                    raise TimeoutError("Inference deadline exceeded")

                if current >= 95 and not paused:
                    os.killpg(p.pid, signal.SIGSTOP)
                    paused = True
                    events.append({
                        "event": "pause",
                        "temperature": current,
                        "seconds": elapsed
                    })
                    print(f"    GPU paused at {current} C")

                elif current <= 85 and paused:
                    os.killpg(p.pid, signal.SIGCONT)
                    paused = False
                    events.append({
                        "event": "resume",
                        "temperature": current,
                        "seconds": elapsed
                    })
                    print(f"    GPU resumed at {current} C")

                time.sleep(0.25)

        finally:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait(timeout=10)

            save(directory / "thermal.json", {
                "peak_gpu_c": peak,
                "events": events,
                "wall_seconds": time.monotonic() - started,
                "returncode": p.returncode,
                "sensors": list(map(str, sensors))
            })

    print(f"    Peak GPU: {peak} C")
    return p.returncode

def acoustic(audio, directory):
    result = directory / "full-mix-yamnet.json"

    if result.exists():
        data = read(result)
    else:
        env = os.environ.copy()

        for key in (
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES"
        ):
            env[key] = ""

        env["OMP_NUM_THREADS"] = "4"

        temp = directory / "full-mix-yamnet.tmp.json"

        with (directory / "yamnet.log").open("w") as log:
            subprocess.run([
                "timeout", "-k", "5s", "300s",
                str(YPYTHON), "-c", YWORKER,
                str(YMODEL), str(YLABELS),
                str(audio), str(temp)
            ], env=env, stdout=log,
               stderr=subprocess.STDOUT, check=True)

        data = read(temp)
        summary = data.get("summary", data)

        assert isinstance(summary["vocal_detected"], bool)

        temp.replace(result)

    summary = data.get("summary", data)

    assert isinstance(summary["vocal_detected"], bool)

    return {
        key: summary[key]
        for key in (
            "duration",
            "windows",
            "positive_windows",
            "longest_positive_run",
            "maximum_speech",
            "maximum_singing",
            "vocal_detected"
        )
    }

def parse_output(text):
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    for line in reversed(text.splitlines()):
        try:
            data = json.loads(line)
            if isinstance(data, dict) and "text" in data:
                return data
        except json.JSONDecodeError:
            continue

    raise RuntimeError("Handy JSON output unavailable")

def recognize(audio, directory, mode):
    receipt = directory / f"cohere-{mode}.json"

    if receipt.exists():
        data = read(receipt)
        assert data["audio_sha256"] == sha(audio)
        return data

    verify_settings()

    attempt = Path(tempfile.mkdtemp(
        prefix=f"{mode}-",
        dir=directory
    ))

    print(f"  Cohere GPU: {mode}")

    rc = run_gpu([
        HANDY, "--transcribe-file", audio, "--json"
    ], attempt)

    stdout = (attempt / "stdout.log").read_text(
        errors="replace"
    )
    stderr = (attempt / "stderr.log").read_text(
        errors="replace"
    )

    data = {
        "mode": mode,
        "audio_sha256": sha(audio),
        "attempt_directory": str(attempt),
        "returncode": rc,
        "thermal": read(attempt / "thermal.json")
    }

    verify_settings()

    if rc == 0:
        parsed = parse_output(stdout)

        model = str(parsed.get("model", "")).lower()
        backend = parsed.get("bound_backend")

        assert "cohere" in model and "q8_0" in model, (
            f"Unexpected model: {model}"
        )

        assert backend == "Vulkan0", (
            f"Unexpected execution backend: {backend}"
        )

        text = parsed["text"]
        assert isinstance(text, str)

        data.update({
            "status": "completed" if text.strip() else "empty",
            "text": text,
            "raw_result": parsed
        })

    elif (
        rc not in (124, 137)
        and "output repetition" in (stdout + stderr).lower()
    ):
        data.update({
            "status": "repetition_abort",
            "text": "",
            "model_evidence": "verified_saved_settings",
            "backend_evidence": "not_returned"
        })

    else:
        data.update({
            "status": "technical_failure",
            "text": ""
        })

        save(attempt / "failure.json", data)

        raise RuntimeError(
            f"Cohere technical failure; inspect {attempt}"
        )

    save(receipt, data)
    return data

def words(text):
    return re.findall(
        r"[a-z]+(?:'[a-z]+)*|[0-9]+",
        text.lower().replace("’", "'")
    )

def classify(full, stem, cf, cs):
    acoustic_positive = (
        full["vocal_detected"]
        or stem["vocal_detected"]
    )

    a = words(cf["text"])
    b = words(cs["text"])

    similarity = (
        SequenceMatcher(
            None, a, b, autojunk=False
        ).ratio()
        if a and b else None
    )

    consistent = (
        cf["status"] == cs["status"] == "completed"
        and len(a) >= 5
        and len(b) >= 5
        and similarity >= 0.60
    )

    both_abort = (
        cf["status"] == cs["status"]
        == "repetition_abort"
    )

    successful = (
        (cf["status"] == "completed" and bool(a))
        or (cs["status"] == "completed" and bool(b))
    )

    if not acoustic_positive and both_abort:
        prediction = "instrumental_candidate"
    elif (acoustic_positive and successful) or consistent:
        prediction = "vocal_candidate"
    else:
        prediction = "undetermined"

    return prediction, similarity

def summarize():
    rows = []

    for item in inputs:
        path = OUT / item["id"] / "result.json"
        if path.exists():
            rows.append(read(path))

    save(OUT / "blind-results.json", {
        "experiment": "32B",
        "config": frozen,
        "results": rows,
        "summary": dict(Counter(
            r["prediction"] for r in rows
        ))
    })

    return rows

def terminate(signum, frame):
    raise SystemExit("Experiment interrupted")

signal.signal(signal.SIGTERM, terminate)

print("=== EXPERIMENT 32B ===")
print("70 recordings; ground truth withheld")
print("Reusing Experiment 32A vocal stems")

try:
    for index, item in enumerate(inputs, 1):
        rid = item["id"]
        directory = OUT / rid
        directory.mkdir(exist_ok=True)

        if (directory / "result.json").exists():
            print(f"[{index}/70] {rid}: already completed")
            continue

        print(f"\n[{index}/70] {rid}")

        full_audio = Path(item["mono_audio"])
        stem_audio = Path(old[rid]["stem_16k_path"])

        assert sha(full_audio) == item["mono_sha256"]
        assert sha(stem_audio) == old[rid]["stem_16k_sha256"]

        print("  YAMNet: original full mix")

        full = acoustic(full_audio, directory)
        stem = old[rid]["yamnet"]

        cf = recognize(full_audio, directory, "full")
        cs = recognize(stem_audio, directory, "stem")

        prediction, similarity = classify(
            full, stem, cf, cs
        )

        save(directory / "result.json", {
            "id": rid,
            "prediction": prediction,
            "yamnet_full": full,
            "yamnet_stem": stem,
            "cohere_full": cf,
            "cohere_stem": cs,
            "transcript_similarity": similarity
        })

        print("  Result:", prediction)
        summarize()

finally:
    rows = summarize()

    print("\n=== EXPERIMENT 32B SUMMARY ===")
    print(f"Completed: {len(rows)}/70")
    print(json.dumps(dict(Counter(
        r["prediction"] for r in rows
    )), indent=2))

    print("Results:", OUT / "blind-results.json")
    print("Ground truth not consulted.")
