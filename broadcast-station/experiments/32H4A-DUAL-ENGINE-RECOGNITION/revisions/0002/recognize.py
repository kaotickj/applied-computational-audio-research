import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time
from collections import Counter
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parent / "stage-32h3/blind/inputs.json"
HANDY = HOME / ".local/bin/handy"

MODELS = {
    "qwen": (
        "handy-computer/Qwen3-ASR-1.7B-gguf/"
        "Qwen3-ASR-1.7B-Q8_0.gguf"
    ),
    "cohere": (
        "handy-computer/cohere-transcribe-03-2026-gguf/"
        "cohere-transcribe-03-2026-Q8_0.gguf"
    )
}

EXPECTED_INPUTS = (
    "b922953f8b1c9506badf7fb03e0db9030"
    "5e9d74a53ff980d40cdb26bb9bb0eb6"
)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False)
        + "\n"
    )

    temporary.replace(path)

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

def interrupted(signum, frame):
    raise KeyboardInterrupt("Termination requested")

signal.signal(signal.SIGTERM, interrupted)

lock = (ROOT / ".inference.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

assert sha(INPUTS) == EXPECTED_INPUTS
assert HANDY.is_file()

inputs = read(INPUTS)

assert len(inputs) == 48
assert {r["id"] for r in inputs} == {
    f"G{i:03d}" for i in range(1, 49)
}

def sensors():
    found = set()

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
                found.update(
                    p.resolve()
                    for p in hwmon.glob("temp*_input")
                )

    assert found, "No AMD GPU temperature sensors"
    return sorted(found)

def temperature(paths):
    values = [
        int(p.read_text().strip()) / 1000
        for p in paths
    ]

    assert all(0 < t < 200 for t in values)

    return max(values)

def recognize(item, engine):
    rid = item["id"]
    audio = Path(item["mono_audio"])
    model = MODELS[engine]

    destination = ROOT / "local-results" / rid / engine
    destination.mkdir(parents=True, exist_ok=True)

    receipt = destination / "result.json"
    failure = destination / "failure.json"

    if failure.exists():
        prior = read(failure)
        assert prior["audio_sha256"] == item["mono_sha256"]
        assert prior["requested_model"] == model
        assert prior["status"] == "decoder_repetition"
        assert not receipt.exists()
        print(f"{rid} {engine}: cached repetition failure",
              flush=True)
        return

    assert sha(audio) == item["mono_sha256"]

    if receipt.exists():
        result = read(receipt)

        assert result["audio_sha256"] == item["mono_sha256"]
        assert result["requested_model"] == model
        assert result["launcher_sha256"] == sha(HANDY)

        print(f"{rid} {engine}: cached", flush=True)
        return

    attempt = destination / datetime.datetime.now(
        datetime.timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    attempt.mkdir()

    paths = sensors()
    peak = temperature(paths)

    assert peak < 95, f"GPU too warm: {peak} C"

    events = []
    paused = False
    started = time.monotonic()
    process = None
    deadline = 1800

    try:
        with (
            (attempt / "stdout.json").open("w") as out,
            (attempt / "stderr.log").open("w") as err
        ):
            process = subprocess.Popen([
                str(HANDY),
                "--transcribe-file", str(audio),
                "--model", model,
                "--device-index", "0",
                "--json"
            ], stdout=out, stderr=err,
               start_new_session=True)

            while process.poll() is None:
                elapsed = time.monotonic() - started

                if elapsed >= deadline:
                    raise TimeoutError(
                        "Recognition deadline exceeded"
                    )

                current = temperature(paths)
                peak = max(peak, current)

                if current >= 105:
                    raise RuntimeError(
                        f"Emergency thermal cutoff: {current} C"
                    )

                if not paused and current >= 95:
                    os.killpg(process.pid, signal.SIGSTOP)
                    paused = True
                    events.append({
                        "event": "pause",
                        "temperature": current
                    })

                elif paused and current <= 85:
                    os.killpg(process.pid, signal.SIGCONT)
                    paused = False
                    events.append({
                        "event": "resume",
                        "temperature": current
                    })

                time.sleep(0.25)

            if process.returncode != 0:
                diagnostic = (attempt / "stderr.log").read_text(
                    errors="replace"
                )

                repetition = (
                    process.returncode == 1
                    and "error: transcribe failed:" in diagnostic
                    and "output repetition:" in diagnostic
                    and "(status 19)" in diagnostic
                )

                if not repetition:
                    raise RuntimeError(
                        f"Unexpected Handy exit status "
                        f"{process.returncode}; inspect {attempt}"
                    )

    finally:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

            process.wait(timeout=10)

        save(attempt / "thermal.json", {
            "peak_gpu_c": peak,
            "events": events,
            "wall_seconds": time.monotonic() - started,
            "returncode": (
                process.returncode if process else None
            )
        })

    if process.returncode != 0:
        assert repetition

        save(failure, {
            "id": rid,
            "engine": engine,
            "requested_model": model,
            "audio_sha256": item["mono_sha256"],
            "launcher_sha256": sha(HANDY),
            "recorded_at": now(),
            "status": "decoder_repetition",
            "decoder_status": 19,
            "process_exit_status": process.returncode,
            "stderr_sha256": sha(attempt / "stderr.log"),
            "thermal_receipt_sha256": sha(
                attempt / "thermal.json"
            ),
            "peak_gpu_c": peak,
            "reference_label": None,
            "transcription_available": False
        })

        print(f"{rid} {engine}: repetition failure recorded",
              flush=True)
        return

    result = read(attempt / "stdout.json")

    assert isinstance(result["text"], str)

    diagnostic = (attempt / "stderr.log").read_text(
        errors="replace"
    )

    assert f"Loaded transcribe-cpp model '{model}'" in diagnostic
    assert "bound backend 'Vulkan0'" in diagnostic

    if "model" in result:
        assert result["model"] == model

    if "bound_backend" in result:
        assert "vulkan" in str(
            result["bound_backend"]
        ).lower()

    assert sha(audio) == item["mono_sha256"]

    save(receipt, {
        "id": rid,
        "engine": engine,
        "requested_model": model,
        "audio_sha256": item["mono_sha256"],
        "launcher_sha256": sha(HANDY),
        "recorded_at": now(),
        "recognition": result,
        "peak_gpu_c": peak,
        "thermal_events": events
    })

    print(
        f"{rid} {engine}: completed "
        f"| GPU peak {peak:.1f} C "
        f"| {time.monotonic()-started:.1f}s",
        flush=True
    )

config = {
    "inputs_sha256": sha(INPUTS),
    "launcher_sha256": sha(HANDY),
    "runner_sha256": sha(__file__),
    "models": MODELS,
    "device_index": 0,
    "expected_attempts": 96,
    "decoder_repetition_policy":
        "Record unavailable evidence and continue",
    "decoder_repetition_status": 19,
    "thermal_pause_c": 95,
    "thermal_resume_c": 85,
    "thermal_cutoff_c": 105,
    "poll_interval_seconds": 0.25,
    "acoustic_predictions_consulted": False,
    "embedded_lyrics_consulted": False
}

config_path = ROOT / "configuration.json"

if config_path.exists():
    assert read(config_path) == config
else:
    save(config_path, config)

print("=== VERIFY HANDY MODEL REGISTRY ===", flush=True)

registry = subprocess.check_output([
    str(HANDY), "--list-models", "--json"
], timeout=30)

(ROOT / "local-model-registry.json").write_bytes(registry)

for model in MODELS.values():
    assert model.encode() in registry, (
        f"Model missing from registry: {model}"
    )

print("Model identifiers: PASS", flush=True)

devices = subprocess.check_output([
    str(HANDY), "--list-devices"
], timeout=30, text=True)

print(devices, flush=True)

assert "vulkan" in devices.lower()

print("\n=== INDEPENDENT RECOGNITION ===", flush=True)

try:
    for index, item in enumerate(inputs, 1):
        print(f"\n[{index}/48] {item['id']}", flush=True)

        for engine in MODELS:
            recognize(item, engine)

finally:
    counts = Counter()

    for receipt in ROOT.glob(
        "local-results/*/*/result.json"
    ):
        counts[read(receipt)["engine"]] += 1

    print("\n=== RECOGNITION PROGRESS ===", flush=True)
    print(dict(counts), flush=True)
    failures = Counter()

    for receipt in ROOT.glob(
        "local-results/*/*/failure.json"
    ):
        failures[read(receipt)["engine"]] += 1

    print("Successful:", dict(counts), flush=True)
    print("Repetition failures:", dict(failures), flush=True)
    print(
        f"Accounted for: "
        f"{sum(counts.values()) + sum(failures.values())}/96",
        flush=True
    )
