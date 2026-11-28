import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from thermal_guard import evaluate, monitor

ROOT = Path.cwd()
results = []

def utc():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

def save(name, data):
    (ROOT / name).write_text(
        json.dumps(data, indent=2) + "\n"
    )

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def temps(edge=60, junction=65, mem=65):
    return {
        "edge": edge,
        "junction": junction,
        "mem": mem,
    }

assignment = {
    "experiment": "GPU-THERMAL-01-PREFLIGHT",
    "execution_id": ROOT.name,
    "started_at": utc(),
    "scope": "Synthetic CPU-only emergency monitor qualification",
    "gpu_used": False,
    "model_loaded": False,
    "real_gpu_lock_used": False,
    "publication": "withheld",
    "source_sha256": hashlib.sha256(
        (ROOT / "thermal_guard.py").read_bytes()
    ).hexdigest(),
    "qualification_sha256": hashlib.sha256(
        (ROOT / "qualify.py").read_bytes()
    ).hexdigest(),
}

save("assignment.json", assignment)

def test(name, function):
    try:
        details = function()
        result = {
            "test": name,
            "status": "PASS",
            "details": details,
        }
    except Exception as exc:
        result = {
            "test": name,
            "status": "FAIL",
            "error": repr(exc),
        }

    results.append(result)

    with (ROOT / "results.jsonl").open("a") as f:
        f.write(json.dumps(result) + "\n")

    print(result["status"], name, flush=True)


def policy_test(values, expected_action, expected_interval):
    action, interval, breached = evaluate(values)

    require(action == expected_action, "Incorrect action")
    require(interval == expected_interval, "Incorrect interval")

    return {
        "temperatures": values,
        "action": action,
        "interval_seconds": interval,
        "breached_sensors": breached,
    }


def process_test(name, critical_values=None, paused=False):
    lock_path = ROOT / f"{name}.lock"
    telemetry = []

    with lock_path.open("a+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)

        with lock_path.open("a+") as contender:
            try:
                fcntl.flock(
                    contender,
                    fcntl.LOCK_EX | fcntl.LOCK_NB
                )
            except BlockingIOError:
                pass
            else:
                raise RuntimeError("Lock contention failed")

        duration = 0.3 if critical_values is None else 60

        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                f"import time; time.sleep({duration})"
            ],
            start_new_session=True,
        )

        try:
            if paused:
                os.killpg(process.pid, signal.SIGSTOP)

                deadline = time.monotonic() + 3

                while time.monotonic() < deadline:
                    pid, status = os.waitpid(
                        process.pid,
                        os.WUNTRACED | os.WNOHANG
                    )

                    if pid and os.WIFSTOPPED(status):
                        break

                    time.sleep(0.01)
                else:
                    raise RuntimeError(
                        "Could not verify paused process"
                    )

            samples = [temps()]

            if critical_values is not None:
                samples.append(critical_values)

            def read_synthetic():
                if len(samples) > 1:
                    return samples.pop(0)
                return samples[0]

            def record(sample):
                telemetry.append(sample)
                with (ROOT / f"{name}-telemetry.jsonl").open("a") as f:
                    f.write(json.dumps(sample) + "\n")

            outcome = monitor(
                process,
                read_synthetic,
                record
            )

            if critical_values is None:
                require(
                    outcome["returncode"] == 0,
                    "Normal workload did not complete"
                )
            else:
                require(
                    outcome["termination"] == "thermal_hard_kill",
                    "Emergency termination did not occur"
                )
                require(
                    process.returncode == -signal.SIGKILL,
                    "SIGKILL termination not verified"
                )

        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)

    with lock_path.open("a+") as verifier:
        fcntl.flock(
            verifier,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

    return {
        **outcome,
        "paused_before_termination": paused,
        "lock_contention_verified": True,
        "lock_release_verified": True,
        "telemetry_samples": len(telemetry),
    }


print("=== Synthetic threshold qualification ===")

cases = [
    ("normal_polling", temps(), "monitor", 0.25),
    ("junction_100", temps(junction=100), "monitor", 0.10),
    ("junction_107", temps(junction=107), "monitor", 0.10),
    ("junction_108", temps(junction=108), "monitor", 0.05),
    ("junction_109.9", temps(junction=109.9), "monitor", 0.05),
    ("junction_110", temps(junction=110), "kill", 0.0),
    ("edge_110", temps(edge=110), "kill", 0.0),
    ("memory_98", temps(mem=98), "monitor", 0.10),
    ("memory_106", temps(mem=106), "monitor", 0.05),
    ("memory_107.9", temps(mem=107.9), "monitor", 0.05),
    ("memory_108", temps(mem=108), "kill", 0.0),
]

for name, values, action, interval in cases:
    test(
        name,
        lambda: policy_test(values, action, interval)
    )

print("\n=== Process and lock qualification ===")

test("normal_completion",
     lambda: process_test("normal"))

test("junction_emergency",
     lambda: process_test("junction", temps(junction=110)))

test("edge_emergency",
     lambda: process_test("edge", temps(edge=110)))

test("memory_emergency",
     lambda: process_test("memory", temps(mem=108)))

test("paused_process_emergency",
     lambda: process_test(
         "paused",
         temps(junction=110),
         paused=True
     ))

passed = sum(r["status"] == "PASS" for r in results)
failed = len(results) - passed

summary = {
    **assignment,
    "completed_at": utc(),
    "passed": passed,
    "failed": failed,
    "status": "PASS" if failed == 0 else "FAIL",
    "evidence": str(ROOT),
    "application_update": "none",
    "academic_integration": "pending_reporting",
    "academic_commit": None,
    "results": results,
}

save("qualification-report.json", summary)

print("\n=== FINAL REPORT SUMMARY ===")
print(json.dumps({
    k: v for k, v in summary.items()
    if k != "results"
}, indent=2))

sys.exit(1 if failed else 0)
