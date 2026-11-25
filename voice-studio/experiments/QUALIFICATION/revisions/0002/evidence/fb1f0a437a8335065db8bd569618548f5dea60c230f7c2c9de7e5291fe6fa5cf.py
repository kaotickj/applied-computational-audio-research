#!/usr/bin/env python3
"""Prepared CPU acceptance runner. Default invocation never opens model/audio.

Execute only after root explicitly confirms Broadcast/resource availability.
Model packages are not imported here. Test the pinned frozen application by
default; source execution requires an explicit --source selection.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
from uuid import uuid4
import wave

PLAN = Path(__file__).resolve().parent
CANDIDATE = PLAN.parents[1] / "voice-studio-qualification"
VENV = CANDIDATE / ".venv-linux-build"
PYTHON = VENV / "bin/python"
PLANNED_COMMIT = "aac92f9aa15d6630aaff8293cd0459b267b8096d"
PLANNED_FROZEN = CANDIDATE / "dist/linux-qualified-aac92f9/PlaguesVoiceStudio030Experimental/PlaguesVoiceStudio030Experimental"
TIMEOUT_SECONDS = 300
TERMINATE_AT_SECONDS = 295
HARD_KILL_AT_SECONDS = 299
DEADLINE_REASON = "300-second hard cap (TERM at 295 seconds; KILL at 299 seconds)"
HASH_TIMEOUT_SECONDS = 120
RSS_BUDGET_BYTES = 12 * 1024**3
MIN_AVAILABLE_BEFORE_RUN_BYTES = 14 * 1024**3
MIN_AVAILABLE_DURING_RUN_BYTES = 2 * 1024**3
FREE_RESERVE_BYTES = 20 * 1024**3
MAX_RUN_OUTPUT_BYTES = 100 * 1024**2
MAX_INDIVIDUAL_FILE_BYTES = 10 * 1024**2
EXPECTED_SETTINGS = {
    "max_chars": 220, "pause_ms": 180, "exaggeration": .5,
    "cfg_weight": .5, "temperature": .8, "conditioning_exaggeration": .5,
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def git(*args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    return subprocess.check_output(["git", "-C", str(CANDIDATE), *args], env=env, text=True).strip()


def assert_frozen(commit):
    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain"):
        raise RuntimeError("Candidate changed or is dirty; freeze/review again before inference")


def template(label):
    return json.loads((PLAN / ("baseline-custom.json" if label == "baseline" else "clear-narration.json")).read_text())


def isolated_environment(state):
    shared = state / "shared"
    app = shared / "apps/voice-studio"
    hf = shared / "models/huggingface"
    paths = {
        "PLAGUED_AI_HOME": shared, "PLAGUES_VOICE_STUDIO_HOME": app,
        "XDG_CONFIG_HOME": state / "config", "XDG_DATA_HOME": state / "data",
        "XDG_CACHE_HOME": state / "cache", "HF_HOME": hf,
        "HF_HUB_CACHE": hf / "hub", "HUGGINGFACE_HUB_CACHE": hf / "hub",
        "TRANSFORMERS_CACHE": hf / "transformers", "TORCH_HOME": state / "torch",
        "NUMBA_CACHE_DIR": state / "numba", "MPLCONFIGDIR": state / "matplotlib",
        "TMPDIR": state / "tmp", "TEMP": state / "tmp", "TMP": state / "tmp",
    }
    for value in paths.values():
        value.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env.update({key: str(value) for key, value in paths.items()})
    env.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "6", "MKL_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "6",
        "NUMEXPR_NUM_THREADS": "6", "TOKENIZERS_PARALLELISM": "false",
        "QT_QPA_PLATFORM": "offscreen",
    })
    model = Path(json.loads((PLAN / "model-identity-expected.json").read_text())["existing_model_root"])
    link = shared / "models/chatterbox/english"
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() != model.resolve():
            raise RuntimeError("Isolated model link points to an unexpected location")
    elif link.exists():
        raise RuntimeError("Refusing to replace an existing isolated model directory")
    else:
        link.symlink_to(model, target_is_directory=True)
    return env, paths, link


def hash_file(path, algorithm="sha256", deadline=None):
    size = path.stat().st_size
    digest = hashlib.sha1() if algorithm == "git_blob_sha1" else hashlib.sha256()
    if algorithm == "git_blob_sha1":
        digest.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        while block := stream.read(1024**2):
            if deadline is not None and time.monotonic() > deadline:
                raise RuntimeError("Model identity hashing exceeded its 120-second budget")
            digest.update(block)
    return digest.hexdigest()


def verify_assets():
    expected = json.loads((PLAN / "model-identity-expected.json").read_text())
    root = Path(expected["existing_model_root"])
    deadline = time.monotonic() + HASH_TIMEOUT_SECONDS
    verified = []
    for item in expected["files"]:
        path = root / item["name"]
        before = path.stat()
        if before.st_size != item["size_bytes"]:
            raise RuntimeError("Existing model size differs from reviewed metadata: " + item["name"])
        actual = hash_file(path, item["algorithm"], deadline)
        after = path.stat()
        if actual != item["expected"] or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("Existing model failed its cached-object hash check: " + item["name"])
        verified.append({**item, "actual": actual, "mtime_ns": after.st_mtime_ns, "verified": True})
    request = template("baseline")
    index = Path("/home/kaotickj/.local/share/PlaguedAI/voices.json")
    voices = json.loads(index.read_text())
    matched = [row for row in voices if row.get("id") == request["voice_id"]]
    reference = Path(request["voice_path"])
    if len(matched) != 1 or index.parent / "voices" / matched[0]["file"] != reference:
        raise RuntimeError("Stable approved reference ID no longer resolves to the reviewed path")
    reference_stat = reference.stat()
    return {
        **expected, "files": verified,
        "reference": {"voice_id": request["voice_id"], "path": str(reference),
                      "size_bytes": reference_stat.st_size, "mtime_ns": reference_stat.st_mtime_ns,
                      "sha256": hash_file(reference)},
    }


def process_group_snapshot(pgid, proc_root=Path("/proc")):
    """Follow a bootloader's full session/group, even after its parent exits."""
    total, members = 0, []
    for folder in proc_root.iterdir():
        if not folder.name.isdigit():
            continue
        try:
            # comm can contain spaces/parentheses; fields after its final ')' are
            # state, ppid, process-group id, session id, ... . Read status only
            # for this run's matching process group/session, never other logs.
            fields = (folder / "stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if int(fields[2]) != pgid or int(fields[3]) != pgid or fields[0] == "Z":
            continue
        try:
            members.append(int(folder.name))
            for line in (folder / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
        except (FileNotFoundError, ProcessLookupError):
            pass
    return {"rss_bytes": total, "members": members}


def qualify_execution(args):
    """Validate the selected application without importing it or its models."""
    if args.source:
        if args.expected_executable_sha256 or args.owned_source_report or args.owned_source_proof:
            raise RuntimeError("Frozen-artifact pins do not apply to explicit source mode")
        if sys.version_info[:2] != (3, 12) or Path(sys.prefix).absolute() != VENV.absolute():
            raise RuntimeError("Source fallback requires the prepared candidate Python 3.12 virtual environment")
        if importlib.metadata.version("torch") != "2.6.0+cpu":
            raise RuntimeError("Source fallback requires verified Torch 2.6.0 CPU")
        return {"mode": "source", "frozen": False,
                "command_prefix": [str(PYTHON), str(CANDIDATE / "launcher.py")],
                "working_directory": str(CANDIDATE), "candidate_commit": args.expected_commit}
    if args.frozen_executable is None:
        raise RuntimeError("Select --frozen-executable explicitly, or --source for an explicit source fallback")
    if not args.expected_executable_sha256 or not re.fullmatch(r"[a-fA-F0-9]{64}", args.expected_executable_sha256):
        raise RuntimeError("Frozen acceptance requires the approved executable's exact --expected-executable-sha256")
    executable = args.frozen_executable.absolute()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise RuntimeError("Selected frozen executable is unavailable or not executable")
    build_path = executable.parent / "BUILD-INFO.json"
    build_info = json.loads(build_path.read_text())
    if build_info.get("commit") != args.expected_commit:
        raise RuntimeError("Frozen BUILD-INFO commit differs from the exact reviewed source commit")
    if build_info.get("python") != "3.12.15" or "CPU" not in build_info.get("edition", ""):
        raise RuntimeError("Frozen BUILD-INFO differs from the qualified Python 3.12.15 CPU build")
    before = executable.stat()
    actual = hash_file(executable, deadline=time.monotonic() + HASH_TIMEOUT_SECONDS)
    after = executable.stat()
    if actual != args.expected_executable_sha256.lower() or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Frozen executable does not match the approved SHA256 pin")
    proof_path = args.owned_source_proof or PLAN / "frozen-acceptance-provenance.json"
    source_proof = json.loads(proof_path.read_text())
    if (source_proof.get("candidate_commit") != args.expected_commit
            or source_proof.get("executable_sha256") != actual
            or Path(source_proof.get("executable_path", "")).absolute() != executable
            or Path(source_proof.get("build_info_path", "")).absolute() != build_path):
        raise RuntimeError("Owned-source provenance does not bind this exact source commit and pinned application")
    report_path = args.owned_source_report or Path(source_proof["owned_source_report"])
    if (report_path.absolute() != Path(source_proof["owned_source_report"]).absolute()
            or hash_file(report_path) != source_proof.get("owned_source_report_sha256")):
        raise RuntimeError("Owned-source comparison differs from the bound provenance report")
    source_report = json.loads(report_path.read_text())
    required = {"chatterbox_studio.engine", "chatterbox_studio.jobs", "chatterbox_studio.speech_check",
                "chatterbox_studio.paths", "chatterbox_studio.model_downloads", "plagued_ai", "launcher"}
    checks = source_report.get("checks", {})
    if source_report.get("status") != "passed" or not required.issubset(checks) or not all(value is True for value in checks.values()):
        raise RuntimeError("Complete passing owned-source comparison evidence is required for this frozen candidate")
    return {"mode": "frozen", "frozen": True, "command_prefix": [str(executable)],
            "working_directory": str(executable.parent), "candidate_commit": args.expected_commit,
            "executable": str(executable), "executable_sha256": actual,
            "executable_size_bytes": after.st_size, "executable_mtime_ns": after.st_mtime_ns,
            "build_info_path": str(build_path), "build_info": build_info, "build_info_sha256": hash_file(build_path),
            "owned_source_report": str(report_path), "owned_source_report_sha256": hash_file(report_path),
            "owned_source_provenance": str(proof_path), "owned_source_provenance_sha256": hash_file(proof_path),
            "owned_source_checks": len(checks)}


def ensure_execution_unchanged(execution):
    if execution["mode"] == "frozen":
        current = Path(execution["executable"]).stat()
        if (current.st_size, current.st_mtime_ns) != (execution["executable_size_bytes"], execution["executable_mtime_ns"]):
            raise RuntimeError("Pinned frozen executable changed during acceptance")
        if hash_file(Path(execution["build_info_path"])) != execution["build_info_sha256"]:
            raise RuntimeError("Frozen BUILD-INFO changed during acceptance")


def output_size(root):
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            # Candidate atomically publishes partial WAVs/sidecars.
            continue
    return total


def memory_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot verify available system memory")


def child_limits():
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_INDIVIDUAL_FILE_BYTES, MAX_INDIVIDUAL_FILE_BYTES))
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, allowed[:6])


def emergency_cleanup(process, reaped, directory, error):
    """Confirm the whole group drained, even if the entry parent was reaped."""
    started = time.monotonic()
    result = {"entry_pid": process.pid, "entry_reaped": reaped, "signal": "SIGKILL",
              "group_drained": False, "resource_gate_retained": True,
              "triggering_error": repr(error), "remaining_members": None}
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError as cleanup_error:
        result["signal_error"] = repr(cleanup_error)
    while time.monotonic() - started < 5:
        if not reaped:
            try:
                waited, status, _ = os.wait4(process.pid, os.WNOHANG)
                if waited:
                    process.returncode = os.waitstatus_to_exitcode(status)
                    reaped = True
            except ChildProcessError:
                reaped = True
        try:
            result["remaining_members"] = process_group_snapshot(process.pid)["members"]
            drained = not result["remaining_members"]
        except Exception as monitor_error:
            result["cleanup_monitor_error"] = repr(monitor_error)
            # If RSS enumeration itself failed, signal-zero can still prove
            # that the process group no longer exists. Never infer completion
            # merely because the bootloader parent exited.
            try:
                os.killpg(process.pid, 0)
                drained = False
            except ProcessLookupError:
                drained = True
            except OSError:
                drained = False
        if reaped and drained:
            result["group_drained"] = True
            break
        time.sleep(.05)
    result.update(entry_reaped=reaped, resource_gate_retained=not result["group_drained"],
                  elapsed_seconds=round(time.monotonic() - started, 3))
    write_json(directory / "emergency-cleanup.json", result)
    return result


def run_one(label, run_root, env, execution):
    if memory_available() < MIN_AVAILABLE_BEFORE_RUN_BYTES:
        raise RuntimeError("At least 14 GiB available system memory is required before each render")
    directory = run_root / label
    directory.mkdir()
    request = template(label)
    request["output_path"] = str(directory / f"{label}.wav")
    request_path, report_path = directory / "request.json", directory / "speech-report.json"
    write_json(request_path, request)
    command = [*execution["command_prefix"], "--speech-self-test", str(request_path), str(report_path)]
    started, peak_sampled, stopping, stop_reason = time.monotonic(), 0, None, None
    with (directory / "console.log").open("wb") as console:
        process = subprocess.Popen(command, cwd=execution["working_directory"], env=env, stdout=console,
                                   stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=child_limits)
        reaped, usage = False, None
        try:
            while True:
                if not reaped:
                    waited, status, child_usage = os.wait4(process.pid, os.WNOHANG)
                    if waited:
                        process.returncode = os.waitstatus_to_exitcode(status)
                        usage, reaped = child_usage, True
                group = process_group_snapshot(process.pid)
                if reaped and not group["members"]:
                    break
                now = time.monotonic()
                rss = group["rss_bytes"]
                peak_sampled = max(peak_sampled, rss)
                if now - started >= HARD_KILL_AT_SECONDS:
                    # Kill one second before the user hard cap, leaving polling/
                    # dispatch margin. Never add a grace period after 300s.
                    stop_reason = stop_reason or DEADLINE_REASON
                    stopping = stopping or now
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                elif stopping is None:
                    if reaped and process.returncode:
                        stop_reason = "Entry process failed while its process group remains active"
                    elif now - started >= TERMINATE_AT_SECONDS:
                        stop_reason = DEADLINE_REASON
                    elif rss >= RSS_BUDGET_BYTES:
                        stop_reason = "12 GiB sampled process-group RSS budget reached"
                    elif memory_available() < MIN_AVAILABLE_DURING_RUN_BYTES:
                        stop_reason = "Available system memory fell below 2 GiB"
                    elif output_size(run_root) > MAX_RUN_OUTPUT_BYTES:
                        stop_reason = "100 MiB combined comparison output budget reached"
                    elif shutil.disk_usage(PLAN).free < FREE_RESERVE_BYTES:
                        stop_reason = "20 GiB free disk reserve reached"
                    if stop_reason:
                        stopping = now
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                elif now - stopping >= 5:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                time.sleep(.25)
        except BaseException as error:
            # A failed/interrupting supervisor must not leave synthesis running.
            cleanup = emergency_cleanup(process, reaped, directory, error)
            if not cleanup["group_drained"]:
                raise RuntimeError(f"Supervisor failed and group cleanup is incomplete; retain resource gate. Evidence: {directory}") from error
            raise
    result = {
        "label": label, "command": command, "returncode": process.returncode,
        "wall_seconds": round(time.monotonic() - started, 3), "stop_reason": stop_reason,
        "peak_rss_bytes_kernel": usage.ru_maxrss * 1024,
        "kernel_rusage_scope": "reaped entry child and any descendants it waited for; not an aggregate process-group peak",
        "peak_process_group_rss_bytes_sampled": peak_sampled, "rss_sampling_interval_seconds": .25,
        "application_mode": execution["mode"],
        "cpu_user_seconds": usage.ru_utime, "cpu_system_seconds": usage.ru_stime,
        "cpu_affinity_threads_maximum": 6, "torch_intraop_threads": 6, "torch_seed": 731,
        "timeout_seconds": TIMEOUT_SECONDS, "rss_budget_bytes": RSS_BUDGET_BYTES,
        "deadline_terminate_at_seconds": TERMINATE_AT_SECONDS,
        "deadline_hard_kill_at_seconds": HARD_KILL_AT_SECONDS,
        "supervisor_nice": os.getpriority(os.PRIO_PROCESS, 0),
        "child_priority": "inherited from supervisor",
        "memory_guard_note": "RSS watchdog is sampled, not a kernel hard memory cgroup; overshoot between samples is possible.",
        "report_path": str(report_path),
    }
    write_json(directory / "resource-report.json", result)
    if stop_reason or process.returncode:
        raise RuntimeError(f"{label} stopped/failed; preserve evidence at {directory}")
    report = json.loads(report_path.read_text())
    if report.get("status") != "passed" or report.get("frozen") is not execution["frozen"]:
        raise RuntimeError(f"{label} did not pass the existing speech acceptance entry point")
    audio = Path(report["audio"])
    if not audio.resolve().is_relative_to(directory.resolve()) or audio.stat().st_size > MAX_INDIVIDUAL_FILE_BYTES:
        raise RuntimeError("Speech output escaped its isolated bounded directory")
    with wave.open(str(audio), "rb") as sound:
        channels, width, rate, frames = sound.getnchannels(), sound.getsampwidth(), sound.getframerate(), sound.getnframes()
        if channels != 1 or width != 2 or not 0 < frames / rate <= 30:
            raise RuntimeError("Speech WAV must be mono PCM16 and at most 30 seconds")
        data = sound.readframes(frames)
    if len(data) != frames * channels * width:
        raise RuntimeError("Speech WAV payload is truncated")
    samples = [value[0] / 32768 for value in struct.iter_unpack("<h", data)]
    rms = math.sqrt(sum(value * value for value in samples) / len(samples))
    if rms <= 1e-5:
        raise RuntimeError("Speech WAV is silent")
    sidecar = json.loads(audio.with_suffix(".json").read_text())
    if (sidecar.get("device_used") != "cpu" or sidecar.get("engine") != "chatterbox"
            or sidecar.get("model") != "english" or sidecar.get("text") != request["text"]
            or sidecar.get("original_text") != request["text"]
            or sidecar.get("prepared_text") != request["prepared_text"]
            or sidecar.get("voice_id") != request["voice_id"]
            or sidecar.get("voice_path") != request["voice_path"]
            or sidecar.get("profile") != request["profile"]
            or sidecar.get("render_scope") != "full_document"
            or sidecar.get("effective_settings") != EXPECTED_SETTINGS
            or sidecar.get("generation_kwargs") != {"temperature": .8, "exaggeration": .5, "cfg_weight": .5}):
        raise RuntimeError("Speech sidecar identity/text/effective settings differ from the matched request")
    expected_plan = [{"kind": "speech", "text": request["prepared_text"], "pause_ms": 0,
                      "rate": 1., "volume": 1., "emphasis": False}]
    if sidecar.get("render_plan") != expected_plan:
        raise RuntimeError("Render plan differs from the one neutral reviewed passage")
    result.update(audio=str(audio), metadata=str(audio.with_suffix(".json")),
                  sample_rate=rate, frames=frames, duration_seconds=frames / rate,
                  rms=rms, peak=max(abs(value) for value in samples),
                  clipped_samples=sum(abs(value) >= 32767 / 32768 for value in samples),
                  wav_sha256=hash_file(audio), pcm_sha256=hashlib.sha256(data).hexdigest(),
                  application_frozen=report["frozen"],
                  software_acceptance="passed", listening_acceptance="not evaluated")
    write_json(directory / "resource-report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-after-root-confirmation", action="store_true",
                        help="Use only after explicit Broadcast/resource confirmation; opens models/audio and starts CPU synthesis")
    parser.add_argument("--expected-commit", default=PLANNED_COMMIT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frozen-executable", type=Path, help="Exact packaged application to qualify; requires its approved SHA256 pin")
    mode.add_argument("--source", action="store_true", help="Explicit fallback: qualify source rather than the packaged application")
    parser.add_argument("--expected-executable-sha256")
    parser.add_argument("--owned-source-report", type=Path, help="Passing complete source/package comparison report for this frozen candidate")
    parser.add_argument("--owned-source-proof", type=Path, help="Root-approved provenance binding source checks to exact executable SHA, package path and source commit")
    args = parser.parse_args()
    plan = {
        "candidate": str(CANDIDATE), "planned_commit": args.expected_commit, "python": str(PYTHON),
        "application_mode": "frozen" if args.frozen_executable else "source" if args.source else "unselected; prefer pinned frozen executable",
        "planned_frozen_executable": str(PLANNED_FROZEN),
        "selected_frozen_executable": str(args.frozen_executable) if args.frozen_executable else None,
        "expected_executable_sha256": args.expected_executable_sha256,
        "profiles": ["custom", "clear_narration"], "torch_seed": 731, "cpu_threads": 6,
        "per_run_timeout_seconds": TIMEOUT_SECONDS, "hashing_timeout_seconds": HASH_TIMEOUT_SECONDS,
        "deadline_terminate_at_seconds": TERMINATE_AT_SECONDS,
        "deadline_hard_kill_at_seconds": HARD_KILL_AT_SECONDS,
        "rss_budget_gib": 12, "free_disk_reserve_gib": 20,
        "minimum_available_system_memory_gib_before_run": 14,
        "model_root": json.loads((PLAN / "model-identity-expected.json").read_text())["existing_model_root"],
        "reference_path": template("baseline")["voice_path"],
        "interpretation": "Matched effective settings; consistency regression check, not demonstrated audio quality improvement.",
        "status": "prepared only; no model/audio contents opened and no inference started",
    }
    if not args.execute_after_root_confirmation:
        print(json.dumps(plan, indent=2))
        return
    plan["status"] = "execution explicitly requested after root resource confirmation"
    assert_frozen(args.expected_commit)
    if shutil.disk_usage(PLAN).free < FREE_RESERVE_BYTES:
        raise RuntimeError("20 GiB free disk reserve unavailable")
    if memory_available() < MIN_AVAILABLE_BEFORE_RUN_BYTES:
        raise RuntimeError("At least 14 GiB available system memory is required before asset verification")
    run_root = PLAN / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    run_root.mkdir(parents=True, exist_ok=False)
    write_json(run_root / "plan.json", plan)
    env, paths, model_link = isolated_environment(run_root / "state")
    write_json(run_root / "isolation.json", {"environment": {key: env[key] for key in [*paths,
        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]},
        "model_symlink": str(model_link), "model_target": str(model_link.resolve()), "weights_copied": False})
    try:
        execution = qualify_execution(args)
        write_json(run_root / "execution-identity.json", execution)
        assets = verify_assets()
        write_json(run_root / "assets-verified.json", assets)
        versions = ({name: importlib.metadata.version(name) for name in
                    ("torch", "torchaudio", "chatterbox-tts", "resemble-perth", "numpy", "soundfile", "transformers")}
                    if execution["mode"] == "source" else {})
        write_json(run_root / "runtime.json", {"supervisor_python": sys.version, "supervisor_executable": sys.executable,
                   "application_execution": execution, "source_runtime_packages": versions,
                   "device": "cpu", "hardware_acceleration_claim": "none"})
        results = []
        for label in ("baseline", "clear"):
            assert_frozen(args.expected_commit)
            ensure_execution_unchanged(execution)
            results.append(run_one(label, run_root, env, execution))
        ensure_execution_unchanged(execution)
        for item in assets["files"]:
            current = (Path(assets["existing_model_root"]) / item["name"]).stat()
            if (current.st_size, current.st_mtime_ns) != (item["size_bytes"], item["mtime_ns"]):
                raise RuntimeError("Original model metadata changed during comparison")
        ref = assets["reference"]
        current = Path(ref["path"]).stat()
        if (current.st_size, current.st_mtime_ns) != (ref["size_bytes"], ref["mtime_ns"]):
            raise RuntimeError("Original reference metadata changed during comparison")
        write_json(run_root / "comparison.json", {"status": "software checks passed",
                   "results": results, "identical_pcm": results[0]["pcm_sha256"] == results[1]["pcm_sha256"],
                   "interpretation": plan["interpretation"], "listening_acceptance": "not evaluated",
                   "listen_for": ["omissions/repeats", "pronunciation", "intelligibility", "pacing", "voice identity", "unwanted effects"]})
        print(json.dumps({"status": "software checks passed", "evidence": str(run_root),
                          "listening_acceptance": "not evaluated"}, indent=2))
    except BaseException as error:
        write_json(run_root / "comparison-failed.json", {"status": "failed", "error": str(error),
                   "evidence": str(run_root), "listening_acceptance": "not evaluated"})
        raise


if __name__ == "__main__":
    main()
