#!/usr/bin/env python3
"""Fixed four-case evidence wrapper; default is plan-only, never inference."""
import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


watch = load_module("fixed_reviewed_watchdog", ROOT / "_reviewed_watchdog.py")
PLAN = json.loads((ROOT / "private-provenance/experiment-plan.json").read_text())
CHECKPOINT = datetime.fromisoformat(PLAN["checkpoint_utc"])
MIN_JOB_WINDOW = 310  # 300-second cap plus validation/checkpoint margin


def utc_now():
    return datetime.now(timezone.utc)


def fits_job(now=None):
    return (CHECKPOINT - (now or utc_now())).total_seconds() >= MIN_JOB_WINDOW


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".next")
    temporary.write_text(json.dumps(value, indent=2) + "\n"); os.replace(temporary, path)


def requests():
    result = {}
    expected = [("builtin_A", "builtin", .5), ("mama_B", "mama_mire", .3),
                ("builtin_B", "builtin", .3), ("mama_A", "mama_mire", .5)]
    if [(j["job_id"], j["voice_key"], j["cfg_weight"]) for j in PLAN["jobs"]] != expected:
        raise RuntimeError("Fixed four-case order/identity changed")
    mama = json.loads((ROOT / "baseline-custom.json").read_text())
    for job in PLAN["jobs"]:
        req = json.loads((ROOT / job["request_template"]).read_text())
        wanted = dict(mama, profile="custom", cfg_weight=job["cfg_weight"])
        if job["voice_key"] == "builtin": wanted.update(voice_id="", voice_path="")
        wanted["output_path"] = req["output_path"]
        if req != wanted or req["text"] != PLAN["text"] or len(req["text"]) != 138:
            raise RuntimeError("Case contains an unauthorized text/control/reference change")
        result[job["job_id"]] = req
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--root-confirms-broadcast-comparison-exited", action="store_true")
    args = parser.parse_args()
    fixed = requests()
    if not args.execute:
        print(json.dumps({"status": "prepared only", "jobs": 4, "voices": 2,
            "changed_control_only": "CFG .5 versus .3", "checkpoint_utc": PLAN["checkpoint_utc"],
            "deadline_utc": PLAN["deadline_utc"], "model_or_audio_or_executable_read": False}, indent=2))
        return
    if not args.root_confirms_broadcast_comparison_exited:
        raise RuntimeError("Root's explicit later-window Broadcast exit/resource confirmation is required")
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError("Invoke supervisor with nice -n 10")
    lock = (ROOT / ".execution.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run = ROOT / "runs" / (utc_now().strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    state = {"schema_version": 1, "completion": False, "phase": "preflight", "cleanup_hold": False,
        "resource_gate_retained": True, "supervisor_pid": os.getpid(), "active_process_groups": [],
        "checkpoint_utc": PLAN["checkpoint_utc"], "deadline_utc": PLAN["deadline_utc"],
        "run_root": str(run), "jobs": {j["job_id"]: {"status": "pending", "request_template": str(ROOT/j["request_template"])} for j in PLAN["jobs"]}}

    def save():
        state["updated_at_utc"] = utc_now().isoformat()
        atomic_json(run / "checkpoint.json", state)
        atomic_json(run / "active-state.json", {key: state[key] for key in
            ("updated_at_utc", "phase", "supervisor_pid", "active_process_groups", "resource_gate_retained", "cleanup_hold")})

    def defer(reason):
        state.update(phase="checkpoint", stop_reason=reason, resource_gate_retained=state["cleanup_hold"])
        for item in state["jobs"].values():
            if item["status"] == "pending": item.update(status="deferred", stop_reason=reason)
        save()

    save()
    if not fits_job():
        defer("Insufficient time for another 300-second job plus checkpoint margin")
        print(json.dumps({"status": "deferred", "checkpoint": str(run/"checkpoint.json")})); return
    # Prevent an accidental second four-render invocation. Recovery/retry needs
    # root to inspect this evidence and explicitly resolve the reservation.
    with (ROOT / ".execution-reservation.json").open("x") as reservation:
        json.dump({"run_root": str(run), "supervisor_pid": os.getpid(), "jobs_authorized": 4}, reservation)
    budget = load_module("existing_setup_budget_guard", ROOT.parents[1]/"voice-studio-build-env/budget_download.py")
    try:
        watch.assert_frozen(watch.PLANNED_COMMIT)
        budget.guard(extra=20*1024**2, full=True)
        if watch.memory_available() < watch.MIN_AVAILABLE_BEFORE_RUN_BYTES:
            raise RuntimeError("14 GiB available memory preflight failed")
        proof = json.loads((ROOT / "frozen-acceptance-provenance.json").read_text())
        execution = watch.qualify_execution(SimpleNamespace(source=False,
            frozen_executable=Path(proof["executable_path"]), expected_executable_sha256=proof["executable_sha256"],
            expected_commit=watch.PLANNED_COMMIT, owned_source_report=None, owned_source_proof=None))
        watch.write_json(run/"execution-identity.json", execution)
        if not fits_job(): defer("Deadline after executable verification"); return
        assets = watch.verify_assets(); watch.write_json(run/"assets-verified.json", assets)
        env, paths, link = watch.isolated_environment(run/"state")
        watch.write_json(run/"isolation.json", {"environment": {k: env[k] for k in paths},
            "model_symlink": str(link), "model_target": str(link.resolve()), "weights_copied": False})
        last_disk = [time.monotonic()]
        for job in PLAN["jobs"]:
            if not fits_job(): defer("Remaining deadline cannot fit another full bounded job"); break
            watch.assert_frozen(watch.PLANNED_COMMIT); watch.ensure_execution_unchanged(execution)
            budget.guard(extra=20*1024**2, full=True)
            if not fits_job(): defer("Remaining deadline after capacity check cannot fit another job"); break
            job_id = job["job_id"]; item = state["jobs"][job_id]
            item.update(status="launching", request=str(run/job_id/"request.json"),
                        resource_report=str(run/job_id/"resource-report.json"), speech_report=str(run/job_id/"speech-report.json"))
            state.update(phase="launching", active_process_groups=[], resource_gate_retained=True); save()

            def started(pid, directory, command):
                item.update(status="running", pid=pid, process_group=pid, command=command, started_at_utc=utc_now().isoformat())
                state.update(phase="running", active_process_groups=[pid]); save()

            def drained():
                state.update(phase="validating", active_process_groups=[]); item["process_group_drained"] = True; save()

            def poll():
                if utc_now() >= CHECKPOINT - timedelta(seconds=5):
                    return "Absolute 17:58 UTC checkpoint: stop process group before reporting"
                if time.monotonic() - last_disk[0] >= 10:
                    last_disk[0] = time.monotonic()
                    try: budget.guard(full=True)
                    except Exception as error: return "Retained setup/disk guard: " + str(error)
                    save()
                return None

            try:
                result = watch.run_one(job_id, run, env, execution, request=fixed[job_id],
                                       on_started=started, on_drained=drained, on_poll=poll)
                item.update(status="completed", audio=result["audio"], metadata=result["metadata"],
                            returncode=result["returncode"], stop_reason=result["stop_reason"])
                save()
            except BaseException as error:
                item.update(status="failed", stop_reason=str(error))
                cleanup = run/job_id/"emergency-cleanup.json"
                if cleanup.exists():
                    state["cleanup_hold"] = json.loads(cleanup.read_text()).get("resource_gate_retained", True)
                    if not state["cleanup_hold"]: state["active_process_groups"] = []
                elif state["active_process_groups"]: state["cleanup_hold"] = True
                raise
        state["completion"] = all(item["status"] == "completed" for item in state["jobs"].values())
        state.update(phase="completed" if state["completion"] else "checkpoint", resource_gate_retained=state["cleanup_hold"])
        save(); budget.guard(full=True)
    except BaseException as error:
        state.update(phase="failed", error=str(error), resource_gate_retained=state["cleanup_hold"] or bool(state["active_process_groups"]))
        for item in state["jobs"].values():
            if item["status"] == "pending": item.update(status="deferred", stop_reason="Stopped after failure; no automatic retry")
        save(); raise
    finally:
        save()
    print(json.dumps({"status": state["phase"], "completion": state["completion"],
        "cleanup_hold": state["cleanup_hold"], "checkpoint": str(run/"checkpoint.json")}, indent=2))


if __name__ == "__main__":
    main()
