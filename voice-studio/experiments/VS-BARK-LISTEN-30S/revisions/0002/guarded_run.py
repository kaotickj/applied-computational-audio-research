"""Wait for the existing research controller. Admit at most one synthesis worker."""
import json
from pathlib import Path
import subprocess
import sys
import time


def run(guard, worker, evidence, wait_seconds=1800, poll_seconds=15):
    deadline = time.monotonic() + wait_seconds
    root = evidence / "private-controller"
    for attempt in range(1, 10000):
        attempt_dir = root / f"admission-{attempt}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        result = subprocess.run([sys.executable, str(guard), "--evidence-root", str(attempt_dir),
                                 "--timeout", "1800", "--", *worker])
        summaries = list(attempt_dir.glob("gpu-run-*/summary.json"))
        if len(summaries) != 1:
            raise RuntimeError("Missing or ambiguous controller summary. Inspect private evidence.")
        record = json.loads(summaries[0].read_text())
        busy = (result.returncode == 1 and record.get("outcome") == "gpu_lock_busy"
                and record.get("lock_acquired") is False and record.get("cleanup_verified") is True
                and record.get("pid") is None and record.get("samples") == 0
                and record.get("returncode") is None)
        if busy and time.monotonic() < deadline:
            time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))
            continue
        if busy:
            outcome = "blocked"
        elif result.returncode == 0 and record.get("outcome") == "completed" and record.get("returncode") == 0 and record.get("cleanup_verified") is True:
            outcome = "executed"
        else:
            outcome = "failed"
        # Only enumerated, publication-safe outcome data leaves the private controller log.
        reason = "gpu_lock_busy" if busy else ("completed" if outcome == "executed" else "controller_or_worker_failed")
        (evidence / "admission.json").write_text(json.dumps(dict(scientific_status=outcome,
            admission_attempts=attempt, reason=reason, worker_started=record.get("pid") is not None)) + "\n")
        print("Controller disposition:", reason, flush=True)
        return 1 if outcome == "failed" else 0
    raise RuntimeError("Admission loop exhausted")


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), sys.argv[2:], Path.cwd()))
