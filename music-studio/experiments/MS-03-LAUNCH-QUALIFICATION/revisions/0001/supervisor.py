import os
import signal
import fcntl
import time
import subprocess
from pathlib import Path

def live_group_members(group):
    members = []

    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue

        try:
            fields = (entry / "stat").read_text().rsplit(
                ")", 1
            )[1].split()

            if int(fields[2]) == group and fields[0] != "Z":
                members.append(int(entry.name))

        except (OSError, ValueError, IndexError):
            continue

    return members

def terminate_group(group):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not live_group_members(group):
            break

        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            pass

        deadline = time.monotonic() + 2

        while time.monotonic() < deadline:
            if not live_group_members(group):
                break
            time.sleep(0.05)

    return live_group_members(group)

def execute(lock_path, argv, logdir, timeout):
    logdir = Path(logdir)
    logdir.mkdir(parents=True, exist_ok=False)

    # Never create, truncate or replace the shared lock.
    with Path(lock_path).open("rb") as lease:
        try:
            fcntl.flock(
                lease.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError:
            return {"status": "busy", "launched": False}

        env = os.environ.copy()
        env["MS03_LEASE_FD"] = str(lease.fileno())

        with (logdir / "stdout.log").open("wb") as stdout, \
             (logdir / "stderr.log").open("wb") as stderr:

            proc = subprocess.Popen(
                argv,
                stdout=stdout,
                stderr=stderr,
                env=env,
                start_new_session=True,
                pass_fds=(lease.fileno(),)
            )

            timed_out = False

            try:
                proc.wait(timeout=timeout)

            except subprocess.TimeoutExpired:
                timed_out = True

            finally:
                remaining = terminate_group(proc.pid)
                proc.wait(timeout=5)

            if remaining:
                raise RuntimeError(
                    f"Process group cleanup incomplete: {remaining}"
                )

            return {
                "status": (
                    "timeout" if timed_out else
                    "completed" if proc.returncode == 0 else
                    "failed"
                ),
                "launched": True,
                "returncode": proc.returncode,
                "group_cleanup_verified": True,
                "timed_out": timed_out
            }
