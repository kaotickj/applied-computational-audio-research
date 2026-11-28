import os
import signal
import time

CRITICAL = {
    "edge": 110.0,
    "junction": 110.0,
    "mem": 108.0,
}

def evaluate(temperatures):
    margin = min(
        CRITICAL[sensor] - temperatures[sensor]
        for sensor in CRITICAL
    )

    breached = [
        sensor for sensor in CRITICAL
        if temperatures[sensor] >= CRITICAL[sensor]
    ]

    if breached:
        return "kill", 0.0, breached

    if margin <= 2:
        return "monitor", 0.05, []

    if margin <= 10:
        return "monitor", 0.10, []

    return "monitor", 0.25, []


def monitor(process, read_temperatures, record):
    started = time.monotonic()

    while process.poll() is None:
        temperatures = read_temperatures()
        action, interval, breached = evaluate(temperatures)

        record({
            "elapsed_seconds": time.monotonic() - started,
            "temperatures": temperatures,
            "action": action,
            "poll_interval_seconds": interval,
            "breached_sensors": breached,
        })

        if action == "kill":
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)

            return {
                "termination": "thermal_hard_kill",
                "returncode": process.returncode,
                "breached_sensors": breached,
            }

        time.sleep(interval)

    return {
        "termination": "normal",
        "returncode": process.returncode,
    }
