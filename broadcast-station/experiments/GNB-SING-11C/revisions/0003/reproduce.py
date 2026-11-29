#!/usr/bin/env python3

import argparse
import ctypes as C
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback

from pathlib import Path

OUT = Path.cwd()

LOCK = Path("/run/lock/gnb-ai-gpu.lock")

LIMITS = {
    "edge": 110.0,
    "junction": 110.0,
    "mem": 108.0
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(name, value):
    path = OUT / name
    temporary = path.with_suffix(".tmp")

    with temporary.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())

    temporary.replace(path)

def discover_sensors():
    candidates = []

    for folder in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (folder / "name").read_text().strip() != "amdgpu":
                continue

            sensors = {}

            for label in folder.glob("temp*_label"):
                name = label.read_text().strip().lower()

                if name == "memory":
                    name = "mem"

                if name in LIMITS:
                    sensors[name] = folder / (
                        label.name.replace("_label", "_input")
                    )

            if set(sensors) == set(LIMITS):
                candidates.append(sensors)

        except OSError:
            continue

    require(
        len(candidates) == 1,
        "Cannot uniquely identify Radeon thermal sensors"
    )

    return candidates[0]

def read_temperatures(sensors):
    return {
        name: int(path.read_text()) / 1000
        for name, path in sensors.items()
    }

def monitor(process, temperatures, record):
    paused_at = None

    try:
        while process.poll() is None:
            values = temperatures()

            require(
                set(values) == set(LIMITS)
                and all(
                    math.isfinite(x) and -20 <= x <= 150
                    for x in values.values()
                ),
                "Missing or invalid GPU telemetry"
            )

            margin = min(
                LIMITS[k] - values[k]
                for k in LIMITS
            )

            interval = (
                0.05 if margin <= 2
                else 0.10 if margin <= 10
                else 0.25
            )

            action = "monitor"

            if margin <= 0:
                action = "critical-kill"

            elif paused_at is not None:
                if values["junction"] <= 85:
                    os.killpg(process.pid, signal.SIGCONT)
                    paused_at = None
                    action = "resume"

                elif time.monotonic() - paused_at >= 30:
                    action = "cooling-timeout"

            elif values["junction"] >= 98:
                os.killpg(process.pid, signal.SIGSTOP)
                paused_at = time.monotonic()
                action = "pause"

            record({
                "time": time.time(),
                "temperatures": values,
                "action": action
            })

            if action in ("critical-kill", "cooling-timeout"):
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

                return process.returncode, action

            time.sleep(interval)

        return process.returncode, "process-exited"

    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

def qualify_monitor():
    normal = {
        "edge": 60.0,
        "junction": 65.0,
        "mem": 60.0
    }

    cases = [
        ("normal", [normal], 0),
        (
            "pause-resume",
            [
                normal,
                {**normal, "junction": 98.0},
                {**normal, "junction": 85.0}
            ],
            0
        ),
        (
            "critical",
            [
                normal,
                {**normal, "junction": 110.0}
            ],
            -signal.SIGKILL
        ),
        (
            "paused-critical",
            [
                normal,
                {**normal, "junction": 98.0},
                {**normal, "mem": 108.0}
            ],
            -signal.SIGKILL
        )
    ]

    results = []

    for name, sequence, expected in cases:
        observations = []

        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import time; time.sleep(1.0)"
            ],
            start_new_session=True
        )

        samples = iter(sequence)
        latest = normal

        def get_sample():
            nonlocal latest
            latest = next(samples, latest)
            return latest

        code, reason = monitor(
            child, get_sample, observations.append
        )

        require(
            code == expected,
            f"Controller qualification failed: {name}"
        )

        actions = [
            row["action"] for row in observations
        ]

        if name == "pause-resume":
            require(
                "pause" in actions and "resume" in actions,
                "Pause/resume transitions not observed"
            )

        if name == "paused-critical":
            require(
                "pause" in actions
                and "critical-kill" in actions,
                "Paused emergency handling not verified"
            )

        results.append({
            "case": name,
            "returncode": code,
            "reason": reason,
            "actions": actions,
            "passed": True
        })

    save("controller-tests.json", results)

    return results


class HIPDecoder:

    def __init__(self, torch, np):
        self.torch = torch
        self.np = np
        self.device = torch.device("cuda:0")

        require(
            torch.version.hip is not None,
            "Torch is not ROCm-enabled"
        )

        require(
            torch.cuda.device_count() == 1,
            "GPU identity is not unambiguous"
        )

        torch.cuda.set_device(self.device)

        properties = torch.cuda.get_device_properties(0)

        architecture = getattr(
            properties, "gcnArchName", ""
        )

        require(
            architecture
            and architecture.split(":")[0] == "gfx1102",
            f"Unexpected GPU architecture: {architecture}"
        )

        print(
            "GPU runtime name:", properties.name,
            "architecture:", architecture,
            flush=True
        )

        self.properties = {
            "name": properties.name,
            "architecture": architecture or "not exposed",
            "total_memory_bytes": properties.total_memory,
            "torch": torch.__version__,
            "hip": torch.version.hip
        }

        runtime = (
            Path(torch.__file__).resolve().parent
            / "lib/libamdhip64.so"
        )

        if not runtime.is_file():
            matches = sorted(
                runtime.parent.glob("libamdhip64.so*")
            )

            require(
                bool(matches),
                "Existing HIP runtime library not located"
            )

            runtime = matches[0]

        self.lib = C.CDLL(str(runtime))

        P = C.c_void_p
        I = C.c_int
        U = C.c_uint

        def bind(name, args):
            function = getattr(self.lib, name)
            function.argtypes = args
            function.restype = I
            return function

        pci_address = bind(
            "hipDeviceGetPCIBusId",
            [C.c_void_p, I, I]
        )

        buffer = C.create_string_buffer(64)

        self.check(pci_address(
            buffer, len(buffer), 0
        ))

        address = buffer.value.decode().lower()

        pci_root = Path("/sys/bus/pci/devices")

        matches = [
            p for p in pci_root.iterdir()
            if p.name.lower() == address
            or (
                len(address.split(":")) == 2
                and p.name.lower().endswith(":" + address)
            )
        ]

        require(
            len(matches) == 1,
            f"Cannot resolve HIP PCI identity: {address}"
        )

        pci_device = matches[0].resolve(strict=True)

        vendor = (
            pci_device / "vendor"
        ).read_text().strip().lower()

        device_id = (
            pci_device / "device"
        ).read_text().strip().lower()

        require(
            vendor == "0x1002",
            "HIP device is not an AMD PCI device"
        )

        sensors = discover_sensors()

        require(
            all(
                pci_device in sensor.resolve().parents
                for sensor in sensors.values()
            ),
            "GPU and monitored thermal sensors differ"
        )

        self.properties.update({
            "pci_address": matches[0].name,
            "pci_vendor": vendor,
            "pci_device": device_id,
            "thermal_device_identity_verified": True,
            "marketing_name_required": False
        })

        print(
            "VERIFIED GPU HARDWARE IDENTITY",
            json.dumps(self.properties),
            flush=True
        )

        self.module_load = bind(
            "hipModuleLoad", [C.POINTER(P), C.c_char_p]
        )

        self.module_get_function = bind(
            "hipModuleGetFunction",
            [C.POINTER(P), P, C.c_char_p]
        )

        self.module_unload = bind(
            "hipModuleUnload", [P]
        )

        self.launch = bind(
            "hipModuleLaunchKernel",
            [
                P, U, U, U,
                U, U, U,
                U, P,
                C.POINTER(P), C.POINTER(P)
            ]
        )

        self.synchronize = bind(
            "hipDeviceSynchronize", []
        )

        self.module = P()
        self.kernel = P()

        self.check(self.module_load(
            C.byref(self.module),
            os.fsencode(OUT / "exact_decode.hsaco")
        ))

        self.check(self.module_get_function(
            C.byref(self.kernel),
            self.module,
            b"exact_advance"
        ))

    def check(self, code):
        require(code == 0, f"HIP runtime error: {code}")

    def close(self):
        if self.module:
            self.check(self.module_unload(self.module))
            self.module = None

    def decode(self, graph, emissions):
        np = self.np
        torch = self.torch

        started = time.perf_counter()

        if not emissions:
            return None, {}

        states = graph["states"]
        count = len(states)
        slots = 2 * count
        frames = len(emissions)

        labels = sorted({
            state["phone"] for state in states
        })

        label_map = {
            label: i for i, label in enumerate(labels)
        }

        incoming = [[] for _ in states]
        outgoing = [[] for _ in states]

        for source, destinations in graph["successors"].items():
            source = int(source)

            outgoing[source] = sorted(
                set(destinations)
            )

            require(
                len(outgoing[source]) == len(destinations),
                "Duplicate graph edges"
            )

            for destination in outgoing[source]:
                incoming[destination].append(source)

        def csr(rows):
            offsets = [0]
            values = []

            for row in rows:
                values.extend(row)
                offsets.append(len(values))

            return (
                np.array(offsets, dtype=np.int32),
                np.array(values, dtype=np.int32)
            )

        inc_offsets, inc_states = csr(incoming)
        out_offsets, out_states = csr(outgoing)

        dense = np.array([
            [
                frame.get(label, -math.inf)
                for label in labels
            ]
            for frame in emissions
        ], dtype=np.float64)

        scores = np.full(
            2 * slots, -np.inf,
            dtype=np.float64
        )

        ranks = np.full(
            2 * slots, -1,
            dtype=np.int32
        )

        active = 0

        for state in sorted(graph["starts"]):
            value = dense[
                0, label_map[states[state]["phone"]]
            ]

            if np.isfinite(value):
                scores[2 * state] = value
                ranks[2 * state] = active
                active += 1

        if not active:
            return None, {}

        def device(array):
            return torch.from_numpy(
                np.ascontiguousarray(array)
            ).to(self.device)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        arrays = [
            device(dense),
            device(np.array([
                label_map[s["phone"]]
                for s in states
            ], dtype=np.int32)),
            device(inc_offsets),
            device(inc_states),
            device(out_offsets),
            device(out_states),
            device(scores),
            device(ranks),
            torch.full(
                (frames, slots), -1,
                dtype=torch.int32,
                device=self.device
            )
        ]

        torch.cuda.synchronize()

        threads = 256
        shared_bytes = (slots + threads) * 4

        launch_count = 0

        kernel_started = time.perf_counter()

        # Each launch preserves rolling state across
        # consecutive frame ranges. No frames are discarded.
        for begin in range(1, frames, 2048):
            end = min(begin + 2048, frames)

            arguments = [
                C.c_void_p(x.data_ptr())
                for x in arrays
            ] + [
                C.c_int(count),
                C.c_int(len(labels)),
                C.c_int(begin),
                C.c_int(end)
            ]

            pointer_array = (
                C.c_void_p * len(arguments)
            )(*[
                C.cast(C.byref(x), C.c_void_p).value
                for x in arguments
            ])

            self.check(self.launch(
                self.kernel,
                1, 1, 1,
                threads, 1, 1,
                shared_bytes,
                None,
                pointer_array,
                None
            ))

            self.check(self.synchronize())

            launch_count += 1

        kernel_seconds = (
            time.perf_counter() - kernel_started
        )

        final_scores = arrays[6].cpu().numpy()
        final_ranks = arrays[7].cpu().numpy()

        base = ((frames - 1) & 1) * slots

        finalists = []

        for state in graph["ends"]:
            for slot in (2 * state, 2 * state + 1):
                score = float(final_scores[base + slot])
                rank = int(final_ranks[base + slot])

                if math.isfinite(score):
                    require(rank >= 0, "Invalid final rank")
                    finalists.append((score, rank, slot))

        finalists.sort(
            key=lambda x: (-x[0], x[1])
        )

        metrics = {
            "kernel_seconds": kernel_seconds,
            "kernel_launches": launch_count,
            "frames": frames,
            "states": count,
            "backpointer_bytes": frames * slots * 4,
            "peak_torch_allocated_bytes":
                torch.cuda.max_memory_allocated(),
            "peak_torch_reserved_bytes":
                torch.cuda.max_memory_reserved()
        }

        if not finalists:
            metrics["elapsed_seconds"] = (
                time.perf_counter() - started
            )

            return None, metrics

        pointers = arrays[8].cpu().numpy()

        def traceback_path(slot):
            path = []

            for frame in range(frames - 1, -1, -1):
                require(
                    0 <= slot < slots,
                    "Broken GPU backpointer"
                )

                path.append(slot // 2)

                if frame:
                    slot = int(pointers[frame, slot])

            return tuple(reversed(path))

        score, _, slot = finalists[0]

        second = finalists[1] if len(finalists) > 1 else None

        result = {
            "score": score,
            "path": traceback_path(slot),
            "runner_up_score":
                second[0] if second else None,
            "runner_up_path":
                traceback_path(second[2]) if second else None,
            "score_margin":
                score - second[0] if second else None
        }

        metrics["elapsed_seconds"] = (
            time.perf_counter() - started
        )

        return result, metrics


def same_result(candidate, reference):
    if candidate is None or reference is None:
        return candidate is None and reference is None

    for field in (
        "score",
        "runner_up_score",
        "score_margin"
    ):
        if candidate[field] != reference[field]:
            return False

    for field in ("path", "runner_up_path"):
        left, right = candidate[field], reference[field]

        if left is None or right is None:
            if left is not None or right is not None:
                return False

        elif tuple(left) != tuple(right):
            return False

    return True


def gpu_worker(args):
    import numpy as np
    import torch
    import reference

    report = read(OUT / "results.json")

    decoder = HIPDecoder(torch, np)

    report["gpu_runtime_initialized"] = True
    report["runtime"] = decoder.properties

    save("results.json", report)

    started = time.perf_counter()

    try:
        baseline, compact, adapter, vocab, activity_fn, assignments = (
            reference.prepare(args.research_root, args.model)
        )

        cases = (
            baseline.named_fixtures()
            + list(baseline.randomized_fixtures())
        )

        require(
            len(cases) == 114,
            "Unexpected controlled fixture count"
        )

        for case in cases:
            graph = baseline.build_graph(case["words"])
            emissions = case["emissions"]

            expected = compact.decode_compact(
                graph, emissions
            )

            report["gpu_used"] = True
            save("results.json", report)

            actual, metrics = decoder.decode(
                graph, emissions
            )

            passed = same_result(actual, expected)

            report["controlled"].append({
                "name": case["name"],
                "exact_match": passed,
                "feasible": actual is not None,
                "metrics": metrics
            })

            save("results.json", report)

            require(
                passed,
                f"Controlled equivalence failure: {case['name']}"
            )

        print("114/114 CONTROLLED FIXTURES MATCH", flush=True)

        journal = (
            args.research_root
            / "experiment-journals"
            / "broadcast-station--GNB-SING-11B--3"
        )

        final = read(journal / "finalization.json")

        require(
            final["academic"] == "verified"
            and final["commit"] ==
                "d98b1425faa8e9162518d95e35a4992e32355556",
            "CPU parent receipt mismatch"
        )

        frozen_results = journal / "package/results.json"

        require(
            sha(frozen_results) ==
                "9a1387da95055633fd0bf5a159e6a4c9d4c4ac2ab226c4e3b717c270594e6439",
            "CPU baseline results checksum mismatch"
        )

        cpu_results = read(frozen_results)

        cpu_index = {
            row["recording_id"]: row["conditions"]
            for row in cpu_results["recordings"]
        }

        (OUT / "private-gpu-paths").mkdir()

        for item in assignments:
            rid = item["recording_id"]
            graph = item["graph"]
            count = len(item["words"])

            mix, labels = reference.load_emissions(
                item["mix"], adapter, vocab
            )

            stem, stem_labels = reference.load_emissions(
                item["stem"], adapter, vocab
            )

            require(
                labels == stem_labels
                and mix.shape == stem.shape,
                "Acoustic cache mismatch"
            )

            audio = reference.verified(
                item["stem"]["audio_path"],
                item["stem"]["audio_sha256"]
            )

            activity, _ = activity_fn(
                audio, len(stem), reference.DT
            )

            active_labels = sorted({
                state["phone"]
                for state in graph["states"]
            })

            for name, matrix, assisted in (
                ("A", mix, False),
                ("B", stem, False),
                ("C", mix, True),
                ("D", stem, True)
            ):
                identity = f"{rid}-{name}"

                print(
                    "GPU DECODING", identity,
                    flush=True
                )

                cpu_row = cpu_index[rid][name]

                raw = (
                    args.cpu_reference
                    / "private-raw-paths"
                    / f"{identity}.json"
                )

                require(
                    sha(raw) ==
                    cpu_row["numerical_verification"][
                        "raw_path_sha256"
                    ],
                    "Frozen CPU raw path hash mismatch"
                )

                expected = read(raw)

                require(
                    expected["graph"] ==
                        json.loads(json.dumps(graph)),
                    "CPU reference graph mismatch"
                )

                emissions = [
                    {
                        label: float(
                            matrix[t, labels[label]]
                            + (
                                activity[
                                    t,
                                    0 if label == "sp" else 1
                                ]
                                if assisted else 0.0
                            )
                        )
                        for label in active_labels
                    }
                    for t in range(len(matrix))
                ]

                actual, metrics = decoder.decode(
                    graph, emissions
                )

                # Preserve candidate evidence before validation.
                filename = (
                    f"private-gpu-paths/{identity}.json"
                )

                save(filename, {
                    "identity": identity,
                    "result": actual,
                    "metrics": metrics
                })

                matched = same_result(
                    actual, expected["result"]
                )

                row = {
                    "identity": identity,
                    "exact_match": matched,
                    "metrics": metrics,
                    "cpu_reference_seconds":
                        cpu_row["elapsed_seconds"],
                    "raw_gpu_path_sha256":
                        sha(OUT / filename)
                }

                report["natural"].append(row)

                save("results.json", report)

                require(
                    matched,
                    f"Natural path equivalence failed: {identity}"
                )

                for path_key, score_key in (
                    ("path", "score"),
                    ("runner_up_path", "runner_up_score")
                ):
                    baseline.inspect_path(
                        graph, actual[path_key], count
                    )

                    check = reference.verify_natural_score(
                        graph,
                        emissions,
                        actual[path_key],
                        actual[score_key]
                    )

                    require(
                        check["sequential_exact_match"]
                        and check["high_precision_bound_pass"],
                        "GPU numerical verification failed"
                    )

                row["numerical_verification_passed"] = True

                row["cpu_to_gpu_decode_ratio"] = (
                    cpu_row["elapsed_seconds"]
                    / metrics["elapsed_seconds"]
                )

                save("results.json", report)

                print(
                    identity,
                    "EXACT MATCH",
                    f"GPU={metrics['elapsed_seconds']:.3f}s",
                    f"CPU={cpu_row['elapsed_seconds']:.3f}s",
                    flush=True
                )

                del emissions

        require(
            len(report["natural"]) == 24,
            "Incomplete natural qualification"
        )

        report.update({
            "complete": True,
            "controlled_exact_matches": 114,
            "natural_exact_matches": 24,
            "numerical_checks_passed": 48,
            "gpu_decode_seconds": sum(
                row["metrics"]["elapsed_seconds"]
                for row in report["natural"]
            ),
            "gpu_kernel_seconds": sum(
                row["metrics"]["kernel_seconds"]
                for row in report["natural"]
            ),
            "cpu_reference_seconds": sum(
                row["cpu_reference_seconds"]
                for row in report["natural"]
            ),
            "worker_elapsed_seconds":
                time.perf_counter() - started
        })

        report["cpu_to_gpu_decode_ratio"] = (
            report["cpu_reference_seconds"]
            / report["gpu_decode_seconds"]
        )

        save("results.json", report)

    finally:
        decoder.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--research-root", required=True, type=Path
    )

    parser.add_argument(
        "--model", required=True, type=Path
    )

    parser.add_argument(
        "--cpu-reference", required=True, type=Path
    )

    parser.add_argument(
        "--gpu-worker", action="store_true"
    )

    args = parser.parse_args()

    if args.gpu_worker:
        try:
            gpu_worker(args)
        except BaseException as exc:
            (OUT / "private-worker-errors.log").write_text(
                traceback.format_exc()
            )

            report = read(OUT / "results.json")

            report["worker_error_type"] = type(exc).__name__

            save("results.json", report)

            raise

        return

    started = time.perf_counter()

    report = {
        "experiment": "GNB-SING-11C",
        "revision": 3,
        "complete": False,
        "gpu_used": False,
        "controlled": [],
        "natural": [],
        "new_inference": False,
        "new_separation": False,
        "absolute_timing_validation": False,
        "accuracy_objective_percent": 98,
        "production_changes": False,
        "protected_holdouts_accessed": False,
        "ai_assistance": "ChatGPT"
    }

    save("results.json", report)

    try:
        # Current documented GPU policy only.
        master = (
            Path.home() / "AgentShared/AGENTS.md"
        ).read_text()

        require(
            "98°C" in master and "85°C" in master,
            "Current GPU policy requires reconciliation"
        )

        tests = qualify_monitor()

        require(
            all(row["passed"] for row in tests),
            "Controller qualification incomplete"
        )

        sensors = discover_sensors()

        temperatures = read_temperatures(sensors)

        require(
            all(
                -20 <= temperatures[k] < LIMITS[k]
                for k in LIMITS
            ),
            "GPU telemetry preflight failed"
        )

        require(
            LOCK.is_file(),
            "Existing shared GPU lock missing"
        )

        with LOCK.open("r+") as lease:
            print("ACQUIRING SHARED GPU LEASE", flush=True)

            fcntl.flock(lease, fcntl.LOCK_EX)

            print("GPU LEASE ACQUIRED", flush=True)

            child = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--gpu-worker"
                ],
                start_new_session=True,
                pass_fds=(lease.fileno(),)
            )

            with (OUT / "private-thermal.jsonl").open("a") as log:

                def record(sample):
                    log.write(json.dumps(sample) + "\n")
                    log.flush()

                code, reason = monitor(
                    child,
                    lambda: read_temperatures(sensors),
                    record
                )

        report = read(OUT / "results.json")

        report["controller_exit_code"] = code
        report["controller_disposition"] = reason

        save("results.json", report)

        require(
            code == 0 and report["complete"],
            "GPU worker did not complete qualification"
        )

        report["elapsed_seconds"] = (
            time.perf_counter() - started
        )

        save("results.json", report)

        save("status.json", {
            "scientific_status": "executed"
        })

        print(json.dumps({
            key: value
            for key, value in report.items()
            if key not in ("natural", "controlled")
        }, indent=2), flush=True)

    except BaseException as exc:
        report = read(OUT / "results.json")

        report.update({
            "complete": False,
            "error_type": type(exc).__name__,
            "elapsed_seconds":
                time.perf_counter() - started
        })

        save("results.json", report)

        (OUT / "private-errors.log").write_text(
            traceback.format_exc()
        )

        save("status.json", {
            "scientific_status": "failed"
        })

        raise


if __name__ == "__main__":
    main()
