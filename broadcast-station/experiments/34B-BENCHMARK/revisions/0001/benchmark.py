import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
import shutil
import signal
import statistics
import time
from collections import Counter
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
MODELS = HOME / "Land of Misfit Models/essentia"

RESERVE = 300 * 2**30
WORKING = 5 * 2**30

lock = (ROOT / ".benchmark.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

def interrupted(signum, frame):
    raise KeyboardInterrupt("Termination requested")

signal.signal(signal.SIGTERM, interrupted)

if hasattr(os, "sched_getaffinity"):
    cores = sorted(os.sched_getaffinity(0))[:4]
    os.sched_setaffinity(0, cores)

import numpy as np
import essentia
import essentia.standard as es

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

def stamp():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).strftime("%Y%m%dT%H%M%S%f")

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")

def verify(path, expected):
    assert sha(path) == expected, (
        f"Checksum mismatch: {path}"
    )
    return read(path)

def storage_check():
    assert shutil.disk_usage(ROOT).free >= (
        RESERVE + WORKING
    ), "Protected storage reserve reached"

def indexed(rows):
    result = {r["id"]: r for r in rows}
    assert len(result) == len(rows)
    return result

model_specs = {
    "musicnn": {
        "name": "voice_instrumental-musicnn-msd-2",
        "sha256":
            "b734bca3fc99257cf0088211b44bd36e8a26fbb1f9ce67e1e97d39f188094b0a",
        "metadata_sha256":
            "5d30ae8919c47c1097f8b5e782657aec1afa472bd419ef050c57d2ab3b163a65",
        "algorithm": "TensorflowPredictMusiCNN"
    },
    "vggish": {
        "name": "voice_instrumental-vggish-audioset-1",
        "sha256":
            "ce62ba7ef760f472188794ee6eef129e8dcb4dc915f0ce49a9c2353a43e0d794",
        "metadata_sha256":
            "7816754bdf1ad88cd7ced4cf39e10b1f76a182277185a0edf4cc97d98e861206",
        "algorithm": "TensorflowPredictVGGish"
    }
}

datasets = {
    "historical": {
        "root": HOME / "instrumental-validation-exp32g4",
        "classification": "experiment-32g4b",
        "count": 200,
        "inputs_sha256":
            "6bcf918eab170c639ae1295a9ae4a5592427f197125485f6b488fe0b16ef0de0",
        "predictions_sha256":
            "8d52f2c957f00a58fe4ae62d929147ae904cd3fadff56bb08facf0dbc2999a9f"
    },
    "modern": {
        "root": HOME /
            "instrumental-validation-exp32h/stage-32h3",
        "classification": "experiment-32h3a",
        "count": 48,
        "inputs_sha256":
            "b922953f8b1c9506badf7fb03e0db90305e9d74a53ff980d40cdb26bb9bb0eb6",
        "predictions_sha256":
            "54f97a6b92e5003e16cac877bd559718114fb0264584e56648dbfd1fd965a2bd"
    }
}

configuration = {
    "experiment": "34B-BENCHMARK",
    "models": model_specs,
    "python": __import__("sys").version.split()[0],
    "essentia": importlib.metadata.version(
        "essentia-tensorflow"
    ),
    "numpy": np.__version__,
    "device": "cpu",
    "sample_rate": 16000,
    "input_tensor": "model/Placeholder",
    "output_tensor": "model/Sigmoid",
    "classes": ["instrumental", "voice"],
    "model_patch_parameters": "publisher algorithm defaults",
    "runner_sha256": sha(__file__),
    "expected_evaluations": 992,
    "reference_labels_consulted": False
}

assert configuration["essentia"] == "2.1b6.dev1389"
assert configuration["numpy"] == "2.2.6"

config_path = ROOT / "configuration.json"

if config_path.exists():
    assert read(config_path) == configuration
else:
    save(config_path, configuration)

tasks = []
counts = Counter()
errors = []
completed = []
timings = {}
started = time.monotonic()
preflight_complete = False
interrupted_run = False
fatal_error = None

try:
    storage_check()

    print("=== VERIFY MODELS ===")

    for key, spec in model_specs.items():
        name = spec["name"]

        assert sha(MODELS / (name + ".pb")) == (
            spec["sha256"]
        )

        metadata = verify(
            MODELS / (name + ".json"),
            spec["metadata_sha256"]
        )

        assert metadata["classes"] == (
            configuration["classes"]
        )

        assert metadata["inference"]["sample_rate"] == 16000
        assert metadata["inference"]["algorithm"] == (
            spec["algorithm"]
        )

        print(key, "PASS")

    print("\n=== VERIFY FROZEN DATASETS ===")

    for cohort, spec in datasets.items():
        directory = spec["root"]

        inputs = indexed(verify(
            directory / "blind/inputs.json",
            spec["inputs_sha256"]
        ))

        predictions = indexed(verify(
            directory / spec["classification"]
            / "blind-results.json",
            spec["predictions_sha256"]
        )["results"])

        separation = indexed(read(
            directory / "experiment-32a-gpu"
            / "blind-results.json"
        )["results"])

        assert len(inputs) == spec["count"]
        assert set(inputs) == set(predictions)
        assert set(inputs) == set(separation)

        for rid in sorted(inputs):
            item = inputs[rid]
            pred = predictions[rid]
            sep = separation[rid]

            assert sep["status"] == "completed"
            assert sep["source_sha256"] == (
                item["stereo_sha256"]
            )

            assert pred["original_sha256"] == (
                item["mono_sha256"]
            )

            assert pred["stem_sha256"] == (
                sep["stem_16k_sha256"]
            )

            for route, path, digest in (
                (
                    "original",
                    item["mono_audio"],
                    item["mono_sha256"]
                ),
                (
                    "vocal_stem",
                    sep["stem_16k_path"],
                    pred["stem_sha256"]
                )
            ):
                path = Path(path)

                assert path.is_file()
                assert sha(path) == digest

                tasks.append({
                    "cohort": cohort,
                    "id": rid,
                    "route": route,
                    "audio": path,
                    "audio_sha256": digest
                })

        print(
            cohort,
            spec["count"],
            "recordings verified"
        )

    assert len(tasks) == 496

    preflight_complete = True

    print("\n=== BEGIN CPU BENCHMARK ===")

    for model_key, spec in model_specs.items():
        print("\nLoading:", model_key)

        algorithm = getattr(es, spec["algorithm"])

        model = algorithm(
            graphFilename=str(
                MODELS / (spec["name"] + ".pb")
            ),
            input=configuration["input_tensor"],
            output=configuration["output_tensor"]
        )

        for index, task in enumerate(tasks, 1):
            cohort = task["cohort"]
            rid = task["id"]
            route = task["route"]

            group = f"{model_key}:{cohort}:{route}"

            directory = (
                ROOT / "local-results"
                / model_key / cohort / rid / route
            )

            destination = directory / "result.json"

            identity = {
                "model": model_key,
                "model_sha256": spec["sha256"],
                "cohort": cohort,
                "id": rid,
                "route": route,
                "audio_sha256": task["audio_sha256"],
                "configuration_sha256": sha(config_path)
            }

            storage_check()

            try:
                if destination.exists():
                    result = read(destination)

                    for k, v in identity.items():
                        assert result[k] == v

                    scores = np.asarray(
                        result["window_scores"]
                    )

                    assert scores.ndim == 2
                    assert scores.shape[1] == 2
                    assert len(scores) > 0
                    assert np.isfinite(scores).all()
                    assert ((scores >= 0) &
                            (scores <= 1)).all()

                    status = "cached"

                else:
                    t = time.monotonic()

                    assert sha(task["audio"]) == (
                        task["audio_sha256"]
                    )

                    audio = es.MonoLoader(
                        filename=str(task["audio"]),
                        sampleRate=16000
                    )()

                    assert len(audio) > 0
                    assert np.isfinite(audio).all()

                    if hasattr(model, "reset"):
                        model.reset()

                    scores = np.asarray(
                        model(audio),
                        dtype=np.float32
                    )

                    assert scores.ndim == 2
                    assert scores.shape[1] == 2
                    assert len(scores) > 0
                    assert np.isfinite(scores).all()
                    assert ((scores >= 0) &
                            (scores <= 1)).all()

                    result = {
                        **identity,
                        "recorded_at": now(),
                        "audio_seconds": len(audio) / 16000,
                        "audio_rms": float(
                            np.sqrt(np.mean(
                                audio.astype(np.float64)**2
                            ))
                        ),
                        "audio_peak": float(
                            np.max(np.abs(audio))
                        ),
                        "wall_seconds": time.monotonic()-t,
                        "windows": len(scores),
                        "mean_scores":
                            scores.mean(axis=0).tolist(),
                        "maximum_scores":
                            scores.max(axis=0).tolist(),
                        "window_scores": scores.tolist()
                    }

                    save(destination, result)
                    status = "completed"

                counts[group] += 1

                timings.setdefault(group, []).append(
                    result["wall_seconds"]
                )

                completed.append({
                    **identity,
                    "result_sha256": sha(destination)
                })

                print(
                    f"{model_key} {index}/496 "
                    f"{cohort} {rid} {route}: {status} "
                    f"({result['wall_seconds']:.2f}s)"
                )

            except Exception as exc:
                failure = {
                    **identity,
                    "recorded_at": now(),
                    "error_type": type(exc).__name__,
                    "error": str(exc)
                }

                save(
                    directory / f"failure-{stamp()}.json",
                    failure
                )

                errors.append(failure)
                print("FAILED:", group, rid, str(exc))

        del model

except KeyboardInterrupt:
    interrupted_run = True
    print("\nInterrupted. Completed results preserved.")

except Exception as exc:
    fatal_error = {
        "type": type(exc).__name__,
        "message": str(exc)
    }
    print("\nBenchmark stopped:", str(exc))

finally:
    print("\n=== BUILD BENCHMARK REPORT ===")

    tag = stamp()

    index_path = ROOT / f"local-index-{tag}.json"
    save(index_path, completed)

    errors_path = ROOT / f"local-errors-{tag}.json"
    save(errors_path, errors)

    duration_summary = {}

    for group, values in timings.items():
        duration_summary[group] = {
            "count": len(values),
            "median_seconds": statistics.median(values),
            "maximum_seconds": max(values),
            "total_inference_seconds": sum(values)
        }

    complete = (
        len(completed) == 992
        and not errors
        and not fatal_error
        and not interrupted_run
    )

    revision = 1

    while (
        RESEARCH / f"34B-benchmark-{revision:03d}"
    ).exists():
        revision += 1

    package = (
        RESEARCH / f"34B-benchmark-{revision:03d}"
    )
    package.mkdir()

    report = package / "report.json"

    save(report, {
        "experiment": "34B-BENCHMARK",
        "revision": revision,
        "recorded_at": now(),
        "configuration_sha256": sha(config_path),
        "model_specs": model_specs,
        "preflight_complete": preflight_complete,
        "expected_evaluations": 992,
        "completed_evaluations": len(completed),
        "failed_evaluations_this_run": len(errors),
        "completion_counts": dict(counts),
        "inference_duration_summary": duration_summary,
        "run_wall_seconds": time.monotonic()-started,
        "local_result_index_sha256": sha(index_path),
        "local_error_index_sha256": sha(errors_path),
        "fatal_error": fatal_error,
        "interrupted": interrupted_run,
        "benchmark_completed": complete,
        "reference_labels_consulted": False,
        "individual_scores_exported": False,
        "thresholds_selected": False,
        "gpu_requested": False,
        "protected_reserve_gib": 300,
        "available_gib_after": round(
            shutil.disk_usage(ROOT).free / 2**30, 2
        ),
        "models_deleted": 0,
        "external_drives_modified": False,
        "production_certified": False
    })

    script_copy = package / "benchmark.py"
    script_copy.write_bytes(Path(__file__).read_bytes())

    config_copy = package / "configuration.json"
    config_copy.write_bytes(config_path.read_bytes())

    save(package / "manifest.json", {
        "schema_version": 1,
        "project": "broadcast-station",
        "experiment_id": "34B-BENCHMARK",
        "revision": revision,
        "scientific_status":
            "executed" if complete else "incomplete",
        "evidence_class": "controlled-experiment",
        "source": {
            "repository_id": 1471026644,
            "commit":
                "0bec6fd22994d4a6727a4714e7308a97d87006e1",
            "commit_context":
                "Historical application baseline only."
        },
        "privacy": "private-research",
        "original_date": now()[:10],
        "sync_status": "pending",
        "application_update": {
            "status": "pending",
            "reason":
                "Research-only detector benchmarking; scoring pending."
        },
        "files": [{
            "path": p.name,
            "sha256": sha(p),
            "source_path": str(p),
            "source_mtime_ns": p.stat().st_mtime_ns
        } for p in (
            report, script_copy, config_copy
        )]
    })

    (RESEARCH / "latest-34b-benchmark.txt").write_text(
        str(package) + "\n"
    )

    print(report.read_text())
