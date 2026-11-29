import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path

repo, base, out = map(Path, sys.argv[1:4])
home = Path.home()

REV = "49869e4f3777a72e1d8962f576ade70ed1561433"
MODEL_SHA = "47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, value):
    (out / name).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def metrics(values):
    if not values:
        return None
    a = sorted(abs(v) for v in values)
    k = .95 * (len(a) - 1)
    lo, hi = math.floor(k), math.ceil(k)
    return {
        "count": len(a),
        "median_absolute_ms": statistics.median(a),
        "p95_absolute_ms": a[lo] + (a[hi] - a[lo]) * (k - lo),
        "over_250ms": sum(v > 250 for v in a),
        "mean_signed_ms": statistics.mean(values)
    }

phase = "preflight"
report = {
    "experiment": "GNB-TIMING-02",
    "source_commit": REV,
    "absolute_ground_truth": False,
    "window_source": "frozen CTC processing boundaries",
    "backend": "CPU FP32",
    "conditions": {}
}

try:
    require(
        subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True
        ).strip() == REV,
        "Unexpected research checkout revision"
    )

    require(
        not subprocess.check_output(
            ["git", "-C", str(repo), "status",
             "--porcelain", "--untracked-files=no"],
            text=True
        ).strip(),
        "Modified tracked research source"
    )

    old = base / "timing-01-automatic-nlak3pkq"

    hashes = {
        "full-mix":
            "dcce3c5a9f6c660d854b13ca6d5e2a62bedbbc40c6d5345cc4f3a2e75e79b86d",
        "isolated-vocals":
            "a41ba1dec931cde677e04f0e6feb03a2a02af8b184e0efb4e306693227b2398a",
        "full-mix-delayed-2s":
            "99458dc4ce0b93074b06916a9d2a27d1b9b06d45314498869de54d8d49a4b278"
    }

    ctc = {}
    for name, expected in hashes.items():
        path = old / name / "words.json"
        require(sha(path) == expected, "CTC evidence hash mismatch")
        ctc[name] = json.loads(path.read_text())

    primary = ctc["full-mix"]
    words = [w["text"] for w in primary]

    require(len(words) == 219, "Unexpected word count")
    require(all(
        [w["text"] for w in rows] == words
        for rows in ctc.values()
    ), "Word identity mismatch")

    mix = base / "experiment-1a-qwen-29iytixo/audio-16k-mono-pcm16.wav"
    stem = base / "experiment-1h-vocal-isolation-ipauxu1i/vocals.wav"

    require(
        sha(mix) ==
        "0e5972bc511be8be1aba188c07b7ffae06987fa3df412f26e27df7ae1f50bb9b",
        "Full mix changed"
    )
    require(
        sha(stem) ==
        "8f25a6efab79179ce433b7dae24d0781f4811038f3289a6a2eca13d3415b4e75",
        "Stem changed"
    )

    # Select the largest available CTC inter-word gap
    # near the middle, before seeing Qwen output.
    gaps = [
        (primary[i]["start"] - primary[i-1]["end"], i)
        for i in range(1, len(primary))
        if 100 <= primary[i]["start"] <= 170
    ]

    require(bool(gaps), "No eligible processing boundary")
    gap, split = max(gaps)
    require(gap >= 0, "No nonoverlapping processing boundary")

    cut = (
        primary[split-1]["end"] + primary[split]["start"]
    ) / 2

    report.update(
        ctc_evidence_sha256=hashes,
        split_word_index=split,
        split_seconds=cut,
        split_gap_seconds=gap
    )

    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1"
    )

    env.pop("GNB_GPU_HELPER_ACTIVE", None)

    runtime = Path(sys.argv[4])

    require(runtime.is_file(), "Selected runtime unavailable")

    check = subprocess.run(
        [str(runtime), "-c",
         "import importlib.metadata as m;"
         "assert m.version('qwen-asr')=='0.0.6';"
         "from qwen_asr import Qwen3ForcedAligner;"
         "import torch,soundfile;"
         "print(torch.__version__)"],
        env=env, capture_output=True, text=True, timeout=60
    )

    (out / "runtime-check.log").write_text(
        check.stdout + check.stderr
    )

    require(check.returncode == 0, "Selected runtime failed qualification")

    report["torch_version"] = check.stdout.strip()
    report["qwen_asr_version"] = "0.0.6"

    model = None
    for root in (
        Path("/srv/ai/models"),
        home / ".cache/huggingface/hub",
        home / ".local/share",
        Path("/opt")
    ):
        if not root.exists():
            continue
        for p in root.rglob("model.safetensors"):
            name = str(p).lower().replace("-", "").replace("_", "")
            if "forcedaligner" in name and sha(p) == MODEL_SHA:
                model = p.parent
                break
        if model:
            break

    require(model is not None, "Verified local Qwen aligner unavailable")

    report["model_sha256"] = MODEL_SHA
    save("protocol.json", report)

    delayed = out / "delayed.wav"

    with wave.open(str(mix), "rb") as src:
        require(
            src.getframerate() == 16000
            and src.getnchannels() == 1
            and src.getsampwidth() == 2,
            "Unexpected mix format"
        )
        with wave.open(str(delayed), "wb") as dst:
            dst.setparams(src.getparams())
            dst.writeframes(b"\x00" * 64000)
            dst.writeframes(src.readframes(src.getnframes()))

    backend = repo / "src/gnb_player/qwen_review_backend.py"
    candidates = {}

    phase = "alignment"

    for name, audio, shift in (
        ("full-mix", mix, 0),
        ("isolated-vocals", stem, 0),
        ("full-mix-delayed-2s", delayed, 2)
    ):
        stage = out / name
        stage.mkdir()
        windows = []

        for start, end, subset in (
            (0, cut + shift, words[:split]),
            (cut + shift, 272.8 + shift, words[split:])
        ):
            windows.append({
                "start": start,
                "end": end,
                "text": " ".join(subset),
                "evidence": {
                    "kind": "detector_candidate",
                    "source": "Frozen CTC-derived processing window"
                }
            })

        request = {
            "wav": str(audio),
            "reference_text": " ".join(words),
            "alignment_windows": windows,
            "alignment_language": "English",
            "config": {
                "qwen_aligner_model": str(model),
                "review_device": "cpu",
                "review_precision": "float32"
            }
        }

        request_file = stage / "request.json"
        request_file.write_text(json.dumps(request, indent=2))

        print("Qwen alignment:", name, flush=True)
        start = time.monotonic()

        with (stage / "worker.log").open("wb") as log:
            subprocess.run(
                [str(runtime), str(backend),
                 "--stage", "qwen-align",
                 "--request", str(request_file)],
                env=env, stdout=log, stderr=subprocess.STDOUT,
                timeout=900, check=True
            )

        result = json.loads((stage / "qwen-align.json").read_text())

        mapped = {}
        for cue in result["segments"]:
            for word in cue["words"]:
                index = word["token_index"] + (
                    split if word["region"] == 1 else 0
                )
                require(index not in mapped, "Duplicate occurrence")
                require(word["text"] == words[index], "Token mismatch")
                mapped[index] = word

        candidates[name] = mapped

        report["conditions"][name] = {
            "elapsed_seconds": time.monotonic() - start,
            "timed_words": len(mapped),
            "unresolved_words": 219 - len(mapped),
            "native_repaired_words": sum(
                "qwen_timestamp_repaired_review" in w.get("flags", [])
                for w in mapped.values()
            ),
            "qwen_vs_ctc": {
                edge: metrics([
                    (w[edge] - ctc[name][i][edge]) * 1000
                    for i, w in mapped.items()
                ])
                for edge in ("start", "end")
            }
        }

        save("results.json", report)

    phase = "comparison"

    a = candidates["full-mix"]

    for label, name, shift in (
        ("mix_vs_stem", "isolated-vocals", 0),
        ("known_shift_recovery", "full-mix-delayed-2s", 2)
    ):
        b = candidates[name]
        common = sorted(a.keys() & b.keys())

        report[label] = {
            edge: metrics([
                (b[i][edge] - a[i][edge] - shift) * 1000
                for i in common
            ])
            for edge in ("start", "end")
        }

    shifted = candidates["full-mix-delayed-2s"]
    common = sorted(a.keys() & shifted.keys())

    report["shift_recovery_by_window"] = {}

    for label, indices in (
        ("leading_silence_window", [i for i in common if i < split]),
        ("translated_window", [i for i in common if i >= split])
    ):
        report["shift_recovery_by_window"][label] = {
            edge: metrics([
                (shifted[i][edge] - a[i][edge] - 2) * 1000
                for i in indices
            ])
            for edge in ("start", "end")
        }

    report["result"] = "completed"
    save("results.json", report)
    save("status.json", {"scientific_status": "executed"})

except Exception as exc:
    report.update(
        result="blocked" if phase == "preflight" else "incomplete",
        failure_phase=phase,
        exception_type=type(exc).__name__
    )
    save("results.json", report)
    save("status.json", {
        "scientific_status": report["result"]
    })
    print(type(exc).__name__, str(exc), flush=True)

print(json.dumps(report, indent=2), flush=True)
