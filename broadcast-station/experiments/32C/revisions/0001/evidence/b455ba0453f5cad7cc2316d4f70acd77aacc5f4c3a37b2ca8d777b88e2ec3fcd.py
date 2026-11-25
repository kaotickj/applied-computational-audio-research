import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import hashlib
import json
import re
import time
import wave

from pathlib import Path
from collections import Counter

import numpy as np
from ai_edge_litert.interpreter import Interpreter

HOME = Path.home()
ROOT = HOME / "instrumental-validation-exp32"
OUT = ROOT / "experiment-32c"
OUT.mkdir(exist_ok=True)

YROOT = HOME / ".local/share/lyrics-research/yamnet"

MODEL = YROOT / "models/yamnet.tflite"
LABELS = YROOT / "models/yamnet_label_list.txt"

A = ROOT / "experiment-32a-gpu/blind-results.json"
B = ROOT / "experiment-32b/blind-results.json"
INPUTS = ROOT / "blind-catalog/inputs.json"

WINDOW = 15600
STRIDE = 7680
THRESHOLD = 0.25
MIN_RUN = 3

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)

a = read(A)
b = read(B)
inputs = read(INPUTS)

assert len(a["results"]) == 70
assert len(b["results"]) == 70
assert len(inputs) == 70

assert sha(A) == b["config"]["experiment32a_sha256"]
assert sha(INPUTS) == b["config"]["inputs_sha256"]
assert sha(MODEL) == b["config"]["yamnet_sha256"]
assert sha(LABELS) == b["config"]["labels_sha256"]

aa = {r["id"]: r for r in a["results"]}
bb = {r["id"]: r for r in b["results"]}

assert len(aa) == len(bb) == 70
assert set(aa) == set(bb) == {r["id"] for r in inputs}

labels = LABELS.read_text().splitlines()

assert len(labels) == 521
assert labels[0] == "Speech"
assert labels[24] == "Singing"

lookup = {
    name.strip().lower(): i
    for i, name in enumerate(labels)
}

requested = {
    "baseline": [
        "Speech", "Singing"
    ],

    "singing": [
        "Singing", "Choir", "Yodeling",
        "Chant", "Mantra", "Child singing",
        "Synthetic singing", "Rapping", "Humming"
    ],

    "speech": [
        "Speech", "Child speech, kid speaking",
        "Conversation", "Narration, monologue",
        "Babbling", "Speech synthesizer",
        "Shout", "Bellow", "Whoop", "Yell",
        "Children shouting", "Screaming",
        "Whispering"
    ],

    "nonverbal": [
        "Laughter", "Baby laughter", "Giggle",
        "Snicker", "Belly laugh", "Chuckle, chortle",
        "Crying, sobbing", "Baby cry, infant cry",
        "Whimper", "Wail, moan", "Groan", "Grunt"
    ]
}

groups = {}
missing = {}

for name, requested_labels in requested.items():
    groups[name] = sorted({
        lookup[label.lower()]
        for label in requested_labels
        if label.lower() in lookup
    })

    missing[name] = [
        label for label in requested_labels
        if label.lower() not in lookup
    ]

    assert groups[name], name

groups["lexical_voice"] = sorted(
    set(groups["singing"] + groups["speech"])
)

groups["extended_voice"] = sorted(
    set(groups["lexical_voice"] + groups["nonverbal"])
)

protocol = {
    "experiment": "32C",
    "script_sha256": sha(__file__),
    "experiment32a_sha256": sha(A),
    "experiment32b_sha256": sha(B),
    "inputs_sha256": sha(INPUTS),
    "model_sha256": sha(MODEL),
    "labels_sha256": sha(LABELS),
    "threshold": THRESHOLD,
    "minimum_run": MIN_RUN,
    "window": WINDOW,
    "stride": STRIDE,
    "groups": {
        name: [labels[i] for i in ids]
        for name, ids in groups.items()
    },
    "missing_requested_labels": missing,
    "ground_truth_consulted": False
}

manifest = OUT / "protocol.json"

if manifest.exists():
    assert read(manifest) == protocol, (
        "Experimental configuration changed"
    )
else:
    save(manifest, protocol)

print("=== EXPERIMENT 32C ===")

for name, ids in groups.items():
    print(name, ":", [labels[i] for i in ids])

print("Unavailable requested labels:", missing)

# Preserve actual model labels rather than assume indices.

interpreter = Interpreter(
    model_path=str(MODEL),
    num_threads=4
)

interpreter.allocate_tensors()

ins = interpreter.get_input_details()
outs = interpreter.get_output_details()

assert len(ins) == 1

inp = ins[0]

out_candidates = [
    x for x in outs
    if int(np.prod(x["shape"])) == 521
]

assert len(out_candidates) == 1

out = out_candidates[0]

assert int(np.prod(inp["shape"])) == WINDOW

print("Input:", inp["shape"], inp["dtype"])
print("Output:", out["shape"], out["dtype"])

def infer(samples):
    samples = samples.reshape(inp["shape"])

    dtype = np.dtype(inp["dtype"])

    if np.issubdtype(dtype, np.integer):
        scale, zero = inp["quantization"]

        assert scale > 0

        bounds = np.iinfo(dtype)

        samples = np.clip(
            np.rint(samples / scale + zero),
            bounds.min,
            bounds.max
        ).astype(dtype)
    else:
        samples = samples.astype(dtype)

    interpreter.set_tensor(inp["index"], samples)
    interpreter.invoke()

    scores = interpreter.get_tensor(
        out["index"]
    ).reshape(-1)

    if np.issubdtype(scores.dtype, np.integer):
        scale, zero = out["quantization"]

        assert scale > 0

        scores = (
            scores.astype(np.float32) - zero
        ) * scale

    scores = scores.astype(np.float32)

    assert scores.shape == (521,)
    assert np.isfinite(scores).all()
    assert scores.min() >= 0
    assert scores.max() <= 1.000001

    return scores

def longest_run(flags):
    best = current = 0

    for positive in flags:
        current = current + 1 if positive else 0
        best = max(best, current)

    return best

def metrics(values):
    positive = values >= THRESHOLD
    longest = longest_run(positive)

    return {
        "maximum": float(values.max()),
        "positive_windows": int(positive.sum()),
        "positive_fraction": float(positive.mean()),
        "longest_positive_run": longest,
        "detected": longest >= MIN_RUN
    }

def verify_baseline(scores, baseline):
    assert scores.shape == (
        baseline["windows"], 521
    )

    m = metrics(
        scores[:, groups["baseline"]].max(axis=1)
    )

    assert m["positive_windows"] == (
        baseline["positive_windows"]
    )

    assert m["longest_positive_run"] == (
        baseline["longest_positive_run"]
    )

    assert m["detected"] == baseline["vocal_detected"]

    assert np.isclose(
        scores[:, 0].max(),
        baseline["maximum_speech"],
        atol=1e-6, rtol=0
    )

    assert np.isclose(
        scores[:, 24].max(),
        baseline["maximum_singing"],
        atol=1e-6, rtol=0
    )

def valid_matrix(scores, baseline):
    if scores.shape != (baseline["windows"], 521):
        return False

    if not np.isfinite(scores).all():
        return False

    if scores.min() < 0 or scores.max() > 1.000001:
        return False

    try:
        verify_baseline(scores, baseline)
        return True
    except AssertionError:
        return False

def existing_matrix(path, baseline):
    path = Path(path)

    if path.exists():
        data = read(path)

        for key in ("scores", "frame_scores", "all_scores"):
            if isinstance(data, dict) and key in data:
                try:
                    scores = np.asarray(
                        data[key], dtype=np.float32
                    )

                    if valid_matrix(scores, baseline):
                        return scores, str(path)
                except (TypeError, ValueError):
                    pass

    for candidate in (
        path.with_suffix(".npz"),
        path.parent / "scores.npz"
    ):
        if not candidate.exists():
            continue

        with np.load(candidate, allow_pickle=False) as archive:
            for key in archive.files:
                scores = archive[key]

                if scores.ndim != 2:
                    continue

                if valid_matrix(scores, baseline):
                    return scores.astype(np.float32), str(candidate)

    return None, None

def analyze(audio, baseline, previous_path, dest):
    dest.mkdir(exist_ok=True)

    score_path = dest / "scores.npz"
    receipt = dest / "summary.json"
    audio_hash = sha(audio)

    if receipt.exists() and score_path.exists():
        result = read(receipt)

        assert result["audio_sha256"] == audio_hash
        assert result["scores_sha256"] == sha(score_path)

        return result

    started = time.monotonic()

    scores, reused_from = existing_matrix(
        previous_path, baseline
    )

    if scores is None:
        with wave.open(str(audio), "rb") as w:
            assert w.getframerate() == 16000
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2

            pcm = w.readframes(w.getnframes())

        samples = np.frombuffer(
            pcm, dtype="<i2"
        ).astype(np.float32) / 32768.0

        frames = []

        for start in range(0, len(samples), STRIDE):
            clip = samples[start:start + WINDOW]

            if len(clip) < WINDOW:
                clip = np.pad(
                    clip, (0, WINDOW - len(clip))
                )

            frames.append(infer(clip))

        scores = np.stack(frames)

    verify_baseline(scores, baseline)

    np.savez_compressed(
        score_path, scores=scores
    )

    result = {
        "audio_sha256": audio_hash,
        "scores_sha256": sha(score_path),
        "reused_from": reused_from,
        "baseline_reproduced": True,
        "windows": len(scores),
        "groups": {},
        "classes": {},
        "wall_seconds": time.monotonic() - started
    }

    for name, ids in groups.items():
        result["groups"][name] = metrics(
            scores[:, ids].max(axis=1)
        )

    # Keep metrics for every class, not just selected groups.

    for index, label in enumerate(labels):
        result["classes"][label] = metrics(
            scores[:, index]
        )

    save(receipt, result)

    return result

def words(text):
    return re.findall(
        r"[a-z]+(?:'[a-z]+)*|[0-9]+",
        text.lower().replace("’", "'")
    )

def repetition(text):
    tokens = words(text)
    best = None

    for start in range(len(tokens)):
        for size in range(2, 13):
            block = tokens[start:start + size]

            if len(block) != size:
                continue

            if len(set(block)) < 2:
                continue

            n = 1

            while (
                start + (n + 1) * size <= len(tokens)
                and tokens[
                    start + n * size:
                    start + (n + 1) * size
                ] == block
            ):
                n += 1

            if n >= 3 and n * size >= 9:
                if best is None or n * size > best["words"]:
                    best = {
                        "phrase": " ".join(block),
                        "repetitions": n,
                        "words": n * size,
                        "total_words": len(tokens)
                    }

    return best

def summarize():
    rows = []

    for item in inputs:
        result = OUT / item["id"] / "result.json"

        if result.exists():
            rows.append(read(result))

    save(OUT / "blind-results.json", {
        "experiment": "32C",
        "config": protocol,
        "results": rows
    })

    return rows

try:
    for index, item in enumerate(inputs, 1):
        rid = item["id"]

        dest = OUT / rid
        dest.mkdir(exist_ok=True)

        if (dest / "result.json").exists():
            print(f"[{index}/70] {rid}: cached")
            continue

        print(f"\n[{index}/70] {rid}")

        full = Path(item["mono_audio"])
        stem = Path(aa[rid]["stem_16k_path"])

        assert sha(full) == item["mono_sha256"]
        assert sha(stem) == aa[rid]["stem_16k_sha256"]

        assert sha(full) == bb[rid]["cohere_full"]["audio_sha256"]
        assert sha(stem) == bb[rid]["cohere_stem"]["audio_sha256"]

        print("  Full-mix acoustic evidence")

        f = analyze(
            full,
            bb[rid]["yamnet_full"],
            B.parent / rid / "full-mix-yamnet.json",
            dest / "full"
        )

        print("  Isolated-stem acoustic evidence")

        s = analyze(
            stem,
            bb[rid]["yamnet_stem"],
            aa[rid]["yamnet_result"],
            dest / "stem"
        )

        result = {
            "id": rid,
            "prediction32b": bb[rid]["prediction"],
            "full": {
                key: value for key, value in f.items()
                if key != "classes"
            },
            "stem": {
                key: value for key, value in s.items()
                if key != "classes"
            },
            "repetition_full": repetition(
                bb[rid]["cohere_full"]["text"]
            ),
            "repetition_stem": repetition(
                bb[rid]["cohere_stem"]["text"]
            ),
            "cohere_full_status":
                bb[rid]["cohere_full"]["status"],
            "cohere_stem_status":
                bb[rid]["cohere_stem"]["status"]
        }

        save(dest / "result.json", result)

        print("  Baseline reproduced: PASS")

        for name in groups:
            print(
                f"  {name}:",
                "full =", f["groups"][name]["detected"],
                "stem =", s["groups"][name]["detected"]
            )

        summarize()

finally:
    rows = summarize()

    print("\n=== EXPERIMENT 32C SUMMARY ===")
    print(f"Completed: {len(rows)}/70")

    for name in groups:
        if not rows:
            break

        counts = Counter(
            (
                r["full"]["groups"][name]["detected"],
                r["stem"]["groups"][name]["detected"]
            )
            for r in rows
        )

        print(name, dict(counts))

    print("Ground truth not consulted.")
    print("Results:", OUT / "blind-results.json")
