import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

base, j2, j3, out = map(Path, sys.argv[1:])

def load(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, data):
    (out / name).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def metrics(values):
    if not values:
        return {"count": 0}

    a = sorted(abs(v) for v in values)
    p = .95 * (len(a) - 1)
    lo, hi = math.floor(p), math.ceil(p)

    return {
        "count": len(a),
        "median_absolute_ms": statistics.median(a),
        "p95_absolute_ms": a[lo] + (a[hi] - a[lo]) * (p-lo),
        "over_250ms": sum(v > 250 for v in a),
        "mean_absolute_ms": statistics.mean(a),
        "max_absolute_ms": max(a)
    }

N = 219
FLAG = .250
AGREE = .160

report = {
    "experiment": "GNB-TIMING-04",
    "absolute_ground_truth": False,
    "exploratory": True,
    "new_inference": False,
    "production_changes": False,
    "thresholds_ms": {
        "ctc_disagreement": 250,
        "qwen_agreement": 160
    }
}

try:
    for journal, commit in (
        (j2, "9a96d94cb048ff7810445e0cffc239dc391b20bc"),
        (j3, "1e519ff1f0eec68c1481e80f63e0f01c3e97538b")
    ):
        receipt = load(journal / "finalization.json")

        require(
            receipt["commit"] == commit
            and receipt["academic"] == "verified"
            and receipt["outcome"] == "executed",
            "Unexpected prior receipt"
        )

    invpath = j3 / "package/input-inventory.json"

    require(
        sha(invpath) ==
        "b60803a1c0d5969aad8c2923f6108b96e5a9bc3a056e00bd21674b66ba884721",
        "Frozen input inventory changed"
    )

    previous_path = j3 / "package/results.json"

    require(
        sha(previous_path) ==
        "df75915e76648478d500f53237bb8974c03c3014c43bed5c1c14b0bbc2c2c7b8",
        "Prior result changed"
    )

    inventory = load(invpath)
    previous = load(previous_path)

    qroot = Path(
        load(j2 / "registration.json")["evidence_root"]
    )

    croot = base / "timing-01-automatic-nlak3pkq"

    split = 138

    names = [
        "full-mix",
        "isolated-vocals",
        "full-mix-delayed-2s"
    ]

    ctc, qwen = {}, {}

    def valid(rows, duration):
        last = 0

        for w in rows:
            a, b = w["start"], w["end"]

            if not (
                math.isfinite(a)
                and math.isfinite(b)
                and last <= a < b <= duration + .001
            ):
                return False

            last = b

        return True

    for name in names:
        cp = croot / name / "words.json"
        qp = qroot / name / "qwen-align.json"

        require(
            sha(cp) == inventory[name]["ctc_sha256"]
            and sha(qp) == inventory[name]["qwen_sha256"],
            "Frozen prediction mismatch"
        )

        ctc[name] = load(cp)

        require(len(ctc[name]) == N, "CTC coverage changed")

        require(
            valid(
                ctc[name],
                274.8 if name.endswith("2s") else 272.8
            ),
            "Invalid CTC boundaries"
        )

        mapped = {}

        for cue in load(qp)["segments"]:
            for w in cue["words"]:
                i = w["token_index"] + (
                    split if w["region"] == 1 else 0
                )

                require(
                    0 <= i < N
                    and i not in mapped
                    and w["text"] == ctc[name][i]["text"],
                    "Occurrence identity mismatch"
                )

                mapped[i] = w

        qwen[name] = mapped

    labels = [w["text"] for w in ctc["full-mix"]]

    require(
        all([w["text"] for w in ctc[n]] == labels for n in names),
        "Cross-condition word mismatch"
    )

    stem = ctc["isolated-vocals"]
    qstem = qwen["isolated-vocals"]

    def candidate(name, shift, method):
        original = ctc[name]
        output = [dict(w) for w in original]
        accepted = []

        if method == "A":
            return output, accepted

        for i, w in enumerate(original):
            target = stem[i]["end"] + shift

            if abs(w["end"] - target) <= FLAG:
                continue

            replacement = target

            if method in ("C", "D"):
                a = qwen[name].get(i)
                b = qstem.get(i)

                if a is None or b is None:
                    continue

                if a.get("flags") or b.get("flags"):
                    continue

                if abs(a["end"] - b["end"] - shift) > AGREE:
                    continue

                if abs(a["end"] - target) > AGREE:
                    continue

                if method == "D":
                    replacement = a["end"]

            limit = (
                original[i+1]["start"]
                if i+1 < N else 272.8 + shift
            )

            if not w["start"] < replacement <= limit:
                continue

            output[i]["end"] = replacement
            accepted.append(i)

        require(
            valid(output, 272.8 + shift),
            "Structural regression"
        )

        require(
            [w["start"] for w in output] ==
            [w["start"] for w in original],
            "Word starts changed"
        )

        return output, accepted

    def errors(a, b, shift=0, indices=range(N)):
        return [
            (b[i]["end"] - a[i]["end"] - shift)*1000
            for i in indices
        ]

    original = ctc["full-mix"]
    original_delay = ctc["full-mix-delayed-2s"]

    baseline = errors(original, original_delay, 2)

    report["strategies"] = {}

    for method in ("A", "B", "C", "D"):
        full, selected = candidate("full-mix", 0, method)
        delayed, selected_delay = candidate(
            "full-mix-delayed-2s", 2, method
        )

        if method == "D":
            require(
                selected == previous["full_mix_repaired_indices"]
                and selected_delay ==
                previous["delayed_mix_repaired_indices"],
                "Prior repair decisions not reproduced"
            )

        shifted = errors(full, delayed, 2)

        changes = [
            abs(new) - abs(old)
            for old, new in zip(baseline, shifted)
        ]

        touched = sorted(set(selected) | set(selected_delay))

        report["strategies"][method] = {
            "coverage": len(full),
            "full_mix_repairs": len(selected),
            "delayed_mix_repairs": len(selected_delay),
            "full_mix_indices": selected,
            "delayed_mix_indices": selected_delay,
            "mix_stem_end": metrics(errors(full, stem)),
            "shift_end": metrics(shifted),
            "first_window_shift_end": metrics(shifted[:split]),
            "second_window_shift_end": metrics(shifted[split:]),
            "selected_shift_before": metrics(
                [baseline[i] for i in touched]
            ),
            "selected_shift_after": metrics(
                [shifted[i] for i in touched]
            ),
            "improved_occurrences": sum(
                v < -.001 for v in changes
            ),
            "worsened_occurrences": sum(
                v > .001 for v in changes
            ),
            "worsened_over_80ms": sum(
                v > 80 for v in changes
            ),
            "new_over_250ms_outliers": sum(
                abs(old) <= 250 < abs(new)
                for old, new in zip(baseline, shifted)
            ),
            "maximum_regression_ms": max(0, max(changes)),
            "structural_regressions": 0,
            "changed_word_starts": 0
        }

        save("private-" + method + "-mix.json", full)
        save("private-" + method + "-delayed.json", delayed)

    report["result"] = "completed"

    report["limitations"] = [
        "Previously exposed single development recording.",
        "Stem agreement is a conditioned metric.",
        "Translated stem reuse affects offset consistency.",
        "No absolute acoustic boundary reference.",
        "No new thresholds fitted or production acceptance claimed."
    ]

    save("input-inventory.json", inventory)
    save("results.json", report)
    save("status.json", {"scientific_status": "executed"})

except Exception as exc:
    report.update(
        result="incomplete",
        exception_type=type(exc).__name__
    )

    save("results.json", report)
    save("status.json", {"scientific_status": "incomplete"})

    print(type(exc).__name__, str(exc), flush=True)

print(json.dumps(report, indent=2), flush=True)
