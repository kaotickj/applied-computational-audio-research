import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

base, journal, out = map(Path, sys.argv[1:])

def load(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, data):
    (out / name).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

def require(value, reason):
    if not value:
        raise RuntimeError(reason)

def metrics(values):
    if not values:
        return {"count": 0}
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

N = 219
FLAG = .250
AGREEMENT = .160

report = {
    "experiment": "GNB-TIMING-03",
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
    final = load(journal / "finalization.json")

    require(
        final["commit"] ==
        "9a96d94cb048ff7810445e0cffc239dc391b20bc"
        and final["outcome"] == "executed"
        and final["academic"] == "verified",
        "Unexpected Qwen execution receipt"
    )

    prior = journal / "package/results.json"

    require(
        sha(prior) ==
        "e8d3fdab2d542d591ce68fd45059ab13a4b4bad265da51a9576da88a75b40229",
        "Published Qwen result mismatch"
    )

    previous = load(prior)
    qroot = Path(load(journal / "registration.json")["evidence_root"])
    croot = base / "timing-01-automatic-nlak3pkq"

    split = previous["split_word_index"]

    names = [
        "full-mix",
        "isolated-vocals",
        "full-mix-delayed-2s"
    ]

    ctc, qwen, inventory = {}, {}, {}

    for name in names:
        cp = croot / name / "words.json"
        qp = qroot / name / "qwen-align.json"

        require(
            sha(cp) == previous["ctc_evidence_sha256"][name],
            "Frozen CTC evidence mismatch"
        )

        ctc[name] = load(cp)
        raw = load(qp)

        require(
            raw["model_sha256"] == previous["model_sha256"],
            "Qwen model identity mismatch"
        )

        mapped = {}

        for cue in raw["segments"]:
            for w in cue["words"]:
                i = w["token_index"] + (
                    split if w["region"] == 1 else 0
                )

                require(
                    0 <= i < N and i not in mapped,
                    "Invalid occurrence index"
                )

                require(
                    w["text"] == ctc[name][i]["text"],
                    "Occurrence identity mismatch"
                )

                mapped[i] = w

        require(
            len(mapped) ==
            previous["conditions"][name]["timed_words"],
            "Qwen coverage mismatch"
        )

        qwen[name] = mapped

        inventory[name] = {
            "ctc_sha256": sha(cp),
            "qwen_sha256": sha(qp)
        }

    save("input-inventory.json", inventory)

    require(
        all(len(ctc[n]) == N for n in names),
        "CTC coverage mismatch"
    )

    labels = [w["text"] for w in ctc["full-mix"]]

    require(
        all([w["text"] for w in ctc[n]] == labels for n in names),
        "Cross-condition identity mismatch"
    )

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
        require(
            valid(
                ctc[name],
                274.8 if name.endswith("2s") else 272.8
            ),
            "Invalid original CTC timing"
        )

    stem = ctc["isolated-vocals"]
    qstem = qwen["isolated-vocals"]

    def repair(name, shift):
        original = ctc[name]
        candidate = [dict(w) for w in original]
        proposed = {}
        counts = {
            "flagged": 0,
            "missing_qwen": 0,
            "native_warning": 0,
            "qwen_disagreement": 0,
            "stem_disagreement": 0,
            "invalid_replacement": 0,
            "accepted": 0
        }

        for i, w in enumerate(original):
            target = stem[i]["end"] + shift

            if abs(w["end"] - target) <= FLAG:
                continue

            counts["flagged"] += 1

            a = qwen[name].get(i)
            b = qstem.get(i)

            if a is None or b is None:
                counts["missing_qwen"] += 1
                continue

            if a.get("flags") or b.get("flags"):
                counts["native_warning"] += 1
                continue

            end = a["end"]

            if abs(end - b["end"] - shift) > AGREEMENT:
                counts["qwen_disagreement"] += 1
                continue

            if abs(end - target) > AGREEMENT:
                counts["stem_disagreement"] += 1
                continue

            limit = (
                original[i+1]["start"]
                if i+1 < N else 272.8 + shift
            )

            if not w["start"] < end <= limit:
                counts["invalid_replacement"] += 1
                continue

            candidate[i]["end"] = end
            proposed[i] = end

        require(
            valid(candidate, 272.8 + shift),
            "Candidate structural regression"
        )

        counts["accepted"] = len(proposed)

        return candidate, proposed, counts

    full, accepted, counts = repair("full-mix", 0)
    delayed, delayed_accepted, delayed_counts = repair(
        "full-mix-delayed-2s", 2
    )

    original = ctc["full-mix"]
    original_delay = ctc["full-mix-delayed-2s"]

    def compare(a, b, shift=0, indices=range(N)):
        return {
            edge: metrics([
                (b[i][edge] - a[i][edge] - shift) * 1000
                for i in indices
            ])
            for edge in ("start", "end")
        }

    report.update(
        result="completed",
        full_mix_selection=counts,
        delayed_mix_selection=delayed_counts,
        full_mix_repaired_indices=sorted(accepted),
        delayed_mix_repaired_indices=sorted(delayed_accepted),
        jointly_repaired=len(
            accepted.keys() & delayed_accepted.keys()
        ),
        coverage_before=N,
        coverage_after=N,
        comparison={
            "ctc_mix_stem": compare(original, stem),
            "repaired_mix_stem": compare(full, stem),
            "ctc_shift": compare(original, original_delay, 2),
            "repaired_shift": compare(full, delayed, 2),
            "ctc_first_window_shift": compare(
                original, original_delay, 2, range(split)
            ),
            "repaired_first_window_shift": compare(
                full, delayed, 2, range(split)
            ),
            "ctc_selected_shift": compare(
                original, original_delay, 2, sorted(accepted)
            ),
            "repaired_selected_shift": compare(
                full, delayed, 2, sorted(accepted)
            )
        },
        limitations=[
            "Single exposed development recording.",
            "Stem agreement is used for selection.",
            "Delayed test reuses translated stem evidence.",
            "Consistency does not establish absolute accuracy.",
            "Raw Qwen input hashes captured retrospectively."
        ]
    )

    # Retain full predictions privately.
    save("private-repaired-mix.json", full)
    save("private-repaired-delayed.json", delayed)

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
