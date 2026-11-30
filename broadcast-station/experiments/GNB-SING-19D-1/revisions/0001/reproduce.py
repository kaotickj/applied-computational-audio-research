import hashlib
import itertools
import json
import runpy
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.home() / "AgentShared/research"
OUT = Path.cwd()

EXP = "GNB-SING-19D-1"
PARENT = "GNB-SING-19C-2"
PROFILES = (
    "baseline",
    "combined_repair",
    "constant_preservation"
)

VOWELS = {
    "aa", "ae", "ah", "ao", "aw",
    "ay", "eh", "er", "ey", "ih",
    "iy", "ow", "oy", "uh", "uw"
}

CONTEXT_SECONDS = 2.0

RESULT = {
    "experiment": EXP,
    "revision": 1,
    "complete": False,
    "diagnostic_only": True,
    "gpu_required": False,
    "gpu_used": False,
    "new_acoustic_inference": False,
    "decoder_executed": False,
    "predictions_changed": False,
    "production_changes": False,
    "parameter_fitting": False,
    "research_only_corpus": True,
    "benchmark_class": "Previously exposed natural development corpus",
    "ai_assistance": "ChatGPT"
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)

def verified(path, digest):
    require(sha(path) == digest, "Frozen checksum mismatch")
    return Path(path)

def journal(exp):
    return (
        ROOT / "experiment-journals"
        / f"broadcast-station--{exp}--1"
    )

def runs(mask, offset):
    # Half-open intervals of contiguous True frames.
    x = np.r_[False, mask, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(x))
    return [
        [int(a + offset), int(b + offset)]
        for a, b in zip(edges[::2], edges[1::2])
    ]

def overlap(intervals, start, end):
    return sum(
        max(0, min(b, end) - max(a, start))
        for a, b in intervals
    )

def interval_owner(starts, ends, frames):
    owners = np.zeros(frames, dtype=np.int32)
    for i, (a, b) in enumerate(zip(starts, ends)):
        require(0 <= a < b <= frames, "Invalid interval")
        require(not owners[a:b].any(), "Overlapping intervals")
        owners[a:b] = i + 1
    return owners

def describe_path(path, expected_sha):
    with np.load(
        verified(path, expected_sha),
        allow_pickle=False
    ) as z:
        return {
            key: z[key].copy()
            for key in (
                "starts", "ends", "frame_labels",
                "mutable", "mutable_frames"
            )
        }

def load_helpers():
    path = journal(PARENT) / "package/reproduce.py"

    verified(
        path,
        "baf8f0174acd7172183f6e0fa63055d843d6925601a79102f8108f6d36409f46"
    )

    # Safe main guard: load functions without executing
    # the registered parent experiment.
    return runpy.run_path(
        str(path), run_name="registered_parent"
    )

def extract():
    h = load_helpers()
    src = h["sources"]()

    parent_package = h["package"](PARENT)
    parent_local = h["private"](PARENT)

    old_package = h["package"]("GNB-SING-19B-3")
    old_local = h["private"]("GNB-SING-19B-3")

    freeze = read(parent_package / "prediction-freeze.json")
    old_freeze = read(old_package / "prediction-freeze.json")

    require(
        freeze["paths"] == 20
        and freeze["combined_control_exactly_reproduced"]
        and not freeze["reference_timestamps_opened"],
        "Invalid 19C-2 prediction freeze"
    )

    inv = {
        (r["recording"], r["profile"]): r
        for r in read(verified(
            parent_package / "repair-inventory.json",
            freeze["inventory_sha256"]
        ))
    }

    old_inv = {
        (r["recording"], r["profile"]): r
        for r in read(verified(
            old_package / "repair-inventory.json",
            old_freeze["inventory_sha256"]
        ))
    }

    regions = read(verified(
        parent_local / "private-repair-regions.json",
        freeze["private_region_sha256"]
    ))

    require(len(regions) == 163, "Region count mismatch")

    all_features = []
    all_paths = {}
    source_identities = []

    for item in src["inputs"]:
        name = item["recording"]
        sequence = [
            row["phone"]
            for row in item["lexical_sequence"]
        ]

        target = np.asarray([
            src["mapping"]["lexical_mapping"][p]["sofa_id"]
            for p in sequence
        ])

        record, starts, ends, labels = h["baseline"](src, name)

        dt = record["frame_period_seconds"]
        center = record["first_frame_center_seconds"]
        origin = center - dt / 2
        T = record["frames"]
        N = len(sequence)

        require(len(starts) == len(ends) == N, "Occurrence mismatch")
        require(len(labels) == T, "Frame count mismatch")

        emission = src["emissions"][name]

        require(
            emission["emission_sha256"]
            == record["source_emission_sha256"],
            "Emission provenance mismatch"
        )

        require(
            emission["frames"] == T
            and abs(emission["frame_period_seconds"] - dt) < 1e-12
            and abs(emission["first_frame_center_seconds"] - center) < 1e-12,
            "Acoustic clock mismatch"
        )

        emission_path = verified(
            src["local18"] / "private-sofa-emissions" / f"{name}.npz",
            emission["emission_sha256"]
        )

        with np.load(emission_path, allow_pickle=False) as z:
            logits = z["frame_logits"].astype(np.float64)

        require(
            logits.shape == (T, 40)
            and np.isfinite(logits).all(),
            "Invalid acoustic evidence"
        )

        feature_rows = {
            row["occurrence"]: row
            for row in src["features"]
            if row["recording"] == name
        }

        require(len(feature_rows) == N, "Feature identity mismatch")

        for i, phone in enumerate(sequence):
            r = feature_rows[i + 1]
            require(
                r["phone"] == phone
                and r["predicted_frames"] == int(ends[i] - starts[i]),
                "Parent occurrence identity mismatch"
            )

        candidates = {
            "baseline": {
                "starts": starts,
                "ends": ends,
                "frame_labels": labels
            }
        }

        for profile in PROFILES[1:]:
            row = inv[(name, profile)]

            require(
                row["baseline_sha256"] == record["path_sha256"],
                "Repair baseline provenance mismatch"
            )

            candidates[profile] = describe_path(
                parent_local / "private-repair-paths"
                / f"{name}-{profile}.npz",
                row["path_sha256"]
            )

        previous = describe_path(
            old_local / "private-repair-paths"
            / f"{name}-combined_repair.npz",
            old_inv[(name, "combined_repair")]["path_sha256"]
        )

        for key in previous:
            require(
                np.array_equal(
                    previous[key],
                    candidates["combined_repair"][key]
                ),
                "Combined parent reproduction mismatch"
            )

        window_by_index = {}

        for w in regions:
            if w["recording"] != name:
                continue

            require(w["within_qualified_scope"], "Unqualified region")

            for i in range(w["first_index"], w["end_index"]):
                require(i not in window_by_index, "Overlapping region")
                window_by_index[i] = w

        all_paths[name] = {
            "sequence": sequence,
            "origin": origin,
            "center": center,
            "dt": dt,
            "frames": T,
            "profiles": {}
        }

        owners = {}

        for profile, path in candidates.items():
            a = path["starts"]
            b = path["ends"]

            require(len(a) == len(b) == N, "Candidate identity mismatch")

            owners[profile] = interval_owner(a, b, T)

            expected_labels = np.zeros(T, dtype=np.int16)

            for i in range(N):
                expected_labels[a[i]:b[i]] = target[i]

            require(
                np.array_equal(
                    expected_labels, path["frame_labels"]
                ),
                "Candidate frame label mismatch"
            )

            if profile != "baseline":
                mutable = path["mutable"]

                require(
                    np.array_equal(
                        mutable,
                        np.asarray([
                            i in window_by_index for i in range(N)
                        ])
                    ),
                    "Mutable occurrence mask mismatch"
                )

                require(
                    np.array_equal(a[~mutable], starts[~mutable])
                    and np.array_equal(b[~mutable], ends[~mutable]),
                    "Outside-region change"
                )

            all_paths[name]["profiles"][profile] = {
                "starts": a.tolist(),
                "ends": b.tolist()
            }

        context_frames = int(np.ceil(CONTEXT_SECONDS / dt))

        for i, phone in enumerate(sequence):
            if phone not in VOWELS:
                continue

            left = max(0, int(starts[i]) - context_frames)
            right = min(T, int(ends[i]) + context_frames)

            x = logits[left:right]
            target_id = int(target[i])

            score = x[:, target_id]
            other = np.max(
                np.delete(x, target_id, axis=1), axis=1
            )

            support = score > other
            beats_silence = score > x[:, 0]

            support_runs = runs(support, left)
            silence_margin_runs = runs(beats_silence, left)

            window = window_by_index.get(i)

            row = {
                "recording": name,
                "occurrence": i + 1,
                "phone": phone,
                "context": [left, right],
                "strict_target_top1_runs": support_runs,
                "target_beats_silence_runs": silence_margin_runs,
                "region": window,
                "nearby_same_label_occurrences": [
                    j + 1 for j in range(N)
                    if j != i
                    and sequence[j] == phone
                    and starts[j] < right
                    and ends[j] > left
                ],
                "profiles": {}
            }

            for profile, path in candidates.items():
                a = int(path["starts"][i])
                b = int(path["ends"][i])

                own = owners[profile][left:right]

                inside_support = overlap(support_runs, a, b)
                total_support = int(support.sum())

                ctc = feature_rows[i + 1]["ctc"]

                disagreement = {}

                for engine in ("sofa_acoustic", "alternate_acoustic"):
                    median = ctc[engine].get("median_seconds")

                    disagreement[engine] = (
                        None if median is None else
                        abs(origin + a * dt - median) * 1000
                    )

                duration = (b - a) * dt * 1000

                flags = {
                    "outside_repair_region": window is None,
                    "predicted_duration_at_most_100ms": duration <= 100,
                    "target_top1_below_half": (
                        inside_support / (b - a) < 0.5
                    ),
                    "target_support_outside_interval": (
                        total_support > inside_support
                    ),
                    "both_ctc_disagree_100ms": (
                        None if any(
                            v is None for v in disagreement.values()
                        ) else all(
                            v > 100 for v in disagreement.values()
                        )
                    )
                }

                row["profiles"][profile] = {
                    "start": a,
                    "end": b,
                    "duration_ms": duration,
                    "target_top1_inside_frames": inside_support,
                    "target_top1_context_frames": total_support,
                    "target_top1_inside_fraction": inside_support / (b - a),
                    "support_assigned_silence_frames": int(
                        (support & (own == 0)).sum()
                    ),
                    "support_assigned_other_occurrences_frames": int(
                        (support & (own != 0) & (own != i + 1)).sum()
                    ),
                    "mean_target_silence_margin": float(
                        (score - x[:, 0]).mean()
                    ),
                    "ctc_disagreement_ms": disagreement,
                    "flags": flags
                }

            all_features.append(row)

        source_identities.append({
            "recording": name,
            "baseline_path_sha256": record["path_sha256"],
            "emission_sha256": emission["emission_sha256"],
            "combined_path_sha256": inv[
                (name, "combined_repair")
            ]["path_sha256"],
            "constant_path_sha256": inv[
                (name, "constant_preservation")
            ]["path_sha256"]
        })

        print("Frozen features extracted:", name, flush=True)

    require(
        sum(len(x["sequence"]) for x in all_paths.values()) == 1852,
        "Frozen target count changed"
    )

    save("private-vowel-features.json", all_features)
    save("private-occurrence-paths.json", all_paths)
    save("private-source-identities.json", source_identities)

    save("diagnostic-freeze.json", {
        "protocol_sha256": sha(OUT / "diagnostic-protocol.json"),
        "features_sha256": sha(OUT / "private-vowel-features.json"),
        "paths_sha256": sha(OUT / "private-occurrence-paths.json"),
        "source_identities_sha256": sha(
            OUT / "private-source-identities.json"
        ),
        "recordings": 4,
        "lexical_occurrences": 1852,
        "vowel_occurrences": len(all_features),
        "profiles": list(PROFILES),
        "reference_timestamps_opened": False,
        "predictions_changed": False,
        "new_inference": False
    })

    return h, src

def aggregate(rows):
    n = len(rows)

    if not n:
        return {"occurrences": 0}

    result = {
        "occurrences": n,
        "joint_successes": sum(r["joint_success"] for r in rows),
        "joint_failures": sum(not r["joint_success"] for r in rows),
        "severe_failures": sum(r["severe"] for r in rows),
        "joint_within_100ms_percent": (
            100 * sum(r["joint_success"] for r in rows) / n
        )
    }

    for field in ("entry", "exit", "duration"):
        e = np.asarray([
            r[f"{field}_error_ms"] for r in rows
        ])

        result[field] = {
            "mae_ms": float(np.abs(e).mean()),
            "median_absolute_error_ms": float(
                np.median(np.abs(e))
            ),
            "p95_absolute_error_ms": float(
                np.percentile(np.abs(e), 95)
            ),
            "maximum_absolute_error_ms": float(np.abs(e).max()),
            "signed_bias_ms": float(e.mean())
        }

    return result

def flag_summary(rows, key):
    if not rows:
        return {}

    output = {}

    names = sorted({
        name for row in rows
        for name in row[key]
    })

    for name in names:
        known = [
            r for r in rows
            if r[key].get(name) is not None
        ]

        flagged = [
            r for r in known
            if r[key][name]
        ]

        tp = sum(not r["joint_success"] for r in flagged)
        severe_tp = sum(r["severe"] for r in flagged)

        failures = sum(not r["joint_success"] for r in known)
        severe = sum(r["severe"] for r in known)

        output[name] = {
            "eligible": len(known),
            "missing": len(rows) - len(known),
            "flagged": len(flagged),
            "joint_failures_flagged": tp,
            "severe_failures_flagged": severe_tp,
            "failure_precision": (
                tp / len(flagged) if flagged else None
            ),
            "failure_recall": (
                tp / failures if failures else None
            ),
            "severe_recall": (
                severe_tp / severe if severe else None
            )
        }

    return output

def score(h, src):
    freeze_path = OUT / "diagnostic-freeze.json"
    freeze_sha = sha(freeze_path)
    freeze = read(freeze_path)

    require(
        not freeze["reference_timestamps_opened"],
        "Feature isolation failure"
    )

    verified(
        OUT / "diagnostic-protocol.json",
        freeze["protocol_sha256"]
    )

    features = read(verified(
        OUT / "private-vowel-features.json",
        freeze["features_sha256"]
    ))

    paths = read(verified(
        OUT / "private-occurrence-paths.json",
        freeze["paths_sha256"]
    ))

    verified(
        OUT / "private-source-identities.json",
        freeze["source_identities_sha256"]
    )

    # First access to private scoring timestamps.
    refs = {
        r["recording"]: r
        for r in read(verified(
            src["local17"] / "private-scoring-references.json",
            src["pilot"]["private_reference_manifest_sha256"]
        ))
    }

    indexed_features = {
        (r["recording"], r["occurrence"]): r
        for r in features
    }

    all_scored = {p: [] for p in PROFILES}
    vowel_scored = {p: [] for p in PROFILES}

    for name, rec in paths.items():
        ref = refs[name]["lexical_references"]

        dt = rec["dt"]
        origin = rec["origin"]
        center = rec["center"]
        T = rec["frames"]

        for profile in PROFILES:
            path = rec["profiles"][profile]
            starts = np.asarray(path["starts"])
            ends = np.asarray(path["ends"])

            owners = interval_owner(starts, ends, T)

            scores = h["occurrence_metrics"](
                starts, ends, ref, origin, dt, rec["sequence"]
            )

            for row in scores:
                row["recording"] = name
                all_scored[profile].append(row)

                occurrence = row["occurrence"]
                i = occurrence - 1

                feature = indexed_features.get((name, occurrence))

                if feature is None:
                    continue

                f = feature["profiles"][profile]
                reference = ref[i]

                ra = float(reference["start_seconds"])
                rb = float(reference["end_seconds"])

                left, right = feature["context"]

                frame_a = max(0, int(np.ceil((ra - center) / dt)))
                frame_b = min(T, int(np.ceil((rb - center) / dt)))

                a = max(left, frame_a)
                b = min(right, frame_b)
                b = max(a, b)

                ref_frames = max(0, frame_b - frame_a)
                covered = max(0, b - a)

                support_mask = np.zeros(covered, dtype=bool)

                for s, e in feature["strict_target_top1_runs"]:
                    x = max(a, s)
                    y = min(b, e)

                    if x < y:
                        support_mask[x-a:y-a] = True

                own = owners[a:b]

                support_count = int(support_mask.sum())

                silence_support = int(
                    (support_mask & (own == 0)).sum()
                )

                competing_support = int(
                    (
                        support_mask
                        & (own != 0)
                        & (own != occurrence)
                    ).sum()
                )

                same_label_support = 0

                for j in feature["nearby_same_label_occurrences"]:
                    same_label_support += int(
                        (support_mask & (own == j)).sum()
                    )

                window = feature["region"]
                outside_window = None
                fixed_anchor_error = None
                anchor_intrusion = None
                anchor_available = 0
                anchor_errors = []

                if window is not None:
                    wl = origin + window["left_frame"] * dt
                    wr = origin + window["right_frame"] * dt

                    outside_window = ra < wl or rb > wr

                    first = window["first_index"]
                    last = window["end_index"]

                    intrusions = []

                    if first > 0 and ref[first-1]["scoring_eligible"]:
                        anchor_available += 1

                        pred = origin + ends[first-1] * dt
                        actual = float(ref[first-1]["end_seconds"])

                        anchor_errors.append(
                            abs(pred - actual) * 1000
                        )

                        intrusions.append(
                            pred > ra and actual <= ra
                        )

                    if last < len(ref) and ref[last]["scoring_eligible"]:
                        anchor_available += 1

                        pred = origin + starts[last] * dt
                        actual = float(ref[last]["start_seconds"])

                        anchor_errors.append(
                            abs(pred - actual) * 1000
                        )

                        intrusions.append(
                            pred < rb and actual >= rb
                        )

                    if anchor_available:
                        fixed_anchor_error = any(
                            x > 100 for x in anchor_errors
                        )
                        anchor_intrusion = any(intrusions)

                fully_covered = (
                    ref_frames > 0 and covered == ref_frames
                )

                diagnostic = {
                    "region_excluded": window is None,
                    "reference_outside_fixed_region": outside_window,
                    "fixed_anchor_error_over_100ms": fixed_anchor_error,
                    "fixed_anchor_intrudes_reference": anchor_intrusion,
                    "reference_context_incomplete": not fully_covered,
                    "weak_target_support_in_reference": (
                        support_count / covered < 0.5
                        if fully_covered else None
                    ),
                    "reference_support_assigned_silence": (
                        silence_support > 0 if covered else None
                    ),
                    "reference_support_assigned_other_occurrence": (
                        competing_support > 0 if covered else None
                    ),
                    "reference_support_assigned_same_label_occurrence": (
                        same_label_support > 0 if covered else None
                    )
                }

                vowel_scored[profile].append({
                    **row,
                    "reference_duration_ms": (rb - ra) * 1000,
                    "reference_frames": ref_frames,
                    "covered_reference_frames": covered,
                    "target_support_frames": support_count,
                    "support_assigned_silence_frames": silence_support,
                    "support_assigned_other_occurrences_frames": (
                        competing_support
                    ),
                    "support_assigned_same_label_frames": same_label_support,
                    "available_fixed_anchors": anchor_available,
                    "fixed_anchor_errors_ms": anchor_errors,
                    "reference_free_flags": f["flags"],
                    "diagnostic_flags": diagnostic
                })

    parent = read(
        journal(PARENT) / "package/results.json"
    )

    summary = {
        "overall": {},
        "sustained_vowels": {},
        "other_vowels": {},
        "by_recording": {},
        "reference_free_flags": {},
        "diagnostic_flags": {},
        "diagnostic_overlaps": {},
        "paired": {},
        "neighbour_metrics": {}
    }

    for profile in PROFILES:
        rows = all_scored[profile]

        require(len(rows) == 1846, "Scored denominator changed")

        overall = aggregate(rows)

        for field in ("entry", "exit", "duration"):
            require(
                abs(
                    overall[field]["mae_ms"]
                    - parent["overall"][profile][field]["mae_ms"]
                ) <= 1e-6,
                "Parent MAE reproduction failed"
            )

        summary["overall"][profile] = overall

        sustained = [
            r for r in vowel_scored[profile]
            if r["sustained_vowel"]
        ]

        ordinary = [
            r for r in vowel_scored[profile]
            if not r["sustained_vowel"]
        ]

        sustained_metrics = aggregate(sustained)

        require(
            len(sustained) == 87
            and sustained_metrics["joint_successes"] == 59
            and sustained_metrics["severe_failures"] == 12,
            "Sustained parent reproduction failed"
        )

        for field in ("entry", "exit", "duration"):
            require(
                abs(
                    sustained_metrics[field]["mae_ms"]
                    - parent["sustained_vowels"][profile][field]["mae_ms"]
                ) <= 1e-6,
                "Sustained MAE reproduction failed"
            )

        summary["sustained_vowels"][profile] = sustained_metrics
        summary["other_vowels"][profile] = aggregate(ordinary)

        summary["reference_free_flags"][profile] = {
            "all_vowels": flag_summary(
                vowel_scored[profile], "reference_free_flags"
            ),
            "sustained_vowels": flag_summary(
                sustained, "reference_free_flags"
            ),
            "other_vowels": flag_summary(
                ordinary, "reference_free_flags"
            )
        }

        summary["diagnostic_flags"][profile] = {
            "sustained_vowels": flag_summary(
                sustained, "diagnostic_flags"
            ),
            "other_vowels": flag_summary(
                ordinary, "diagnostic_flags"
            )
        }

        severe = [r for r in sustained if r["severe"]]

        combinations = Counter()

        for row in severe:
            flags = [
                key for key, value in row["diagnostic_flags"].items()
                if value is True
            ]

            combinations[
                " + ".join(sorted(flags)) if flags else "unresolved"
            ] += 1

        summary["diagnostic_overlaps"][profile] = {
            "severe_denominator": len(severe),
            "combinations": dict(combinations)
        }

        summary["by_recording"][profile] = {}

        for k, name in enumerate(sorted(paths), 1):
            subset = [
                r for r in sustained
                if r["recording"] == name
            ]

            summary["by_recording"][profile][f"recording_{k}"] = {
                "metrics": aggregate(subset),
                "diagnostics": flag_summary(
                    subset, "diagnostic_flags"
                ),
                "reference_frames": sum(
                    r["reference_frames"] for r in subset
                ),
                "covered_reference_frames": sum(
                    r["covered_reference_frames"] for r in subset
                ),
                "target_support_frames": sum(
                    r["target_support_frames"] for r in subset
                ),
                "support_assigned_silence_frames": sum(
                    r["support_assigned_silence_frames"]
                    for r in subset
                ),
                "support_assigned_other_occurrences_frames": sum(
                    r["support_assigned_other_occurrences_frames"]
                    for r in subset
                )
            }

        neighbours = {
            (r["recording"], r["occurrence"] + delta)
            for r in sustained
            for delta in (-1, 1)
        }

        summary["neighbour_metrics"][profile] = aggregate([
            r for r in rows
            if (r["recording"], r["occurrence"]) in neighbours
        ])

    for first, second in itertools.combinations(PROFILES, 2):
        left = {
            (r["recording"], r["occurrence"]): r
            for r in vowel_scored[first]
            if r["sustained_vowel"]
        }

        right = {
            (r["recording"], r["occurrence"]): r
            for r in vowel_scored[second]
            if r["sustained_vowel"]
        }

        require(left.keys() == right.keys(), "Paired identity mismatch")

        pairs = [(left[k], right[k]) for k in left]

        summary["paired"][f"{first}_to_{second}"] = {
            "occurrences": len(pairs),
            "joint_recovered": sum(
                not a["joint_success"] and b["joint_success"]
                for a, b in pairs
            ),
            "joint_regressed": sum(
                a["joint_success"] and not b["joint_success"]
                for a, b in pairs
            ),
            "severe_recovered": sum(
                a["severe"] and not b["severe"]
                for a, b in pairs
            ),
            "new_severe": sum(
                not a["severe"] and b["severe"]
                for a, b in pairs
            ),
            "severe_persistent": sum(
                a["severe"] and b["severe"]
                for a, b in pairs
            )
        }

    require(
        sha(freeze_path) == freeze_sha,
        "Diagnostic freeze changed during scoring"
    )

    save("private-scored-vowels.json", vowel_scored)
    save("diagnostic-summary.json", summary)

    return summary

def main():
    started = time.monotonic()

    save("diagnostic-protocol.json", {
        "experiment": EXP,
        "coordinator_guidance": 7276059372,
        "worker_protocol": 7276118251,
        "profiles": list(PROFILES),
        "context_seconds_each_side_of_baseline": CONTEXT_SECONDS,
        "strict_target_top1": True,
        "target_support_thresholds_fitted": False,
        "short_duration_ms": 100,
        "ctc_disagreement_ms": 100,
        "fixed_anchor_error_ms": 100,
        "sustained_reference_duration_seconds": 1,
        "low_target_support_fraction": 0.5,
        "reference_free_features_before_scoring": True,
        "pitch_voicing_evidence_available": False,
        "cpu_only_cached_diagnostic": True,
        "new_inference": False,
        "decoder_execution": False,
        "predictions_changed": False,
        "production_changes": False
    })

    h, src = extract()

    print("=== DIAGNOSTIC FEATURES FROZEN ===", flush=True)

    summary = score(h, src)

    RESULT.update({
        "complete": True,
        "citation": src["citation"],
        "recordings": 4,
        "scored_occurrences_per_profile": 1846,
        "overall": summary["overall"],
        "sustained_vowels": summary["sustained_vowels"],
        "paired": summary["paired"],
        "diagnostic_overlaps": summary["diagnostic_overlaps"],
        "reference_free_flags": summary["reference_free_flags"],
        "diagnostic_flags": summary["diagnostic_flags"],
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            "Previously exposed four-recording development cohort.",
            "Known-text timing, not blind lyric recognition.",
            "CTC evidence is not calibrated physical timing.",
            "Frame-level acoustic support is not independent ground truth.",
            "Nearby same-label phones may share acoustic evidence.",
            "Diagnostic context is fixed and can truncate evidence.",
            "Reference-dependent classifications are not deployable selectors.",
            "No qualified pitch or voicing evidence available.",
            "Associations do not establish causation.",
            "No production selection or independent validation."
        ]
    })

    save("results.json", RESULT)
    save("status.json", {"scientific_status": "executed"})

    print(json.dumps({
        "overall": summary["overall"],
        "sustained_vowels": summary["sustained_vowels"],
        "paired": summary["paired"],
        "diagnostic_overlaps": summary["diagnostic_overlaps"],
        "diagnostic_flags": {
            p: summary["diagnostic_flags"][p]["sustained_vowels"]
            for p in PROFILES
        }
    }, indent=2), flush=True)

if __name__ == "__main__":
    save("results.json", RESULT)

    try:
        main()
    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)
        save("status.json", {"scientific_status": "failed"})

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        raise
