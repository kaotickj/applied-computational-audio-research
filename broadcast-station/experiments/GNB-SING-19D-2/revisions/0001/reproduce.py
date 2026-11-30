import hashlib
import itertools
import json
import math
import runpy
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.home() / "AgentShared/research"
OUT = Path.cwd()

EXP = "GNB-SING-19D-2"
PARENT = "GNB-SING-19D-1"

PROFILES = (
    "baseline",
    "combined_repair",
    "constant_preservation"
)

PARENT_COMMIT = "874b9d1b3781efc3aefb0620a46fadda03bc6840"

PARENT_RUNNER_SHA = (
    "101fa40799f741b86f0ec148af2d2dad22683"
    "fee5b7ddc0752b7806a496919a2"
)

PARENT_FREEZE_SHA = (
    "c78f1efcd0fee8a8b9722c5151a371bca040"
    "14b99800e817b83404ea2a3676a5"
)

REFERENCES = [
    {
        "id": "Duan2013",
        "citation": (
            "Duan, Z., Fang, H., Li, B., Sim, K. C., "
            "and Wang, Y. (2013). The NUS Sung and "
            "Spoken Lyrics Corpus: A Quantitative Comparison "
            "of Singing and Speech. APSIPA ASC 2013."
        ),
        "url": "https://doi.org/10.1109/APSIPA.2013.6694316",
        "application": (
            "Corpus identity and phone annotation provenance. "
            "The existing four-recording exposed subset is reused."
        ),
        "limitation": (
            "This subset is not independent validation of the "
            "complete corpus or of Goodneighbor Blues."
        )
    },
    {
        "id": "ChangLee2017",
        "citation": (
            "Chang, S., and Lee, K. (2017). Lyrics-to-Audio "
            "Alignment by Unsupervised Discovery of Repetitive "
            "Patterns in Vowel Acoustics. IEEE Access."
        ),
        "url": "https://doi.org/10.1109/ACCESS.2017.2738558",
        "application": (
            "Repeated vowel acoustics motivate separating "
            "phoneme-class evidence from occurrence identity."
        ),
        "limitation": (
            "Canonical time warping is not implemented here. "
            "Shared-label support cannot identify a unique occurrence."
        )
    },
    {
        "id": "Huang2022",
        "citation": (
            "Huang, J., Benetos, E., and Ewert, S. (2022). "
            "Improving Lyrics Alignment through Joint Pitch Detection. "
            "ICASSP 2022."
        ),
        "url": "https://arxiv.org/abs/2202.01646",
        "application": (
            "Motivates investigating alignment errors at "
            "more than one temporal scale."
        ),
        "limitation": (
            "No pitch detection, line-boundary model, "
            "multitask training or new inference is performed."
        )
    },
    {
        "id": "Chu2026",
        "citation": (
            "Chu, W., et al. (2026). FA-Bench: A Benchmark "
            "for Phone- and Word-Level Timestamp Accuracy in "
            "Forced Alignment and ASR on Clean and Noisy Speech. "
            "arXiv:2609.32396v2."
        ),
        "url": "https://arxiv.org/abs/2609.32396v2",
        "application": (
            "Supports separate evaluation of known-text alignment "
            "and recognized-transcript timing."
        ),
        "limitation": (
            "Speech benchmark preprint. Its benchmark results "
            "and calibration properties are not transferred to singing."
        )
    },
    {
        "id": "SOFA",
        "citation": (
            "SOFA: Singing-Oriented Forced Aligner. "
            "Upstream implementation and SOFA-combined model card."
        ),
        "url": "https://github.com/qiuqiao/SOFA",
        "additional_url": "https://huggingface.co/Silasimo/SOFA-combined",
        "application": (
            "Provenance of inherited native acoustic emission scores "
            "captured in GNB-SING-18A."
        ),
        "limitation": (
            "No model loading or training in this experiment. "
            "Acoustic scores are not calibrated physical probabilities."
        )
    },
    {
        "id": "Wav2Vec2",
        "citation": (
            "Meta/Facebook. wav2vec2-lv-60-espeak-cv-ft. "
            "Published phoneme-recognition model card."
        ),
        "url": "https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft",
        "application": (
            "Provenance of inherited alternate CTC evidence "
            "used by the frozen dual-disagreement flag."
        ),
        "limitation": (
            "No new model inference. CTC event locations "
            "are not physical phoneme boundaries."
        )
    }
]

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
    "ai_assistance": "ChatGPT",
    "references": REFERENCES
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def verified(path, expected):
    path = Path(path)
    require(sha(path) == expected, "Frozen checksum mismatch")
    return path

def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)

def journal(exp):
    return ROOT / "experiment-journals" / f"broadcast-station--{exp}--1"

def load_parent():
    p = journal(PARENT) / "package"

    runner = verified(p / "reproduce.py", PARENT_RUNNER_SHA)
    freeze = read(verified(
        p / "diagnostic-freeze.json", PARENT_FREEZE_SHA
    ))

    require(
        freeze["vowel_occurrences"] == 785
        and freeze["lexical_occurrences"] == 1852
        and freeze["recordings"] == 4
        and not freeze["reference_timestamps_opened"],
        "Unexpected parent diagnostic freeze"
    )

    old = runpy.run_path(
        str(runner),
        run_name="registered_19d1_parent"
    )

    h = old["load_helpers"]()
    src = h["sources"]()

    local = h["private"](PARENT)
    h["package"](PARENT)

    paths = read(verified(
        local / "private-occurrence-paths.json",
        freeze["paths_sha256"]
    ))

    features = read(verified(
        local / "private-vowel-features.json",
        freeze["features_sha256"]
    ))

    identities = read(verified(
        local / "private-source-identities.json",
        freeze["source_identities_sha256"]
    ))

    return old, h, src, paths, features, identities

def acoustic_features(x, classes):
    ranks = np.empty((len(classes), len(x)), dtype=np.uint8)
    margins = np.empty((len(classes), len(x)), dtype=np.float64)
    silence = np.empty_like(margins)

    for k, c in enumerate(classes):
        target = x[:, c]

        ranks[k] = (
            1 + (x > target[:, None]).sum(axis=1)
        )

        other = np.max(
            np.delete(x, c, axis=1), axis=1
        )

        margins[k] = target - other
        silence[k] = target - x[:, 0]

    return ranks, margins, silence

def qualify():
    x = np.array([
        [0., 3., 1.],
        [3., 1., 2.],
        [0., 2., 2.]
    ])

    ranks, margin, silence = acoustic_features(x, [1])

    require(ranks.tolist() == [[1, 3, 1]], "Rank oracle failed")
    require(margin.tolist() == [[2., -2., 0.]], "Margin oracle failed")
    require(silence.tolist() == [[3., -2., 2.]], "Silence oracle failed")

    require(
        (margin > 0).tolist() == [[True, False, False]],
        "Strict-top1 tie handling failed"
    )

def extract(h, src, paths, features, identities):
    folder = OUT / "private-full-recording-features"
    folder.mkdir()

    identity_index = {
        row["recording"]: row for row in identities
    }

    inventory = []

    for item in src["inputs"]:
        name = item["recording"]
        rec = paths[name]
        identity = identity_index[name]

        sequence = [
            row["phone"] for row in item["lexical_sequence"]
        ]

        require(
            sequence == rec["sequence"],
            "Frozen occurrence identity changed"
        )

        target = np.array([
            src["mapping"]["lexical_mapping"][p]["sofa_id"]
            for p in sequence
        ], dtype=np.int16)

        require(
            np.all((target > 0) & (target < 40)),
            "Invalid lexical mapping"
        )

        record, a, b, labels = h["baseline"](src, name)

        require(
            record["path_sha256"] == identity["baseline_path_sha256"]
            and a.tolist() == rec["profiles"]["baseline"]["starts"]
            and b.tolist() == rec["profiles"]["baseline"]["ends"],
            "Baseline identity changed"
        )

        emission = src["emissions"][name]

        require(
            emission["emission_sha256"]
            == identity["emission_sha256"]
            == record["source_emission_sha256"],
            "Emission identity changed"
        )

        T = rec["frames"]

        require(
            record["frames"] == T
            and emission["frames"] == T
            and abs(record["frame_period_seconds"] - rec["dt"]) < 1e-12
            and abs(emission["frame_period_seconds"] - rec["dt"]) < 1e-12
            and abs(
                emission["first_frame_center_seconds"] - rec["center"]
            ) < 1e-12,
            "Frame clock changed"
        )

        source = verified(
            src["local18"] / "private-sofa-emissions" / f"{name}.npz",
            emission["emission_sha256"]
        )

        with np.load(source, allow_pickle=False) as z:
            x = z["frame_logits"].astype(np.float64)

        require(
            x.shape == (T, 40) and np.isfinite(x).all(),
            "Invalid full-recording acoustic evidence"
        )

        classes = sorted(set(target.tolist()))

        rank, margin, silence = acoustic_features(x, classes)

        path = folder / f"{name}.npz"

        np.savez(
            path,
            classes=np.asarray(classes, dtype=np.int16),
            target=target,
            rank=rank,
            margin=margin,
            silence_margin=silence
        )

        inventory.append({
            "recording": name,
            "frames": T,
            "mapped_classes": len(classes),
            "occurrences": len(sequence),
            "emission_sha256": emission["emission_sha256"],
            "feature_sha256": sha(path)
        })

        print(
            "Full-recording features frozen:",
            name, T, "frames",
            flush=True
        )

    save("private-feature-inventory.json", inventory)
    save("private-occurrence-paths.json", paths)
    save("private-vowel-features.json", features)

    require(
        sum(row["occurrences"] for row in inventory) == 1852,
        "Occurrence denominator changed"
    )

    save("diagnostic-freeze.json", {
        "complete": True,
        "parent_commit": PARENT_COMMIT,
        "parent_freeze_sha256": PARENT_FREEZE_SHA,
        "protocol_sha256": sha(OUT / "diagnostic-protocol.json"),
        "inventory_sha256": sha(OUT / "private-feature-inventory.json"),
        "paths_sha256": sha(OUT / "private-occurrence-paths.json"),
        "vowel_features_sha256": sha(OUT / "private-vowel-features.json"),
        "recordings": 4,
        "lexical_occurrences": 1852,
        "vowel_occurrences": len(features),
        "reference_timestamps_opened": False,
        "predictions_changed": False,
        "new_inference": False
    })

def summarize_interval(rank, margin, silence, a, b):
    if b <= a:
        return None

    return {
        "frames": b - a,
        "strict_top1_frames": int((margin[a:b] > 0).sum()),
        "target_beats_silence_frames": int((silence[a:b] > 0).sum()),
        "mean_rank": float(rank[a:b].mean()),
        "median_rank": float(np.median(rank[a:b])),
        "mean_margin": float(margin[a:b].mean()),
        "mean_silence_margin": float(silence[a:b].mean())
    }

def direction(row):
    a = row["entry_error_ms"]
    b = row["exit_error_ms"]

    if a > 100 and b > 100:
        return 1

    if a < -100 and b < -100:
        return -1

    return 0

def contiguous_length(index, i, predicate, edge=None):
    if i not in index or not predicate(index[i]):
        return 0

    lo = hi = i

    while (
        lo - 1 in index
        and predicate(index[lo - 1])
        and (edge is None or edge(index[lo - 1], index[lo]))
    ):
        lo -= 1

    while (
        hi + 1 in index
        and predicate(index[hi + 1])
        and (edge is None or edge(index[hi], index[hi + 1]))
    ):
        hi += 1

    return hi - lo + 1

def score(old, h, src):
    freeze_path = OUT / "diagnostic-freeze.json"
    freeze_sha = sha(freeze_path)
    freeze = read(freeze_path)

    require(
        freeze["complete"]
        and not freeze["reference_timestamps_opened"],
        "Incomplete reference-free freeze"
    )

    verified(
        OUT / "diagnostic-protocol.json",
        freeze["protocol_sha256"]
    )

    inventory = read(verified(
        OUT / "private-feature-inventory.json",
        freeze["inventory_sha256"]
    ))

    paths = read(verified(
        OUT / "private-occurrence-paths.json",
        freeze["paths_sha256"]
    ))

    old_features = read(verified(
        OUT / "private-vowel-features.json",
        freeze["vowel_features_sha256"]
    ))

    for row in inventory:
        verified(
            OUT / "private-full-recording-features"
            / f"{row['recording']}.npz",
            row["feature_sha256"]
        )

    feature_index = {
        (r["recording"], r["occurrence"]): r
        for r in old_features
    }

    # First access to evaluation timestamps.
    refs = {
        r["recording"]: r
        for r in read(verified(
            src["local17"] / "private-scoring-references.json",
            src["pilot"]["private_reference_manifest_sha256"]
        ))
    }

    scored = {p: [] for p in PROFILES}

    for item in inventory:
        name = item["recording"]
        rec = paths[name]
        seq = rec["sequence"]
        T = rec["frames"]
        dt = rec["dt"]
        origin = rec["origin"]
        center = rec["center"]

        reference = refs[name]["lexical_references"]

        with np.load(
            OUT / "private-full-recording-features" / f"{name}.npz",
            allow_pickle=False
        ) as z:
            classes = z["classes"].copy()
            targets = z["target"].copy()
            rank = z["rank"].copy()
            margin = z["margin"].copy()
            silence = z["silence_margin"].copy()

        class_index = {
            int(c): k for k, c in enumerate(classes)
        }

        owner_class = np.r_[0, targets]

        for profile in PROFILES:
            p = rec["profiles"][profile]
            starts = np.asarray(p["starts"])
            ends = np.asarray(p["ends"])

            owners = old["interval_owner"](starts, ends, T)

            rows = h["occurrence_metrics"](
                starts, ends, reference,
                origin, dt, seq
            )

            index = {
                r["occurrence"] - 1: r for r in rows
            }

            for row in rows:
                i = row["occurrence"] - 1
                ref = reference[i]
                target = int(targets[i])
                k = class_index[target]

                ra = float(ref["start_seconds"])
                rb = float(ref["end_seconds"])

                raw_a = math.ceil((ra - center) / dt)
                raw_b = math.ceil((rb - center) / dt)

                expected = max(0, raw_b - raw_a)

                a = max(0, min(T, raw_a))
                b = max(a, min(T, raw_b))

                covered = b - a
                full = expected > 0 and covered == expected

                ref_support = summarize_interval(
                    rank[k], margin[k], silence[k], a, b
                )

                pred_support = summarize_interval(
                    rank[k], margin[k], silence[k],
                    int(starts[i]), int(ends[i])
                )

                require(
                    pred_support is not None,
                    "Empty mandatory predicted occupancy"
                )

                own = owners[a:b]
                top = margin[k, a:b] > 0

                same_occ = top & (own == i + 1)
                assigned_silence = top & (own == 0)

                other_occ = (
                    top & (own != 0) & (own != i + 1)
                )

                same_label = (
                    other_occ & (owner_class[own] == target)
                )

                different_label = (
                    other_occ & (owner_class[own] != target)
                )

                require(
                    int(same_occ.sum())
                    + int(assigned_silence.sum())
                    + int(other_occ.sum())
                    == int(top.sum()),
                    "Support partition mismatch"
                )

                require(
                    int(same_label.sum()) + int(different_label.sum())
                    == int(other_occ.sum()),
                    "Competing support partition mismatch"
                )

                neighbours = [
                    index[j]
                    for j in (i - 1, i + 1)
                    if j in index
                ]

                distinct = [
                    n for n in neighbours
                    if n["phone"] != row["phone"]
                ]

                d = direction(row)

                coherent = contiguous_length(
                    index, i,
                    lambda r: d != 0 and direction(r) == d,
                    lambda x, y: x["phone"] != y["phone"]
                )

                cluster = contiguous_length(
                    index, i,
                    lambda r: not r["joint_success"]
                )

                duration_loss = row["duration_error_ms"] < -100

                isolated_loss = (
                    duration_loss
                    and all(n["joint_success"] for n in neighbours)
                    if len(neighbours) == 2 else None
                )

                feature = feature_index.get((name, i + 1))

                old_context_incomplete = None
                old_context_empty = None
                ctc_flag = None

                if feature is not None:
                    left, right = feature["context"]

                    old_covered = max(
                        0, min(b, right) - max(a, left)
                    )

                    old_context_incomplete = not (
                        covered > 0 and old_covered == covered
                    )

                    old_context_empty = old_covered == 0

                    ctc_flag = feature["profiles"][profile][
                        "flags"
                    ]["both_ctc_disagree_100ms"]

                weak = (
                    ref_support["strict_top1_frames"] / covered < 0.5
                    if full else None
                )

                flags = {
                    "reference_clock_incomplete": not full,
                    "weak_reference_target_support": weak,
                    "reference_support_assigned_silence": (
                        bool(assigned_silence.any()) if covered else None
                    ),
                    "reference_support_assigned_other_occurrence": (
                        bool(other_occ.any()) if covered else None
                    ),
                    "reference_support_assigned_same_label": (
                        bool(same_label.any()) if covered else None
                    ),
                    "reference_support_assigned_different_label": (
                        bool(different_label.any()) if covered else None
                    ),
                    "coherent_distinct_label_displacement": coherent >= 2,
                    "same_direction_endpoint_displacement": d != 0,
                    "opposing_endpoint_duration_loss": (
                        row["entry_error_ms"] > 100
                        and row["exit_error_ms"] < -100
                    ),
                    "duration_loss_over_100ms": duration_loss,
                    "isolated_duration_loss": isolated_loss
                }

                scored[profile].append({
                    **row,
                    "recording": name,
                    "is_vowel": feature is not None,
                    "reference_expected_frames": expected,
                    "reference_covered_frames": covered,
                    "reference_support": ref_support,
                    "predicted_support": pred_support,
                    "reference_support_own_frames": int(same_occ.sum()),
                    "reference_support_silence_frames": int(
                        assigned_silence.sum()
                    ),
                    "reference_support_other_frames": int(other_occ.sum()),
                    "reference_support_same_label_frames": int(
                        same_label.sum()
                    ),
                    "reference_support_different_label_frames": int(
                        different_label.sum()
                    ),
                    "displacement_direction": d,
                    "coherent_cluster_length": coherent,
                    "joint_failure_cluster_length": cluster,
                    "eligible_neighbours": len(neighbours),
                    "distinct_label_neighbours": len(distinct),
                    "distinct_label_neighbours_same_direction": sum(
                        d != 0 and direction(n) == d
                        for n in distinct
                    ),
                    "old_context_incomplete": old_context_incomplete,
                    "old_context_empty": old_context_empty,
                    "ctc_flag": ctc_flag,
                    "diagnostic_flags": flags
                })

    require(
        sha(freeze_path) == freeze_sha,
        "Feature freeze changed during scoring"
    )

    save("private-scored-occurrences.json", scored)

    return scored

def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None

def group_summary(old, rows):
    ref = [
        r["reference_support"] for r in rows
        if r["reference_support"] is not None
    ]

    pred = [r["predicted_support"] for r in rows]

    result = {
        "timing": old["aggregate"](rows),
        "reference_expected_frames": sum(
            r["reference_expected_frames"] for r in rows
        ),
        "reference_covered_frames": sum(
            r["reference_covered_frames"] for r in rows
        ),
        "missing_reference_support": len(rows) - len(ref),
        "reference_mean_occurrence_rank": mean(
            x["mean_rank"] for x in ref
        ),
        "predicted_mean_occurrence_rank": mean(
            x["mean_rank"] for x in pred
        ),
        "reference_mean_occurrence_margin": mean(
            x["mean_margin"] for x in ref
        ),
        "predicted_mean_occurrence_margin": mean(
            x["mean_margin"] for x in pred
        ),
        "reference_mean_occurrence_silence_margin": mean(
            x["mean_silence_margin"] for x in ref
        ),
        "reference_strict_top1_frames": sum(
            x["strict_top1_frames"] for x in ref
        ),
        "reference_beats_silence_frames": sum(
            x["target_beats_silence_frames"] for x in ref
        ),
        "predicted_frames": sum(x["frames"] for x in pred),
        "predicted_strict_top1_frames": sum(
            x["strict_top1_frames"] for x in pred
        ),
        "reference_support_partition": {
            key: sum(r[f"reference_support_{key}_frames"] for r in rows)
            for key in (
                "own", "silence", "other",
                "same_label", "different_label"
            )
        },
        "directions": dict(Counter(
            str(r["displacement_direction"]) for r in rows
        )),
        "coherent_cluster_lengths": dict(Counter(
            str(r["coherent_cluster_length"]) for r in rows
        )),
        "failure_cluster_lengths": dict(Counter(
            str(r["joint_failure_cluster_length"]) for r in rows
        )),
        "diagnostic_flags": old["flag_summary"](
            rows, "diagnostic_flags"
        )
    }

    ctc = [
        r for r in rows if r["ctc_flag"] is not None
    ]

    flagged = [r for r in ctc if r["ctc_flag"]]

    result["dual_ctc_flag"] = {
        "eligible": len(ctc),
        "missing": len(rows) - len(ctc),
        "flagged": len(flagged),
        "joint_failures_flagged": sum(
            not r["joint_success"] for r in flagged
        ),
        "severe_failures_flagged": sum(
            r["severe"] for r in flagged
        )
    }

    return result

def summarize(old, scored):
    parent = read(journal(PARENT) / "package/results.json")

    summary = {
        "overall": {},
        "sustained_vowels": {},
        "other_vowels": {},
        "cohorts": {},
        "by_recording": {},
        "diagnostic_overlaps": {},
        "paired": {}
    }

    for profile, rows in scored.items():
        require(len(rows) == 1846, "Lexical denominator mismatch")

        vowels = [r for r in rows if r["is_vowel"]]
        sustained = [r for r in vowels if r["sustained_vowel"]]
        ordinary = [r for r in vowels if not r["sustained_vowel"]]

        require(
            len(vowels) == 782
            and len(sustained) == 87
            and len(ordinary) == 695,
            "Vowel denominator mismatch"
        )

        severe = [r for r in sustained if r["severe"]]

        require(len(severe) == 12, "Severe denominator mismatch")

        require(
            sum(r["old_context_incomplete"] for r in severe) == 5
            and sum(r["old_context_empty"] for r in severe) == 2,
            "Parent context censoring reproduction failed"
        )

        overall = old["aggregate"](rows)
        sv = old["aggregate"](sustained)

        for key, value in (
            ("overall", overall),
            ("sustained_vowels", sv)
        ):
            for metric in ("entry", "exit", "duration"):
                require(
                    abs(
                        value[metric]["mae_ms"]
                        - parent[key][profile][metric]["mae_ms"]
                    ) <= 1e-6,
                    "Frozen parent metric mismatch"
                )

            for field in ("joint_successes", "severe_failures"):
                require(
                    value[field] == parent[key][profile][field],
                    "Frozen parent outcome mismatch"
                )

        summary["overall"][profile] = overall
        summary["sustained_vowels"][profile] = sv
        summary["other_vowels"][profile] = old["aggregate"](ordinary)

        neighbour_ids = {
            (r["recording"], r["occurrence"] + delta)
            for r in sustained
            for delta in (-1, 1)
        }

        neighbours = [
            r for r in rows
            if (r["recording"], r["occurrence"]) in neighbour_ids
        ]

        groups = {
            "all_vowels": vowels,
            "sustained_all": sustained,
            "sustained_successful": [
                r for r in sustained if r["joint_success"]
            ],
            "sustained_nonsevere_failure": [
                r for r in sustained
                if not r["joint_success"] and not r["severe"]
            ],
            "sustained_severe": severe,
            "previously_censored_severe": [
                r for r in severe if r["old_context_incomplete"]
            ],
            "ordinary_vowels": ordinary,
            "ordinary_successful": [
                r for r in ordinary if r["joint_success"]
            ],
            "ordinary_failed": [
                r for r in ordinary if not r["joint_success"]
            ],
            "adjacent_lexical_controls": neighbours
        }

        summary["cohorts"][profile] = {
            name: group_summary(old, group)
            for name, group in groups.items()
        }

        summary["by_recording"][profile] = {}

        for k, name in enumerate(sorted({
            r["recording"] for r in rows
        }), 1):
            summary["by_recording"][profile][f"recording_{k}"] = {
                "sustained": group_summary(old, [
                    r for r in sustained if r["recording"] == name
                ]),
                "ordinary": group_summary(old, [
                    r for r in ordinary if r["recording"] == name
                ])
            }

        overlaps = Counter()

        for r in severe:
            flags = [
                name for name, flag in r["diagnostic_flags"].items()
                if flag is True
            ]

            overlaps[
                " + ".join(sorted(flags)) if flags else "unresolved"
            ] += 1

        summary["diagnostic_overlaps"][profile] = {
            "denominator": 12,
            "combinations": dict(overlaps)
        }

    for a, b in itertools.combinations(PROFILES, 2):
        left = {
            (r["recording"], r["occurrence"]): r
            for r in scored[a] if r["sustained_vowel"]
        }

        right = {
            (r["recording"], r["occurrence"]): r
            for r in scored[b] if r["sustained_vowel"]
        }

        require(left.keys() == right.keys(), "Paired identity mismatch")

        pairs = [(left[k], right[k]) for k in left]

        summary["paired"][f"{a}_to_{b}"] = {
            "occurrences": len(pairs),
            "joint_recovered": sum(
                not x["joint_success"] and y["joint_success"]
                for x, y in pairs
            ),
            "joint_regressed": sum(
                x["joint_success"] and not y["joint_success"]
                for x, y in pairs
            ),
            "severe_persistent": sum(
                x["severe"] and y["severe"]
                for x, y in pairs
            )
        }

    return summary

def write_report(summary=None, error=None):
    lines = [
        "# GNB-SING-19D-2: Full-recording acoustic evidence",
        "",
        "## Research question",
        "",
        "Does the complete cached acoustic evidence distinguish "
        "weak phoneme-class support, occurrence competition, "
        "duration loss and sequence displacement?",
        "",
        "## Methodology and attribution",
        "",
        "The NUS corpus and phone annotations are attributed to "
        "Duan et al. [Duan2013]. The original exposed cohort and "
        "frozen reference policy are unchanged.",
        "",
        "Acoustic emission provenance is attributed to the inherited "
        "SOFA-combined and alternate Wav2Vec2 model sources "
        "[SOFA; Wav2Vec2]. No additional inference is performed.",
        "",
        "Repeated vowel acoustics motivate the class-versus-occurrence "
        "distinction [ChangLee2017]. Hierarchical timing work motivates "
        "the neighboring-phone investigation [Huang2022]. Neither "
        "published algorithm is implemented or reproduced here.",
        "",
        "Known-text timing remains separate from blind lyric recognition "
        "[Chu2026]. The prospective 98% recognition target is not a "
        "timing acceptance threshold.",
        "",
        "Frame ranks, acoustic margins, support partitioning and "
        "signed residual cluster diagnostics are original "
        "experimental procedures in this research program.",
        "",
        "All full-recording features and ordered occurrence paths "
        "are frozen before reference timestamp access. The existing "
        "100 ms and 500 ms timing definitions are preserved. "
        "The diagnostics do not alter predictions.",
        "",
        "Coordinator guidance:",
        "",
        "- https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7276467740",
        "- https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7276494034",
        "- https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7276791741",
        "- https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7277078898",
        "",
        "## Primary internal evidence",
        "",
        f"https://github.com/kaotickj/applied-computational-audio-research/tree/{PARENT_COMMIT}/broadcast-station/experiments/GNB-SING-19D-1/revisions/0001",
        "",
        "## Results",
        ""
    ]

    if summary is None:
        lines.append(
            f"Execution failed: {error}."
            if error else "Execution pending."
        )
    else:
        lines.extend([
            "| Profile | Sustained occurrences | Joint successes | Severe |",
            "| --- | ---: | ---: | ---: |"
        ])

        for p, m in summary["sustained_vowels"].items():
            lines.append(
                f"| {p} | {m['occurrences']} | "
                f"{m['joint_successes']} | {m['severe_failures']} |"
            )

        lines.extend(["", "### Severe sustained-vowel evidence", ""])

        for p in PROFILES:
            g = summary["cohorts"][p]["sustained_severe"]

            lines.extend([
                f"#### {p}",
                "",
                f"- Expected reference frames: {g['reference_expected_frames']}",
                f"- Covered reference frames: {g['reference_covered_frames']}",
                f"- Mean reference rank: {g['reference_mean_occurrence_rank']}",
                f"- Mean predicted rank: {g['predicted_mean_occurrence_rank']}",
                f"- Reference top1 support frames: {g['reference_strict_top1_frames']}",
                f"- Reference support partition: {json.dumps(g['reference_support_partition'])}",
                f"- Coherent cluster lengths: {json.dumps(g['coherent_cluster_lengths'])}",
                ""
            ])

        lines.extend([
            "Complete aggregate results, per-recording denominators, "
            "missingness, signed timing summaries, overlapping "
            "diagnostic flags and paired comparisons are preserved "
            "in diagnostic-summary.json.",
            "",
            "The diagnostic does not establish which intervention "
            "would improve timing. Subsequent implementation must "
            "be justified by the measured results."
        ])

    lines.extend([
        "",
        "## Limitations",
        "",
        "- Previously exposed development recordings.",
        "- Sustained vowels are concentrated in two recordings.",
        "- Acoustic class support is not occurrence identity.",
        "- Strict top1 and logit margins are not calibrated probabilities.",
        "- Frame observations are correlated.",
        "- Reference-dependent classifications are diagnostic only.",
        "- Cohorts can overlap; counts must not be added indiscriminately.",
        "- No qualified pitch or voicing cache is available.",
        "- No causal, production-readiness or independent-validation claim.",
        "- Literature metadata, abstracts and relevant model cards were "
        "checked; complete advisory-paper HTML was not accessible in "
        "this session. No claim of independently reviewing every full text.",
        "- Material AI assistance: ChatGPT.",
        "",
        "## References",
        ""
    ])

    for r in REFERENCES:
        lines.extend([
            f"### [{r['id']}]",
            "",
            r["citation"],
            "",
            r["url"],
            ""
        ])

        if "additional_url" in r:
            lines.extend([r["additional_url"], ""])

        lines.extend([
            f"Application: {r['application']}",
            "",
            f"Limitation: {r['limitation']}",
            ""
        ])

    (OUT / "report.md").write_text("\n".join(lines) + "\n")

def main():
    started = time.monotonic()

    qualify()

    save("diagnostic-protocol.json", {
        "experiment": EXP,
        "parent": PARENT_COMMIT,
        "coordinator_guidance": [
            7276467740, 7276494034, 7276791741, 7277078898
        ],
        "profiles": list(PROFILES),
        "feature_context": "Complete native recording",
        "rank": "1 + number of strictly greater class logits",
        "strict_top1": "Target logit greater than every other class",
        "target_margin": "Target logit minus largest other class logit",
        "silence_margin": "Target logit minus silence logit",
        "joint_tolerance_ms": 100,
        "severe_tolerance_ms": 500,
        "duration_loss_ms": 100,
        "sustained_reference_seconds": 1,
        "weak_support_fraction": 0.5,
        "coherent_displacement": (
            "Consecutive distinct-label occurrences with both "
            "endpoint residuals exceeding 100ms in the same direction"
        ),
        "isolated_duration_loss": (
            "Duration residual below -100ms and both eligible "
            "immediate neighbors jointly successful"
        ),
        "reference_free_features_before_scoring": True,
        "parameter_fitting": False,
        "pitch_voicing_available": False,
        "new_inference": False,
        "decoder_execution": False,
        "predictions_changed": False,
        "production_changes": False,
        "references": REFERENCES
    })

    old, h, src, paths, features, identities = load_parent()

    extract(h, src, paths, features, identities)

    print("=== FULL-RECORDING FEATURES FROZEN ===", flush=True)

    scored = score(old, h, src)
    summary = summarize(old, scored)

    save("diagnostic-summary.json", summary)
    write_report(summary)

    RESULT.update({
        "complete": True,
        "recordings": 4,
        "scored_occurrences_per_profile": 1846,
        "scored_vowels_per_profile": 782,
        "overall": summary["overall"],
        "sustained_vowels": summary["sustained_vowels"],
        "other_vowels": summary["other_vowels"],
        "diagnostic_overlaps": summary["diagnostic_overlaps"],
        "paired": summary["paired"],
        "severe_cohorts": {
            p: summary["cohorts"][p]["sustained_severe"]
            for p in PROFILES
        },
        "previously_censored_cohorts": {
            p: summary["cohorts"][p]["previously_censored_severe"]
            for p in PROFILES
        },
        "elapsed_seconds": time.monotonic() - started
    })

    save("results.json", RESULT)
    save("status.json", {"scientific_status": "executed"})

    print(json.dumps({
        "sustained_vowels": summary["sustained_vowels"],
        "paired": summary["paired"],
        "severe_cohorts": RESULT["severe_cohorts"],
        "previously_censored_cohorts": RESULT[
            "previously_censored_cohorts"
        ],
        "diagnostic_overlaps": summary["diagnostic_overlaps"]
    }, indent=2), flush=True)

if __name__ == "__main__":
    save("results.json", RESULT)
    save("diagnostic-freeze.json", {"complete": False})
    save("diagnostic-summary.json", {"complete": False})
    save("diagnostic-protocol.json", {"experiment": EXP})
    write_report()

    try:
        main()
    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)
        save("status.json", {"scientific_status": "failed"})
        write_report(error=type(exc).__name__)

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        raise
