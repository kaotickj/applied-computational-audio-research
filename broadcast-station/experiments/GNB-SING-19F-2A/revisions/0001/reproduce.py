import hashlib
import json
import math
import resource
import runpy
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path.home() / "AgentShared/research"
OUT = Path.cwd()
EXP = "GNB-SING-19F-2A"

PARENT_RUNNER_SHA = (
    "8305c9d057a9688d4dc79f124f656d496"
    "ebdc0bd89ce5d756e184c1d8a088c04"
)

PARENT_FREEZE_SHA = (
    "a124ac38fbdafbdc8fe8d6b01fa8a0c7f"
    "9deeccbeda794af8b07599f289260c7"
)

SOFA_REVISION = (
    "9549c6a86d16019c817eefe4bb8183405da524cc"
)

SOFA_TASK_BLOB = (
    "1fb85f7499ff0b79b90dd970873e6542e23ed427"
)

VOWELS = {
    "aa", "ae", "ah", "ao", "aw",
    "ay", "eh", "er", "ey", "ih",
    "iy", "ow", "oy", "uh", "uw"
}

WINDOW = 0.100

REFERENCES = [
    {
        "citation": (
            "SOFA: Singing-Oriented Forced Aligner. "
            "Pinned upstream implementation."
        ),
        "url": (
            "https://github.com/qiuqiao/SOFA/blob/"
            + SOFA_REVISION
            + "/modules/task/forced_alignment.py"
        ),
        "application": (
            "Separate boundary head and original "
            "sigmoid/rescale/adjacent-frame transformation."
        ),
        "limitation": (
            "Same-model evidence, not an independent "
            "reviewer or calibrated boundary probability."
        )
    },
    {
        "citation": (
            "Duan et al. (2013). The NUS Sung and Spoken "
            "Lyrics Corpus: A Quantitative Comparison "
            "of Singing and Speech."
        ),
        "url": "https://doi.org/10.1109/APSIPA.2013.6694316",
        "application": "Inherited corpus and annotation provenance.",
        "limitation": "Previously exposed development recordings."
    },
    {
        "citation": "GNB-SING-18A, revision 1.",
        "url": (
            "https://github.com/kaotickj/"
            "applied-computational-audio-research/tree/"
            "4c4ce61af448788736846f24c5866f8ac336274d/"
            "broadcast-station/experiments/GNB-SING-18A/"
            "revisions/0001"
        ),
        "application": "Frozen ROCm acoustic outputs."
    },
    {
        "citation": "GNB-SING-19E-2B, revision 1.",
        "url": (
            "https://github.com/kaotickj/"
            "applied-computational-audio-research/tree/"
            "e1a3ea66dc511a6d2904df100c0a926f6bb1f73d/"
            "broadcast-station/experiments/GNB-SING-19E-2B/"
            "revisions/0001"
        ),
        "application": "Frozen alignment paths and failure cohorts."
    },
    {
        "citation": "GNB-SING-19F-1, revision 1.",
        "url": (
            "https://github.com/kaotickj/"
            "applied-computational-audio-research/tree/"
            "27528e479792588da3e3a77a633be72cccf0bb75/"
            "broadcast-station/experiments/GNB-SING-19F-1/"
            "revisions/0001"
        ),
        "application": "Frozen class-rank evidence and cohort controls."
    }
]

RESULT = {
    "experiment": EXP,
    "revision": 1,
    "complete": False,
    "diagnostic_only": True,
    "new_acoustic_inference": False,
    "cpu_inference": False,
    "gpu_inference": False,
    "source_acoustic_capture_device": "ROCm GPU",
    "analysis_device": "CPU cached-array statistics",
    "predictions_changed": False,
    "new_downloads": False,
    "fitted_thresholds": False,
    "fitted_offsets": False,
    "production_changes": False,
    "research_only_corpus": True,
    "benchmark_class": "Previously exposed natural development corpus",
    "references": REFERENCES,
    "ai_assistance": "ChatGPT"
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def verified(path, digest):
    path = Path(path)

    require(
        sha(path) == digest,
        "Frozen checksum mismatch: " + path.name
    )

    return path

def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )

    tmp.replace(path)

def journal(exp, revision=1):
    return (
        ROOT / "experiment-journals"
        / f"broadcast-station--{exp}--{revision}"
    )

def package(exp):
    return journal(exp) / "package"

def private(exp, revision=1):
    return Path(read(
        journal(exp, revision) / "registration.json"
    )["evidence_root"])

def describe(values):
    a = np.asarray(list(values), dtype=np.float64)

    if not len(a):
        return None

    require(np.isfinite(a).all(), "Invalid aggregate")

    return {
        "count": len(a),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p05": float(np.percentile(a, 5)),
        "p95": float(np.percentile(a, 95)),
        "minimum": float(a.min()),
        "maximum": float(a.max())
    }

def git(source, *args):
    return subprocess.check_output(
        ["git", "-C", str(source), *args],
        text=True
    ).strip()

def verify_upstream():
    j = journal("GNB-SING-01", 2)
    receipt = read(j / "finalization.json")

    require(
        receipt["commit"]
        == "722c98e0b84e7555b7e93a8d1bff64daafce2d9c"
        and receipt["academic"] == "verified",
        "SOFA acquisition receipt changed"
    )

    source = private("GNB-SING-01", 2) / "upstream-sofa"

    require(
        git(source, "rev-parse", "HEAD") == SOFA_REVISION
        and not git(source, "status", "--porcelain"),
        "Pinned SOFA source changed"
    )

    task = source / "modules/task/forced_alignment.py"

    data = task.read_bytes()

    blob = hashlib.sha1(
        f"blob {len(data)}\0".encode() + data
    ).hexdigest()

    require(
        blob == SOFA_TASK_BLOB,
        "SOFA boundary transformation source changed"
    )

    text = data.decode()

    for fragment in (
        "sigmoid(ph_edge_logits.float())",
        "- 0.1) / 0.8",
        "ph_edge_pred + np.concatenate",
        "edge_prob + 1e-6"
    ):
        require(
            fragment in text,
            "Expected upstream boundary transform unavailable"
        )

    return {
        "revision": SOFA_REVISION,
        "task_blob": blob,
        "task_sha256": sha(task)
    }

def transform(logits):
    """
    Numerical emulation of the pinned SOFA transformation.

    No inference or parameter fitting.
    No assertion of bitwise GPU numerical parity.
    """
    logits = np.asarray(logits, dtype=np.float64)

    probability = np.empty_like(logits)

    positive = logits >= 0

    probability[positive] = (
        1 / (1 + np.exp(-logits[positive]))
    )

    negative_exp = np.exp(logits[~positive])

    probability[~positive] = (
        negative_exp / (1 + negative_exp)
    )

    scaled = np.clip(
        (probability - 0.1) / 0.8, 0, 1
    )

    previous = np.concatenate(
        ([0.0], scaled[:-1])
    )

    transition = np.clip(
        scaled + previous, 0, 1
    )

    return probability, transition

def peaks(a):
    """
    Strict interior plateau maxima.
    Choose the lower midpoint of each maximal plateau.
    No amplitude threshold or fitted distance.
    """
    a = np.asarray(a)

    starts = np.concatenate((
        [0], np.flatnonzero(a[1:] != a[:-1]) + 1
    ))

    ends = np.concatenate((starts[1:], [len(a)]))

    found = []

    for start, end in zip(starts, ends):
        start, end = int(start), int(end)

        if start == 0 or end == len(a):
            continue

        if a[start] > a[start-1] and a[end-1] > a[end]:
            found.append((start+end-1)//2)

    return np.asarray(found, dtype=np.int64)

def qualify():
    require(
        peaks([0, 1, 1, 0]).tolist() == [1]
        and peaks([0, 1, 1, 1, 0]).tolist() == [2]
        and peaks([1, 1, 1]).tolist() == []
        and peaks([2, 1, 2]).tolist() == [],
        "Peak extraction qualification failed"
    )

    p, t = transform([-1000, 0, 1000])

    require(
        np.allclose(p, [0, .5, 1])
        and np.allclose(t, [0, .5, 1]),
        "Boundary transform qualification failed"
    )

def prepare():
    qualify()
    upstream = verify_upstream()

    parent = verified(
        package("GNB-SING-19F-1") / "reproduce.py",
        PARENT_RUNNER_SHA
    )

    h1 = runpy.run_path(
        str(parent),
        run_name="frozen_19f1_helpers"
    )

    h, src, alt, old_freeze, paths = h1["load_sources"]()

    prior = read(verified(
        package("GNB-SING-19F-1") / "diagnostic-freeze.json",
        PARENT_FREEZE_SHA
    ))

    require(
        prior["complete"]
        and prior["recordings"] == 4
        and not prior["reference_timestamps_opened"]
        and prior["path_records_sha256"]
            == old_freeze["path_records_sha256"],
        "19F-1 freeze changed"
    )

    local = private("GNB-SING-19F-1")

    feature_index = read(verified(
        local / "private-feature-index.json",
        prior["feature_index_sha256"]
    ))

    require(
        len(feature_index) == 4,
        "Unexpected frozen feature index"
    )

    feature_index = {
        r["recording"]: r for r in feature_index
    }

    folder = OUT / "private-boundary-features"
    folder.mkdir()

    records = []

    for item in src["inputs"]:
        name = item["recording"]
        rec = src["emissions"][name]

        require(
            rec["audio_sha256"] == item["audio_sha256"],
            "SOFA source audio identity mismatch"
        )

        verified(
            src["local18"] / "private-sofa-gpu-loader.py",
            rec["derived_loader_sha256"]
        )

        path = verified(
            src["local18"] / "private-sofa-emissions"
            / f"{name}.npz",
            rec["emission_sha256"]
        )

        T = int(rec["frames"])

        with np.load(path, allow_pickle=False) as z:
            raw = z["edge_logits"].astype(np.float64)

            require(
                raw.shape == (T,)
                and z["frame_logits"].shape == (T, 40)
                and z["ctc_logits"].shape == (T, 40)
                and np.isfinite(raw).all(),
                "Original acoustic output dimensions changed"
            )

        dt = float(rec["frame_period_seconds"])
        center = float(rec["first_frame_center_seconds"])
        origin = center-dt/2

        require(
            abs(origin) <= 1e-10
            and abs(dt-128/44100) <= 1e-10,
            "Unexpected SOFA native clock"
        )

        old = paths[name]

        require(
            old["frames"] == T
            and abs(old["dt"]-dt) <= 1e-12
            and abs(old["origin"]-origin) <= 1e-12,
            "Original alignment clock mismatch"
        )

        raw_clock = center + np.arange(T)*dt
        transition_clock = origin + np.arange(T)*dt

        probability, transition = transform(raw)

        frozen = feature_index[name]

        require(
            frozen["sofa_emission_sha256"]
            == rec["emission_sha256"]
            and frozen["combined_path_sha256"]
            == old["profiles"]["combined_repair"]["path_sha256"],
            "19F-1 source or path identity changed"
        )

        feature_path = verified(
            local / "private-acoustic-features"
            / frozen["filename"],
            frozen["sha256"]
        )

        with np.load(feature_path, allow_pickle=False) as z:
            ranks = z["sofa_rank"].copy()

            require(
                np.allclose(
                    z["sofa_clock"], raw_clock,
                    atol=1e-12, rtol=0
                )
                and ranks.shape == (T, len(frozen["classes"])),
                "Frozen native class evidence changed"
            )

        raw_peaks = peaks(raw)
        transition_peaks = peaks(transition)

        destination = folder / f"{len(records):02d}.npz"

        np.savez_compressed(
            destination,
            raw_logits=raw,
            raw_probability=probability,
            raw_clock=raw_clock,
            raw_peaks=raw_peaks,
            transition_score=transition,
            transition_clock=transition_clock,
            transition_peaks=transition_peaks,
            sofa_rank=ranks
        )

        records.append({
            "recording": name,
            "filename": destination.name,
            "sha256": sha(destination),
            "frames": T,
            "classes": frozen["classes"],
            "emission_sha256": rec["emission_sha256"],
            "parent_feature_sha256": frozen["sha256"],
            "raw_peak_count": len(raw_peaks),
            "transition_peak_count": len(transition_peaks)
        })

        print(
            "Frozen boundary evidence:",
            len(records), "/ 4",
            flush=True
        )

    require(
        len(records) == 4
        and sum(r["frames"] for r in records) == 190029,
        "Unexpected native frame totals"
    )

    save("private-boundary-index.json", records)
    save("private-frozen-path-records.json", paths)

    save("diagnostic-freeze.json", {
        "complete": True,
        "recordings": 4,
        "native_frames": 190029,
        "upstream": upstream,
        "feature_index_sha256": sha(
            OUT / "private-boundary-index.json"
        ),
        "path_records_sha256": sha(
            OUT / "private-frozen-path-records.json"
        ),
        "parent_feature_index_sha256": (
            prior["feature_index_sha256"]
        ),
        "protocol_sha256": sha(
            OUT / "diagnostic-protocol.json"
        ),
        "reference_timestamps_opened": False,
        "predictions_changed": False,
        "new_acoustic_inference": False
    })

    return h, src

def nearest(clock, target):
    k = int(np.searchsorted(clock, target))

    candidates = [
        i for i in (k-1, k)
        if 0 <= i < len(clock)
    ]

    return min(
        candidates,
        key=lambda i: (abs(float(clock[i])-target), i)
    )

def endpoint(clock, score, peak_ids, target):
    if target < clock[0] or target > clock[-1]:
        return None

    k = nearest(clock, target)

    lo = int(np.searchsorted(
        clock, target-WINDOW, side="left"
    ))

    hi = int(np.searchsorted(
        clock, target+WINDOW, side="right"
    ))

    window_peaks = peak_ids[
        (peak_ids >= lo) & (peak_ids < hi)
    ]

    result = {
        "nearest_bin_score": float(score[k]),
        "nearest_bin_displacement_ms": (
            1000*(float(clock[k])-target)
        ),
        "maximum_window_score": float(score[lo:hi].max()),
        "peaks_within_100ms": len(window_peaks),
        "nearest_peak_error_ms": None,
        "nearest_peak_score": None,
        "peak_within_100ms": False
    }

    if len(peak_ids):
        pk = int(peak_ids[nearest(clock[peak_ids], target)])
        error = 1000*(float(clock[pk])-target)

        result.update({
            "nearest_peak_error_ms": error,
            "nearest_peak_score": float(score[pk]),
            "peak_within_100ms": abs(error) <= 100
        })

    return result

def score(h, src):
    freeze_path = OUT / "diagnostic-freeze.json"
    freeze = read(freeze_path)
    freeze_digest = sha(freeze_path)

    require(
        freeze["complete"]
        and not freeze["reference_timestamps_opened"],
        "Incomplete reference-free freeze"
    )

    verified(
        OUT / "diagnostic-protocol.json",
        freeze["protocol_sha256"]
    )

    records = read(verified(
        OUT / "private-boundary-index.json",
        freeze["feature_index_sha256"]
    ))

    paths = read(verified(
        OUT / "private-frozen-path-records.json",
        freeze["path_records_sha256"]
    ))

    folder = OUT / "private-boundary-features"

    for rec in records:
        verified(folder / rec["filename"], rec["sha256"])

    print("=== BOUNDARY FEATURES FROZEN ===", flush=True)

    # First access to reference timing annotations.
    refs = {
        r["recording"]: r
        for r in read(verified(
            src["local17"] / "private-scoring-references.json",
            src["pilot"]["private_reference_manifest_sha256"]
        ))
    }

    rows = []
    excluded = 0

    for rec in records:
        name = rec["recording"]
        path = paths[name]
        hard = path["profiles"]["combined_repair"]

        references = refs[name]["lexical_references"]

        metrics = {
            x["occurrence"]: x
            for x in h["occurrence_metrics"](
                hard["starts"], hard["ends"],
                references, path["origin"], path["dt"],
                path["sequence"]
            )
        }

        with np.load(
            folder / rec["filename"],
            allow_pickle=False
        ) as archive:
            z = {k: archive[k].copy() for k in archive.files}

        for i, ref in enumerate(references):
            require(
                ref["occurrence"] == i+1
                and ref["label"] == path["sequence"][i],
                "Frozen occurrence identity changed"
            )

            if not ref["scoring_eligible"]:
                excluded += 1
                continue

            a = float(ref["start_seconds"])
            b = float(ref["end_seconds"])

            require(b > a, "Invalid annotation duration")

            pa = path["origin"] + hard["starts"][i]*path["dt"]
            pb = path["origin"] + hard["ends"][i]*path["dt"]

            curves = {
                "raw": (
                    z["raw_clock"],
                    z["raw_logits"],
                    z["raw_peaks"]
                ),
                "transition": (
                    z["transition_clock"],
                    z["transition_score"],
                    z["transition_peaks"]
                )
            }

            evidence = {}

            for key, (clock, values, candidates) in curves.items():
                evidence[key] = {
                    "reference_entry": endpoint(
                        clock, values, candidates, a
                    ),
                    "reference_exit": endpoint(
                        clock, values, candidates, b
                    ),
                    "hard_entry": endpoint(
                        clock, values, candidates, pa
                    ),
                    "hard_exit": endpoint(
                        clock, values, candidates, pb
                    )
                }

            phone = path["sequence"][i]
            k = rec["classes"].index(phone)

            native = (
                (z["raw_clock"] >= a)
                & (z["raw_clock"] < b)
            )

            frames = int(native.sum())

            require(frames > 0, "Missing native occurrence coverage")

            sustained = phone in VOWELS and b-a >= 1

            interior = None

            if sustained:
                mask = (
                    (z["transition_clock"] >= a+.25*(b-a))
                    & (z["transition_clock"] < b-.25*(b-a))
                )

                if mask.any():
                    interior = {
                        "frames": int(mask.sum()),
                        "mean_score": float(
                            z["transition_score"][mask].mean()
                        ),
                        "maximum_score": float(
                            z["transition_score"][mask].max()
                        )
                    }

            rows.append({
                **metrics[i+1],
                "recording": name,
                "vowel": phone in VOWELS,
                "reference_duration_ms": 1000*(b-a),
                "native_frames": frames,
                "mapped_top1_frames": int((
                    z["sofa_rank"][native, k] == 1
                ).sum()),
                "boundary_evidence": evidence,
                "sustained_middle_half": interior
            })

        print(
            "Scored recording:",
            len({r["recording"] for r in rows}), "/ 4",
            flush=True
        )

    require(
        len(rows) == 1846 and excluded == 6,
        "Annotation eligibility changed"
    )

    require(
        sha(freeze_path) == freeze_digest,
        "Reference-free freeze modified"
    )

    save("private-scored-occurrences.json", rows)

    return rows

def aggregate_endpoint(items):
    covered = [x for x in items if x is not None]
    peak_items = [
        x for x in covered
        if x["nearest_peak_error_ms"] is not None
    ]

    return {
        "endpoints": len(items),
        "covered": len(covered),
        "uncovered": len(items)-len(covered),
        "nearest_peak_available": len(peak_items),
        "peak_within_100ms": sum(
            x["peak_within_100ms"] for x in covered
        ),
        "nearest_bin_score": describe(
            x["nearest_bin_score"] for x in covered
        ),
        "maximum_window_score": describe(
            x["maximum_window_score"] for x in covered
        ),
        "competing_peak_count": describe(
            x["peaks_within_100ms"] for x in covered
        ),
        "nearest_peak_absolute_error_ms": describe(
            abs(x["nearest_peak_error_ms"]) for x in peak_items
        ),
        "nearest_peak_signed_error_ms": describe(
            x["nearest_peak_error_ms"] for x in peak_items
        ),
        "nearest_peak_score": describe(
            x["nearest_peak_score"] for x in peak_items
        )
    }

def cohort(rows):
    curves = {}

    for name in ("raw", "transition"):
        pairs = [
            r["boundary_evidence"][name] for r in rows
        ]

        data = {
            endpoint_name: aggregate_endpoint([
                r[endpoint_name] for r in pairs
            ])
            for endpoint_name in (
                "reference_entry", "reference_exit",
                "hard_entry", "hard_exit"
            )
        }

        joint = [
            r for r in pairs
            if r["reference_entry"] is not None
            and r["reference_exit"] is not None
        ]

        data["reference_joint_covered"] = len(joint)

        data["reference_joint_peak_within_100ms"] = sum(
            r["reference_entry"]["peak_within_100ms"]
            and r["reference_exit"]["peak_within_100ms"]
            for r in joint
        )

        for kind in ("entry", "exit"):
            rr = "reference_"+kind
            hh = "hard_"+kind

            data[kind+"_reference_minus_hard_score"] = describe(
                r[rr]["nearest_bin_score"]
                - r[hh]["nearest_bin_score"]
                for r in pairs
                if r[rr] is not None and r[hh] is not None
            )

        curves[name] = data

    frames = sum(r["native_frames"] for r in rows)
    correct = sum(r["mapped_top1_frames"] for r in rows)

    interiors = [
        r["sustained_middle_half"]
        for r in rows
        if r["sustained_middle_half"] is not None
    ]

    return {
        "occurrences": len(rows),
        "hard_joint_successes": sum(
            r["joint_success"] for r in rows
        ),
        "hard_severe_failures": sum(
            r["severe"] for r in rows
        ),
        "native_frames": frames,
        "mapped_top1_frames": correct,
        "mapped_top1_percent": (
            100*correct/frames if frames else None
        ),
        "boundary_curves": curves,
        "sustained_interior_mean_score": describe(
            x["mean_score"] for x in interiors
        )
    }

def summarize(rows):
    vowels = [r for r in rows if r["vowel"]]
    sustained = [r for r in vowels if r["sustained_vowel"]]
    severe = [r for r in sustained if r["severe"]]
    successful = [r for r in sustained if r["joint_success"]]

    neighbors = {
        (r["recording"], r["occurrence"]+delta)
        for r in sustained for delta in (-1, 1)
    }

    adjacent = [
        r for r in rows
        if (r["recording"], r["occurrence"]) in neighbors
    ]

    require(
        len(vowels) == 782
        and len(sustained) == 87
        and len(severe) == 12
        and len(successful) == 59
        and len(adjacent) == 170,
        "Original cohorts changed"
    )

    require(
        sum(r["joint_success"] for r in rows) == 1640
        and sum(r["severe"] for r in rows) == 45,
        "Original hard alignment outcomes changed"
    )

    groups = {
        "all_lexical": rows,
        "all_vowels": vowels,
        "sustained": sustained,
        "sustained_severe": severe,
        "sustained_successful": successful,
        "sustained_nonsevere_failure": [
            r for r in sustained
            if not r["joint_success"] and not r["severe"]
        ],
        "ordinary_failed": [
            r for r in vowels
            if not r["sustained_vowel"] and not r["joint_success"]
        ],
        "adjacent_controls": adjacent
    }

    require(
        len(groups["ordinary_failed"]) == 87,
        "Ordinary failure cohort changed"
    )

    strata = {}

    for lo, hi in (
        (0, 100), (100, 250), (250, 500),
        (500, 1000), (1000, math.inf)
    ):
        label = f"{lo}_to_{hi}_ms"

        strata[label] = cohort([
            r for r in rows
            if lo <= r["reference_duration_ms"] < hi
        ])

    require(
        sum(r["occurrences"] for r in strata.values()) == 1846,
        "Duration strata coverage changed"
    )

    by_recording = {}

    for i, name in enumerate(sorted({
        r["recording"] for r in rows
    }), 1):
        by_recording[f"recording_{i}"] = {
            group: cohort([
                r for r in subset if r["recording"] == name
            ])
            for group, subset in groups.items()
        }

    return {
        "cohorts": {
            name: cohort(subset)
            for name, subset in groups.items()
        },
        "duration_strata": strata,
        "by_recording": by_recording
    }

def report():
    lines = [
        "# GNB-SING-19F-2A: Cached SOFA boundary-head diagnostic",
        "",
        "## Methodology",
        "",
        "SOFA boundary-head outputs were captured previously "
        "using ROCm in GNB-SING-18A. The exact pinned source "
        "and capture identities were verified [1,3].",
        "",
        "Native edge logits and the original documented "
        "sigmoid/rescale/adjacent-frame transformation "
        "were evaluated separately. The NumPy transformation "
        "is a numerical emulation, not a claim of GPU parity.",
        "",
        "Reference-free scores, interior plateau maxima, "
        "clocks and baseline occurrence identities were "
        "frozen before timing annotation access.",
        "",
        "Evaluation uses the inherited 100 ms endpoint "
        "tolerance and frozen NUS development cohort [2,4,5].",
        "",
        "Peak amplitude and density accompany proximity. "
        "No reference-directed repair or prediction "
        "substitution is performed.",
        "",
        "## Results",
        ""
    ]

    if RESULT["complete"]:
        for name, group in RESULT["key_cohorts"].items():
            curve = group["boundary_curves"]["transition"]

            lines.extend([
                f"### {name}",
                "",
                f"- Occurrences: {group['occurrences']}",
                f"- Original hard joint successes: "
                f"{group['hard_joint_successes']}",
                f"- Original severe failures: "
                f"{group['hard_severe_failures']}",
                f"- Native mapped top1: "
                f"{group['mapped_top1_percent']}",
                f"- Reference joint boundary evidence coverage: "
                f"{curve['reference_joint_covered']}",
                f"- Both reference endpoints have nearby peaks: "
                f"{curve['reference_joint_peak_within_100ms']}",
                ""
            ])
    else:
        lines.append(
            "Diagnostic incomplete: "
            + RESULT.get("error_type", "pending")
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "- Boundary peaks are not phoneme identities.",
        "- Nearby peaks do not establish a legal alignment.",
        "- Dense or weak peaks may inflate proximity coverage.",
        "- Raw and transformed amplitudes have different semantics.",
        "- No terminal boundary evidence is extrapolated.",
        "- A sustained vowel may contain musical note changes.",
        "- SOFA heads are correlated, not independent reviewers.",
        "- Only four previously exposed development recordings.",
        "- No new model loading, inference, fitting or deployment.",
        "- No blind recognition acceptance claim.",
        "- Prospective blind recognition still requires >=98% "
        "normalized accuracy and zero unsupported hallucinations "
        "or word insertions.",
        "- Material AI assistance: ChatGPT.",
        "",
        "## References",
        ""
    ])

    for i, ref in enumerate(REFERENCES, 1):
        lines.extend([
            f"[{i}] {ref['citation']}",
            "",
            ref["url"],
            "",
            ref["application"],
            "",
            ref.get("limitation", ""),
            ""
        ])

    (OUT / "report.md").write_text(
        "\n".join(lines) + "\n"
    )

def main():
    started = time.monotonic()

    save("diagnostic-protocol.json", {
        "experiment": EXP,
        "recordings": 4,
        "eligible_lexical": 1846,
        "eligible_vowels": 782,
        "sustained_vowels": 87,
        "severe_sustained": 12,
        "successful_sustained": 59,
        "adjacent_controls": 170,
        "boundary_window_ms": 100,
        "peak_rule": (
            "Strict interior plateau maxima, "
            "lower midpoint, no amplitude threshold"
        ),
        "raw_clock": "Native frame centers",
        "transformed_clock": "Native frame start edges",
        "terminal_extrapolation": False,
        "source_transform": (
            "sigmoid; clip((p-.1)/.8); "
            "clip(current+previous)"
        ),
        "sustained_interior_control": "Middle half",
        "reference_freeze_required": True,
        "new_inference": False,
        "predictions_changed": False,
        "references": REFERENCES
    })

    h, src = prepare()
    rows = score(h, src)
    summary = summarize(rows)

    save("diagnostic-summary.json", summary)

    RESULT.update({
        "complete": True,
        "recordings": 4,
        "scored_occurrences": 1846,
        "scored_vowels": 782,
        "native_frames": 190029,
        "key_cohorts": summary["cohorts"],
        "elapsed_seconds": time.monotonic()-started,
        "process_peak_rss_kib": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        )
    })

    save("results.json", RESULT)
    report()

    save("status.json", {
        "scientific_status": "executed"
    })

    print("=== BOUNDARY DIAGNOSTIC COMPLETE ===", flush=True)

if __name__ == "__main__":
    save("results.json", RESULT)
    save("diagnostic-protocol.json", {"experiment": EXP})
    save("diagnostic-freeze.json", {"complete": False})
    save("diagnostic-summary.json", {"complete": False})

    report()

    try:
        main()

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)
        report()

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        raise
