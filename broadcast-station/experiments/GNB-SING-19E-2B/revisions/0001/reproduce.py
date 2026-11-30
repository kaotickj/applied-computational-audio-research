import hashlib
import json
import math
import resource
import runpy
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.home() / "AgentShared/research"
OUT = Path.cwd()

EXP = "GNB-SING-19E-2B"

PROFILES = (
    "local_acoustic_control",
    "combined_repair",
    "constant_preservation",
    "acoustic_preservation",
    "strong_acoustic_preservation"
)

VOWELS = {
    "aa", "ae", "ah", "ao", "aw",
    "ay", "eh", "er", "ey", "ih",
    "iy", "ow", "oy", "uh", "uw"
}

SCORE_TOL = 1e-7
MASS_TOL = 1e-7
TOLERANCE_MS = 100.0

REPAIR_COMMIT = "f7c8786bc4d2b4392600a0d3b0edf1c2eb6f0811"
SOLVER_COMMIT = "d1f9ec54a498e163486b2ff50b6d61ea3edaba96"

REPAIR_SHA = (
    "baf8f0174acd7172183f6e0fa63055d843"
    "d6925601a79102f8108f6d36409f46"
)

SOLVER_SHA = (
    "9a716f570544aabb49f1120ca70b98a7f"
    "9e4f8cda1d69fff68adae0ab62ad0e4"
)

REPAIR_FREEZE_SHA = (
    "c05f1068ac9fa40752990e999e421dcd"
    "7b7af4890b4610511f83fb982079dc88"
)

RESULT = {
    "experiment": EXP,
    "revision": 1,
    "complete": False,
    "diagnostic_only": True,
    "benchmark_class": "Previously exposed natural development corpus",
    "research_only_corpus": True,
    "gpu_used": False,
    "natural_audio_read": False,
    "new_acoustic_inference": False,
    "predictions_changed": False,
    "parameter_fitting": False,
    "production_changes": False,
    "temperature": 1.0,
    "reference_event_tolerance_ms": TOLERANCE_MS,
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

def verified(path, digest):
    path = Path(path)

    require(
        sha(path) == digest,
        "Frozen artifact checksum mismatch: " + path.name
    )

    return path

def save(name, data):
    path = OUT / name
    temp = path.with_suffix(path.suffix + ".tmp")

    temp.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

    temp.replace(path)

def journal(name):
    return (
        ROOT / "experiment-journals"
        / f"broadcast-station--{name}--1"
    )

def package(name):
    return journal(name) / "package"

def close(a, b, tolerance=SCORE_TOL):
    require(
        np.isfinite(a) and np.isfinite(b)
        and abs(a-b) <= tolerance,
        f"Numerical mismatch: {a} vs {b}"
    )

def load_helpers():
    repair = runpy.run_path(
        str(verified(
            package("GNB-SING-19C-2") / "reproduce.py",
            REPAIR_SHA
        )),
        run_name="frozen_repair_parent"
    )

    scalable = runpy.run_path(
        str(verified(
            package("GNB-SING-19E-2A") / "reproduce.py",
            SOLVER_SHA
        )),
        run_name="qualified_scalable_parent"
    )

    qualified = read(
        package("GNB-SING-19E-2A") / "results.json"
    )

    require(
        qualified["complete"]
        and qualified["qualification"]["all_hard_paths_reproduced"]
        and qualified["qualification"]["selected_joint_queries_qualified"]
        and qualified["qualification"]["multi_occurrence_constraints_qualified"],
        "Scalable solver qualification unavailable"
    )

    parent = scalable["load_parent"]()

    return repair, scalable, parent

def references():
    a = read(
        package("GNB-SING-19E-2A") / "results.json"
    )["references"]

    b = read(
        package("GNB-SING-19D-2") / "results.json"
    )["references"]

    return a + [
        r for r in b
        if r["id"] in ("Duan2013", "SOFA", "Wav2Vec2")
    ]

def make_scores(h, profile, acoustic, labels,
                starts, ends, entry, alternate_clock,
                origin, dt, w):

    a = w["first_index"]
    b = w["end_index"]
    left = w["left_frame"]
    right = w["right_frame"]

    original_raw = acoustic[left:right]
    raw = original_raw.copy()

    original_labels = labels[left:right]
    lexical = original_labels != 0

    margin = (
        original_raw[
            np.arange(len(raw)), original_labels
        ] - original_raw[:, 0]
    )

    positive = np.maximum(margin, 0.0) * lexical

    penalty = np.zeros(len(raw), dtype=np.float64)

    if profile == "constant_preservation":
        penalty = lexical.astype(np.float64)

    elif profile == "acoustic_preservation":
        penalty = positive

    elif profile == "strong_acoustic_preservation":
        penalty = 2.0 * positive

    require(
        np.isfinite(penalty).all()
        and (penalty >= 0).all()
        and (penalty[~lexical] == 0).all(),
        "Invalid reconstructed silence penalty"
    )

    raw[:, 0] -= penalty

    minimum = [
        2 if (
            profile != "local_acoustic_control"
            and ends[i]-starts[i] == 1
        ) else 1
        for i in range(a, b)
    ]

    if profile == "local_acoustic_control":
        bonus = np.zeros(
            (b-a, right-left), dtype=np.float64
        )
    else:
        native_clock = (
            origin + np.arange(left, right)*dt
        )

        bonus = np.stack([
            h["alternate_bonus"](
                entry[i], alternate_clock, native_clock
            )
            for i in range(a, b)
        ])

    require(
        sum(minimum) <= len(raw),
        "Unexpected minimum occupancy infeasibility"
    )

    return raw, bonus, minimum, penalty, original_raw

def label_path(segments, phones, frames):
    labels = np.zeros(frames, dtype=np.int16)

    previous = 0

    for (a, b), phone in zip(segments, phones):
        require(
            previous <= a < b <= frames,
            "Invalid ordered segment"
        )

        labels[a:b] = phone
        previous = b

    return labels

def path_score(raw, bonus, phones, segments):
    labels = label_path(
        segments, phones, len(raw)
    )

    entries = {
        a: i for i, (a, b) in enumerate(segments)
    }

    score = 0.0

    for t, label in enumerate(labels):
        if t in entries:
            score += float(bonus[entries[t], t])

        score += float(raw[t, label])

    return score

def freeze_features(h, solver, parent, src):
    local = h["private"]("GNB-SING-19C-2")
    p = h["package"]("GNB-SING-19C-2")

    frozen = read(verified(
        p / "prediction-freeze.json",
        REPAIR_FREEZE_SHA
    ))

    require(
        frozen["paths"] == 20
        and frozen["combined_control_exactly_reproduced"]
        and not frozen["reference_timestamps_opened"],
        "Original prediction freeze invalid"
    )

    regions = read(verified(
        local / "private-repair-regions.json",
        frozen["private_region_sha256"]
    ))

    prior_metrics = read(verified(
        local / "private-window-metrics.json",
        frozen["private_window_metrics_sha256"]
    ))

    inventory = {
        (r["recording"], r["profile"]): r
        for r in read(verified(
            p / "repair-inventory.json",
            frozen["inventory_sha256"]
        ))
    }

    require(
        len(regions) == 163
        and len(prior_metrics) == 815
        and len(inventory) == 20,
        "Frozen repair inventory changed"
    )

    folder = OUT / "private-probabilistic-windows"
    folder.mkdir()

    index = []
    path_records = {}
    max_residual = 0.0
    tie_count = 0

    for item in src["inputs"]:
        name = item["recording"]

        sequence = [
            x["phone"]
            for x in item["lexical_sequence"]
        ]

        targets = [
            src["mapping"]["lexical_mapping"][x]["sofa_id"]
            for x in sequence
        ]

        record, starts, ends, labels = h["baseline"](
            src, name
        )

        T = int(record["frames"])
        dt = float(record["frame_period_seconds"])
        origin = float(
            record["first_frame_center_seconds"]-dt/2
        )

        emission = src["emissions"][name]

        require(
            emission["emission_sha256"]
            == record["source_emission_sha256"],
            "Emission identity changed"
        )

        with np.load(
            verified(
                src["local18"] / "private-sofa-emissions"
                / f"{name}.npz",
                emission["emission_sha256"]
            ),
            allow_pickle=False
        ) as z:
            acoustic = h["normalize"](z["frame_logits"])

        require(
            acoustic.shape == (T, 40),
            "Unexpected acoustic dimensions"
        )

        alternate = src["posteriors"][
            (name, "alternate_acoustic")
        ]

        with np.load(
            verified(
                src["local18b"] / "private-posteriors"
                / f"{name}-alternate_acoustic.npz",
                alternate["posterior_sha256"]
            ),
            allow_pickle=False
        ) as z:
            entry = z["entry"].copy()

        require(
            entry.shape == (
                len(sequence),
                alternate["frames"]+1
            ),
            "Alternate posterior shape changed"
        )

        alternate_clock = (
            alternate["first_frame_center_seconds"]
            + np.arange(alternate["frames"]+1)
            * alternate["frame_period_seconds"]
        )

        features = sorted(
            [
                r for r in src["features"]
                if r["recording"] == name
            ],
            key=lambda r: r["occurrence"]
        )

        require(
            len(features) == len(sequence),
            "Diagnostic identities changed"
        )

        flags = []

        for i, row in enumerate(features):
            require(
                row["occurrence"] == i+1
                and row["phone"] == sequence[i]
                and row["predicted_frames"] == ends[i]-starts[i],
                "Frozen feature mismatch"
            )

            flags.append(
                row["flags"]["collapse_or_ctc_disagreement"]
            )

        windows = h["regions"](
            flags, starts, ends, T
        )

        expected_windows = [
            r for r in regions
            if r["recording"] == name
        ]

        require(
            [dict(w, recording=name) for w in windows]
            == expected_windows,
            "Repair-region geometry changed"
        )

        expected_mutable = np.zeros(
            len(sequence), dtype=bool
        )

        expected_frames = np.zeros(T, dtype=bool)

        for w in windows:
            require(
                w["within_qualified_scope"],
                "Unexpected out-of-scope region"
            )

            expected_mutable[
                w["first_index"]:w["end_index"]
            ] = True

            expected_frames[
                w["left_frame"]:w["right_frame"]
            ] = True

        path_records[name] = {
            "sequence": sequence,
            "origin": origin,
            "dt": dt,
            "frames": T,
            "baseline_sha256": record["path_sha256"],
            "profiles": {}
        }

        for profile in PROFILES:
            previous = inventory[(name, profile)]

            previous_path = verified(
                local / "private-repair-paths"
                / f"{name}-{profile}.npz",
                previous["path_sha256"]
            )

            with np.load(
                previous_path, allow_pickle=False
            ) as z:
                stored = {
                    k: z[k].copy()
                    for k in (
                        "starts", "ends", "frame_labels",
                        "mutable", "mutable_frames"
                    )
                }

            require(
                np.array_equal(
                    stored["mutable"], expected_mutable
                )
                and np.array_equal(
                    stored["mutable_frames"], expected_frames
                ),
                "Mutable region geometry changed"
            )

            require(
                np.array_equal(
                    stored["starts"][~expected_mutable],
                    starts[~expected_mutable]
                )
                and np.array_equal(
                    stored["ends"][~expected_mutable],
                    ends[~expected_mutable]
                )
                and np.array_equal(
                    stored["frame_labels"][~expected_frames],
                    labels[~expected_frames]
                ),
                "Frozen outside-region predictions changed"
            )

            metrics = [
                r for r in prior_metrics
                if r["recording"] == name
                and r["profile"] == profile
            ]

            require(
                len(metrics) == len(windows),
                "Prior window metric count changed"
            )

            path_records[name]["profiles"][profile] = {
                "starts": stored["starts"].tolist(),
                "ends": stored["ends"].tolist(),
                "mutable": stored["mutable"].tolist(),
                "path_sha256": previous["path_sha256"]
            }

            for w, old_metric in zip(windows, metrics):
                a = w["first_index"]
                b = w["end_index"]
                left = w["left_frame"]
                right = w["right_frame"]

                require(
                    old_metric["status"] == "executed"
                    and old_metric["occurrences"] == b-a
                    and old_metric["frames"] == right-left,
                    "Original window status changed"
                )

                raw, bonus, minimum, penalty, original_raw = (
                    make_scores(
                        h, profile, acoustic, labels,
                        starts, ends, entry,
                        alternate_clock, origin, dt, w
                    )
                )

                phones = targets[a:b]

                fit = solver["solve"](
                    parent, raw, phones, bonus, minimum,
                    True, k=5, tolerance=MASS_TOL
                )

                require(
                    fit is not None,
                    "Frozen objective unexpectedly infeasible"
                )

                actual = tuple(
                    (
                        int(stored["starts"][i])-left,
                        int(stored["ends"][i])-left
                    )
                    for i in range(a, b)
                )

                decoded = fit["segments"]

                require(
                    all(
                        e-s >= m
                        for (s, e), m in zip(actual, minimum)
                    ),
                    "Frozen path violates original minimum"
                )

                actual_labels = label_path(
                    actual, phones, len(raw)
                )

                require(
                    np.array_equal(
                        actual_labels,
                        stored["frame_labels"][left:right]
                    ),
                    "Stored window label mismatch"
                )

                decoded_labels = label_path(
                    decoded, phones, len(raw)
                )

                original_acoustic = float(
                    original_raw[
                        np.arange(len(raw)),
                        labels[left:right]
                    ].sum()
                )

                candidate_acoustic = float(
                    original_raw[
                        np.arange(len(raw)),
                        decoded_labels
                    ].sum()
                )

                close(
                    candidate_acoustic-original_acoustic,
                    old_metric["acoustic_score_difference"]
                )

                close(
                    float(penalty[decoded_labels == 0].sum()),
                    old_metric["applied_silence_penalty"]
                )

                new_silence = int((
                    (labels[left:right] != 0)
                    & (decoded_labels == 0)
                ).sum())

                require(
                    new_silence
                    == old_metric["new_silence_frames"],
                    "Silence accounting changed"
                )

                differences = sum(
                    x != y for x, y in zip(actual, decoded)
                )

                if profile == "local_acoustic_control":
                    require(
                        differences
                        == old_metric["acoustic_control_tie_changes"],
                        "Original acoustic-control tie behavior changed"
                    )

                    tie_count += differences
                else:
                    require(
                        differences == 0,
                        "Frozen non-control hard path changed"
                    )

                actual_score = path_score(
                    raw, bonus, phones, actual
                )

                close(actual_score, fit["score"])

                hard_mass = np.array([
                    solver["interval_log_mass"](
                        fit, i, s, e
                    )
                    for i, (s, e) in enumerate(actual)
                ])

                require(
                    np.isfinite(hard_mass).all()
                    and (hard_mass <= MASS_TOL).all(),
                    "Invalid frozen hard interval log mass"
                )

                window_id = len(index)

                artifact = folder / f"{window_id:04d}.npz"

                np.savez_compressed(
                    artifact,
                    raw=raw,
                    bonus=bonus,
                    phones=np.asarray(phones),
                    minimum=np.asarray(minimum),
                    hard_segments=np.asarray(actual),
                    hard_interval_log_mass=hard_mass,
                    entry_mass=fit["entry"],
                    exit_mass=fit["exit"],
                    alternative_scores=np.asarray([
                        x["score"]
                        for x in fit["alternatives"]
                    ]),
                    alternative_paths=np.stack([
                        x["path"]
                        for x in fit["alternatives"]
                    ]),
                    best_score=np.asarray(fit["score"]),
                    log_partition=np.asarray(fit["logz"])
                )

                residual = abs(
                    actual_score-fit["score"]
                )

                max_residual = max(
                    max_residual, residual
                )

                index.append({
                    "window_id": window_id,
                    "recording": name,
                    "profile": profile,
                    "first_index": a,
                    "end_index": b,
                    "left_frame": left,
                    "right_frame": right,
                    "occurrences": b-a,
                    "frames": right-left,
                    "artifact_sha256": sha(artifact),
                    "source_path_sha256": previous["path_sha256"],
                    "emission_sha256": emission["emission_sha256"],
                    "alternate_sha256": alternate["posterior_sha256"],
                    "normalization_residual": fit[
                        "normalization_residual"
                    ],
                    "hard_score_residual": residual
                })

                del fit

            save("private-window-index.json", index)
            save("private-path-records.json", path_records)

            print(
                "Reference-free windows verified:",
                len(index), "/ 815",
                profile,
                flush=True
            )

    require(
        len(index) == 815,
        "Incomplete profile-window freeze"
    )

    require(
        sum(
            x["profile"] == "local_acoustic_control"
            for x in index
        ) == 163,
        "Incomplete acoustic control"
    )

    freeze = {
        "complete": True,
        "recordings": 4,
        "regions": 163,
        "profile_windows": len(index),
        "profiles": list(PROFILES),
        "maximum_hard_score_residual": max_residual,
        "acoustic_control_tie_changes": tie_count,
        "maximum_normalization_residual": max(
            x["normalization_residual"]
            for x in index
        ),
        "window_index_sha256": sha(
            OUT / "private-window-index.json"
        ),
        "path_records_sha256": sha(
            OUT / "private-path-records.json"
        ),
        "protocol_sha256": sha(
            OUT / "diagnostic-protocol.json"
        ),
        "reference_timestamps_opened": False,
        "predictions_changed": False,
        "new_inference": False
    }

    save("diagnostic-freeze.json", freeze)

    return freeze

def event_sets(origin, dt, left, T, ref_a, ref_b):
    edges = origin + (
        left + np.arange(T+1)
    ) * dt

    starts = np.flatnonzero(
        np.abs(1000*(edges[:-1]-ref_a))
        <= TOLERANCE_MS
    )

    ends = np.flatnonzero(
        np.abs(1000*(edges-ref_b))
        <= TOLERANCE_MS
    )

    return starts.tolist(), ends.tolist()

def geometry_status(starts, ends, minimum, i, T):
    if not starts or not ends:
        return "reference_neighborhood_outside_window"

    earliest = sum(minimum[:i])
    latest = T-sum(minimum[i+1:])

    starts = [
        a for a in starts if a >= earliest
    ]

    ends = [
        b for b in ends if b <= latest
    ]

    if not starts or not ends:
        return "neighbor_minimum_geometry"

    if max(ends)-min(starts) < minimum[i]:
        return "target_minimum_geometry"

    return "feasible"

def score_events(h, solver, parent, src):
    freeze = read(OUT / "diagnostic-freeze.json")
    freeze_digest = sha(OUT / "diagnostic-freeze.json")

    require(
        freeze["complete"]
        and freeze["profile_windows"] == 815
        and not freeze["reference_timestamps_opened"],
        "Reference-free diagnostic freeze incomplete"
    )

    verified(
        OUT / "diagnostic-protocol.json",
        freeze["protocol_sha256"]
    )

    index = read(verified(
        OUT / "private-window-index.json",
        freeze["window_index_sha256"]
    ))

    paths = read(verified(
        OUT / "private-path-records.json",
        freeze["path_records_sha256"]
    ))

    folder = OUT / "private-probabilistic-windows"

    for row in index:
        verified(
            folder / f"{row['window_id']:04d}.npz",
            row["artifact_sha256"]
        )

    print(
        "=== ALL UNCONSTRAINED FEATURES FROZEN ===",
        flush=True
    )

    # First access to timing references.
    refs = {
        r["recording"]: r
        for r in read(verified(
            src["local17"] / "private-scoring-references.json",
            src["pilot"]["private_reference_manifest_sha256"]
        ))
    }

    scored_events = {}

    for number, row in enumerate(index, 1):
        name = row["recording"]
        profile = row["profile"]

        reference = refs[name]["lexical_references"]

        rec = paths[name]

        left = row["left_frame"]

        with np.load(
            verified(
                folder / f"{row['window_id']:04d}.npz",
                row["artifact_sha256"]
            ),
            allow_pickle=False
        ) as z:
            raw = z["raw"].copy()
            bonus = z["bonus"].copy()
            phones = z["phones"].tolist()
            minimum = z["minimum"].tolist()
            hard = z["hard_segments"].copy()
            hard_mass = z["hard_interval_log_mass"].copy()
            best_score = float(z["best_score"])
            logz = float(z["log_partition"])

        T = len(raw)

        for i in range(row["occurrences"]):
            j = row["first_index"]+i
            ref = reference[j]

            require(
                ref["occurrence"] == j+1
                and ref["label"] == rec["sequence"][j],
                "Reference identity changed"
            )

            if not ref["scoring_eligible"]:
                continue

            ra = float(ref["start_seconds"])
            rb = float(ref["end_seconds"])

            allowed_a, allowed_b = event_sets(
                rec["origin"], rec["dt"], left, T, ra, rb
            )

            geometry = geometry_status(
                allowed_a, allowed_b,
                minimum, i, T
            )

            event = solver["solve"](
                parent, raw, phones, bonus, minimum,
                True,
                constraints={
                    i: (allowed_a, allowed_b)
                },
                k=1,
                tolerance=MASS_TOL
            )

            require(
                (event is not None)
                == (geometry == "feasible"),
                "Analytical/event feasibility disagreement"
            )

            hard_in_event = (
                int(hard[i, 0]) in allowed_a
                and int(hard[i, 1]) in allowed_b
            )

            deficit = None
            log_mass = None

            if event is not None:
                deficit = best_score-event["score"]
                log_mass = event["logz"]-logz

                require(
                    deficit >= -SCORE_TOL
                    and log_mass <= MASS_TOL,
                    "Invalid constrained objective result"
                )

                if hard_in_event:
                    close(deficit, 0.0)

                    require(
                        log_mass >= hard_mass[i]-MASS_TOL,
                        "Event mass smaller than contained hard interval"
                    )

                # Discard numerical roundoff only.
                deficit = max(0.0, float(deficit))
                log_mass = min(0.0, float(log_mass))

            else:
                require(
                    not hard_in_event,
                    "Infeasible event contains frozen path"
                )

            key = (name, profile, j+1)

            require(
                key not in scored_events,
                "Duplicate scored occurrence"
            )

            scored_events[key] = {
                "status": geometry,
                "hard_in_event": hard_in_event,
                "score_deficit": deficit,
                "reference_event_log_mass": log_mass,
                "frozen_hard_interval_log_mass": min(
                    0.0, float(hard_mass[i])
                ),
                "entry_event_frames": len(allowed_a),
                "exit_event_frames": len(allowed_b)
            }

            # Do not save, select or deploy any
            # reference-constrained alternative path.
            del event

        if number % 25 == 0 or number == len(index):
            save("private-event-progress.json", {
                "completed_windows": number,
                "events": [
                    {
                        "recording": k[0],
                        "profile": k[1],
                        "occurrence": k[2],
                        **v
                    }
                    for k, v in scored_events.items()
                ]
            })

            print(
                "Reference event scoring:",
                number, "/", len(index),
                flush=True
            )

    require(
        sha(OUT / "diagnostic-freeze.json")
        == freeze_digest,
        "Reference-free freeze modified"
    )

    rows = {p: [] for p in PROFILES}

    for name, rec in paths.items():
        reference = refs[name]["lexical_references"]

        for profile in PROFILES:
            path = rec["profiles"][profile]

            metrics = h["occurrence_metrics"](
                path["starts"],
                path["ends"],
                reference,
                rec["origin"],
                rec["dt"],
                rec["sequence"]
            )

            for r in metrics:
                i = r["occurrence"]-1
                ref = reference[i]

                ra = float(ref["start_seconds"])
                rb = float(ref["end_seconds"])

                pa = rec["origin"] + path["starts"][i]*rec["dt"]
                pb = rec["origin"] + path["ends"][i]*rec["dt"]

                duration = rb-ra

                require(
                    duration > 0,
                    "Nonpositive eligible reference duration"
                )

                intersection = max(
                    0.0, min(rb, pb)-max(ra, pa)
                )

                union = duration + (pb-pa)-intersection

                event = scored_events.get(
                    (name, profile, i+1)
                )

                require(
                    (event is not None)
                    == bool(path["mutable"][i]),
                    "Mutable occurrence diagnostic coverage mismatch"
                )

                if event is not None:
                    require(
                        event["hard_in_event"] == r["joint_success"],
                        "Native clock event/timing disagreement"
                    )

                rows[profile].append({
                    **r,
                    "recording": name,
                    "vowel": r["phone"] in VOWELS,
                    "reference_duration_ms": duration*1000,
                    "predicted_reference_duration_ratio": (
                        (pb-pa)/duration
                    ),
                    "interval_iou": intersection/union,
                    "event": event
                })

    save("private-scored-occurrences.json", rows)

    return rows

def distribution(values):
    a = np.asarray(
        list(values), dtype=np.float64
    )

    if not len(a):
        return None

    return {
        "count": len(a),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p05": float(np.percentile(a, 5)),
        "p95": float(np.percentile(a, 95)),
        "minimum": float(a.min()),
        "maximum": float(a.max())
    }

def group_summary(h, rows):
    covered = [
        r for r in rows
        if r["event"] is not None
    ]

    feasible = [
        r for r in covered
        if r["event"]["status"] == "feasible"
    ]

    status = Counter(
        r["event"]["status"]
        for r in covered
    )

    return {
        "occurrences": len(rows),
        "timing": h["summarize"](rows),
        "joint_successes": sum(
            r["joint_success"] for r in rows
        ),
        "onset_successes": sum(
            abs(r["entry_error_ms"]) <= 100
            for r in rows
        ),
        "offset_successes": sum(
            abs(r["exit_error_ms"]) <= 100
            for r in rows
        ),
        "severe_failures": sum(
            r["severe"] for r in rows
        ),
        "probability_diagnostic_covered": len(covered),
        "outside_region_unavailable": len(rows)-len(covered),
        "geometry_status": dict(status),
        "feasible_reference_events": len(feasible),
        "zero_deficit_events": sum(
            r["event"]["score_deficit"] <= SCORE_TOL
            for r in feasible
        ),
        "positive_deficit_events": sum(
            r["event"]["score_deficit"] > SCORE_TOL
            for r in feasible
        ),
        "score_deficit": distribution(
            r["event"]["score_deficit"]
            for r in feasible
        ),
        "reference_event_log_mass": distribution(
            r["event"]["reference_event_log_mass"]
            for r in feasible
        ),
        "frozen_hard_interval_log_mass": distribution(
            r["event"]["frozen_hard_interval_log_mass"]
            for r in covered
        ),
        "duration_ratio": distribution(
            r["predicted_reference_duration_ratio"]
            for r in rows
        ),
        "interval_iou": distribution(
            r["interval_iou"] for r in rows
        ),
        "signed_onset_ms": distribution(
            r["entry_error_ms"] for r in rows
        ),
        "signed_offset_ms": distribution(
            r["exit_error_ms"] for r in rows
        ),
        "signed_duration_ms": distribution(
            r["duration_error_ms"] for r in rows
        )
    }

def summarize(h, rows):
    previous = read(
        package("GNB-SING-19C-2")
        / "natural-repair-summary.json"
    )

    summary = {
        "profiles": {},
        "paired_profiles": {}
    }

    for profile, records in rows.items():
        require(
            len(records) == 1846,
            "Eligible lexical denominator changed"
        )

        vowels = [r for r in records if r["vowel"]]

        sustained = [
            r for r in vowels if r["sustained_vowel"]
        ]

        ordinary = [
            r for r in vowels if not r["sustained_vowel"]
        ]

        severe = [
            r for r in sustained if r["severe"]
        ]

        require(
            len(vowels) == 782
            and len(sustained) == 87
            and len(ordinary) == 695
            and len(severe) == 12,
            "Original vowel denominator changed"
        )

        for name, cohort in (
            ("overall", records),
            ("sustained_vowels", sustained)
        ):
            actual = h["summarize"](cohort)
            expected = previous[name][profile]

            for metric in ("entry", "exit", "duration"):
                close(
                    actual[metric]["mae_ms"],
                    expected[metric]["mae_ms"],
                    1e-6
                )

            require(
                actual["severe_failures_500ms"]
                == expected["severe_failures_500ms"],
                "Frozen severe outcome changed"
            )

            close(
                actual["joint_within_100ms_percent"],
                expected["joint_within_100ms_percent"],
                1e-6
            )

        neighbor_ids = {
            (r["recording"], r["occurrence"]+delta)
            for r in sustained
            for delta in (-1, 1)
        }

        adjacent = [
            r for r in records
            if (
                r["recording"], r["occurrence"]
            ) in neighbor_ids
        ]

        require(
            len(adjacent) == 170,
            "Adjacent control denominator changed"
        )

        cohorts = {
            "all_lexical": records,
            "all_vowels": vowels,
            "sustained": sustained,
            "sustained_successful": [
                r for r in sustained if r["joint_success"]
            ],
            "sustained_nonsevere_failure": [
                r for r in sustained
                if not r["joint_success"] and not r["severe"]
            ],
            "sustained_severe": severe,
            "ordinary_vowels": ordinary,
            "ordinary_successful": [
                r for r in ordinary if r["joint_success"]
            ],
            "ordinary_failed": [
                r for r in ordinary if not r["joint_success"]
            ],
            "adjacent_controls": adjacent
        }

        bins = (
            (0, 100),
            (100, 250),
            (250, 500),
            (500, 1000),
            (1000, math.inf)
        )

        duration_strata = {}

        for a, b in bins:
            name = (
                f"{a}_to_under_{b}_ms"
                if math.isfinite(b)
                else f"{a}_ms_and_above"
            )

            duration_strata[name] = group_summary(
                h, [
                    r for r in records
                    if a <= r["reference_duration_ms"] < b
                ]
            )

        require(
            sum(
                r["occurrences"]
                for r in duration_strata.values()
            ) == len(records),
            "Duration strata accounting mismatch"
        )

        per_recording = {}

        for i, name in enumerate(sorted({
            r["recording"] for r in records
        }), 1):
            per_recording[f"recording_{i}"] = {
                cohort: group_summary(
                    h, [
                        r for r in data
                        if r["recording"] == name
                    ]
                )
                for cohort, data in (
                    ("all_lexical", records),
                    ("sustained", sustained),
                    ("sustained_severe", severe),
                    ("ordinary_vowels", ordinary)
                )
            }

        summary["profiles"][profile] = {
            "cohorts": {
                k: group_summary(h, v)
                for k, v in cohorts.items()
            },
            "duration_strata": duration_strata,
            "by_recording": per_recording
        }

    control = {
        (r["recording"], r["occurrence"]): r
        for r in rows["local_acoustic_control"]
    }

    for profile in PROFILES[1:]:
        candidate = {
            (r["recording"], r["occurrence"]): r
            for r in rows[profile]
        }

        require(
            control.keys() == candidate.keys(),
            "Paired occurrence identities changed"
        )

        pairs = [
            (control[k], candidate[k]) for k in control
        ]

        feasibility_changes = Counter()

        for a, b in pairs:
            if a["event"] is None or b["event"] is None:
                continue

            feasibility_changes[
                a["event"]["status"]
                + " -> "
                + b["event"]["status"]
            ] += 1

        summary["paired_profiles"][profile] = {
            "occurrences": len(pairs),
            "joint_recovered": sum(
                not a["joint_success"] and b["joint_success"]
                for a, b in pairs
            ),
            "joint_regressed": sum(
                a["joint_success"] and not b["joint_success"]
                for a, b in pairs
            ),
            "severe_persistent": sum(
                a["severe"] and b["severe"]
                for a, b in pairs
            ),
            "geometry_transitions": dict(feasibility_changes)
        }

    return summary

def write_report(result):
    lines = [
        "# GNB-SING-19E-2B: Natural-recording occupancy diagnosis",
        "",
        "## Research question",
        "",
        "Can reference-compatible phoneme intervals be represented "
        "under the original repair-region topology, and how competitive "
        "are their maximum scores and normalized path masses?",
        "",
        "## Methodology and attribution",
        "",
        "The NUS corpus and phone annotations are attributed to "
        "Duan et al. [Duan2013]. SOFA and alternate Wav2Vec2 acoustic "
        "evidence are inherited from frozen model captures "
        "[SOFA; Wav2Vec2]. No model is reloaded.",
        "",
        "Forward-backward calculation follows established "
        "dynamic-programming methodology [Rabiner1989]. "
        "Soft path aggregation is motivated by [Rousso2026], "
        "while duration-stratified evaluation addresses the "
        "duration-compression motivation in [KimLee2026].",
        "",
        "The original repair objectives and qualified scalable "
        "solver remain unchanged. External methods are not "
        "reimplemented or independently validated here.",
        "",
        "All unconstrained marginals, hard interval log masses, "
        "alternatives, objective arrays and occurrence identities "
        "are frozen before timing reference access.",
        "",
        "Reference events require both boundaries to fall within "
        "100 ms of their annotations. Event feasibility, maximum "
        "score deficit and normalized log partition difference "
        "are distinct measurements.",
        "",
        "Duration strata were prespecified for descriptive "
        "evaluation, not as learned correction thresholds.",
        "",
        "## Internal primary evidence",
        "",
        f"https://github.com/kaotickj/applied-computational-audio-research/tree/{REPAIR_COMMIT}/broadcast-station/experiments/GNB-SING-19C-2/revisions/0001",
        "",
        f"https://github.com/kaotickj/applied-computational-audio-research/tree/{SOLVER_COMMIT}/broadcast-station/experiments/GNB-SING-19E-2A/revisions/0001",
        "",
        "https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7285301542",
        "",
        "## Results",
        ""
    ]

    if result["complete"]:
        for profile, s in result["severe_cohorts"].items():
            lines.extend([
                f"### {profile}",
                "",
                f"- Severe sustained occurrences: {s['occurrences']}",
                f"- Covered: {s['probability_diagnostic_covered']}",
                f"- Geometry: {json.dumps(s['geometry_status'])}",
                f"- Feasible events: {s['feasible_reference_events']}",
                f"- Zero-deficit events: {s['zero_deficit_events']}",
                f"- Positive-deficit events: {s['positive_deficit_events']}",
                f"- Score deficit distribution: {json.dumps(s['score_deficit'])}",
                f"- Log event mass distribution: {json.dumps(s['reference_event_log_mass'])}",
                ""
            ])

        lines.append(
            "Complete profile, cohort, duration-stratified, "
            "paired and anonymized recording results appear "
            "in diagnostic-summary.json."
        )

    else:
        lines.append(
            "Diagnostic incomplete: "
            + result.get("error_type", "pending")
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "- Previously exposed natural development recordings.",
        "- Sustained occurrences concentrated in two recordings.",
        "- Probabilities are conditional on the original repair "
        "window and its objective, not calibrated whole-recording "
        "physical-boundary probabilities.",
        "- Outside-region occurrences are included in timing "
        "denominators but have no window probability diagnostic.",
        "- Individual feasible events do not imply simultaneous "
        "multi-occurrence feasibility.",
        "- Objective scores from different profiles are not pooled.",
        "- No reference-selected correction or new predictions.",
        "- No new audio acquisition, waveform reading or inference.",
        "- No actual ROCm execution or production promotion.",
        "- No independent natural validation.",
        "- References inherit previously documented source-access "
        "limitations; no new full-text literature review claimed.",
        "- Restricted primary features and occurrence-level "
        "records remain local.",
        "- Material AI assistance: ChatGPT.",
        "",
        "## References",
        ""
    ])

    for ref in result.get("references", []):
        lines.extend([
            f"### [{ref['id']}]",
            "",
            ref["citation"],
            "",
            ref["url"],
            ""
        ])

        if "additional_url" in ref:
            lines.extend([ref["additional_url"], ""])

        lines.extend([
            "Application: " + ref["application"],
            "",
            "Limitation: " + ref["limitation"],
            ""
        ])

    (OUT / "report.md").write_text(
        "\n".join(lines) + "\n"
    )

def main():
    started = time.monotonic()

    h, solver, parent = load_helpers()

    RESULT["references"] = references()

    save("diagnostic-protocol.json", {
        "experiment": EXP,
        "repair_commit": REPAIR_COMMIT,
        "solver_commit": SOLVER_COMMIT,
        "profiles": list(PROFILES),
        "regions": 163,
        "profile_windows": 815,
        "temperature": 1.0,
        "boundary_tolerance_ms": 100,
        "severe_tolerance_ms": 500,
        "sustained_reference_seconds": 1,
        "duration_strata_ms": [0, 100, 250, 500, 1000],
        "score_tolerance": SCORE_TOL,
        "mass_tolerance": MASS_TOL,
        "alternative_count": 5,
        "event_type": "single occurrence joint boundary neighborhood",
        "reference_freeze_required": True,
        "conditional_window_mass": True,
        "parameter_fitting": False,
        "predictions_changed": False,
        "new_inference": False,
        "references": RESULT["references"]
    })

    src = h["sources"]()

    freeze = freeze_features(
        h, solver, parent, src
    )

    rows = score_events(
        h, solver, parent, src
    )

    summary = summarize(h, rows)

    save("diagnostic-summary.json", summary)

    RESULT.update({
        "complete": True,
        "recordings": 4,
        "regions": 163,
        "profile_windows": 815,
        "scored_occurrences_per_profile": 1846,
        "scored_vowels_per_profile": 782,
        "maximum_hard_score_residual": freeze[
            "maximum_hard_score_residual"
        ],
        "maximum_normalization_residual": freeze[
            "maximum_normalization_residual"
        ],
        "acoustic_control_tie_changes": freeze[
            "acoustic_control_tie_changes"
        ],
        "severe_cohorts": {
            p: summary["profiles"][p]["cohorts"][
                "sustained_severe"
            ]
            for p in PROFILES
        },
        "successful_sustained_cohorts": {
            p: summary["profiles"][p]["cohorts"][
                "sustained_successful"
            ]
            for p in PROFILES
        },
        "overall": {
            p: summary["profiles"][p]["cohorts"][
                "all_lexical"
            ]
            for p in PROFILES
        },
        "paired_profiles": summary["paired_profiles"],
        "process_peak_rss_kib": int(
            resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss
        ),
        "elapsed_seconds": time.monotonic()-started
    })

    save("results.json", RESULT)
    write_report(RESULT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print(
        json.dumps({
            "complete": True,
            "profile_windows": 815,
            "severe_cohorts": RESULT["severe_cohorts"],
            "elapsed_seconds": RESULT["elapsed_seconds"]
        }, indent=2),
        flush=True
    )

if __name__ == "__main__":
    save("results.json", RESULT)
    save("diagnostic-protocol.json", {"experiment": EXP})
    save("diagnostic-freeze.json", {"complete": False})
    save("diagnostic-summary.json", {"complete": False})

    write_report(RESULT)

    try:
        main()

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)
        write_report(RESULT)

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        raise
