import hashlib
import json
import math
import resource
import runpy
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path.home() / "AgentShared/research"
OUT = Path.cwd()

EXP = "GNB-SING-19F-1"

REPAIR_SHA = (
    "baf8f0174acd7172183f6e0fa63055d843"
    "d6925601a79102f8108f6d36409f46"
)

DIAGNOSTIC_FREEZE_SHA = (
    "488f535674ee0f3d706347dad425ba225"
    "cbe77af0b9c78bdb4ec00a50d82e41d"
)

EMISSION_FREEZE_SHA = (
    "c3dd2fd7bcdf346595a53ad5c0c0e4acc"
    "600b251d67c4f31aac542980cda2051"
)

VOWELS = {
    "aa", "ae", "ah", "ao", "aw",
    "ay", "eh", "er", "ey", "ih",
    "iy", "ow", "oy", "uh", "uw"
}

MODELS = ("sofa", "alternate")

CTC_PROFILES = {
    "sofa": "sofa_acoustic",
    "alternate": "alternate_acoustic"
}

DURATION_BINS = (
    (0, 100),
    (100, 250),
    (250, 500),
    (500, 1000),
    (1000, math.inf)
)

TOLERANCE_MS = 100.0

REFERENCES = [
    {
        "id": "Duan2013",
        "citation": (
            "Duan, Z., Fang, H., Li, B., Sim, K. C., "
            "and Wang, Y. (2013). The NUS Sung and Spoken "
            "Lyrics Corpus: A Quantitative Comparison of "
            "Singing and Speech. APSIPA ASC 2013."
        ),
        "url": "https://doi.org/10.1109/APSIPA.2013.6694316",
        "application": (
            "Identity of the previously acquired singing corpus "
            "and its phoneme annotation provenance."
        ),
        "limitation": (
            "Four previously exposed development recordings; "
            "not independent validation of singing or blind lyrics."
        )
    },
    {
        "id": "SOFA",
        "citation": (
            "SOFA: Singing-Oriented Forced Aligner. "
            "Upstream repository and SOFA-combined model card."
        ),
        "url": "https://github.com/qiuqiao/SOFA",
        "additional_url": (
            "https://huggingface.co/Silasimo/SOFA-combined"
        ),
        "application": (
            "Provenance of the existing native acoustic "
            "emission evidence captured in GNB-SING-18A."
        ),
        "limitation": (
            "The exact previously captured arrays are reused. "
            "No model reloading, training or new inference. "
            "Native scores are not calibrated physical probabilities."
        )
    },
    {
        "id": "Wav2Vec2",
        "citation": (
            "Meta/Facebook. wav2vec2-lv-60-espeak-cv-ft. "
            "Published phoneme-recognition model card."
        ),
        "url": (
            "https://huggingface.co/facebook/"
            "wav2vec2-lv-60-espeak-cv-ft"
        ),
        "application": (
            "Independent model architecture and cached "
            "alternate CTC acoustic evidence."
        ),
        "limitation": (
            "Speech phoneme recognition evidence is not a "
            "validated singing occupancy model. CTC blank is "
            "not physical silence; transition medians are "
            "not calibrated physical boundary estimates."
        )
    }
]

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
    "score_fusion": False,
    "production_changes": False,
    "references": REFERENCES,
    "ai_assistance": "ChatGPT"
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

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

def package(exp):
    return (
        ROOT / "experiment-journals"
        / f"broadcast-station--{exp}--1"
        / "package"
    )

def distribution(values):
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

def class_features(raw, ids, structural_id):
    raw = np.asarray(raw, dtype=np.float64)

    require(
        raw.ndim == 2
        and np.isfinite(raw).all(),
        "Invalid native acoustic evidence"
    )

    T, C = raw.shape

    require(
        len(ids) >= 2
        and all(
            len(x) > 0
            and all(0 <= i < C for i in x)
            and structural_id not in x
            for x in ids
        ),
        "Invalid frozen phoneme mapping"
    )

    scores = np.column_stack([
        raw[:, candidate].max(axis=1)
        for candidate in ids
    ])

    K = len(ids)

    margin = np.empty((T, K), dtype=np.float64)
    rank = np.empty((T, K), dtype=np.int16)
    full = np.empty((T, K), dtype=bool)

    for k, target_ids in enumerate(ids):
        other = np.arange(K) != k

        target = scores[:, k]
        competitor = scores[:, other].max(axis=1)

        margin[:, k] = target-competitor

        # Conservative rank: competing tied labels
        # count ahead of the target.
        rank[:, k] = (
            1 + (scores[:, other] >= target[:, None]).sum(axis=1)
        )

        outside = np.ones(C, dtype=bool)
        outside[target_ids] = False

        full[:, k] = (
            target > raw[:, outside].max(axis=1)
        )

    structure = raw.argmax(axis=1) == structural_id

    return {
        "rank": rank,
        "margin": margin,
        "full": full,
        "structure": structure
    }

def ctc_medians(h, src, name, model, count, emission):
    profile = CTC_PROFILES[model]

    record = src["posteriors"][(name, profile)]

    require(
        record["source_emission_sha256"]
        == emission["emission_sha256"],
        "CTC source acoustic evidence mismatch"
    )

    require(
        record["frames"] == emission["frames"]
        and record["occurrences"] == count,
        "CTC source dimensions changed"
    )

    dt = float(record["frame_period_seconds"])
    center = float(record["first_frame_center_seconds"])

    require(
        abs(dt-emission["frame_period_seconds"]) <= 1e-12
        and abs(
            center-emission["first_frame_center_seconds"]
        ) <= 1e-12,
        "CTC clock changed"
    )

    path = h["verified"](
        src["local18b"] / "private-posteriors"
        / f"{name}-{profile}.npz",
        record["posterior_sha256"]
    )

    clock = center + np.arange(record["frames"]+1)*dt

    medians = {}

    with np.load(path, allow_pickle=False) as z:
        for kind in ("entry", "exit"):
            pmf = z[kind]

            require(
                pmf.shape == (count, len(clock)),
                "Unexpected CTC posterior dimensions"
            )

            times = np.empty(count, dtype=np.float64)

            for i, row in enumerate(pmf):
                require(
                    np.isfinite(row).all()
                    and row.min() >= -1e-12,
                    "Invalid CTC posterior"
                )

                # Numerical roundoff only.
                nonnegative = np.maximum(row, 0.0)

                total = float(nonnegative.sum())

                require(
                    abs(total-1.0) <= 1e-7,
                    "CTC posterior normalization changed"
                )

                cdf = np.cumsum(nonnegative)

                idx = int(np.searchsorted(
                    cdf, total*0.5, side="left"
                ))

                require(
                    idx < len(clock),
                    "CTC median outside event clock"
                )

                times[i] = clock[idx]

            medians[kind] = times

            del pmf

    require(
        np.all(
            medians["exit"] >= medians["entry"]-1e-10
        ),
        "Unordered CTC median events"
    )

    return (
        medians["entry"],
        medians["exit"],
        record["posterior_sha256"]
    )

def load_sources():
    runner = verified(
        package("GNB-SING-19C-2") / "reproduce.py",
        REPAIR_SHA
    )

    h = runpy.run_path(
        str(runner),
        run_name="frozen_19c2_helpers"
    )

    src = h["sources"]()

    emission_freeze = read(verified(
        package("GNB-SING-18A") / "emission-freeze.json",
        EMISSION_FREEZE_SHA
    ))

    require(
        emission_freeze["recordings"] == 4
        and emission_freeze["sofa_frames"] == 190029
        and emission_freeze["alternate_frames"] == 27576
        and not emission_freeze["references_opened_before_freeze"],
        "Original acoustic capture freeze changed"
    )

    alternate = {
        r["recording"]: r
        for r in read(verified(
            package("GNB-SING-18A")
            / "alternate-emission-inventory.json",
            emission_freeze["alternate_inventory_sha256"]
        ))
    }

    parent_freeze = read(verified(
        package("GNB-SING-19E-2B") / "diagnostic-freeze.json",
        DIAGNOSTIC_FREEZE_SHA
    ))

    require(
        parent_freeze["complete"]
        and parent_freeze["profile_windows"] == 815
        and parent_freeze["maximum_hard_score_residual"] == 0
        and not parent_freeze["reference_timestamps_opened"],
        "Parent natural diagnostic freeze unavailable"
    )

    local = h["private"]("GNB-SING-19E-2B")

    path_records = read(verified(
        local / "private-path-records.json",
        parent_freeze["path_records_sha256"]
    ))

    return (
        h, src, alternate,
        parent_freeze, path_records
    )

def freeze_features(h, src, alternate,
                    parent_freeze, path_records):

    folder = OUT / "private-acoustic-features"
    folder.mkdir()

    mapping = src["mapping"]["lexical_mapping"]

    single = {
        phone: sorted({
            int(candidate["ids"][0])
            for candidate in info["alternate_candidates"]
            if len(candidate["ids"]) == 1
        })
        for phone, info in mapping.items()
    }

    require(
        len(mapping) == 38
        and all(single.values()),
        "Frozen single-token mapping unavailable"
    )

    require(
        src["mapping"]["sofa_structural_silence_id"] == 0
        and src["mapping"]["alternate_ctc_blank_id"] == 0,
        "Structural mapping changed"
    )

    index = []
    counts = {"sofa": 0, "alternate": 0}

    for item in src["inputs"]:
        name = item["recording"]

        sequence = [
            x["phone"]
            for x in item["lexical_sequence"]
        ]

        require(
            sequence == path_records[name]["sequence"],
            "Frozen occurrence identities changed"
        )

        # Inherit the 18A per-recording class set.
        # Multi-token candidates are not used for
        # framewise phoneme-class comparison.
        used = sorted(set(sequence))

        require(
            all(p in mapping and single[p] for p in used),
            "Unmapped lexical occurrence"
        )

        srec = src["emissions"][name]
        arec = alternate[name]

        require(
            srec["audio_sha256"]
            == arec["audio_sha256"]
            == item["audio_sha256"],
            "Independent acoustic source identity mismatch"
        )

        with np.load(verified(
            src["local18"] / "private-sofa-emissions"
            / f"{name}.npz",
            srec["emission_sha256"]
        ), allow_pickle=False) as z:
            sofa = z["frame_logits"].copy()

        with np.load(verified(
            src["local18"] / "private-alternate-emissions"
            / f"{name}.npz",
            arec["emission_sha256"]
        ), allow_pickle=False) as z:
            alt = z["logits"].copy()

        require(
            sofa.shape == (srec["frames"], 40)
            and alt.ndim == 2
            and len(alt) == arec["frames"],
            "Native emission dimensions changed"
        )

        sc = (
            srec["first_frame_center_seconds"]
            + np.arange(len(sofa))
            * srec["frame_period_seconds"]
        )

        ac = (
            arec["first_frame_center_seconds"]
            + np.arange(len(alt))
            * arec["frame_period_seconds"]
        )

        dt = float(srec["frame_period_seconds"])

        # Preserve the native SOFA edge convention.
        origin = (
            srec["first_frame_center_seconds"] - dt/2
        )

        require(
            abs(origin) <= 1e-10,
            "Unexpected inherited SOFA frame origin"
        )

        native = np.floor(
            (ac-origin)/dt
        ).astype(np.int64)

        valid = (
            (native >= 0) & (native < len(sc))
        )

        require(
            np.all(
                np.abs(sc[native[valid]]-ac[valid])
                <= dt/2+1e-10
            ),
            "Native clock association changed"
        )

        sf = class_features(
            sofa,
            [[mapping[p]["sofa_id"]] for p in used],
            0
        )

        af = class_features(
            alt,
            [single[p] for p in used],
            0
        )

        del sofa, alt

        se, sx, sp = ctc_medians(
            h, src, name, "sofa",
            len(sequence), srec
        )

        ae, ax, ap = ctc_medians(
            h, src, name, "alternate",
            len(sequence), arec
        )

        filename = f"{len(index):02d}.npz"
        path = folder / filename

        np.savez_compressed(
            path,
            sofa_clock=sc,
            alternate_clock=ac,
            matched_sofa_index=native,
            matched_valid=valid,
            sofa_entry_median=se,
            sofa_exit_median=sx,
            alternate_entry_median=ae,
            alternate_exit_median=ax,
            **{
                "sofa_"+k: v
                for k, v in sf.items()
            },
            **{
                "alternate_"+k: v
                for k, v in af.items()
            }
        )

        counts["sofa"] += len(sc)
        counts["alternate"] += len(ac)

        index.append({
            "recording": name,
            "filename": filename,
            "sha256": sha(path),
            "classes": used,
            "occurrences": len(sequence),
            "sofa_frames": len(sc),
            "alternate_frames": len(ac),
            "matched_frames": int(valid.sum()),
            "sofa_emission_sha256": srec["emission_sha256"],
            "alternate_emission_sha256": arec["emission_sha256"],
            "sofa_posterior_sha256": sp,
            "alternate_posterior_sha256": ap,
            "combined_path_sha256": path_records[name][
                "profiles"
            ]["combined_repair"]["path_sha256"]
        })

        del sf, af

        print(
            "Reference-free acoustic capture verified:",
            len(index), "/ 4",
            flush=True
        )

    require(
        counts == {"sofa": 190029, "alternate": 27576},
        "Original acoustic frame totals changed"
    )

    require(
        len(index) == 4
        and sum(r["occurrences"] for r in index) == 1852,
        "Frozen occurrence coverage changed"
    )

    save("private-feature-index.json", index)
    save("private-frozen-path-records.json", path_records)

    freeze = {
        "complete": True,
        "recordings": 4,
        "lexical_identities": 1852,
        "native_frames": counts,
        "matched_frames": sum(
            r["matched_frames"] for r in index
        ),
        "feature_index_sha256": sha(
            OUT / "private-feature-index.json"
        ),
        "path_records_sha256": sha(
            OUT / "private-frozen-path-records.json"
        ),
        "parent_path_records_sha256": (
            parent_freeze["path_records_sha256"]
        ),
        "protocol_sha256": sha(
            OUT / "diagnostic-protocol.json"
        ),
        "reference_timestamps_opened": False,
        "new_acoustic_inference": False,
        "predictions_changed": False
    }

    save("diagnostic-freeze.json", freeze)

    return freeze

def frame_stats(z, model, idx, k):
    n = len(idx)

    if not n:
        return None

    margins = z[model+"_margin"][idx, k]
    ranks = z[model+"_rank"][idx, k]

    return {
        "frames": n,
        "strict_mapped_top1": int((ranks == 1).sum()),
        "strict_full_vocabulary_support": int(
            z[model+"_full"][idx, k].sum()
        ),
        "structural_argmax": int(
            z[model+"_structure"][idx].sum()
        ),
        "mean_conservative_rank": float(ranks.mean()),
        "mean_within_model_margin": float(margins.mean())
    }

def interval_indices(clock, start, end):
    a = int(np.searchsorted(
        clock, start, side="left"
    ))

    b = int(np.searchsorted(
        clock, end, side="left"
    ))

    return np.arange(a, b, dtype=np.int64)

def score_features(h, src):
    freeze = read(OUT / "diagnostic-freeze.json")
    freeze_digest = sha(OUT / "diagnostic-freeze.json")

    require(
        freeze["complete"]
        and not freeze["reference_timestamps_opened"],
        "Reference-free feature freeze incomplete"
    )

    verified(
        OUT / "diagnostic-protocol.json",
        freeze["protocol_sha256"]
    )

    index = read(verified(
        OUT / "private-feature-index.json",
        freeze["feature_index_sha256"]
    ))

    paths = read(verified(
        OUT / "private-frozen-path-records.json",
        freeze["path_records_sha256"]
    ))

    folder = OUT / "private-acoustic-features"

    for item in index:
        verified(
            folder / item["filename"],
            item["sha256"]
        )

    print(
        "=== REFERENCE-FREE FEATURES FROZEN ===",
        flush=True
    )

    # First access to natural timing references.
    references = {
        r["recording"]: r
        for r in read(verified(
            src["local17"] / "private-scoring-references.json",
            src["pilot"]["private_reference_manifest_sha256"]
        ))
    }

    rows = []
    excluded = 0

    for item in index:
        name = item["recording"]
        rec = paths[name]

        refs = references[name]["lexical_references"]
        sequence = rec["sequence"]

        hard = rec["profiles"]["combined_repair"]

        require(
            len(refs) == len(sequence)
            and hard["path_sha256"]
            == item["combined_path_sha256"],
            "Frozen scoring identities changed"
        )

        metrics = {
            r["occurrence"]: r
            for r in h["occurrence_metrics"](
                hard["starts"], hard["ends"],
                refs, rec["origin"], rec["dt"],
                sequence
            )
        }

        with np.load(verified(
            folder / item["filename"],
            item["sha256"]
        ), allow_pickle=False) as archive:
            z = {
                key: archive[key].copy()
                for key in archive.files
            }

        for i, ref in enumerate(refs):
            require(
                ref["occurrence"] == i+1
                and ref["label"] == sequence[i],
                "Reference occurrence identity changed"
            )

            if not ref["scoring_eligible"]:
                excluded += 1
                continue

            r = metrics[i+1]

            phone = sequence[i]
            k = item["classes"].index(phone)

            a = float(ref["start_seconds"])
            b = float(ref["end_seconds"])

            require(b > a, "Invalid reference duration")

            si = interval_indices(
                z["sofa_clock"], a, b
            )

            ai = interval_indices(
                z["alternate_clock"], a, b
            )

            matched = ai[z["matched_valid"][ai]]
            sm = z["matched_sofa_index"][matched]

            paired = None

            if len(matched):
                sgood = z["sofa_rank"][sm, k] == 1
                agood = z["alternate_rank"][matched, k] == 1

                paired = {
                    "frames": len(matched),
                    "both_correct": int((sgood & agood).sum()),
                    "sofa_only": int((sgood & ~agood).sum()),
                    "alternate_only": int((~sgood & agood).sum()),
                    "neither_correct": int((~sgood & ~agood).sum()),
                    "nearest_sofa_center_outside_interval": int((
                        (z["sofa_clock"][sm] < a)
                        | (z["sofa_clock"][sm] >= b)
                    ).sum()),
                    "sofa": frame_stats(z, "sofa", sm, k),
                    "alternate": frame_stats(
                        z, "alternate", matched, k
                    )
                }

                require(
                    sum(
                        paired[x] for x in (
                            "both_correct", "sofa_only",
                            "alternate_only", "neither_correct"
                        )
                    ) == len(matched),
                    "Matched frame accounting failed"
                )

            ctc = {}

            for model in MODELS:
                onset = float(z[model+"_entry_median"][i])
                offset = float(z[model+"_exit_median"][i])

                entry_error = 1000*(onset-a)
                exit_error = 1000*(offset-b)

                ctc[model] = {
                    "entry_error_ms": entry_error,
                    "exit_error_ms": exit_error,
                    "duration_error_ms": (
                        1000*((offset-onset)-(b-a))
                    ),
                    "joint_within_100ms": bool(
                        abs(entry_error) <= TOLERANCE_MS
                        and abs(exit_error) <= TOLERANCE_MS
                    ),
                    "severe": bool(
                        abs(entry_error) > 500
                        or abs(exit_error) > 500
                    )
                }

            rows.append({
                **r,
                "recording": name,
                "vowel": phone in VOWELS,
                "reference_duration_ms": 1000*(b-a),
                "native": {
                    "sofa": frame_stats(z, "sofa", si, k),
                    "alternate": frame_stats(
                        z, "alternate", ai, k
                    )
                },
                "matched": paired,
                "ctc_boundary_proxy": ctc
            })

        del z

        print(
            "Scored recording:",
            len({r["recording"] for r in rows}),
            "/ 4",
            flush=True
        )

    require(
        len(rows) == 1846
        and excluded == 6,
        "Frozen annotation mask changed"
    )

    require(
        sha(OUT / "diagnostic-freeze.json") == freeze_digest,
        "Reference-free freeze modified"
    )

    save("private-scored-occurrences.json", rows)

    return rows

def aggregate_frames(items):
    items = [x for x in items if x is not None]

    n = sum(x["frames"] for x in items)

    if not n:
        return {
            "covered_occurrences": 0,
            "frames": 0
        }

    correct = sum(
        x["strict_mapped_top1"] for x in items
    )

    full = sum(
        x["strict_full_vocabulary_support"] for x in items
    )

    structure = sum(
        x["structural_argmax"] for x in items
    )

    return {
        "covered_occurrences": len(items),
        "frames": n,
        "strict_mapped_top1": correct,
        "strict_mapped_top1_percent": 100*correct/n,
        "strict_full_vocabulary_support": full,
        "strict_full_vocabulary_support_percent": 100*full/n,
        "structural_argmax": structure,
        "structural_argmax_percent": 100*structure/n,
        "occurrence_top1_percent": distribution(
            100*x["strict_mapped_top1"]/x["frames"]
            for x in items
        ),
        "occurrence_mean_rank": distribution(
            x["mean_conservative_rank"]
            for x in items
        ),
        "occurrence_mean_within_model_margin": distribution(
            x["mean_within_model_margin"]
            for x in items
        )
    }

def cohort(rows):
    matched = [
        r for r in rows
        if r["matched"] is not None
    ]

    pairs = [
        r["matched"] for r in matched
    ]

    paired = {
        key: sum(x[key] for x in pairs)
        for key in (
            "frames", "both_correct", "sofa_only",
            "alternate_only", "neither_correct",
            "nearest_sofa_center_outside_interval"
        )
    }

    paired["covered_occurrences"] = len(matched)
    paired["uncovered_occurrences"] = len(rows)-len(matched)

    # These are acoustic support comparisons,
    # not corrected physical alignments.
    paired["occurrences_alternate_higher_support"] = sum(
        x["alternate"]["strict_mapped_top1"]
        > x["sofa"]["strict_mapped_top1"]
        for x in pairs
    )

    paired["occurrences_sofa_higher_support"] = sum(
        x["sofa"]["strict_mapped_top1"]
        > x["alternate"]["strict_mapped_top1"]
        for x in pairs
    )

    paired["occurrences_equal_support"] = sum(
        x["sofa"]["strict_mapped_top1"]
        == x["alternate"]["strict_mapped_top1"]
        for x in pairs
    )

    paired["models"] = {
        m: aggregate_frames(
            x[m] for x in pairs
        )
        for m in MODELS
    }

    ctc = {}

    for model in MODELS:
        proxies = [
            r["ctc_boundary_proxy"][model]
            for r in rows
        ]

        ctc[model] = {
            "occurrences": len(proxies),
            "joint_within_100ms": sum(
                p["joint_within_100ms"]
                for p in proxies
            ),
            "severe": sum(p["severe"] for p in proxies),
            "joint_proxy_success_where_hard_failed": sum(
                p["joint_within_100ms"]
                and not r["joint_success"]
                for r, p in zip(rows, proxies)
            ),
            "joint_proxy_failure_where_hard_succeeded": sum(
                not p["joint_within_100ms"]
                and r["joint_success"]
                for r, p in zip(rows, proxies)
            ),
            "signed_entry_ms": distribution(
                p["entry_error_ms"] for p in proxies
            ),
            "signed_exit_ms": distribution(
                p["exit_error_ms"] for p in proxies
            ),
            "signed_duration_ms": distribution(
                p["duration_error_ms"] for p in proxies
            ),
            "absolute_entry_ms": distribution(
                abs(p["entry_error_ms"]) for p in proxies
            ),
            "absolute_exit_ms": distribution(
                abs(p["exit_error_ms"]) for p in proxies
            )
        }

    return {
        "occurrences": len(rows),
        "original_hard_joint_successes": sum(
            r["joint_success"] for r in rows
        ),
        "original_hard_severe_failures": sum(
            r["severe"] for r in rows
        ),
        "native": {
            m: aggregate_frames(
                r["native"][m] for r in rows
            )
            for m in MODELS
        },
        "matched": paired,
        "ctc_boundary_proxy": ctc
    }

def summarize(rows):
    vowels = [r for r in rows if r["vowel"]]

    sustained = [
        r for r in vowels if r["sustained_vowel"]
    ]

    severe = [
        r for r in sustained if r["severe"]
    ]

    successful = [
        r for r in sustained if r["joint_success"]
    ]

    ordinary = [
        r for r in vowels if not r["sustained_vowel"]
    ]

    neighbors = {
        (r["recording"], r["occurrence"]+delta)
        for r in sustained
        for delta in (-1, 1)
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
        and len(ordinary) == 695
        and len(adjacent) == 170,
        "Original diagnostic cohort changed"
    )

    require(
        sum(r["joint_success"] for r in rows) == 1640
        and sum(r["severe"] for r in rows) == 45,
        "Original combined hard outcomes changed"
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
        "ordinary_vowels": ordinary,
        "ordinary_successful": [
            r for r in ordinary if r["joint_success"]
        ],
        "ordinary_failed": [
            r for r in ordinary if not r["joint_success"]
        ],
        "adjacent_controls": adjacent
    }

    strata = {}

    for lower, upper in DURATION_BINS:
        label = (
            f"{lower}_to_under_{upper}_ms"
            if math.isfinite(upper)
            else f"{lower}_ms_and_above"
        )

        strata[label] = {
            "all_lexical": cohort([
                r for r in rows
                if lower <= r["reference_duration_ms"] < upper
            ]),
            "vowels": cohort([
                r for r in vowels
                if lower <= r["reference_duration_ms"] < upper
            ])
        }

    require(
        sum(
            v["all_lexical"]["occurrences"]
            for v in strata.values()
        ) == len(rows),
        "Duration strata accounting failed"
    )

    by_recording = {}

    for i, name in enumerate(sorted({
        r["recording"] for r in rows
    }), 1):
        by_recording[f"recording_{i}"] = {
            group: cohort([
                r for r in subset
                if r["recording"] == name
            ])
            for group, subset in groups.items()
        }

    return {
        "cohorts": {
            key: cohort(value)
            for key, value in groups.items()
        },
        "duration_strata": strata,
        "by_recording": by_recording
    }

def write_report(result):
    lines = [
        "# GNB-SING-19F-1: Independent cached acoustic evidence",
        "",
        "## Research question",
        "",
        "Does an alternative acoustic model provide stronger "
        "phoneme-class or boundary-event evidence for the "
        "persistent failures established in GNB-SING-19E-2B?",
        "",
        "## Methodology and attribution",
        "",
        "The previously exposed NUS development recordings and "
        "phoneme annotations are attributed to Duan et al. "
        "[Duan2013]. Existing acoustic captures are inherited "
        "from the SOFA and Wav2Vec2 model sources "
        "[SOFA; Wav2Vec2].",
        "",
        "This experiment extends the original 18A comparison "
        "by scoring paired evidence on established failure "
        "cohorts, rather than repeating inference or fitting.",
        "",
        "The frozen 16B-3/17D single-token mapping and 18A "
        "per-recording lexical class set are retained. "
        "For alternative single-token pronunciations, use "
        "the maximum native score as in the inherited comparison. "
        "Multi-token candidates are not evaluated as frame classes.",
        "",
        "Strict mapped top1 requires the target score to exceed "
        "every mapped competitor. Conservative rank counts "
        "competing ties ahead of the target. Full-vocabulary "
        "support compares the best target candidate against "
        "all non-target classes, including structural classes.",
        "",
        "Native frames are scored separately. The matched grid "
        "uses alternate frame centers and the nearest native "
        "SOFA frame center. The inherited 18A center association "
        "is retained; boundary-adjacent center mismatches are "
        "counted explicitly. No clock offset is fitted.",
        "",
        "Model-specific margins are descriptive within-model "
        "measurements. No heterogeneous score pooling or "
        "calibration is performed.",
        "",
        "The existing 18B-3 CTC entry/exit posterior medians "
        "are evaluated separately using their inherited "
        "center-clock convention. They remain transition "
        "proxies, not validated physical occupancy boundaries.",
        "",
        "Acoustic support wins do not constitute corrected "
        "alignments. The original combined repair predictions "
        "are unchanged.",
        "",
        "All class features, clocks, CTC event estimates and "
        "original path identities are frozen before opening "
        "the timing annotations.",
        "",
        "## Internal provenance",
        "",
        "https://github.com/kaotickj/applied-computational-audio-research/tree/4c4ce61af448788736846f24c5866f8ac336274d/broadcast-station/experiments/GNB-SING-18A/revisions/0001",
        "",
        "https://github.com/kaotickj/applied-computational-audio-research/tree/f3014a377497b1d91a25e2bbe0bd77bd1294970f/broadcast-station/experiments/GNB-SING-18B-3/revisions/0001",
        "",
        "https://github.com/kaotickj/applied-computational-audio-research/tree/e1a3ea66dc511a6d2904df100c0a926f6bb1f73d/broadcast-station/experiments/GNB-SING-19E-2B/revisions/0001",
        "",
        "https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7286120548",
        "",
        "## Results",
        ""
    ]

    if result["complete"]:
        for name, data in result["key_cohorts"].items():
            m = data["matched"]

            lines.extend([
                f"### {name}",
                "",
                f"- Occurrences: {data['occurrences']}",
                f"- Matched coverage: {m['covered_occurrences']}",
                f"- Matched frames: {m['frames']}",
                f"- SOFA-only support: {m['sofa_only']}",
                f"- Alternate-only support: {m['alternate_only']}",
                f"- Neither supports target: {m['neither_correct']}",
                f"- Both support target: {m['both_correct']}",
                f"- Alternate higher-support occurrences: "
                f"{m['occurrences_alternate_higher_support']}",
                f"- SOFA higher-support occurrences: "
                f"{m['occurrences_sofa_higher_support']}",
                "- CTC proxy joint successes: "
                + json.dumps({
                    k: v["joint_within_100ms"]
                    for k, v in data[
                        "ctc_boundary_proxy"
                    ].items()
                }),
                ""
            ])

        lines.append(
            "Complete native, matched, duration-stratified, "
            "paired and anonymized recording aggregates are "
            "provided in diagnostic-summary.json."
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
        "- Previously exposed development corpus.",
        "- Only four recordings; severe sustained failures "
        "are concentrated in two recordings.",
        "- Acoustic captures differ in temporal resolution "
        "and model training domain.",
        "- Original alternate windowed inference has not "
        "been established as full-recording equivalent.",
        "- Model-specific logits and margins are not "
        "directly comparable or calibrated physical probabilities.",
        "- CTC blank is not physical silence.",
        "- Frozen pronunciation mapping was not acoustically "
        "validated; multi-token candidates are excluded from "
        "the framewise comparison.",
        "- Frame observations within occurrences are correlated.",
        "- No independent natural validation or blind "
        "recognition acceptance is established.",
        "- The prospective blind recognition target remains "
        "98% normalized accuracy, with zero unsupported "
        "hallucinations and word insertions.",
        "- No reference-directed candidate selection, "
        "new inference, fitting or production changes.",
        "- Restricted acoustic arrays and occurrence records "
        "remain local.",
        "- Material AI assistance: ChatGPT.",
        "",
        "## References",
        ""
    ])

    for ref in REFERENCES:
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

    save("diagnostic-protocol.json", {
        "experiment": EXP,
        "recordings": 4,
        "lexical_identities": 1852,
        "eligible_lexical": 1846,
        "eligible_vowels": 782,
        "sustained_vowels": 87,
        "severe_sustained": 12,
        "successful_sustained": 59,
        "adjacent_controls": 170,
        "mapping_policy": (
            "Frozen single-token candidates, per-recording "
            "class set, maximum candidate score"
        ),
        "tie_policy": "Strict top1, conservative rank",
        "matched_clock": (
            "Alternate centers, nearest SOFA native center"
        ),
        "duration_strata_ms": [0, 100, 250, 500, 1000],
        "ctc_boundary_tolerance_ms": TOLERANCE_MS,
        "ctc_median_policy": (
            "First native event center reaching half "
            "of normalized posterior mass"
        ),
        "native_and_matched_results_separate": True,
        "reference_freeze_required": True,
        "score_fusion": False,
        "fitted_offsets": False,
        "new_inference": False,
        "predictions_changed": False,
        "references": REFERENCES
    })

    h, src, alternate, parent_freeze, paths = load_sources()

    freeze = freeze_features(
        h, src, alternate, parent_freeze, paths
    )

    rows = score_features(h, src)

    summary = summarize(rows)

    save("diagnostic-summary.json", summary)

    key_cohorts = {
        name: summary["cohorts"][name]
        for name in (
            "all_lexical",
            "all_vowels",
            "sustained_severe",
            "sustained_successful",
            "sustained_nonsevere_failure",
            "ordinary_failed",
            "adjacent_controls"
        )
    }

    RESULT.update({
        "complete": True,
        "recordings": 4,
        "scored_occurrences": 1846,
        "scored_vowels": 782,
        "native_frames": freeze["native_frames"],
        "matched_capture_frames": freeze["matched_frames"],
        "key_cohorts": key_cohorts,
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

    print("=== CACHED ACOUSTIC COMPARISON COMPLETE ===", flush=True)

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
