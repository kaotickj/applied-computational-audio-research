#!/usr/bin/env python3

import argparse
import json
import math
import subprocess
import time
import traceback

from pathlib import Path

import numpy as np
import yaml

import adapter as frozen

OUT = Path.cwd()
DT = frozen.DT

require = frozen.require
save = frozen.save
read = frozen.read
sha = frozen.sha
verified = frozen.verified
journal = frozen.journal

UPSTREAM = (
    "9549c6a86d16019c817eefe4bb8183405da524cc"
)

THRESHOLDS = (0.25, 0.50, 0.75)
TOLERANCES = (20, 50, 100)


def audit_source(root):
    _, evidence = journal(
        root,
        "GNB-SING-01",
        2,
        "722c98e0b84e7555b7e93a8d1bff64daafce2d9c"
    )

    source = evidence / "upstream-sofa"

    revision = subprocess.check_output(
        [
            "git", "-C", str(source),
            "rev-parse", "HEAD"
        ],
        text=True
    ).strip()

    require(
        revision == UPSTREAM,
        "Unexpected upstream revision"
    )

    task = verified(
        source / "modules/task/forced_alignment.py",
        "70be01ec99aa99cc080efd4aa3c134be0ccff85b743705e531db03006f433644"
    )

    files = {}

    for name in (
        "modules/task/forced_alignment.py",
        "modules/loss/GHMLoss.py"
    ):
        path = source / name

        pinned = subprocess.check_output([
            "git", "-C", str(source),
            "show", f"{UPSTREAM}:{name}"
        ])

        require(
            path.read_bytes() == pinned,
            "Modified upstream source"
        )

        files[name] = sha(path)

    task_text = task.read_text()
    loss_text = (
        source / "modules/loss/GHMLoss.py"
    ).read_text()

    markers = {
        "edge_head":
            "ph_edge_logits = logits[:, :, 0]",
        "frame_head":
            "ph_frame_logits = logits[:, :, 2:]",
        "ctc_head":
            "ctc_logits = torch.cat([logits[:, :, [1]], logits[:, :, 3:]], dim=-1)",
        "edge_rescaling":
            "sigmoid(ph_edge_logits.float()) - 0.1) / 0.8",
        "stay_score":
            "not_edge_prob_log[t]",
        "transition_score":
            "edge_prob_log[t]",
        "ctc_greedy":
            "ctc = np.argmax(ctc_logits, axis=-1)"
    }

    for name, marker in markers.items():
        require(
            marker in task_text,
            f"Unexpected upstream semantics: {name}"
        )

    require(
        'nn.CTCLoss(reduction="none")' in loss_text,
        "Unexpected CTC loss configuration"
    )

    result = {
        "upstream_commit": revision,
        "source_hashes": files,
        "source_identity_verified": True,
        "semantic_markers_verified": list(markers),
        "frame_zero_class": "acoustic_SP",
        "ctc_zero_class": "CTC_blank",
        "ctc_blank_is_acoustic_silence": False,
        "edge_semantics":
            "Transition evidence, not occupancy evidence",
        "native_decoder_parity_claimed": False
    }

    save("source-audit.json", result)

    return result


def edge_transform(raw):
    # Reproduce upstream sigmoid, rescaling,
    # clipping and adjacent-frame summation.
    #
    # NumPy FP32 implementation; exact PyTorch
    # transcendental parity is not assumed.

    x = np.asarray(raw, dtype=np.float32)

    require(
        x.ndim == 1 and np.isfinite(x).all(),
        "Invalid edge logits"
    )

    # Stable sigmoid without overflow.
    sigmoid = np.empty_like(x)

    positive = x >= 0

    sigmoid[positive] = (
        1.0 / (1.0 + np.exp(-x[positive]))
    )

    e = np.exp(x[~positive])

    sigmoid[~positive] = e / (1.0 + e)

    rescaled = np.clip(
        (sigmoid - np.float32(0.1))
        / np.float32(0.8),
        0,
        1
    ).astype(np.float32)

    previous = np.concatenate([
        [0.0],
        rescaled[:-1]
    ])

    edge = np.clip(
        rescaled + previous, 0, 1
    )

    require(
        len(edge) == len(x)
        and np.isfinite(edge).all()
        and np.all(edge >= 0)
        and np.all(edge <= 1),
        "Invalid transformed edge probabilities"
    )

    return edge


def edge_events(edge, threshold):
    # One maximum per contiguous excursion.
    # This is a new diagnostic detector, not
    # SOFA's original forced alignment decoder.

    active = edge >= threshold

    active = active.copy()
    active[0] = False

    padded = np.concatenate([
        [False], active, [False]
    ]).astype(np.int8)

    changes = np.diff(padded)

    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    peaks = []

    for start, end in zip(starts, ends):
        peak = int(
            start + np.argmax(edge[start:end])
        )

        peaks.append({
            "frame": peak,
            "time_ms": float(peak * DT * 1000),
            "confidence": float(edge[peak])
        })

    return peaks


def ctc_collapse(ids):
    # Collapse adjacent repeated classes first.
    # Remove blank only after repeat collapsing.

    previous = 0
    result = []

    for value in ids:
        value = int(value)

        if value != previous and value != 0:
            result.append(value)

        previous = value

    return result


def match_events(predicted, reference, tolerance):
    # Ordered one-to-one maximum-cardinality
    # matching for a fixed absolute tolerance.

    predicted = sorted(predicted)
    reference = sorted(reference)

    i = 0
    j = 0
    errors = []

    while i < len(predicted) and j < len(reference):
        delta = predicted[i] - reference[j]

        if delta < -tolerance:
            i += 1

        elif delta > tolerance:
            j += 1

        else:
            errors.append(delta)

            i += 1
            j += 1

    tp = len(errors)

    return {
        "true_positives": tp,
        "false_positives":
            len(predicted) - tp,
        "false_negatives":
            len(reference) - tp,
        "signed_errors_ms": errors
    }


def qualification_checks():
    require(
        ctc_collapse([1, 1, 0, 1, 2, 2, 0])
        == [1, 1, 2],
        "CTC collapse self-test failed"
    )

    edge = edge_transform(
        np.array([-100, 0, 100])
    )

    require(
        np.allclose(edge, [0, 0.5, 1]),
        "Edge transform self-test failed"
    )

    events = edge_events(
        np.array([
            0.0, 0.3, 0.8, 0.7,
            0.0, 0.5, 0.4, 0.0
        ]),
        0.5
    )

    require(
        [row["frame"] for row in events]
        == [2, 5],
        "Edge excursion self-test failed"
    )

    match = match_events(
        [10, 15, 100],
        [12, 102],
        5
    )

    require(
        match["true_positives"] == 2
        and match["false_positives"] == 1
        and match["false_negatives"] == 0,
        "Event matching self-test failed"
    )

    return 4


def summarize_events(rows):
    tp = sum(r["true_positives"] for r in rows)
    fp = sum(r["false_positives"] for r in rows)
    fn = sum(r["false_negatives"] for r in rows)

    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None

    errors = np.array([
        error
        for row in rows
        for error in row["signed_errors_ms"]
    ])

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else None
        ),
        "matched_event_mae_ms": (
            float(np.abs(errors).mean())
            if len(errors) else None
        ),
        "matched_event_signed_bias_ms": (
            float(errors.mean())
            if len(errors) else None
        ),
        "matched_event_p95_ms": (
            float(np.percentile(np.abs(errors), 95))
            if len(errors) else None
        )
    }


def summarize_regions(rows):
    result = {}

    for region in ("lexical", "nonlexical"):
        n = sum(
            row["regions"][region]["frames"]
            for row in rows
        )

        require(
            n > 0,
            "Empty aggregate reference region"
        )

        result[region] = {
            "frames": n
        }

        for key in (
            "ctc_blank_argmax_frames",
            "frame_SP_argmax_frames",
            "both_zero_class_frames"
        ):
            count = sum(
                row["regions"][region][key]
                for row in rows
            )

            result[region][key] = count

            result[region][key + "_fraction"] = (
                count / n
            )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--research-root",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--vocab",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    started = time.perf_counter()

    report = {
        "experiment": "GNB-SING-13A",
        "revision": 1,
        "complete": False,
        "gpu_used": False,
        "new_inference": False,
        "new_alignment_decoding": False,
        "new_separation": False,
        "natural_recordings_accessed": False,
        "protected_holdouts_accessed": False,
        "production_changes": False,
        "reference_scoring_started": False,
        "completed_packages": 0,
        "frame_period_seconds": DT,
        "edge_thresholds": list(THRESHOLDS),
        "tolerance_ms": list(TOLERANCES),
        "ai_assistance": "ChatGPT"
    }

    save("results.json", report)

    try:
        report["self_tests_passed"] = (
            qualification_checks()
        )

        report["source_audit"] = audit_source(
            args.research_root
        )

        vocab = yaml.safe_load(
            verified(
                args.vocab,
                frozen.VOCAB_SHA
            ).read_text()
        )

        require(
            vocab["SP"] == 0
            and vocab["<vocab_size>"] == 40,
            "Vocabulary mismatch"
        )

        j10a, fixtures_root = journal(
            args.research_root,
            "GNB-SING-10A",
            2,
            "1fb383de653ada117a29a3f0e3cc0303d3b3ce5b"
        )

        _, emissions_root = journal(
            args.research_root,
            "GNB-SING-10B",
            1,
            "ba240bab4b4ef7e62add2102fac473b29159afaa"
        )

        inventory = read(verified(
            emissions_root / "emission-inventory.json",
            frozen.INVENTORY_SHA
        ))

        inputs = read(verified(
            j10a / "package/inputs.json",
            frozen.INPUTS_SHA
        ))

        input_index = {
            row["fixture"]: row
            for row in inputs
        }

        require(
            len(inventory) == len(inputs) == 94
            and len(input_index) == 94,
            "Unexpected fixture count"
        )

        require(
            {row["fixture"] for row in inventory}
            == set(input_index),
            "Fixture identity mismatch"
        )

        predictions = []

        # Phase 1: Freeze evidence before reference access.

        for index, row in enumerate(inventory, 1):
            name = row["fixture"]
            original = input_index[name]

            require(
                row["audio_sha256"]
                == original["audio_sha256"],
                "Audio provenance mismatch"
            )

            path = verified(
                emissions_root
                / "private-emissions"
                / (name + ".npz"),
                row["sha256"]
            )

            with np.load(
                path, allow_pickle=False
            ) as archive:
                frame = archive["frame_logits"]
                edge_raw = archive["edge_logits"]
                ctc = archive["ctc_logits"]

            frames = int(row["frames"])

            require(
                frame.shape == (frames, 40)
                and ctc.shape == (frames, 40)
                and edge_raw.shape == (frames,),
                "Cached emission shape mismatch"
            )

            require(
                all(
                    np.isfinite(x).all()
                    for x in (
                        frame, edge_raw, ctc
                    )
                ),
                "Nonfinite acoustic emissions"
            )

            require(
                math.isclose(
                    row["frame_period_seconds"],
                    DT,
                    rel_tol=1e-12
                ),
                "Cached frame clock mismatch"
            )

            edge = edge_transform(edge_raw)

            frame_ids = np.argmax(frame, axis=1)
            ctc_ids = np.argmax(ctc, axis=1)

            predictions.append({
                "fixture": name,
                "audio_sha256":
                    original["audio_sha256"],
                "frames": frames,
                "frame_argmax": frame_ids.tolist(),
                "ctc_argmax": ctc_ids.tolist(),
                "ctc_sequence": ctc_collapse(ctc_ids),
                "edge_probabilities": edge.tolist(),
                "edge_events": {
                    str(threshold): edge_events(
                        edge, threshold
                    )
                    for threshold in THRESHOLDS
                }
            })

            report["completed_packages"] += 1

            print(
                f"{index}/94",
                "ACOUSTIC PACKAGE VERIFIED",
                flush=True
            )

        require(
            len(predictions) == 94,
            "Incomplete acoustic package evaluation"
        )

        save(
            "private-predictions.json",
            predictions
        )

        prediction_file = (
            OUT / "private-predictions.json"
        )

        prediction_hash = sha(prediction_file)

        save("prediction-freeze.json", {
            "prediction_count": 94,
            "prediction_sha256": prediction_hash,
            "edge_thresholds": list(THRESHOLDS),
            "tolerances_ms": list(TOLERANCES),
            "reference_opened_before_freeze": False
        })

        # Phase 2: Open independent synthetic references.

        references = read(verified(
            j10a / "package/references.json",
            "20d310bb063fa00b8b74f76abc9703bb5ed44b89b9cd703adb29d934b844971c"
        ))

        aliases = read(verified(
            j10a / "package/aliases.json",
            "561bf2a6aa258fc2fd434f327c1b0f52392b4002dedca1858e2a146b5c4749b4"
        ))

        require(
            len(references) == 94
            and len(aliases) == 2,
            "Reference inventory mismatch"
        )

        reference_index = {
            row["fixture"]: row
            for row in references
        }

        require(
            set(reference_index) == set(input_index),
            "Reference identity mismatch"
        )

        report["reference_scoring_started"] = True

        save("results.json", report)

        scored = []

        for prediction in read(prediction_file):
            name = prediction["fixture"]
            entry = reference_index[name]

            reference = read(verified(
                fixtures_root / "references"
                / (name + ".json"),
                entry["reference_sha256"]
            ))

            require(
                reference["audio_sha256"]
                    == prediction["audio_sha256"]
                and len(reference["segments"]) == 2,
                "Reference provenance mismatch"
            )

            # Deduplicate identical adjacent boundaries.
            # Exclude beginning/end of the recording,
            # which are not internal decoder transitions.

            samples = {
                int(segment[key])
                for segment in reference["segments"]
                for key in (
                    "start_sample", "end_sample"
                )
            }

            boundaries = sorted([
                sample / 44.1
                for sample in samples
                if 0 < sample
                    < reference["duration_samples"]
            ])

            times = (
                np.arange(prediction["frames"]) * DT
            )

            lexical = np.zeros(
                prediction["frames"],
                dtype=bool
            )

            for segment in reference["segments"]:
                lexical |= (
                    (
                        times >= segment["start_sample"]
                        / 44100
                    )
                    & (
                        times < segment["end_sample"]
                        / 44100
                    )
                )

            ctc_ids = np.array(
                prediction["ctc_argmax"]
            )

            frame_ids = np.array(
                prediction["frame_argmax"]
            )

            edge = np.array(
                prediction["edge_probabilities"]
            )

            regions = {}

            for region, mask in (
                ("lexical", lexical),
                ("nonlexical", ~lexical)
            ):
                regions[region] = {
                    "frames": int(mask.sum()),
                    "ctc_blank_argmax_frames": int(
                        (mask & (ctc_ids == 0)).sum()
                    ),
                    "frame_SP_argmax_frames": int(
                        (mask & (frame_ids == 0)).sum()
                    ),
                    "both_zero_class_frames": int(
                        (
                            mask
                            & (ctc_ids == 0)
                            & (frame_ids == 0)
                        ).sum()
                    )
                }

            event_scores = {}

            for threshold in THRESHOLDS:
                peaks = prediction["edge_events"][
                    str(threshold)
                ]

                peak_times = [
                    row["time_ms"] for row in peaks
                ]

                event_scores[str(threshold)] = {
                    str(tolerance): match_events(
                        peak_times,
                        boundaries,
                        tolerance
                    )
                    for tolerance in TOLERANCES
                }

            # Reference-conditioned diagnostic only.
            # Not an independently detected boundary.

            nearest = []

            frame_times_ms = times * 1000

            for boundary in boundaries:
                window = (
                    np.abs(
                        frame_times_ms - boundary
                    ) <= 50
                )

                nearest.append(
                    float(edge[window].max())
                    if window.any() else 0.0
                )

            expected_ctc = [
                vocab[phone]
                for phone in input_index[name]["phonemes"]
            ]

            scored.append({
                "fixture": name,
                "condition": entry["condition"],
                "base_configuration":
                    entry["base_configuration"],
                "reference_boundary_count":
                    len(boundaries),
                "ctc_sequence_exact": (
                    prediction["ctc_sequence"]
                    == expected_ctc
                ),
                "ctc_empty_sequence": (
                    not prediction["ctc_sequence"]
                ),
                "ctc_predicted_sequence_length":
                    len(prediction["ctc_sequence"]),
                "regions": regions,
                "events": event_scores,
                "reference_conditioned_peak_confidence":
                    nearest
            })

        require(
            len(scored) == 94
            and sha(prediction_file) == prediction_hash,
            "Prediction integrity failure"
        )

        conditions = sorted({
            row["condition"] for row in scored
        })

        require(
            len(conditions) == 24,
            "Acoustic condition count mismatch"
        )

        def summarize(rows):
            count = len(rows)

            nearby = np.array([
                confidence
                for row in rows
                for confidence in row[
                    "reference_conditioned_peak_confidence"
                ]
            ])

            return {
                "fixtures": count,
                "reference_boundaries": sum(
                    row["reference_boundary_count"]
                    for row in rows
                ),
                "ctc_sequence_exact_matches": sum(
                    row["ctc_sequence_exact"]
                    for row in rows
                ),
                "ctc_empty_sequences": sum(
                    row["ctc_empty_sequence"]
                    for row in rows
                ),
                "regions": summarize_regions(rows),
                "edge_detection": {
                    str(threshold): {
                        str(tolerance): summarize_events([
                            row["events"][str(threshold)][
                                str(tolerance)
                            ]
                            for row in rows
                        ])
                        for tolerance in TOLERANCES
                    }
                    for threshold in THRESHOLDS
                },
                "reference_conditioned_peak_confidence": {
                    "mean": float(nearby.mean()),
                    "median": float(np.median(nearby)),
                    "below_0_5": int(
                        (nearby < 0.5).sum()
                    )
                }
            }

        all_results = summarize(scored)

        save("metrics.json", scored)

        report.update({
            "complete": True,
            "semantic_qualification_passed": True,
            "fixture_count": 94,
            "condition_count": 24,
            "excluded_duplicate_aliases": 2,
            "prediction_freeze_sha256": prediction_hash,
            "all": all_results,
            "by_condition": {
                condition: summarize([
                    row for row in scored
                    if row["condition"] == condition
                ])
                for condition in conditions
            },
            "elapsed_seconds":
                time.perf_counter() - started,
            "limitations": [
                "Exposed synthetic development recordings.",
                "Edge detection produces unlabeled events.",
                "Not native SOFA decoder parity.",
                "NumPy transform not bitwise-qualified against Torch.",
                "Matched event MAE excludes missed events.",
                "CTC sequence success is not boundary accuracy.",
                "CTC blank is not acoustic silence.",
                "No natural-song accuracy established.",
                "No threshold selected for production."
            ]
        })

        save("results.json", report)

        save("status.json", {
            "scientific_status": "executed"
        })

        print(
            json.dumps(all_results, indent=2),
            flush=True
        )

    except BaseException as exc:
        report.update({
            "complete": False,
            "error_type": type(exc).__name__,
            "elapsed_seconds":
                time.perf_counter() - started
        })

        save("results.json", report)

        (OUT / "private-errors.log").write_text(
            traceback.format_exc()
        )

        save("status.json", {
            "scientific_status": "failed"
        })

        raise


if __name__ == "__main__":
    main()
