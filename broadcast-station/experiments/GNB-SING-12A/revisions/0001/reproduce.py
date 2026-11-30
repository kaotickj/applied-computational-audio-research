#!/usr/bin/env python3

import argparse
import json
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

VARIANTS = {
    "A0": 0.0,
    "A125": 0.125,
    "A250": 0.25,
    "A500": 0.5,
    "A1000": 1.0,
    "B1000": None
}

def objectives(selected, activity):
    for name, weight in VARIANTS.items():

        if weight is not None:
            yield name, selected + weight * activity

        else:
            # Preserve lexical-class neutrality.
            # Limit the silence-versus-lexical log odds
            # without modifying phoneme preferences.

            odds = np.clip(
                activity[:, 0] - activity[:, 1],
                -1.0, 1.0
            )

            adjustment = np.column_stack([
                0.5 * odds,
                -0.5 * odds,
                -0.5 * odds
            ])

            yield name, selected + adjustment


def summarize(rows):
    require(bool(rows), "Empty metric group")

    result = {"occurrences": len(rows)}

    for field in (
        "onset_error_ms",
        "offset_error_ms",
        "duration_error_ms"
    ):
        signed = np.array([
            row[field] for row in rows
        ], dtype=np.float64)

        absolute = np.abs(signed)

        result[field] = {
            "bias_ms": float(signed.mean()),
            "mae_ms": float(absolute.mean()),
            "median_absolute_ms":
                float(np.median(absolute)),
            "p95_absolute_ms":
                float(np.percentile(absolute, 95)),
            "maximum_absolute_ms":
                float(absolute.max()),
            "within_20ms":
                int((absolute <= 20).sum()),
            "within_50ms":
                int((absolute <= 50).sum()),
            "within_100ms":
                int((absolute <= 100).sum()),
            "within_50ms_percent":
                float(100 * (absolute <= 50).mean())
        }

    result["both_boundaries_within_50ms"] = sum(
        abs(row["onset_error_ms"]) <= 50
        and abs(row["offset_error_ms"]) <= 50
        for row in rows
    )

    return result


def paired(candidate, baseline):
    def index(rows):
        return {
            (r["fixture"], r["occurrence"]): r
            for r in rows
        }

    left = index(candidate)
    right = index(baseline)

    require(
        set(left) == set(right),
        "Unmatched paired observations"
    )

    result = {}

    for field in (
        "onset_error_ms",
        "offset_error_ms",
        "duration_error_ms"
    ):
        delta = np.array([
            abs(left[k][field])
            - abs(right[k][field])
            for k in sorted(left)
        ])

        result[field] = {
            "mae_change_ms": float(delta.mean()),
            "improved": int((delta < -0.001).sum()),
            "worsened": int((delta > 0.001).sum()),
            "unchanged":
                int((np.abs(delta) <= 0.001).sum()),
            "regressions_over_20ms":
                int((delta > 20).sum()),
            "regressions_over_80ms":
                int((delta > 80).sum()),
            "maximum_regression_ms":
                float(max(0.0, delta.max()))
        }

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
        "experiment": "GNB-SING-12A",
        "revision": 1,
        "complete": False,
        "gpu_used": False,
        "new_inference": False,
        "new_separation": False,
        "natural_recordings_accessed": False,
        "protected_holdouts_accessed": False,
        "production_changes": False,
        "absolute_natural_accuracy_established": False,
        "accuracy_objective_percent": 98,
        "variants": VARIANTS,
        "bounded_log_odds_limit": 1.0,
        "completed_decodes": 0,
        "reference_scoring_started": False,
        "frame_period_seconds": DT,
        "ai_assistance": "ChatGPT"
    }

    save("results.json", report)

    try:
        compact = frozen.load_module(
            "compact_decoder",
            OUT / "compact.py",
            frozen.COMPACT_SHA
        )

        baseline = frozen.load_module(
            "baseline_decoder",
            OUT / "baseline.py",
            frozen.BASELINE_SHA
        )

        vocab = yaml.safe_load(
            verified(
                args.vocab,
                frozen.VOCAB_SHA
            ).read_text()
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

        j09, _ = journal(
            args.research_root,
            "GNB-SING-09",
            1,
            "a14d44d45e07deb68edb6692faf4b96c24d17741"
        )

        j08, _ = journal(
            args.research_root,
            "GNB-SING-11B-PREP-08",
            3,
            "3741a526b555c932b01e7e735b1e134ab3e8b10c"
        )

        prior = read(verified(
            j08 / "package/results.json",
            "cebd28be3b720635a47086a398e9b4a7e"
            "51c2d7527452b394df3a22bac3edd86"
        ))

        inventory = read(verified(
            emissions_root / "emission-inventory.json",
            frozen.INVENTORY_SHA
        ))

        inputs = read(verified(
            j10a / "package/inputs.json",
            frozen.INPUTS_SHA
        ))

        require(
            len(inventory) == len(inputs) == 94,
            "Unexpected fixture count"
        )

        input_index = {
            row["fixture"]: row for row in inputs
        }

        require(
            {row["fixture"] for row in inventory}
            == set(input_index),
            "Fixture identity mismatch"
        )

        activity_fn = frozen.extract_activity(
            j09 / "package/reproduce.py",
            np
        )

        graph = baseline.build_graph([
            [["aa"]],
            [["iy"]]
        ])

        predictions = []

        # Phase 1: Decode all frozen variants.
        # Do not open the reference timing files here.

        for index, item in enumerate(inventory, 1):
            name = item["fixture"]
            original = input_index[name]

            require(
                original["phonemes"] == ["aa", "iy"]
                and original["audio_sha256"]
                    == item["audio_sha256"],
                "Fixture provenance mismatch"
            )

            package = verified(
                emissions_root
                / "private-emissions"
                / (name + ".npz"),
                item["sha256"]
            )

            with np.load(
                package, allow_pickle=False
            ) as captured:
                logits = captured["frame_logits"]

            frames = int(item["frames"])

            require(
                len(logits) == frames,
                "Cached frame count mismatch"
            )

            require(
                abs(
                    item["frame_period_seconds"] - DT
                ) <= 1e-12,
                "Frame clock mismatch"
            )

            matrix, labels = frozen.adapt_logits(
                logits, vocab, np
            )

            selected = matrix[:, [
                labels["sp"],
                labels["aa"],
                labels["iy"]
            ]]

            audio = verified(
                fixtures_root / "fixtures"
                / (name + ".wav"),
                original["audio_sha256"]
            )

            activity, scale = activity_fn(
                audio, frames, DT
            )

            require(
                activity.shape == (frames, 3)
                and np.isfinite(activity).all()
                and np.array_equal(
                    activity[:, 1],
                    activity[:, 2]
                ),
                "Activity interface mismatch"
            )

            for variant, scores in objectives(
                selected, activity
            ):
                candidate = frozen.evaluate(
                    compact,
                    baseline,
                    graph,
                    scores,
                    np
                )

                intervals = candidate[
                    "lexical_intervals_frames"
                ]

                # Check both frozen control conditions
                # against the previous qualified replay.

                if variant in ("A0", "A1000"):
                    control = (
                        "unassisted"
                        if variant == "A0"
                        else "activity_assisted"
                    )

                    expected = prior["fixtures"][
                        index - 1
                    ][control]

                    require(
                        np.allclose(
                            intervals,
                            expected[
                                "lexical_intervals_frames"
                            ],
                            atol=1e-9,
                            rtol=0
                        ),
                        "Historical control path mismatch"
                    )

                predictions.append({
                    "fixture": name,
                    "variant": variant,
                    "audio_sha256":
                        original["audio_sha256"],
                    "frames": frames,
                    "activity_scale": float(scale),
                    "intervals_frames": intervals,
                    "silence_frames":
                        candidate["total_sp_frames"],
                    "complete_silence_collapse":
                        candidate[
                            "complete_silence_collapse"
                        ],
                    "independent_optimum_passed":
                        candidate["optimal_score_match"],
                    "score_margin":
                        candidate["score_margin"]
                })

                report["completed_decodes"] += 1

            save(
                "private-predictions.json",
                predictions
            )

            save("results.json", report)

            print(
                f"{index}/94",
                "fixtures;",
                report["completed_decodes"],
                "decodes",
                flush=True
            )

        require(
            len(predictions) == 564,
            "Incomplete prediction freeze"
        )

        prediction_path = (
            OUT / "private-predictions.json"
        )

        prediction_hash = sha(prediction_path)

        save("prediction-freeze.json", {
            "prediction_sha256": prediction_hash,
            "prediction_count": 564,
            "variants": VARIANTS,
            "bounded_log_odds_limit": 1.0,
            "reference_opened_during_decoding": False
        })

        # Phase 2: Open the frozen timing references.

        references = read(verified(
            j10a / "package/references.json",
            "20d310bb063fa00b8b74f76abc9703bb5"
            "ed44b89b9cd703adb29d934b844971c"
        ))

        aliases = read(verified(
            j10a / "package/aliases.json",
            "561bf2a6aa258fc2fd434f327c1b0f523"
            "92b4002dedca1858e2a146b5c4749b4"
        ))

        require(
            len(references) == 94
            and len(aliases) == 2,
            "Reference cohort mismatch"
        )

        reference_index = {
            row["fixture"]: row
            for row in references
        }

        require(
            set(reference_index) == set(input_index),
            "Input/reference identity mismatch"
        )

        report["reference_scoring_started"] = True

        save("results.json", report)

        metrics = []
        reference_cache = {}

        for prediction in read(prediction_path):
            name = prediction["fixture"]
            entry = reference_index[name]

            if name not in reference_cache:
                reference_cache[name] = read(verified(
                    fixtures_root / "references"
                    / (name + ".json"),
                    entry["reference_sha256"]
                ))

            reference = reference_cache[name]

            require(
                reference["audio_sha256"]
                    == prediction["audio_sha256"]
                and len(reference["segments"]) == 2,
                "Reference provenance mismatch"
            )

            intervals = prediction["intervals_frames"]

            require(
                len(intervals) == 2
                and intervals[0][1] <= intervals[1][0],
                "Invalid prediction ordering"
            )

            for occurrence, (segment, interval) in enumerate(
                zip(reference["segments"], intervals),
                1
            ):
                start = interval[0] * DT
                end = interval[1] * DT

                require(
                    0 <= start < end
                    <= reference["duration_samples"]
                    / 44100 + 0.003,
                    "Invalid predicted interval"
                )

                onset = 1000 * (
                    start
                    - segment["start_sample"] / 44100
                )

                offset = 1000 * (
                    end
                    - segment["end_sample"] / 44100
                )

                metrics.append({
                    "fixture": name,
                    "variant": prediction["variant"],
                    "occurrence": occurrence,
                    "condition": entry["condition"],
                    "base_configuration":
                        entry["base_configuration"],
                    "onset_error_ms": onset,
                    "offset_error_ms": offset,
                    "duration_error_ms": offset - onset,
                    "predicted_duration_ms":
                        1000 * (end - start)
                })

        require(
            sha(prediction_path) == prediction_hash,
            "Frozen predictions changed during scoring"
        )

        require(
            len(metrics) == 1128,
            "Incomplete occurrence scoring"
        )

        conditions = sorted({
            row["condition"] for row in references
        })

        configurations = sorted({
            row["base_configuration"]
            for row in references
        })

        require(
            len(conditions) == 24,
            "Unexpected acoustic condition count"
        )

        control = [
            row for row in metrics
            if row["variant"] == "A0"
        ]

        summaries = {}

        for variant in VARIANTS:
            rows = [
                row for row in metrics
                if row["variant"] == variant
            ]

            decoded = [
                row for row in predictions
                if row["variant"] == variant
            ]

            require(
                len(rows) == 188
                and len(decoded) == 94,
                "Incomplete variant evaluation"
            )

            summaries[variant] = {
                "all": summarize(rows),
                "complete_silence_collapses": sum(
                    row["complete_silence_collapse"]
                    for row in decoded
                ),
                "silence_fraction": (
                    sum(
                        row["silence_frames"]
                        for row in decoded
                    ) / sum(
                        row["frames"]
                        for row in decoded
                    )
                ),
                "phonemes_under_50ms": sum(
                    row["predicted_duration_ms"] < 50
                    for row in rows
                ),
                "phonemes_over_2000ms": sum(
                    row["predicted_duration_ms"] > 2000
                    for row in rows
                ),
                "paired_vs_A0":
                    paired(rows, control),
                "by_condition": {
                    condition: summarize([
                        row for row in rows
                        if row["condition"] == condition
                    ])
                    for condition in conditions
                },
                "by_base_configuration": {
                    str(config): summarize([
                        row for row in rows
                        if row["base_configuration"]
                        == config
                    ])
                    for config in configurations
                }
            }

        save("metrics.json", metrics)

        report.update({
            "complete": True,
            "fixture_count": 94,
            "condition_count": 24,
            "excluded_duplicate_aliases": 2,
            "occurrences_per_variant": 188,
            "historical_control_matches": 188,
            "independent_optimum_checks": 564,
            "prediction_freeze_sha256": prediction_hash,
            "summaries": summaries,
            "elapsed_seconds":
                time.perf_counter() - started,
            "limitations": [
                "Exposed synthetic development cohort.",
                "Only aa and iy lexical identities.",
                "Candidate weights are exploratory.",
                "No independent natural timing accuracy.",
                "No audio-only recognition accuracy claim.",
                "No production candidate selected."
            ]
        })

        save("results.json", report)

        save("status.json", {
            "scientific_status": "executed"
        })

        print("\n=== ABLATION RESULTS ===")

        for name, summary in summaries.items():
            row = summary["all"]

            print(json.dumps({
                "variant": name,
                "collapse":
                    summary["complete_silence_collapses"],
                "onset_mae_ms":
                    row["onset_error_ms"]["mae_ms"],
                "offset_mae_ms":
                    row["offset_error_ms"]["mae_ms"],
                "onset_within_50ms":
                    row["onset_error_ms"]["within_50ms"],
                "offset_within_50ms":
                    row["offset_error_ms"]["within_50ms"],
                "both_within_50ms":
                    row["both_boundaries_within_50ms"]
            }), flush=True)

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
