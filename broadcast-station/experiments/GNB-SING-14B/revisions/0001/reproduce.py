#!/usr/bin/env python3

import argparse
import json
import math
import time
import traceback

from pathlib import Path

import numpy as np
import yaml

import adapter as frozen
import ctc_reference as ctc
import posterior

OUT = Path.cwd()
DT = frozen.DT
FRAME_MS = DT * 1000

require = frozen.require
save = frozen.save
read = frozen.read
sha = frozen.sha
verified = frozen.verified
journal = frozen.journal

VARIANTS = (
    "acoustic",
    "uniform"
)


def summarize(rows):
    require(bool(rows), "Empty result group")

    output = {
        "occurrences": len(rows)
    }

    for event in ("entry", "exit"):
        output[event] = {}

        for estimator in ("median", "mode"):
            signed = np.array([
                row[event][
                    estimator + "_error_ms"
                ]
                for row in rows
            ])

            absolute = np.abs(signed)

            output[event][estimator] = {
                "bias_ms": float(signed.mean()),
                "mae_ms": float(absolute.mean()),
                "median_absolute_ms":
                    float(np.median(absolute)),
                "p95_absolute_ms":
                    float(np.percentile(
                        absolute, 95
                    )),
                "maximum_absolute_ms":
                    float(absolute.max()),
                "within_20ms":
                    int((absolute <= 20).sum()),
                "within_50ms":
                    int((absolute <= 50).sum()),
                "within_100ms":
                    int((absolute <= 100).sum())
            }

        widths = np.array([
            row[event]["interval_width_ms"]
            for row in rows
        ])

        included = sum(
            row[event]["reference_in_90_interval"]
            for row in rows
        )

        output[event]["credible_interval"] = {
            "nominal_posterior_mass": 0.90,
            "mean_width_ms":
                float(widths.mean()),
            "median_width_ms":
                float(np.median(widths)),
            "p95_width_ms":
                float(np.percentile(
                    widths, 95
                )),
            "physical_reference_included":
                included,
            "physical_reference_inclusion_fraction":
                included / len(rows)
        }

    return output


def compare(acoustic, uniform):
    def index(rows):
        return {
            (row["fixture"], row["occurrence"]):
                row
            for row in rows
        }

    left = index(acoustic)
    right = index(uniform)

    require(
        set(left) == set(right),
        "Unmatched control observations"
    )

    output = {}

    for event in ("entry", "exit"):
        output[event] = {}

        for estimator in ("median", "mode"):
            field = estimator + "_error_ms"

            delta = np.array([
                abs(left[k][event][field])
                - abs(right[k][event][field])
                for k in sorted(left)
            ])

            output[event][estimator] = {
                "mae_change_ms":
                    float(delta.mean()),
                "improved":
                    int((delta < -0.001).sum()),
                "worsened":
                    int((delta > 0.001).sum()),
                "unchanged":
                    int((
                        np.abs(delta) <= 0.001
                    ).sum()),
                "regressions_over_20ms":
                    int((delta > 20).sum()),
                "regressions_over_80ms":
                    int((delta > 80).sum())
            }

    return output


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
        "experiment": "GNB-SING-14B",
        "revision": 1,
        "complete": False,
        "gpu_used": False,
        "new_inference": False,
        "new_separation": False,
        "model_loaded": False,
        "natural_recordings_accessed": False,
        "protected_holdouts_accessed": False,
        "production_changes": False,
        "reference_scoring_started": False,
        "completed_packages": 0,
        "posterior_evaluations": 0,
        "partition_checks": 0,
        "maximum_partition_residual": 0.0,
        "maximum_normalization_error": 0.0,
        "ctc_blank_is_acoustic_silence": False,
        "ctc_events_are_full_phoneme_boundaries":
            False,
        "variants": list(VARIANTS),
        "frame_period_seconds": DT,
        "ai_assistance": "ChatGPT"
    }

    save("results.json", report)

    try:
        report["exhaustive_oracle"] = (
            posterior.qualify()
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

        target = (
            vocab["aa"],
            vocab["iy"]
        )

        require(
            target[0] != target[1]
            and all(label != 0 for label in target),
            "Invalid target identity"
        )

        j14a, e14a = journal(
            args.research_root,
            "GNB-SING-14A",
            1,
            "f900e48dfe17d58870b5e0e48240cd52d67fa130"
        )

        previous = read(verified(
            e14a / "private-predictions.json",
            "96c6c6cc8a96084a8fe8e037db5cddaf95d0a2f8822a042957e8849bb694b73b"
        ))

        previous_index = {
            row["fixture"]: row
            for row in previous
        }

        require(
            len(previous_index) == 94,
            "Previous CTC prediction mismatch"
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
            len(inventory) == len(inputs)
            == len(input_index) == 94,
            "Unexpected fixture inventory"
        )

        require(
            {row["fixture"] for row in inventory}
            == set(input_index)
            == set(previous_index),
            "Fixture identity mismatch"
        )

        predictions = []

        pmf_directory = OUT / "private-posteriors"
        pmf_directory.mkdir()

        # Phase 1: Generate and freeze posterior
        # distributions without timing references.

        for index, item in enumerate(inventory, 1):
            name = item["fixture"]
            original = input_index[name]

            require(
                original["phonemes"]
                    == ["aa", "iy"]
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
            ) as archive:
                raw = archive["ctc_logits"]

            T = int(item["frames"])

            require(
                raw.shape == (T, 40)
                and previous_index[name]["frames"]
                    == T,
                "Cached frame mismatch"
            )

            require(
                math.isclose(
                    item["frame_period_seconds"],
                    DT,
                    rel_tol=1e-12
                ),
                "Cached clock mismatch"
            )

            logp = ctc.log_softmax(raw)

            for variant in VARIANTS:
                if variant == "acoustic":
                    matrix = logp

                    expected_z = (
                        previous_index[name]
                        ["scores"]["aa iy"]
                    )

                else:
                    # Every legal path receives
                    # identical unit weight.

                    matrix = np.zeros_like(logp)

                    expected_z = (
                        posterior.uniform_partition(
                            T, target
                        )
                    )

                result = posterior.forward_backward(
                    matrix, target
                )

                require(
                    result is not None,
                    "Unexpected impossible sequence"
                )

                residual = abs(
                    result["log_partition"]
                    - expected_z
                )

                require(
                    math.isclose(
                        result["log_partition"],
                        expected_z,
                        abs_tol=1e-8,
                        rel_tol=1e-10
                    ),
                    "Frozen partition mismatch"
                )

                report["partition_checks"] += 1

                report["maximum_partition_residual"] = max(
                    report["maximum_partition_residual"],
                    residual
                )

                report["maximum_normalization_error"] = max(
                    report["maximum_normalization_error"],
                    result["state_normalization_error"],
                    result["event_normalization_error"],
                    result["transition_normalization_error"]
                )

                filename = (
                    f"{name}-{variant}.npz"
                )

                path = pmf_directory / filename

                np.savez_compressed(
                    path,
                    entry=result["entry"],
                    exit=result["exit"],
                    state_marginals=
                        result["state_marginals"]
                )

                occurrences = []

                for occurrence in range(2):
                    occurrences.append({
                        "occurrence": occurrence,
                        "entry":
                            posterior.summarize_pmf(
                                result["entry"][occurrence]
                            ),
                        "exit":
                            posterior.summarize_pmf(
                                result["exit"][occurrence]
                            )
                    })

                predictions.append({
                    "fixture": name,
                    "variant": variant,
                    "audio_sha256":
                        original["audio_sha256"],
                    "frames": T,
                    "posterior_file": filename,
                    "posterior_sha256": sha(path),
                    "log_partition":
                        result["log_partition"],
                    "partition_residual":
                        residual,
                    "occurrences": occurrences
                })

                report["posterior_evaluations"] += 1

            report["completed_packages"] += 1

            save("results.json", report)

            print(
                f"{index}/94",
                "ACOUSTIC AND UNIFORM POSTERIORS VERIFIED",
                flush=True
            )

        require(
            len(predictions) == 188
            and report["partition_checks"] == 188,
            "Incomplete posterior evaluation"
        )

        save(
            "private-predictions.json",
            predictions
        )

        prediction_path = (
            OUT / "private-predictions.json"
        )

        prediction_hash = sha(prediction_path)

        save("prediction-freeze.json", {
            "prediction_sha256":
                prediction_hash,
            "posterior_packages": 188,
            "occurrences_per_variant": 188,
            "reference_opened_before_freeze":
                False
        })

        # Phase 2: Open structural timing references.
        # Reference times describe acoustic phonemes,
        # not necessarily the CTC token events.

        references = read(verified(
            j10a / "package/references.json",
            "20d310bb063fa00b8b74f76abc9703bb5ed44b89b9cd703adb29d934b844971c"
        ))

        reference_index = {
            row["fixture"]: row
            for row in references
        }

        require(
            len(reference_index) == 94
            and set(reference_index)
                == set(input_index),
            "Reference inventory mismatch"
        )

        report["reference_scoring_started"] = True

        save("results.json", report)

        metrics = []

        for prediction in read(prediction_path):
            name = prediction["fixture"]
            entry = reference_index[name]

            verified(
                pmf_directory
                / prediction["posterior_file"],
                prediction["posterior_sha256"]
            )

            reference = read(verified(
                fixtures_root / "references"
                / (name + ".json"),
                entry["reference_sha256"]
            ))

            require(
                reference["audio_sha256"]
                    == prediction["audio_sha256"]
                and len(reference["segments"]) == 2,
                "Timing reference mismatch"
            )

            for occurrence in prediction["occurrences"]:
                index = occurrence["occurrence"]

                segment = reference["segments"][index]

                row = {
                    "fixture": name,
                    "variant":
                        prediction["variant"],
                    "condition":
                        entry["condition"],
                    "base_configuration":
                        entry["base_configuration"],
                    "occurrence": index
                }

                for event, field in (
                    ("entry", "start_sample"),
                    ("exit", "end_sample")
                ):
                    truth_ms = (
                        segment[field] / 44.1
                    )

                    point = occurrence[event]

                    lower = (
                        point["lower_90_frame"]
                        * FRAME_MS
                    )

                    upper = (
                        point["upper_90_frame"]
                        * FRAME_MS
                    )

                    row[event] = {
                        "reference_ms": truth_ms,
                        "median_error_ms": (
                            point["median_frame"]
                            * FRAME_MS
                            - truth_ms
                        ),
                        "mode_error_ms": (
                            point["mode_frame"]
                            * FRAME_MS
                            - truth_ms
                        ),
                        "interval_width_ms":
                            upper - lower,
                        "reference_in_90_interval": (
                            lower <= truth_ms <= upper
                        ),
                        "posterior_summary": point
                    }

                metrics.append(row)

        require(
            len(metrics) == 376
            and sha(prediction_path)
                == prediction_hash,
            "Prediction integrity mismatch"
        )

        conditions = sorted({
            row["condition"] for row in metrics
        })

        configurations = sorted({
            row["base_configuration"]
            for row in metrics
        })

        require(
            len(conditions) == 24,
            "Unexpected acoustic condition count"
        )

        def group(rows):
            variants = {
                name: [
                    row for row in rows
                    if row["variant"] == name
                ]
                for name in VARIANTS
            }

            return {
                "acoustic":
                    summarize(variants["acoustic"]),
                "uniform":
                    summarize(variants["uniform"]),
                "paired_acoustic_vs_uniform":
                    compare(
                        variants["acoustic"],
                        variants["uniform"]
                    )
            }

        save("metrics.json", metrics)

        report.update({
            "complete": True,
            "implementation_qualified": True,
            "fixture_count": 94,
            "condition_count": 24,
            "scored_occurrences": 376,
            "prediction_freeze_sha256":
                prediction_hash,
            "all": group(metrics),
            "by_condition": {
                condition: group([
                    row for row in metrics
                    if row["condition"] == condition
                ])
                for condition in conditions
            },
            "by_base_configuration": {
                str(config): group([
                    row for row in metrics
                    if row["base_configuration"]
                        == config
                ])
                for config in configurations
            },
            "elapsed_seconds":
                time.perf_counter() - started,
            "limitations": [
                "Known target sequence on exposed synthetic fixtures.",
                "Only two distinct lexical identities.",
                "Repeated occurrence handling qualified on tiny fixtures.",
                "Uniform path control is not a fitted duration model.",
                "CTC label entry and exit are not full phoneme boundaries.",
                "Physical reference inclusion is not calibrated token-event coverage.",
                "No independent natural-song accuracy.",
                "No recognition acceptance criterion changed.",
                "No production candidate or CTC fusion."
            ]
        })

        save("results.json", report)

        save("status.json", {
            "scientific_status": "executed"
        })

        print(
            "\n=== CTC LOCALIZATION RESULTS ==="
        )

        print(
            json.dumps(
                report["all"], indent=2
            ),
            flush=True
        )

    except BaseException as exc:
        report.update({
            "complete": False,
            "implementation_qualified": False,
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
