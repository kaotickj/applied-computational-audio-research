#!/usr/bin/env python3

import argparse
import itertools
import json
import math
import time
import traceback

from pathlib import Path

import numpy as np
import yaml

import adapter as frozen

OUT = Path.cwd()

NEG = float("-inf")
TIE_TOLERANCE = 1e-8

require = frozen.require
save = frozen.save
read = frozen.read
sha = frozen.sha
verified = frozen.verified
journal = frozen.journal


def log_softmax(raw):
    x = np.asarray(
        raw, dtype=np.float64
    ).copy()

    require(
        x.ndim == 2
        and np.isfinite(x).all(),
        "Invalid CTC logits"
    )

    x -= x.max(axis=1, keepdims=True)

    x -= np.log(
        np.exp(x).sum(
            axis=1, keepdims=True
        )
    )

    require(
        np.allclose(
            np.exp(x).sum(axis=1),
            1.0,
            atol=1e-12,
            rtol=1e-12
        ),
        "CTC normalization failure"
    )

    return x


def targets_for(alphabet):
    return [
        sequence
        for length in range(4)
        for sequence in itertools.product(
            alphabet, repeat=length
        )
    ]


def collapse(path):
    return tuple(
        label
        for label, _ in itertools.groupby(path)
        if label != 0
    )


def forward_scores(logp, targets):
    """
    Sum probabilities of all valid CTC paths.

    Batched target scoring, FP64 log space.
    Blank index = 0.

    Adjacent repeated target labels require an
    intervening blank. Skip transitions cannot
    bypass that requirement.
    """

    T, classes = logp.shape
    B = len(targets)

    require(T > 0, "Empty acoustic input")
    require(B > 0, "Empty target inventory")

    require(
        all(
            0 < label < classes
            for sequence in targets
            for label in sequence
        ),
        "Invalid lexical class"
    )

    lengths = np.array([
        2 * len(sequence) + 1
        for sequence in targets
    ])

    S = int(lengths.max())

    states = np.zeros(
        (B, S), dtype=np.int64
    )

    valid = (
        np.arange(S)[None, :]
        < lengths[:, None]
    )

    for b, sequence in enumerate(targets):
        states[
            b, 1:2 * len(sequence):2
        ] = sequence

    skip_allowed = np.zeros(
        (B, S), dtype=bool
    )

    skip_allowed[:, 2:] = (
        (states[:, 2:] != 0)
        & (
            states[:, 2:]
            != states[:, :-2]
        )
        & valid[:, 2:]
    )

    alpha = np.full(
        (B, S), NEG,
        dtype=np.float64
    )

    alpha[:, 0] = logp[0, 0]

    if S > 1:
        alpha[:, 1] = np.where(
            valid[:, 1],
            logp[0, states[:, 1]],
            NEG
        )

    for t in range(1, T):
        step = np.full_like(alpha, NEG)
        skip = np.full_like(alpha, NEG)

        step[:, 1:] = alpha[:, :-1]

        skip[:, 2:] = np.where(
            skip_allowed[:, 2:],
            alpha[:, :-2],
            NEG
        )

        alpha = (
            np.logaddexp(
                np.logaddexp(alpha, step),
                skip
            )
            + logp[t, states]
        )

        alpha[~valid] = NEG

    result = []

    for b, length in enumerate(lengths):
        score = alpha[b, length - 1]

        if length > 1:
            score = np.logaddexp(
                score,
                alpha[b, length - 2]
            )

        result.append(float(score))

    return np.asarray(result)


def exhaustive_scores(logp, targets):
    """
    Independent oracle.

    Enumerate every raw CTC path and group its
    probability by collapsed output sequence.
    No dynamic-programming recurrence.
    """

    frames, classes = logp.shape

    grouped = {
        target: []
        for target in targets
    }

    for path in itertools.product(
        range(classes),
        repeat=frames
    ):
        sequence = collapse(path)

        if sequence not in grouped:
            continue

        score = math.fsum(
            float(logp[t, label])
            for t, label in enumerate(path)
        )

        grouped[sequence].append(score)

    return np.array([
        float(np.logaddexp.reduce(grouped[target]))
        if grouped[target] else NEG
        for target in targets
    ])


def qualification_checks():
    rng = np.random.default_rng(20261130)
    targets = targets_for((1, 2))

    count = 0
    max_residual = 0.0

    for T in range(1, 6):
        for logits in (
            np.zeros((T, 3)),
            rng.normal(size=(T, 3))
        ):
            logp = log_softmax(logits)

            actual = forward_scores(
                logp, targets
            )

            expected = exhaustive_scores(
                logp, targets
            )

            require(
                np.array_equal(
                    np.isneginf(actual),
                    np.isneginf(expected)
                ),
                "Impossible-target mismatch"
            )

            finite = np.isfinite(expected)

            residual = np.abs(
                actual[finite]
                - expected[finite]
            )

            require(
                np.all(residual <= 1e-12),
                "Exhaustive CTC oracle mismatch"
            )

            if len(residual):
                max_residual = max(
                    max_residual,
                    float(residual.max())
                )

            count += len(targets)

    require(
        count == 150,
        "Incomplete oracle qualification"
    )

    return {
        "comparisons": count,
        "passed": count,
        "maximum_absolute_residual":
            max_residual
    }


def torch_scores(torch, logp, targets):
    """
    Independent library comparison.
    Explicit CPU execution; no model inference.
    """

    T = len(logp)
    B = len(targets)

    probabilities = torch.from_numpy(
        np.repeat(
            logp[:, None, :],
            B,
            axis=1
        )
    )

    flattened = torch.tensor(
        [
            label
            for sequence in targets
            for label in sequence
        ],
        dtype=torch.long,
        device="cpu"
    )

    input_lengths = torch.full(
        (B,),
        T,
        dtype=torch.long,
        device="cpu"
    )

    target_lengths = torch.tensor(
        [len(sequence) for sequence in targets],
        dtype=torch.long,
        device="cpu"
    )

    with torch.no_grad():
        losses = torch.nn.functional.ctc_loss(
            probabilities,
            flattened,
            input_lengths,
            target_lengths,
            blank=0,
            reduction="none",
            zero_infinity=False
        )

    return -losses.numpy()


def summarize(rows):
    require(bool(rows), "Empty result group")

    result = {
        "fixtures": len(rows),
        "expected_top1_among_four_length2": sum(
            row["length2_rank_min"] == 1
            and row["length2_rank_max"] == 1
            for row in rows
        ),
        "expected_top1_among_all_15": sum(
            row["all_rank_min"] == 1
            and row["all_rank_max"] == 1
            for row in rows
        ),
        "expected_tied_for_top_length2": sum(
            row["length2_rank_min"] == 1
            and row["length2_rank_max"] > 1
            for row in rows
        ),
        "expected_tied_for_top_all": sum(
            row["all_rank_min"] == 1
            and row["all_rank_max"] > 1
            for row in rows
        ),
        "comparisons": {}
    }

    for competitor in rows[0]["margins"]:
        margins = np.array([
            row["margins"][competitor]
            for row in rows
        ])

        result["comparisons"][competitor] = {
            "wins": int(
                (margins > TIE_TOLERANCE).sum()
            ),
            "ties": int(
                (
                    np.abs(margins)
                    <= TIE_TOLERANCE
                ).sum()
            ),
            "losses": int(
                (margins < -TIE_TOLERANCE).sum()
            ),
            "mean_log_likelihood_margin":
                float(margins.mean()),
            "median_log_likelihood_margin":
                float(np.median(margins)),
            "minimum_margin":
                float(margins.min()),
            "maximum_margin":
                float(margins.max())
        }

    result["restricted_candidate_mass"] = {
        "mean_expected_share": float(
            np.mean([
                row["expected_candidate_share"]
                for row in rows
            ])
        ),
        "median_expected_share": float(
            np.median([
                row["expected_candidate_share"]
                for row in rows
            ])
        )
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
        "experiment": "GNB-SING-14A",
        "revision": 1,
        "complete": False,
        "gpu_used": False,
        "new_inference": False,
        "new_separation": False,
        "model_loaded": False,
        "natural_recordings_accessed": False,
        "protected_holdouts_accessed": False,
        "production_changes": False,
        "ctc_blank_is_acoustic_silence": False,
        "reference_conditions_opened": False,
        "completed_packages": 0,
        "sequence_evaluations": 0,
        "torch_crosschecks": 0,
        "maximum_torch_residual": 0.0,
        "tie_tolerance": TIE_TOLERANCE,
        "ai_assistance": "ChatGPT"
    }

    save("results.json", report)

    try:
        import torch

        report["runtime"] = {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_device": "cpu",
            "precision": "FP64"
        }

        # Small batched CPU loss comparisons.
        torch.set_num_threads(1)

        report["exhaustive_oracle"] = (
            qualification_checks()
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
            "Unexpected vocabulary"
        )

        aa = vocab["aa"]
        iy = vocab["iy"]

        require(
            aa != iy and aa != 0 and iy != 0,
            "Invalid phoneme identity"
        )

        targets = targets_for((aa, iy))

        require(
            len(targets) == 15,
            "Unexpected target count"
        )

        names = {
            aa: "aa",
            iy: "iy"
        }

        target_names = [
            " ".join(
                names[label]
                for label in target
            )
            if target else "empty"
            for target in targets
        ]

        report["target_sequences"] = (
            target_names
        )

        j10a, _ = journal(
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
            "Incomplete fixture cohort"
        )

        require(
            {row["fixture"] for row in inventory}
            == set(input_index),
            "Fixture identity mismatch"
        )

        predictions = []

        # Phase 1: Score every frozen candidate.
        # No reference-condition metadata accessed.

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

            path = verified(
                emissions_root
                / "private-emissions"
                / (name + ".npz"),
                item["sha256"]
            )

            with np.load(
                path, allow_pickle=False
            ) as captured:
                raw = captured["ctc_logits"]

            frames = int(item["frames"])

            require(
                raw.shape == (frames, 40),
                "Unexpected CTC emission shape"
            )

            require(
                math.isclose(
                    item["frame_period_seconds"],
                    frozen.DT,
                    rel_tol=1e-12
                ),
                "Frame clock mismatch"
            )

            logp = log_softmax(raw)

            actual = forward_scores(
                logp, targets
            )

            expected = torch_scores(
                torch, logp, targets
            )

            require(
                np.isfinite(actual).all()
                and np.isfinite(expected).all(),
                "Unexpected nonfinite likelihood"
            )

            residual = np.abs(
                actual - expected
            )

            require(
                np.allclose(
                    actual,
                    expected,
                    atol=1e-8,
                    rtol=1e-10
                ),
                "Independent Torch CTC mismatch"
            )

            # Distinct collapsed sequences are
            # disjoint probability events.

            mass = float(
                np.logaddexp.reduce(actual)
            )

            require(
                mass <= 1e-8,
                "Candidate probability mass exceeds one"
            )

            greedy = collapse(
                np.argmax(raw, axis=1).tolist()
            )

            predictions.append({
                "fixture": name,
                "frames": frames,
                "scores": dict(zip(
                    target_names,
                    actual.tolist()
                )),
                "greedy_sequence":
                    list(greedy),
                "restricted_log_mass": mass,
                "torch_maximum_residual":
                    float(residual.max())
            })

            report["completed_packages"] += 1
            report["sequence_evaluations"] += 15
            report["torch_crosschecks"] += 15

            report["maximum_torch_residual"] = max(
                report["maximum_torch_residual"],
                float(residual.max())
            )

            save("results.json", report)

            print(
                f"{index}/94",
                "CTC SCORES VERIFIED",
                flush=True
            )

        require(
            len(predictions) == 94
            and report["sequence_evaluations"] == 1410
            and report["torch_crosschecks"] == 1410,
            "Incomplete CTC qualification"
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
            "prediction_sha256": prediction_hash,
            "fixtures": 94,
            "target_sequences": target_names,
            "sequence_evaluations": 1410,
            "reference_conditions_opened": False
        })

        # Phase 2: Condition-specific evaluation.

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

        report["reference_conditions_opened"] = True

        metrics = []

        for row in read(prediction_path):
            scores = row["scores"]

            correct = scores["aa iy"]

            alternatives = [
                value
                for name, value in scores.items()
                if name != "aa iy"
            ]

            length2 = [
                scores[name]
                for name in (
                    "iy aa", "aa aa", "iy iy"
                )
            ]

            length3 = [
                value
                for name, value in scores.items()
                if len(name.split()) == 3
            ]

            def rank_bounds(values):
                return (
                    1 + sum(
                        value > correct + TIE_TOLERANCE
                        for value in values
                    ),
                    1 + sum(
                        value >= correct - TIE_TOLERANCE
                        for value in values
                    )
                )

            rank2 = rank_bounds(length2)
            rank_all = rank_bounds(alternatives)

            entry = reference_index[
                row["fixture"]
            ]

            metrics.append({
                "fixture": row["fixture"],
                "condition": entry["condition"],
                "base_configuration":
                    entry["base_configuration"],
                "frames": row["frames"],
                "scores": scores,
                "length2_rank_min": rank2[0],
                "length2_rank_max": rank2[1],
                "all_rank_min": rank_all[0],
                "all_rank_max": rank_all[1],
                "expected_candidate_share": (
                    math.exp(
                        correct
                        - row["restricted_log_mass"]
                    )
                ),
                "margins": {
                    "reverse":
                        correct - scores["iy aa"],
                    "repeat_aa":
                        correct - scores["aa aa"],
                    "repeat_iy":
                        correct - scores["iy iy"],
                    "delete_iy":
                        correct - scores["aa"],
                    "delete_aa":
                        correct - scores["iy"],
                    "blank_only":
                        correct - scores["empty"],
                    "strongest_length2_competitor":
                        correct - max(length2),
                    "strongest_length3_competitor":
                        correct - max(length3),
                    "strongest_any_competitor":
                        correct - max(alternatives)
                }
            })

        require(
            sha(prediction_path) == prediction_hash,
            "Frozen prediction integrity failure"
        )

        conditions = sorted({
            row["condition"]
            for row in metrics
        })

        require(
            len(metrics) == 94
            and len(conditions) == 24,
            "Incomplete condition evaluation"
        )

        save("metrics.json", metrics)

        report.update({
            "complete": True,
            "implementation_qualified": True,
            "prediction_freeze_sha256":
                prediction_hash,
            "fixture_count": 94,
            "condition_count": 24,
            "all": summarize(metrics),
            "by_condition": {
                condition: summarize([
                    row for row in metrics
                    if row["condition"] == condition
                ])
                for condition in conditions
            },
            "elapsed_seconds":
                time.perf_counter() - started,
            "limitations": [
                "Exposed synthetic development cohort.",
                "Only aa and iy candidate identities.",
                "Known target sequence evaluation.",
                "Restricted candidate ranking is not blind recognition accuracy.",
                "Raw CTC likelihood may favor particular sequence lengths.",
                "No phoneme boundary localization performed.",
                "No absolute natural timing accuracy established.",
                "No production decision or CTC fusion."
            ]
        })

        save("results.json", report)

        save("status.json", {
            "scientific_status": "executed"
        })

        print("\n=== CTC EVIDENCE RESULTS ===")

        print(
            json.dumps(report["all"], indent=2),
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
