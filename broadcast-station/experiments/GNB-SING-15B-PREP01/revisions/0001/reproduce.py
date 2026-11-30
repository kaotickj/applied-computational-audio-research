#!/usr/bin/env python3

import itertools
import json
import math
import time
import traceback

from pathlib import Path

import numpy as np

import baseline
import compact
import segmental
from adapter import DT

OUT = Path.cwd()
NEG = float("-inf")

PROFILES = {
    "zero": (0.0, 0.0),
    "anchor_only": (16.0, 0.0),
    "duration_only": (0.0, 16.0),
    "combined": (16.0, 16.0)
}

require = segmental.require
save = baseline.save


def close(a, b):
    return math.isclose(
        a, b,
        abs_tol=1e-9,
        rel_tol=1e-10
    )


def make_anchors(words, frames, rng):
    """
    Synthetic occurrence-specific evidence.

    These are not CTC predictions. Distinct
    lexical occurrences and pronunciation
    alternatives receive distinct arrays.
    """

    result = {}

    for occurrence, alternatives in enumerate(
        words
    ):
        for alternative, phones in enumerate(
            alternatives
        ):
            for index, phone in enumerate(
                phones
            ):
                key = (
                    occurrence,
                    alternative,
                    index,
                    phone
                )

                result[key] = (
                    rng.integers(
                        0, 9,
                        size=frames
                    ) / 8.0
                )

    return result


def oracle(
    words,
    emissions,
    anchors,
    duration_weight
):
    """
    Independent exhaustive search.

    Does not use the compiled graph, dynamic
    programming, decoder state IDs or traceback.
    """

    T = len(emissions)

    prior = segmental.make_prior(
        T, duration_weight
    )

    best = NEG
    feasible_paths = 0

    alternatives = [
        list(enumerate(word))
        for word in words
    ]

    for chosen in itertools.product(
        *alternatives
    ):
        for silences in itertools.product(
            (False, True),
            repeat=len(words) + 1
        ):
            sequence = []

            if silences[0]:
                sequence.append(
                    (None, None, None, "sp")
                )

            for occurrence, selection in enumerate(
                chosen
            ):
                alternative, phones = selection

                sequence.extend(
                    (
                        occurrence,
                        alternative,
                        index,
                        phone
                    )
                    for index, phone in enumerate(
                        phones
                    )
                )

                if silences[occurrence + 1]:
                    sequence.append(
                        (None, None, None, "sp")
                    )

            for durations in (
                baseline.positive_compositions(
                    T, len(sequence)
                )
            ):
                terms = []
                start = 0
                valid = True

                for key, duration in zip(
                    sequence, durations
                ):
                    phone = key[3]
                    end = start + duration

                    scores = [
                        emissions[t].get(
                            phone, NEG
                        )
                        for t in range(start, end)
                    ]

                    if not all(
                        math.isfinite(x)
                        for x in scores
                    ):
                        valid = False
                        break

                    terms.extend(scores)

                    if key in anchors:
                        terms.append(
                            float(
                                anchors[key][start]
                            )
                        )

                    if phone in segmental.VOWELS:
                        terms.append(
                            float(prior[duration])
                        )

                    start = end

                if not valid:
                    continue

                feasible_paths += 1

                best = max(
                    best,
                    math.fsum(terms)
                )

    if feasible_paths == 0:
        return None

    return {
        "score": best,
        "feasible_paths": feasible_paths
    }


def controlled():
    rng = np.random.default_rng(20261130)

    cases = (
        baseline.named_fixtures()
        + list(
            baseline.randomized_fixtures()
        )
    )

    require(
        len(cases) == 114,
        "Unexpected fixture inventory"
    )

    rows = []

    for case in cases:
        words = case["words"]
        emissions = case["emissions"]

        graph = baseline.build_graph(
            words
        )

        raw_anchors = make_anchors(
            words,
            len(emissions),
            rng
        )

        original = (
            compact.decode_compact(
                graph, emissions
            )
        )

        for profile, weights in (
            PROFILES.items()
        ):
            aw, dw = weights

            anchors = {
                key: aw * values
                for key, values
                in raw_anchors.items()
            }

            actual = segmental.decode(
                graph,
                emissions,
                anchors,
                dw
            )

            expected = oracle(
                words,
                emissions,
                anchors,
                dw
            )

            require(
                (actual is None)
                == (expected is None),
                "Feasibility mismatch: "
                + case["name"]
            )

            require(
                (actual is None)
                == case["impossible"],
                "Historical feasibility mismatch"
            )

            row = {
                "fixture": case["name"],
                "profile": profile,
                "frames": len(emissions),
                "states": len(graph["states"]),
                "feasible": actual is not None,
                "passed": True,
                "zero_objective_parity":
                    profile == "zero"
            }

            if profile == "zero":
                require(
                    (actual is None)
                    == (original is None),
                    "Zero-objective feasibility mismatch"
                )

            if actual is not None:
                reconstructed, segments = (
                    segmental.reconstruct(
                        graph,
                        emissions,
                        anchors,
                        dw,
                        actual["path"],
                        len(words)
                    )
                )

                require(
                    close(
                        actual["score"],
                        expected["score"]
                    ),
                    "Exhaustive score mismatch: "
                    + case["name"]
                )

                require(
                    close(
                        reconstructed,
                        actual["score"]
                    ),
                    "Path reconstruction mismatch"
                )

                if profile == "zero":
                    require(
                        close(
                            actual["score"],
                            original["score"]
                        ),
                        "Zero-objective score mismatch"
                    )

                row.update({
                    "score": actual["score"],
                    "oracle_score":
                        expected["score"],
                    "feasible_paths":
                        expected["feasible_paths"],
                    "oracle_residual": abs(
                        actual["score"]
                        - expected["score"]
                    ),
                    "reconstruction_residual":
                        abs(
                            reconstructed
                            - actual["score"]
                        ),
                    "segments": segments
                })

            rows.append(row)

        print(
            case["name"],
            "4/4 profiles verified",
            flush=True
        )

    require(
        len(rows) == 456,
        "Incomplete controlled qualification"
    )

    return rows


def stress_fixture(T):
    """
    Construct unambiguous acoustic targets.

    Long AA vowels, consonants, repeated word
    occurrences, pronunciation alternatives,
    and optional leading/internal/trailing SP.

    The target emission is zero; competing
    emissions are -1000. These fixtures test
    decoder mechanics, not acoustic recognition.
    """

    words = [
        [
            ["aa", "b"],
            ["iy", "k"]
        ],
        [
            ["aa", "b"],
            ["iy", "k"]
        ],
        [
            ["iy", "n"]
        ]
    ]

    vowel = int(T * 0.40)
    remaining = T - vowel

    sequence = (
        ["sp"] * 8
        + ["aa"] * vowel
        + ["b"] * 4
        + ["sp"] * 8
        + ["aa"] * (remaining // 3)
        + ["b"] * 4
        + ["iy"] * (
            remaining
            - remaining // 3
            - 36
        )
        + ["n"] * 4
        + ["sp"] * 8
    )

    require(
        len(sequence) == T,
        "Stress frame accounting mismatch"
    )

    alphabet = {
        "sp", "aa", "b",
        "iy", "k", "n"
    }

    emissions = [
        {
            phone: (
                0.0
                if phone == target
                else -1000.0
            )
            for phone in alphabet
        }
        for target in sequence
    ]

    expected = []

    for phone, frames in itertools.groupby(
        sequence
    ):
        duration = sum(
            1 for _ in frames
        )

        if phone != "sp":
            expected.append(
                (phone, duration)
            )

    return words, emissions, expected


def stress():
    rows = []

    for T in (512, 1024, 2048, 4096):
        words, emissions, expected = (
            stress_fixture(T)
        )

        graph = baseline.build_graph(
            words
        )

        started = time.perf_counter()

        # Combined duration and entry objective.
        # Constant entry bonuses do not dictate
        # timing and retain the known acoustic
        # optimum for this fixture.

        anchors = {
            key: np.full(T, 16.0)
            for key in make_anchors(
                words,
                T,
                np.random.default_rng(T)
            )
        }

        result = segmental.decode(
            graph,
            emissions,
            anchors,
            16.0
        )

        require(
            result is not None,
            "Stress fixture infeasible"
        )

        score, segments = (
            segmental.reconstruct(
                graph,
                emissions,
                anchors,
                16.0,
                result["path"],
                len(words)
            )
        )

        require(
            close(
                score,
                result["score"]
            ),
            "Stress reconstruction mismatch"
        )

        lexical = [
            (
                row["phone"],
                row["end_frame"]
                - row["start_frame"]
            )
            for row in segments
            if row["occurrence"] is not None
        ]

        require(
            lexical == expected,
            "Stress lexical boundary mismatch"
        )

        require(
            [
                row["alternative"]
                for row in segments
                if row["occurrence"]
                    is not None
            ] == [0] * 6,
            "Incorrect pronunciation branch"
        )

        maximum_vowel = max(
            duration
            for phone, duration in lexical
            if phone in segmental.VOWELS
        )

        rows.append({
            "frames": T,
            "states": len(graph["states"]),
            "lexical_occurrences": 6,
            "word_occurrences": len(words),
            "maximum_vowel_frames":
                maximum_vowel,
            "maximum_vowel_seconds":
                maximum_vowel
                * DT,
            "score": result["score"],
            "reconstruction_residual": abs(
                score - result["score"]
            ),
            "elapsed_seconds":
                time.perf_counter() - started,
            "exact_expected_intervals": True,
            "passed": True
        })

        print(
            f"STRESS {T} FRAMES PASSED",
            flush=True
        )

    require(
        rows[-1]["maximum_vowel_seconds"] > 2,
        "Long vowel stress requirement unmet"
    )

    return rows


def main():
    started = time.perf_counter()

    report = {
        "experiment":
            "GNB-SING-15B-PREP01",
        "revision": 1,
        "complete": False,
        "gpu_used": False,
        "new_inference": False,
        "new_separation": False,
        "natural_recordings_accessed": False,
        "protected_holdouts_accessed": False,
        "production_changes": False,
        "profiles": PROFILES,
        "duration_scale_seconds": 0.5,
        "duration_weight": 16,
        "hard_duration_maximum": False,
        "top_two_qualified": False,
        "ai_assistance": "ChatGPT"
    }

    save("results.json", report)

    try:
        rows = controlled()

        save(
            "controlled-results.json",
            rows
        )

        stress_rows = stress()

        save(
            "stress-results.json",
            stress_rows
        )

        feasible = [
            row for row in rows
            if row["feasible"]
        ]

        report.update({
            "complete": True,
            "qualification_passed": True,
            "controlled_comparisons":
                len(rows),
            "controlled_matches":
                len(rows),
            "zero_objective_matches": sum(
                row["zero_objective_parity"]
                for row in rows
            ),
            "feasible_cases":
                len(feasible),
            "impossible_cases":
                len(rows) - len(feasible),
            "maximum_oracle_residual": max(
                row["oracle_residual"]
                for row in feasible
            ),
            "maximum_reconstruction_residual":
                max(
                    row["reconstruction_residual"]
                    for row in feasible
                ),
            "stress_fixtures": stress_rows,
            "stress_passed": len(stress_rows),
            "elapsed_seconds":
                time.perf_counter() - started,
            "limitations": [
                "Controlled synthetic decoder qualification only.",
                "Synthetic anchors are not CTC evidence.",
                "No acoustic generalization established.",
                "No fitted consonant duration model.",
                "FP64 best-score agreement within declared tolerance.",
                "No universal floating-point ranking guarantee.",
                "No runner-up qualification.",
                "No natural accuracy or production claim."
            ]
        })

        save("results.json", report)

        save("status.json", {
            "scientific_status": "executed"
        })

        print(
            "\n=== GENERAL SEGMENTAL QUALIFICATION ==="
        )

        print(
            json.dumps(report, indent=2),
            flush=True
        )

    except BaseException as exc:
        report.update({
            "complete": False,
            "qualification_passed": False,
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
