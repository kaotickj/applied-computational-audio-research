#!/usr/bin/env python3

import hashlib
import itertools
import json
import math
import random
import sys
import time
import traceback

from pathlib import Path

import baseline
import compact
import transition

OUT = Path.cwd()
NEG = float("-inf")

FIELDS = (
    "score",
    "path",
    "runner_up_score",
    "runner_up_path",
    "score_margin"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(name, data):
    target = OUT / name
    temporary = target.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
            sort_keys=True
        ) + "\n"
    )

    temporary.replace(target)


def comparable(result):
    if result is None:
        return None

    return {
        key: result[key]
        for key in FIELDS
    }


def compositions(total, count):
    # Independent enumeration of positive durations.

    if count < 1 or total < count:
        return

    for cuts in itertools.combinations(
        range(1, total), count - 1
    ):
        points = (0,) + cuts + (total,)

        yield tuple(
            b - a
            for a, b in zip(
                points, points[1:]
            )
        )


def oracle(words, graph, emissions, transitions):
    """
    Independent exhaustive enumeration.

    Does not use graph successor edges, Viterbi
    recurrence, decoder ranks or backpointers.

    Graph metadata is used only to map independently
    enumerated semantic states to canonical IDs.
    """

    lexical_ids = {}

    silence_ids = []

    for state in graph["states"]:
        if state["occurrence"] is None:
            require(
                state["phone"] == "sp",
                "Unexpected nonlexical state"
            )

            silence_ids.append(state["id"])

        else:
            key = (
                state["occurrence"],
                state["alternative"],
                state["phone_index"]
            )

            require(
                key not in lexical_ids,
                "Duplicate semantic state identity"
            )

            lexical_ids[key] = state["id"]

    require(
        len(silence_ids) == len(words) + 1,
        "Unexpected silence state count"
    )

    labels = {
        state["id"]: state["phone"]
        for state in graph["states"]
    }

    candidates = []

    alternatives = [
        range(len(word))
        for word in words
    ]

    for choices in itertools.product(*alternatives):

        for silences in itertools.product(
            (False, True),
            repeat=len(words) + 1
        ):
            sequence = []

            if silences[0]:
                sequence.append(silence_ids[0])

            for occurrence, alternative in enumerate(
                choices
            ):
                phones = words[occurrence][alternative]

                for index, phone in enumerate(phones):
                    identity = lexical_ids[
                        occurrence,
                        alternative,
                        index
                    ]

                    require(
                        labels[identity] == phone,
                        "Semantic label mismatch"
                    )

                    sequence.append(identity)

                if silences[occurrence + 1]:
                    sequence.append(
                        silence_ids[occurrence + 1]
                    )

            for durations in compositions(
                len(emissions), len(sequence)
            ):
                path = tuple(
                    identity
                    for identity, duration in zip(
                        sequence, durations
                    )
                    for _ in range(duration)
                )

                values = [
                    float(frame.get(labels[sid], NEG))
                    for frame, sid in zip(
                        emissions, path
                    )
                ]

                if not all(
                    math.isfinite(v)
                    for v in values
                ):
                    continue

                score = values[0]

                for t in range(1, len(path)):
                    score += values[t]

                    if transitions is not None:
                        term = transitions[t][
                            int(path[t - 1] != path[t])
                        ]

                        if term != 0:
                            score += term

                candidates.append((score, path))

    candidates.sort(
        key=lambda row: (-row[0], row[1])
    )

    if not candidates:
        return None, 0

    score, path = candidates[0]

    if len(candidates) > 1:
        second, second_path = candidates[1]
    else:
        second = None
        second_path = None

    return {
        "score": score,
        "path": path,
        "runner_up_score": second,
        "runner_up_path": second_path,
        "score_margin": (
            score - second
            if second is not None
            else None
        )
    }, len(candidates)


def profiles(frames, index):
    rng = random.Random(20261130 + index)

    yield "zero", [
        (0.0, 0.0)
        for _ in range(frames)
    ]

    yield "stay_preference", [
        (0.0, -2.0)
        for _ in range(frames)
    ]

    yield "advance_preference", [
        (-2.0, 0.0)
        for _ in range(frames)
    ]

    # Exactly representable binary fractions.

    yield "mixed_dyadic", [
        (
            rng.randint(-16, 0) / 8,
            rng.randint(-16, 0) / 8
        )
        for _ in range(frames)
    ]

    # Realistic continuous transition scores.
    # These are synthetic probabilities, not audio
    # predictions or fitted acoustic thresholds.

    probabilities = [
        rng.uniform(0.001, 0.999)
        for _ in range(frames)
    ]

    yield "continuous_log_edge", [
        (
            0.25 * math.log(1.0 - p + 1e-6),
            0.25 * math.log(p + 1e-6)
        )
        for p in probabilities
    ]


def verify_path(
    graph, emissions, transitions,
    path, score, word_count
):
    baseline.inspect_path(
        graph, path, word_count
    )

    require(
        len(path) == len(emissions),
        "Invalid path length"
    )

    labels = [
        state["phone"]
        for state in graph["states"]
    ]

    terms = [
        float(emissions[0][labels[path[0]]])
    ]

    for t in range(1, len(path)):
        terms.append(
            float(emissions[t][labels[path[t]]])
        )

        edge = transitions[t][
            int(path[t - 1] != path[t])
        ]

        if edge != 0:
            terms.append(edge)

    sequential = terms[0]

    for term in terms[1:]:
        sequential += term

    precise = math.fsum(terms)

    absolute_sum = math.fsum(
        abs(term) for term in terms
    )

    additions = len(terms) - 1

    unit_roundoff = sys.float_info.epsilon / 2

    factor = additions * unit_roundoff

    require(
        factor < 1,
        "Invalid numerical error bound"
    )

    bound = (
        factor / (1 - factor)
        * absolute_sum
        + 2 * math.ulp(precise)
    )

    return {
        "additions": additions,
        "sequential_exact_match":
            sequential == score,
        "high_precision_bound_pass":
            abs(precise - score) <= bound,
        "signed_residual":
            score - precise,
        "absolute_residual":
            abs(score - precise),
        "numerical_error_bound": bound
    }


def main():
    started = time.perf_counter()

    report = {
        "experiment": "GNB-SING-13B",
        "revision": 1,
        "complete": False,
        "qualification_passed": False,
        "gpu_used": False,
        "new_inference": False,
        "new_separation": False,
        "audio_accessed": False,
        "production_changes": False,
        "protected_holdouts_accessed": False,
        "completed_evaluations": 0,
        "zero_weight_matches": 0,
        "exhaustive_matches": 0,
        "numerical_checks": 0,
        "numerical_failures": 0,
        "discrepancies": [],
        "ai_assistance": "ChatGPT"
    }

    save("results.json", report)

    try:
        cases = (
            baseline.named_fixtures()
            + list(
                baseline.randomized_fixtures()
            )
        )

        require(
            len(cases) == 114,
            "Unexpected fixture count"
        )

        rows = []

        for index, case in enumerate(cases):
            graph = baseline.build_graph(
                case["words"]
            )

            emissions = case["emissions"]

            original = compact.decode_compact(
                graph, emissions
            )

            for profile, terms in profiles(
                len(emissions), index
            ):
                actual = transition.decode_compact(
                    graph,
                    emissions,
                    transitions=terms
                )

                expected, feasible_paths = oracle(
                    case["words"],
                    graph,
                    emissions,
                    terms
                )

                matched = (
                    comparable(actual) == expected
                )

                row = {
                    "fixture": case["name"],
                    "profile": profile,
                    "feasible_paths": feasible_paths,
                    "exact_oracle_match": matched,
                    "zero_weight_match": None,
                    "numerical_checks": []
                }

                if profile == "zero":
                    parity = (
                        comparable(actual)
                        == comparable(original)
                    )

                    row["zero_weight_match"] = parity

                    report["zero_weight_matches"] += (
                        int(parity)
                    )

                if matched:
                    report["exhaustive_matches"] += 1
                else:
                    # Preserve discrepancies rather
                    # than accepting approximate ties.

                    discrepancy = {
                        "fixture": case["name"],
                        "profile": profile,
                        "actual": comparable(actual),
                        "expected": expected,
                        "transition_terms": terms
                    }

                    report["discrepancies"].append(
                        discrepancy
                    )

                if actual is not None:

                    for path_key, score_key in (
                        ("path", "score"),
                        (
                            "runner_up_path",
                            "runner_up_score"
                        )
                    ):
                        path = actual[path_key]

                        if path is None:
                            continue

                        check = verify_path(
                            graph,
                            emissions,
                            terms,
                            path,
                            actual[score_key],
                            len(case["words"])
                        )

                        row["numerical_checks"].append(
                            check
                        )

                        report["numerical_checks"] += 1

                        if not (
                            check["sequential_exact_match"]
                            and check[
                                "high_precision_bound_pass"
                            ]
                        ):
                            report["numerical_failures"] += 1

                    if actual["runner_up_path"] is not None:
                        require(
                            actual["path"]
                            != actual["runner_up_path"],
                            "Duplicate runner-up path"
                        )

                rows.append(row)

                report["completed_evaluations"] += 1

            if (index + 1) % 10 == 0:
                print(
                    f"{index + 1}/114 fixtures;",
                    report["exhaustive_matches"],
                    "exact matches",
                    flush=True
                )

            save("results.json", report)

        summaries = {}

        for profile in (
            "zero",
            "stay_preference",
            "advance_preference",
            "mixed_dyadic",
            "continuous_log_edge"
        ):
            group = [
                row for row in rows
                if row["profile"] == profile
            ]

            require(
                len(group) == 114,
                "Incomplete profile"
            )

            summaries[profile] = {
                "evaluations": len(group),
                "exact_matches": sum(
                    row["exact_oracle_match"]
                    for row in group
                ),
                "feasible": sum(
                    row["feasible_paths"] > 0
                    for row in group
                ),
                "impossible": sum(
                    row["feasible_paths"] == 0
                    for row in group
                ),
                "enumerated_feasible_paths": sum(
                    row["feasible_paths"]
                    for row in group
                )
            }

        save("fixture-results.json", rows)

        passed = (
            report["completed_evaluations"] == 570
            and report["exhaustive_matches"] == 570
            and report["zero_weight_matches"] == 114
            and report["numerical_failures"] == 0
        )

        report.update({
            "complete": True,
            "qualification_passed": passed,
            "summaries": summaries,
            "elapsed_seconds":
                time.perf_counter() - started,
            "limitations": [
                "Small controlled graph fixtures.",
                "No acoustic timing evaluation.",
                "No native SOFA decoder parity claim.",
                "No GPU implementation qualification.",
                "Finite precision additions can merge previously unequal prefix scores.",
                "Finite fixture agreement is not a general proof of floating-point path ranking."
            ]
        })

        save("results.json", report)

        # An executed negative qualification result
        # remains valid experimental evidence.

        save("status.json", {
            "scientific_status": "executed"
        })

        print(json.dumps({
            "qualification_passed": passed,
            "evaluations":
                report["completed_evaluations"],
            "zero_weight_matches":
                report["zero_weight_matches"],
            "exhaustive_matches":
                report["exhaustive_matches"],
            "numerical_checks":
                report["numerical_checks"],
            "numerical_failures":
                report["numerical_failures"],
            "summaries": summaries
        }, indent=2), flush=True)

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
