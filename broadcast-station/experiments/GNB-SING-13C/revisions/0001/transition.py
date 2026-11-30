#!/usr/bin/env python3
"""
GNB-SING-11B-PREP-07.
AI assistance: ChatGPT.

Exact top-two graph Viterbi decoder using compact
backpointers and prefix ordering ranks.

No audio, private lyrics or external dependencies.

Baseline: verified GNB-SING-11B-PREP-06.
"""

import hashlib
import importlib.util
import json
import math
import os
import resource
import sys
import time

from array import array
from collections import defaultdict
from pathlib import Path

OUT = Path.cwd()
NEG = float("-inf")

BASELINE_SHA = (
    "6459f004b4e95398171c971dd67977449"
    "519d9984e3c82dcabfc1eb17a0a0290"
)

PREVIOUS_RESULTS_SHA = (
    "0fb2b920d9c95dcfdbe984e1fdb4128"
    "b18e8d65c30f894aa57aec9c4677226dc"
)

def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    path = OUT / name
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    temporary.replace(path)


def load_baseline():
    path = OUT / "baseline.py"

    require(
        digest(path) == BASELINE_SHA,
        "Frozen baseline script checksum mismatch"
    )

    spec = importlib.util.spec_from_file_location(
        "qualified_baseline", path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def decode_compact(graph, emissions, transitions=None):
    """
    Each state has two history slots.

    Rolling scores store only current and previous frames.
    Backpointer rows store predecessor slot identities.

    Prefix ranks preserve full-path lexicographic ordering:
    extending a path is ordered by its previous prefix rank
    followed by the current state identity.

    No approximate pruning is applied.
    """

    if transitions is not None:
        require(
            len(transitions) == len(emissions),
            "Transition/frame length mismatch"
        )

        require(
            all(
                len(pair) == 2
                and all(math.isfinite(x) for x in pair)
                for pair in transitions
            ),
            "Invalid transition scores"
        )

    if not emissions:
        return None

    states = graph["states"]
    successors = graph["successors"]

    state_count = len(states)
    slot_count = 2 * state_count

    require(
        slot_count < 2147483647,
        "Graph exceeds signed backpointer range"
    )

    require(
        array("i").itemsize == 4,
        "Expected 32-bit signed backpointers"
    )

    labels = [s["phone"] for s in states]

    # Compile reverse transitions once.
    incoming = [[] for _ in states]

    for left, rights in successors.items():
        for right in rights:
            incoming[right].append(left)

    scores = [NEG] * slot_count
    ranks = [-1] * slot_count

    active = []

    for state in sorted(graph["starts"]):
        score = emissions[0].get(
            labels[state], NEG
        )

        if math.isfinite(score):
            slot = 2 * state

            scores[slot] = score
            ranks[slot] = len(active)
            active.append(slot)

    if not active:
        return None

    backpointers = [
        array("i", [-1]) * slot_count
    ]

    active_states = {
        slot // 2 for slot in active
    }

    maximum_active_slots = len(active)
    transition_candidates = 0

    for t, frame in enumerate(emissions[1:], 1):
        next_scores = [NEG] * slot_count
        next_ranks = [-1] * slot_count
        pointers = array("i", [-1]) * slot_count

        reachable = set()

        for state in active_states:
            reachable.update(successors[state])

        prefix_order = []
        next_active = []
        next_states = set()

        for current in reachable:
            emission = frame.get(
                labels[current], NEG
            )

            if not math.isfinite(emission):
                continue

            candidates = []

            for previous in incoming[current]:
                first = 2 * previous

                for slot in (first, first + 1):
                    score = scores[slot]

                    if math.isfinite(score):
                        candidate_score = score + emission

                        if transitions is not None:
                            term = transitions[t][
                                0 if previous == current else 1
                            ]

                            if term != 0.0:
                                candidate_score += term

                        candidates.append((
                            candidate_score,
                            ranks[slot],
                            slot
                        ))

            transition_candidates += len(candidates)

            if not candidates:
                continue

            candidates.sort(
                key=lambda item: (
                    -item[0],
                    item[1]
                )
            )

            for index, candidate in enumerate(
                candidates[:2]
            ):
                score, prefix_rank, predecessor = candidate

                slot = 2 * current + index

                next_scores[slot] = score
                pointers[slot] = predecessor

                prefix_order.append((
                    prefix_rank,
                    current,
                    slot
                ))

                next_active.append(slot)
                next_states.add(current)

        if not next_active:
            return None

        prefix_order.sort()

        for rank, (_, _, slot) in enumerate(prefix_order):
            next_ranks[slot] = rank

        backpointers.append(pointers)

        scores = next_scores
        ranks = next_ranks
        active = next_active
        active_states = next_states

        maximum_active_slots = max(
            maximum_active_slots,
            len(active)
        )

    finalists = []

    for state in graph["ends"]:
        for slot in (2 * state, 2 * state + 1):
            if math.isfinite(scores[slot]):
                finalists.append((
                    scores[slot],
                    ranks[slot],
                    slot
                ))

    if not finalists:
        return None

    finalists.sort(
        key=lambda item: (
            -item[0],
            item[1]
        )
    )

    def traceback(slot):
        path = []

        for frame in range(
            len(backpointers) - 1,
            -1,
            -1
        ):
            require(slot >= 0, "Broken backpointer")
            path.append(slot // 2)

            if frame:
                slot = backpointers[frame][slot]

        return tuple(reversed(path))

    score, _, slot = finalists[0]
    path = traceback(slot)

    second = (
        finalists[1][0]
        if len(finalists) > 1
        else None
    )

    runner_up_path = (
        traceback(finalists[1][2])
        if len(finalists) > 1
        else None
    )

    return {
        "score": score,
        "path": path,
        "runner_up_score": second,
        "score_margin":
            score - second
            if second is not None else None,
        "runner_up_path": runner_up_path,
        "metrics": {
            "frames": len(emissions),
            "states": state_count,
            "slots_per_frame": slot_count,
            "backpointer_bytes": (
                len(backpointers)
                * slot_count
                * array("i").itemsize
            ),
            "maximum_active_slots": maximum_active_slots,
            "transition_candidates": transition_candidates
        }
    }


def comparable(result):
    if result is None:
        return None

    return {
        key: result[key]
        for key in (
            "score",
            "path",
            "runner_up_score",
            "score_margin"
        )
    }


def verify_score(graph, emissions, path, score):
    observed = sum(
        frame[graph["states"][state]["phone"]]
        for frame, state in zip(emissions, path)
    )

    require(
        len(path) == len(emissions),
        "Traceback frame count mismatch"
    )

    require(
        observed == score,
        "Traceback score mismatch"
    )


def regression_tests(baseline):
    cases = (
        baseline.named_fixtures()
        + list(baseline.randomized_fixtures())
    )

    rows = []

    for case in cases:
        graph = baseline.build_graph(case["words"])
        emissions = case["emissions"]

        expected = baseline.decode(
            graph, emissions
        )

        actual = decode_compact(
            graph, emissions
        )

        row = {
            "name": case["name"],
            "exact_match":
                comparable(expected) == comparable(actual)
        }

        if actual is not None:
            baseline.inspect_path(
                graph,
                actual["path"],
                len(case["words"])
            )

            verify_score(
                graph,
                emissions,
                actual["path"],
                actual["score"]
            )

            if actual["runner_up_path"] is not None:
                require(
                    actual["runner_up_path"] != actual["path"],
                    "Runner-up duplicates best path"
                )

                baseline.inspect_path(
                    graph,
                    actual["runner_up_path"],
                    len(case["words"])
                )

                verify_score(
                    graph,
                    emissions,
                    actual["runner_up_path"],
                    actual["runner_up_score"]
                )

            repeated = decode_compact(graph, emissions)

            require(
                actual == repeated,
                "Nondeterministic compact result"
            )

        rows.append(row)

        print(
            row["name"],
            "PASS" if row["exact_match"] else "FAIL",
            flush=True
        )

        save("results.json", {
            "experiment": "GNB-SING-11B-PREP-07",
            "phase": "regression",
            "complete": False,
            "regression_results": rows
        })

    return rows


def make_stress_fixture(word_count, target_frames):
    """
    Synthetic repeated words with pronunciation alternatives.

    The selected alternative, each lexical duration and
    silence occupancy have known construction identities.
    All scores remain finite to exercise broad graph search.
    """

    words = []
    intended = []
    expected_alternatives = []

    pattern = [
        [["dh", "ah"], ["dh", "iy"]],
        [["k", "l"], ["k", "ah", "l"]],
        [["g", "ow"]],
        [["b", "aa"], ["b", "ae"]]
    ]

    for index in range(word_count):
        alternatives = pattern[index % len(pattern)]

        words.append(alternatives)

        choice = (
            1 if len(alternatives) > 1 else 0
        )

        expected_alternatives.append(choice)

        if index % 8 == 0:
            intended.append("sp")

        intended.extend(alternatives[choice])

    lexical_states = len(intended)

    require(
        target_frames >= lexical_states,
        "Target shorter than constructed sequence"
    )

    base, extra = divmod(
        target_frames, lexical_states
    )

    labels = []

    for index, phone in enumerate(intended):
        duration = base + (
            1 if index < extra else 0
        )

        labels.extend([phone] * duration)

    alphabet = sorted({
        phone
        for word in words
        for pronunciation in word
        for phone in pronunciation
    } | {"sp"})

    emissions = [
        {
            phone: 0 if phone == label else -10
            for phone in alphabet
        }
        for label in labels
    ]

    return (
        words,
        emissions,
        expected_alternatives,
        labels.count("sp")
    )


def memory_peak_kib():
    return resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss


def stress_test(baseline, name, words_count, frames):
    words, emissions, alternatives, silence = (
        make_stress_fixture(words_count, frames)
    )

    graph = baseline.build_graph(words)

    before = memory_peak_kib()
    started = time.perf_counter()

    result = decode_compact(
        graph, emissions
    )

    elapsed = time.perf_counter() - started
    after = memory_peak_kib()

    require(result is not None, "Stress alignment failed")

    require(
        result["score"] == 0,
        "Synthetic optimum was not recovered"
    )

    segments = baseline.inspect_path(
        graph,
        result["path"],
        len(words)
    )

    verify_score(
        graph,
        emissions,
        result["path"],
        result["score"]
    )

    selected = [
        next(
            segment["alternative"]
            for segment in segments
            if segment["occurrence"] == index
        )
        for index in range(words_count)
    ]

    observed_silence = sum(
        segment["end_frame"] - segment["start_frame"]
        for segment in segments
        if segment["phone"] == "sp"
    )

    require(
        selected == alternatives,
        "Stress pronunciation selection mismatch"
    )

    require(
        observed_silence == silence,
        "Stress silence occupancy mismatch"
    )

    if result["runner_up_path"] is not None:
        baseline.inspect_path(
            graph,
            result["runner_up_path"],
            len(words)
        )

        verify_score(
            graph,
            emissions,
            result["runner_up_path"],
            result["runner_up_score"]
        )

    return {
        "name": name,
        "passed": True,
        "word_occurrences": words_count,
        "frames": frames,
        "score": result["score"],
        "runner_up_score": result["runner_up_score"],
        "score_margin": result["score_margin"],
        "expected_silence_frames": silence,
        "observed_silence_frames": observed_silence,
        "all_pronunciation_choices_correct": True,
        "complete_frame_accounting": True,
        "elapsed_seconds": elapsed,
        "frames_per_second": frames / elapsed,
        "process_peak_rss_before_kib": before,
        "process_peak_rss_after_kib": after,
        "metrics": result["metrics"]
    }


def main():
    baseline = load_baseline()

    # Optional local provenance check.
    # Public reproduction can run without private paths.
    previous = os.environ.get("PREVIOUS")

    if previous:
        require(
            digest(Path(previous) / "results.json")
            == PREVIOUS_RESULTS_SHA,
            "Previous aggregate checksum mismatch"
        )

    started = time.perf_counter()

    regressions = regression_tests(baseline)

    passed = sum(
        row["exact_match"] for row in regressions
    )

    report = {
        "experiment": "GNB-SING-11B-PREP-07",
        "revision": 1,
        "baseline_sha256": BASELINE_SHA,
        "regression_fixtures": len(regressions),
        "regression_exact_matches": passed,
        "regression_results": regressions,
        "stress_tests": [],
        "complete": False,
        "audio_inference": False,
        "gpu_used": False,
        "downloads": False,
        "production_changes": False,
        "protected_holdouts_accessed": False,
        "upstream_sofa_parity_established": False,
        "natural_accuracy_established": False,
        "python": sys.version,
        "ai_assistance": "ChatGPT"
    }

    save("results.json", report)

    if passed != 114 or len(regressions) != 114:
        save("status.json", {
            "scientific_status": "failed"
        })

        raise SystemExit(1)

    # Frame counts are synthetic workload dimensions.
    # They do not assert the actual SOFA frame period.
    workloads = [
        ("small", 40, 1000),
        ("medium", 120, 5000),
        ("song_scale", 250, 15000)
    ]

    for name, words, frames in workloads:
        print(
            "Starting stress test:",
            name, words, frames,
            flush=True
        )

        try:
            row = stress_test(
                baseline,
                name,
                words,
                frames
            )

        except Exception as exc:
            report["stress_tests"].append({
                "name": name,
                "passed": False,
                "error": str(exc)
            })

            save("results.json", report)

            save("status.json", {
                "scientific_status": "failed"
            })

            raise

        report["stress_tests"].append(row)

        save("results.json", report)

        print(
            json.dumps(row, indent=2),
            flush=True
        )

    report.update({
        "complete": True,
        "compact_decoder_qualification_passed": True,
        "stress_tests_passed": len(workloads),
        "elapsed_seconds":
            time.perf_counter() - started,
        "process_peak_rss_kib":
            memory_peak_kib(),
        "limitations": [
            "Exact equivalence tested under synthetic objective.",
            "Peak RSS is a cumulative process high-water mark.",
            "No acoustic model or real SOFA emissions used.",
            "No direct production implementation benchmark.",
            "Dense backpointer memory remains O(frames * states).",
            "No absolute natural singing timing validation."
        ]
    })

    save("results.json", report)

    save("status.json", {
        "scientific_status": "executed"
    })

    print(json.dumps({
        key: value
        for key, value in report.items()
        if key != "regression_results"
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
