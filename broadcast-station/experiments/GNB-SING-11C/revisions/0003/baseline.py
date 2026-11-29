#!/usr/bin/env python3
"""
GNB-SING-11B-PREP-06.

Synthetic pronunciation graph temporal decoder.
AI assistance: ChatGPT.

No private recordings or external dependencies.

Objective:
    Maximize the sum of frame emission scores.
    Each visited phone consumes at least one frame.
    Self-transitions allow sustained phones.
    Optional silence is represented explicitly.
    Every lexical occurrence must be traversed.

This is not a claim of upstream SOFA objective parity.
"""

import itertools
import json
import math
import random
import sys
import time

from collections import defaultdict
from pathlib import Path

OUT = Path.cwd()
NEG = float("-inf")
SILENCE = "sp"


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


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def build_graph(words):
    """
    Compile lexical alternatives into emitting states.

    Each word occurrence has its own branches.
    Silence is optional before, between and after words.

    State identities remain distinct even when their
    phoneme labels are identical.
    """
    states = []
    successors = defaultdict(set)

    def state(phone, occurrence, alternative, index):
        identity = len(states)

        states.append({
            "id": identity,
            "phone": phone,
            "occurrence": occurrence,
            "alternative": alternative,
            "phone_index": index
        })

        successors[identity].add(identity)
        return identity

    initial_silence = state(SILENCE, None, None, None)

    starts = {initial_silence}
    previous = {initial_silence}

    for occurrence, alternatives in enumerate(words):
        require(bool(alternatives), "Missing pronunciation")

        entries = set()
        exits = set()

        for alternative, phones in enumerate(alternatives):
            require(bool(phones), "Empty pronunciation")
            require(
                SILENCE not in phones,
                "Lexical branch contains silence"
            )

            branch = [
                state(phone, occurrence, alternative, i)
                for i, phone in enumerate(phones)
            ]

            entries.add(branch[0])
            exits.add(branch[-1])

            for left, right in zip(branch, branch[1:]):
                successors[left].add(right)

        for left in previous:
            successors[left].update(entries)

        if occurrence == 0:
            starts.update(entries)

        silence = state(SILENCE, None, None, None)

        for left in exits:
            successors[left].add(silence)

        previous = exits | {silence}

    return {
        "states": states,
        "successors": {
            key: sorted(value)
            for key, value in successors.items()
        },
        "starts": sorted(starts),
        "ends": sorted(previous)
    }


def retain_best_two(candidates):
    """
    Retain two distinct complete-prefix histories.

    This supports exact best/runner-up scoring under
    the declared additive, memoryless objective.
    """
    unique = {}

    for score, path in candidates:
        if path not in unique or score > unique[path]:
            unique[path] = score

    return sorted(
        ((score, path) for path, score in unique.items()),
        key=lambda item: (-item[0], item[1])
    )[:2]


def decode(graph, emissions):
    if not emissions:
        return None

    states = graph["states"]
    successors = graph["successors"]
    active = {}

    for sid in graph["starts"]:
        score = emissions[0].get(
            states[sid]["phone"], NEG
        )

        if math.isfinite(score):
            active[sid] = [(score, (sid,))]

    for frame in emissions[1:]:
        candidates = defaultdict(list)

        for previous, histories in active.items():
            for current in successors[previous]:
                emission = frame.get(
                    states[current]["phone"], NEG
                )

                if not math.isfinite(emission):
                    continue

                for score, path in histories:
                    candidates[current].append((
                        score + emission,
                        path + (current,)
                    ))

        active = {
            sid: retain_best_two(histories)
            for sid, histories in candidates.items()
        }

        if not active:
            return None

    finalists = retain_best_two([
        history
        for sid in graph["ends"]
        for history in active.get(sid, [])
    ])

    if not finalists:
        return None

    best_score, best_path = finalists[0]

    second = (
        finalists[1][0]
        if len(finalists) > 1
        else None
    )

    return {
        "score": best_score,
        "path": best_path,
        "runner_up_score": second,
        "score_margin":
            best_score - second
            if second is not None else None
    }


def positive_compositions(total, count):
    """
    Independent exhaustive duration enumeration.
    """
    if count < 1 or total < count:
        return

    for cuts in itertools.combinations(
        range(1, total), count - 1
    ):
        points = (0,) + cuts + (total,)

        yield tuple(
            b - a
            for a, b in zip(points, points[1:])
        )


def exhaustive_oracle(words, emissions):
    """
    Independent reference.

    Enumerates lexical alternatives, optional silence
    placement, and all positive state durations.

    Does not use build_graph(), decode(), graph state
    identities, graph transitions or dynamic programming.
    """
    scores = []
    frame_count = len(emissions)

    for chosen in itertools.product(*words):
        for silences in itertools.product(
            (False, True),
            repeat=len(words) + 1
        ):
            sequence = []

            if silences[0]:
                sequence.append((SILENCE, None))

            for index, pronunciation in enumerate(chosen):
                sequence.extend(
                    (phone, index)
                    for phone in pronunciation
                )

                if silences[index + 1]:
                    sequence.append((SILENCE, None))

            for durations in positive_compositions(
                frame_count, len(sequence)
            ):
                expanded = tuple(
                    item
                    for item, duration in zip(
                        sequence, durations
                    )
                    for _ in range(duration)
                )

                score = sum(
                    frame.get(phone, NEG)
                    for frame, (phone, _) in zip(
                        emissions, expanded
                    )
                )

                if math.isfinite(score):
                    scores.append(score)

    scores.sort(reverse=True)

    if not scores:
        return None

    return {
        "score": scores[0],
        "runner_up_score":
            scores[1] if len(scores) > 1 else None,
        "optimal_path_count": sum(
            score == scores[0] for score in scores
        ),
        "feasible_paths": len(scores)
    }


def linear_baseline(phones, emissions):
    """
    Independent linear stay/advance DP.

    Same synthetic objective, with silence forbidden.
    Not an execution of the upstream SOFA decoder.
    """
    if not phones or not emissions:
        return None

    previous = [NEG] * len(phones)
    previous[0] = emissions[0].get(phones[0], NEG)

    for frame in emissions[1:]:
        current = []

        for index, phone in enumerate(phones):
            stay = previous[index]
            advance = (
                previous[index - 1]
                if index else NEG
            )

            current.append(
                max(stay, advance)
                + frame.get(phone, NEG)
            )

        previous = current

    return (
        previous[-1]
        if math.isfinite(previous[-1])
        else None
    )


def inspect_path(graph, path, word_count):
    states = graph["states"]
    segments = []

    for frame, sid in enumerate(path):
        state = states[sid]

        if segments and segments[-1]["state"] == sid:
            segments[-1]["end_frame"] = frame + 1
        else:
            segments.append({
                "state": sid,
                "phone": state["phone"],
                "occurrence": state["occurrence"],
                "alternative": state["alternative"],
                "phone_index": state["phone_index"],
                "start_frame": frame,
                "end_frame": frame + 1
            })

    require(path[0] in graph["starts"], "Bad start")
    require(path[-1] in graph["ends"], "Bad end")

    for left, right in zip(path, path[1:]):
        require(
            right in graph["successors"][left],
            "Illegal transition"
        )

    occurrences = []

    for segment in segments:
        occurrence = segment["occurrence"]

        if occurrence is not None:
            if not occurrences or occurrences[-1] != occurrence:
                occurrences.append(occurrence)

    require(
        occurrences == list(range(word_count)),
        "Occurrence identity or ordering lost"
    )

    require(
        sum(
            s["end_frame"] - s["start_frame"]
            for s in segments
        ) == len(path),
        "Incomplete frame accounting"
    )

    for left, right in zip(segments, segments[1:]):
        require(
            left["end_frame"] == right["start_frame"],
            "Gap or overlapping boundaries"
        )

    for occurrence in range(word_count):
        lexical = [
            s for s in segments
            if s["occurrence"] == occurrence
        ]

        require(
            len({s["alternative"] for s in lexical}) == 1,
            "Pronunciation branch switching"
        )

        require(
            [s["phone_index"] for s in lexical]
            == list(range(len(lexical))),
            "Phone identity lost"
        )

    return segments


def emissions_for(sequence, alphabet):
    return [
        {
            label: 0 if label == target else -9
            for label in alphabet
        }
        for target in sequence
    ]


def fixture(
    name, words, sequence,
    silence_allowed=True,
    expected_phones=None,
    expected_silence=None,
    expected_alternatives=None,
    expected_durations=None,
    impossible=False
):
    alphabet = {
        phone
        for word in words
        for pronunciation in word
        for phone in pronunciation
    }

    if silence_allowed:
        alphabet.add(SILENCE)

    emissions = emissions_for(sequence, alphabet)

    return {
        "name": name,
        "words": words,
        "emissions": emissions,
        "expected_phones": expected_phones,
        "expected_silence": expected_silence,
        "expected_alternatives": expected_alternatives,
        "expected_durations": expected_durations,
        "impossible": impossible
    }


def run_fixture(case):
    words = case["words"]
    emissions = case["emissions"]

    graph = build_graph(words)
    candidate = decode(graph, emissions)
    oracle = exhaustive_oracle(words, emissions)

    result = {
        "name": case["name"],
        "frames": len(emissions),
        "graph_states": len(graph["states"]),
        "passed": False
    }

    if candidate is None or oracle is None:
        require(
            candidate is None and oracle is None,
            "Feasibility disagrees with oracle"
        )

        require(case.get("impossible"), "Unexpected failure")

        result.update({
            "passed": True,
            "explicit_impossible_alignment": True
        })

        return result

    require(
        not case.get("impossible"),
        "Impossible fixture decoded"
    )

    require(
        candidate["score"] == oracle["score"],
        "Optimal score differs from oracle"
    )

    require(
        candidate["runner_up_score"]
        == oracle["runner_up_score"],
        "Runner-up score differs from oracle"
    )

    repeated = decode(graph, emissions)

    require(
        candidate == repeated,
        "Nondeterministic tie handling"
    )

    segments = inspect_path(
        graph, candidate["path"], len(words)
    )

    lexical = [
        s for s in segments if s["occurrence"] is not None
    ]

    silence_frames = sum(
        s["end_frame"] - s["start_frame"]
        for s in segments
        if s["phone"] == SILENCE
    )

    selected = [
        next(
            s["alternative"] for s in lexical
            if s["occurrence"] == i
        )
        for i in range(len(words))
    ]

    if case.get("expected_phones") is not None:
        require(
            [s["phone"] for s in lexical]
            == case["expected_phones"],
            "Unexpected lexical phone path"
        )

    if case.get("expected_silence") is not None:
        require(
            silence_frames == case["expected_silence"],
            "Silence occupancy mismatch"
        )

    if case.get("expected_alternatives") is not None:
        require(
            selected == case["expected_alternatives"],
            "Wrong pronunciation branch"
        )

    if case.get("expected_durations") is not None:
        require(
            [
                s["end_frame"] - s["start_frame"]
                for s in lexical
            ] == case["expected_durations"],
            "Incorrect lexical durations"
        )

    single = all(len(word) == 1 for word in words)

    no_silence = all(
        SILENCE not in frame for frame in emissions
    )

    linear_match = None

    if single and no_silence:
        phones = [
            p for word in words for p in word[0]
        ]

        baseline = linear_baseline(phones, emissions)

        require(
            baseline == candidate["score"],
            "Linear objective equivalence failed"
        )

        linear_match = True

    result.update({
        "passed": True,
        "score": candidate["score"],
        "runner_up_score": candidate["runner_up_score"],
        "score_margin": candidate["score_margin"],
        "oracle_optimal_path_count":
            oracle["optimal_path_count"],
        "oracle_feasible_paths": oracle["feasible_paths"],
        "silence_frames": silence_frames,
        "selected_alternatives": selected,
        "segments": segments,
        "linear_objective_match": linear_match,
        "deterministic": True,
        "complete_frame_accounting": True
    })

    return result


def named_fixtures():
    cases = [
        fixture(
            "linear_single_pronunciation",
            [[["aa", "b"]]],
            ["aa", "aa", "b"],
            silence_allowed=False,
            expected_phones=["aa", "b"],
            expected_durations=[2, 1]
        ),
        fixture(
            "alternative_second_selected",
            [[["dh", "ah"], ["dh", "iy"]]],
            ["dh", "iy", "iy"],
            expected_alternatives=[1],
            expected_phones=["dh", "iy"]
        ),
        fixture(
            "alternative_first_selected",
            [[["dh", "ah"], ["dh", "iy"]]],
            ["dh", "ah", "ah"],
            expected_alternatives=[0]
        ),
        fixture(
            "unequal_length_alternatives",
            [[["k", "l"], ["k", "ah", "l"]]],
            ["k", "ah", "ah", "l"],
            expected_alternatives=[1],
            expected_durations=[1, 2, 1]
        ),
        fixture(
            "sustained_vowel",
            [[["aa", "b"]]],
            ["aa"] * 7 + ["b"],
            expected_durations=[7, 1]
        ),
        fixture(
            "leading_silence",
            [[["aa", "b"]]],
            ["sp", "sp", "aa", "b"],
            expected_silence=2
        ),
        fixture(
            "internal_silence",
            [[["aa"]], [["b"]]],
            ["aa", "sp", "sp", "b"],
            expected_silence=2
        ),
        fixture(
            "trailing_silence",
            [[["aa", "b"]]],
            ["aa", "b", "sp", "sp"],
            expected_silence=2
        ),
        fixture(
            "no_silence_required",
            [[["aa"]], [["b"]]],
            ["aa", "b"],
            expected_silence=0
        ),
        fixture(
            "repeated_phones",
            [[["aa", "aa"]]],
            ["aa", "aa"],
            expected_phones=["aa", "aa"],
            expected_durations=[1, 1],
            silence_allowed=False
        ),
        fixture(
            "repeated_words",
            [[["g", "ow"]], [["g", "ow"]]],
            ["g", "ow", "g", "ow"],
            expected_phones=["g", "ow", "g", "ow"],
            expected_durations=[1, 1, 1, 1]
        ),
        fixture(
            "insufficient_frames",
            [[["aa", "b", "k"]]],
            ["aa", "b"],
            impossible=True
        )
    ]

    cases.append({
        "name": "exact_pronunciation_tie",
        "words": [[["ah"], ["iy"]]],
        "emissions": [{"ah": 0, "iy": 0}],
        "impossible": False
    })

    cases.append({
        "name": "no_finite_emission_path",
        "words": [[["aa", "b"]]],
        "emissions": [{"aa": 0}, {"aa": 0}],
        "impossible": True
    })

    return cases


def randomized_fixtures(count=100):
    rng = random.Random(20261129)
    alphabet = ["aa", "b", "iy"]

    for index in range(count):
        words = []

        for _ in range(rng.randint(1, 3)):
            alternatives = []

            for _ in range(rng.randint(1, 2)):
                pronunciation = [
                    rng.choice(alphabet)
                    for _ in range(rng.randint(1, 2))
                ]

                if pronunciation not in alternatives:
                    alternatives.append(pronunciation)

            words.append(alternatives)

        frames = [
            {
                phone: rng.randint(-5, 0)
                for phone in alphabet + [SILENCE]
            }
            for _ in range(rng.randint(1, 7))
        ]

        # Determine expected feasibility independently,
        # using minimum mandatory lexical occupancy.
        minimum = sum(
            min(map(len, alternatives))
            for alternatives in words
        )

        yield {
            "name": f"seeded_random_{index:03d}",
            "words": words,
            "emissions": frames,
            "impossible": len(frames) < minimum
        }


def main():
    started = time.perf_counter()
    results = []
    failures = []

    cases = named_fixtures() + list(randomized_fixtures())

    for case in cases:
        try:
            row = run_fixture(case)

            if case["name"] == "exact_pronunciation_tie":
                require(
                    row["score_margin"] == 0,
                    "Tie not exposed by score margin"
                )

                require(
                    row["oracle_optimal_path_count"] == 2,
                    "Incorrect oracle ambiguity count"
                )

        except Exception as exc:
            row = {
                "name": case["name"],
                "passed": False,
                "error": str(exc)
            }

            failures.append(row)

        results.append(row)

        print(
            case["name"],
            "PASS" if row["passed"] else "FAIL",
            flush=True
        )

        save("results.json", {
            "experiment": "GNB-SING-11B-PREP-06",
            "completed_fixtures": len(results),
            "fixtures": results,
            "failures": failures,
            "complete": False
        })

    report = {
        "experiment": "GNB-SING-11B-PREP-06",
        "revision": 1,
        "complete": True,
        "fixtures_total": len(cases),
        "fixtures_passed": sum(
            row["passed"] for row in results
        ),
        "fixtures_failed": len(failures),
        "named_fixtures": 14,
        "randomized_fixtures": 100,
        "random_seed": 20261129,
        "linear_objective_matches": sum(
            row.get("linear_objective_match") is True
            for row in results
        ),
        "impossible_alignment_matches": sum(
            row.get("explicit_impossible_alignment") is True
            for row in results
        ),
        "controlled_decoder_qualification_passed":
            not failures,
        "objective":
            "Additive synthetic frame score; mandatory lexical occupancy; optional explicit silence; self and forward transitions",
        "oracle":
            "Independent lexical alternatives, silence placements and positive duration compositions",
        "upstream_sofa_parity_established": False,
        "natural_audio_accuracy_established": False,
        "calibrated_confidence_established": False,
        "production_scalability_established": False,
        "audio_inference": False,
        "gpu_used": False,
        "production_changes": False,
        "protected_holdouts_accessed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "python": sys.version,
        "ai_assistance": "ChatGPT",
        "fixtures": results,
        "failures": failures
    }

    save("results.json", report)

    save("status.json", {
        "scientific_status":
            "failed" if failures else "executed"
    })

    print(json.dumps({
        key: value
        for key, value in report.items()
        if key not in {"fixtures", "failures"}
    }, indent=2), flush=True)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
