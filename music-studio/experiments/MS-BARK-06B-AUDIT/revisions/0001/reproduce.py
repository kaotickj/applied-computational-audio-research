import os
import re
import json
import hashlib

from pathlib import Path
from collections import Counter

OUT = Path(__file__).resolve().parent
OLD = Path(os.environ["OLD"])

PRIVATE = OLD / "private-recognition"

SPEC = json.loads(
    (OUT / "spec.json").read_text()
)

CONTEXT = SPEC["public_context"]

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def save(name, data):
    path = OUT / name
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    tmp.replace(path)

def normalize(text):
    return re.findall(
        r"[a-z0-9]+(?:'[a-z0-9]+)*",
        text.lower().replace("’", "'")
    )

def align(reference, hypothesis):
    n = len(reference)
    m = len(hypothesis)

    d = [
        [0] * (m + 1)
        for _ in range(n + 1)
    ]

    parents = [
        [[] for _ in range(m + 1)]
        for _ in range(n + 1)
    ]

    for i in range(n + 1):
        for j in range(m + 1):

            if i == j == 0:
                continue

            options = []

            if i and j:
                match = (
                    reference[i-1]
                    == hypothesis[j-1]
                )

                options.append((
                    d[i-1][j-1] + int(not match),
                    i-1,
                    j-1,
                    "match" if match else "substitution"
                ))

            if i:
                options.append((
                    d[i-1][j] + 1,
                    i-1,
                    j,
                    "deletion"
                ))

            if j:
                options.append((
                    d[i][j-1] + 1,
                    i,
                    j-1,
                    "insertion"
                ))

            best = min(x[0] for x in options)

            d[i][j] = best

            parents[i][j] = [
                x[1:] for x in options
                if x[0] == best
            ]

    # Reproduce original deterministic tie order.
    chosen = []
    i, j = n, m

    while i or j:

        pi, pj, operation = parents[i][j][0]

        chosen.append({
            "operation": operation,
            "reference_position": (
                i if operation != "insertion"
                else None
            ),
            "hypothesis_position": (
                j if operation != "deletion"
                else None
            )
        })

        i, j = pi, pj

    chosen.reverse()

    counts = Counter(
        row["operation"] for row in chosen
    )

    # Traverse all nodes reachable on any
    # globally optimal alignment.
    possible = [
        set() for _ in reference
    ]

    todo = [(n, m)]
    visited = set()

    while todo:

        i, j = todo.pop()

        if (i, j) in visited:
            continue

        visited.add((i, j))

        for pi, pj, op in parents[i][j]:

            if op != "insertion":
                possible[i-1].add(op)

            todo.append((pi, pj))

    # Count optimal paths without enumerating
    # every complete alignment.
    ways = [
        [0] * (m + 1)
        for _ in range(n + 1)
    ]

    ways[0][0] = 1

    for i in range(n + 1):
        for j in range(m + 1):

            if i == j == 0:
                continue

            ways[i][j] = sum(
                ways[pi][pj]
                for pi, pj, _ in parents[i][j]
            )

    occurrence_status = [
        {
            "position": i + 1,
            "possible_operations": sorted(options),
            "certain_match": options == {"match"},
            "certain_deletion": (
                options == {"deletion"}
            ),
            "certain_substitution": (
                options == {"substitution"}
            ),
            "ambiguous": len(options) > 1
        }
        for i, options in enumerate(possible)
    ]

    return {
        "edit_distance": d[n][m],
        "substitutions": counts["substitution"],
        "deletions": counts["deletion"],
        "insertions": counts["insertion"],
        "optimal_path_count": ways[n][m],
        "occurrences": occurrence_status,
        "deterministic_alignment": chosen
    }

def audit():

    prior_path = OLD / "results.json"

    assert digest(prior_path) == (
        CONTEXT["recognition_results_sha256"]
    )

    prior = json.loads(prior_path.read_text())

    assert prior["status"] == "executed"
    assert prior["recognition_runs"] == 18

    index = PRIVATE / "recognition-index.json"

    assert digest(index) == (
        CONTEXT["frozen_recognition_index_sha256"]
    )

    frozen = json.loads(index.read_text())

    assert len(frozen) == 18

    complete = json.loads(
        (
            PRIVATE
            / "recognition-complete.json"
        ).read_text()
    )

    assert complete["completed"] == 18
    assert complete["index_sha256"] == digest(index)

    reference = normalize(
        "I left my troubles by the river, "
        "let the midnight carry them away."
    )

    assert len(reference) == 13

    previous = {
        (r["id"], r["engine"]): r
        for r in prior["conditions"]
    }

    assert len(previous) == 18

    rows = []
    transcripts = {}

    for entry in frozen:

        key = (entry["id"], entry["engine"])

        assert key not in transcripts

        original = previous[key]

        path = PRIVATE / (
            f'{entry["id"]}-{entry["engine"]}.json'
        )

        assert digest(path) == (
            entry["raw_result_sha256"]
        )

        assert digest(path) == (
            original["raw_result_sha256"]
        )

        raw = json.loads(path.read_text())

        assert raw["model"] == entry["model"]
        assert raw["bound_backend"] == "Vulkan0"

        hypothesis = normalize(raw["text"])

        transcripts[key] = hypothesis

        result = align(reference, hypothesis)

        for metric in (
            "edit_distance",
            "substitutions",
            "deletions",
            "insertions"
        ):
            assert result[metric] == original[metric], (
                key, metric
            )

        assert len(hypothesis) == (
            original["recognized_words"]
        )

        prefix_length = 0

        for a, b in zip(reference, hypothesis):

            if a != b:
                break

            prefix_length += 1

        suffix_length = 0

        for a, b in zip(
            reversed(reference),
            reversed(hypothesis)
        ):

            if a != b:
                break

            suffix_length += 1

        rows.append({
            "id": entry["id"],
            "engine": entry["engine"],
            "seed": entry["seed"],
            "recognized_words": len(hypothesis),
            "raw_result_sha256": digest(path),
            "wer": result["edit_distance"] / 13,
            "exact_prefix_words": prefix_length,
            "exact_suffix_words": suffix_length,
            "exact_first_phrase": (
                hypothesis == reference[:7]
            ),
            "exact_second_phrase": (
                hypothesis == reference[7:]
            ),
            **result
        })

    assert set(transcripts) == set(previous)

    groups = []

    for configuration in ("default", "preferred"):

        subset = [
            row for row in rows
            if row["id"].startswith(
                configuration + "-"
            )
        ]

        assert len(subset) == 9

        positions = []

        for position in range(13):

            occurrences = [
                r["occurrences"][position]
                for r in subset
            ]

            positions.append({
                "position": position + 1,
                "certain_matches": sum(
                    x["certain_match"]
                    for x in occurrences
                ),
                "possible_matches": sum(
                    "match" in x["possible_operations"]
                    for x in occurrences
                ),
                "certain_deletions": sum(
                    x["certain_deletion"]
                    for x in occurrences
                ),
                "possible_deletions": sum(
                    "deletion" in x["possible_operations"]
                    for x in occurrences
                ),
                "ambiguous_alignments": sum(
                    x["ambiguous"]
                    for x in occurrences
                )
            })

        groups.append({
            "configuration": configuration,
            "recognition_results": len(subset),
            "positions": positions,
            "exact_first_phrase_count": sum(
                r["exact_first_phrase"]
                for r in subset
            ),
            "exact_second_phrase_count": sum(
                r["exact_second_phrase"]
                for r in subset
            )
        })

    unanimous = []

    for label in sorted({
        row["id"] for row in rows
    }):

        hypotheses = [
            transcripts[(label, engine)]
            for engine in ("qwen", "cohere", "canary")
        ]

        agreement = (
            hypotheses[0]
            == hypotheses[1]
            == hypotheses[2]
        )

        unanimous.append({
            "id": label,
            "unanimous": agreement,
            "unanimous_exact_first_phrase": (
                agreement
                and hypotheses[0] == reference[:7]
            ),
            "unanimous_exact_second_phrase": (
                agreement
                and hypotheses[0] == reference[7:]
            )
        })

    return {
        "experiment": "MS-BARK-06B-AUDIT",
        "revision": 1,
        "status": "executed",
        "verified_transcripts": len(rows),
        "original_error_counts_reproduced": len(rows),
        "new_recognition_runs": 0,
        "new_generations": 0,
        "reference_word_count": 13,
        "first_phrase_positions": [1, 7],
        "second_phrase_positions": [8, 13],
        "multiple_optimal_alignments": sum(
            r["optimal_path_count"] > 1
            for r in rows
        ),
        "conditions": rows,
        "configuration_summaries": groups,
        "unanimous_phrase_results": unanimous,
        "interpretation": (
            "Occurrence-level intended-lyric "
            "adherence diagnostics. Recognition "
            "omissions are not necessarily "
            "generation omissions."
        )
    }

try:
    results = audit()

    save("results.json", results)

    save("status.json", {
        "scientific_status": "executed"
    })

except BaseException:

    save("results.json", {
        "experiment": "MS-BARK-06B-AUDIT",
        "revision": 1,
        "status": "incomplete",
        "new_recognition_runs": 0,
        "new_generations": 0
    })

    save("status.json", {
        "scientific_status": "incomplete"
    })

    raise
