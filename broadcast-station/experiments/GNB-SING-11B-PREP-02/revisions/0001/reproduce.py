import ast
import json
import hashlib
import traceback
from pathlib import Path
from types import SimpleNamespace

HOME = Path.home()
OUT = Path(__file__).resolve().parent

UPSTREAM = (
    HOME / "AgentShared/research/"
    "gnb-sing-01-r2-f9Sxxdck/upstream-sofa"
)

SOURCE = UPSTREAM / "modules/task/forced_alignment.py"

VOCAB = (
    HOME / "Land of Misfit Models/"
    "SOFA-combined/vocab.yaml"
)

PREVIOUS = (
    HOME / "AgentShared/research/experiment-journals/"
    "broadcast-station--GNB-SING-11B-PREP-01--1"
)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def save(name, value):
    (OUT / name).write_text(
        json.dumps(value, indent=2) + "\n"
    )

results = {
    "experiment": "GNB-SING-11B-PREP-02",
    "audio_processed": False,
    "model_loaded": False,
    "model_inference": False,
    "source_separation": False,
    "tests": [],
    "ai_assistance": "ChatGPT"
}

status = "blocked"

try:
    import numpy as np
    import yaml
    import numba

    assert sha(SOURCE) == (
        "70be01ec99aa99cc080efd4aa3c134be0"
        "ccff85b743705e531db03006f433644"
    )

    assert sha(VOCAB) == (
        "f2f255a1d945c51b4c798041f145f75"
        "b4554b30507b29fd0cb68954789ee3164"
    )

    registration = json.loads(
        (PREVIOUS / "registration.json").read_text()
    )

    previous_evidence = Path(
        registration["evidence_root"]
    )

    fixture_file = previous_evidence / "fixtures.json"

    fixtures = json.loads(fixture_file.read_text())

    assert len(fixtures) == 6

    vocab = yaml.safe_load(VOCAB.read_text())

    results["fixture_sha256"] = sha(fixture_file)
    results["source_sha256"] = sha(SOURCE)
    results["vocabulary_sha256"] = sha(VOCAB)

    results["runtime"] = {
        "numpy": np.__version__,
        "numba": numba.__version__
    }

    tree = ast.parse(SOURCE.read_text())

    functions = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name in {"forward_pass", "_decode"}:
                functions[node.name] = node

    assert set(functions) == {
        "forward_pass", "_decode"
    }

    namespace = {
        "np": np,
        "numba": numba
    }

    # Preserve the upstream implementation and
    # its original numba decorator.

    module = ast.Module(
        body=[
            functions["forward_pass"],
            functions["_decode"]
        ],
        type_ignores=[]
    )

    exec(
        compile(
            module,
            "<pinned-sofa-decoder>",
            "exec"
        ),
        namespace
    )

    decode = namespace["_decode"]

    context = SimpleNamespace(
        vocab=vocab,
        inference_mode="force"
    )

    for fixture in fixtures:

        test = {
            "name": fixture["name"],
            "sequence": fixture["sequence"],
            "expected_occupancy": fixture["occupancy"],
            "word_mapping": fixture["word_mapping"]
        }

        try:
            ids = np.array([
                vocab[p] for p in fixture["sequence"]
            ], dtype=np.int64)

            occupancy = np.array(
                fixture["occupancy"], dtype=np.int64
            )

            expected_states = np.repeat(
                np.arange(len(ids)),
                occupancy
            )

            frames = ids[expected_states]

            T = len(frames)

            probabilities = np.full(
                (T,40),
                0.001 / 39,
                dtype=np.float32
            )

            probabilities[
                np.arange(T), frames
            ] = 0.999

            # Correct one-dimensional edge contract.

            edge = np.full(
                T, 0.01, dtype=np.float32
            )

            boundaries = np.cumsum(occupancy)[:-1]

            for b in boundaries:
                if 0 < b < T:
                    edge[b] = 0.99

            states, starts, confidence = decode(
                context,
                ids,
                np.log(probabilities),
                edge
            )

            states = np.asarray(states)
            starts = np.asarray(starts)

            assert states.ndim == starts.ndim == 1
            assert len(states) == len(starts)
            assert len(states) > 0

            assert np.all(states >= 0)
            assert np.all(states < len(ids))
            assert np.all(np.diff(states) > 0)
            assert np.all(np.diff(starts) > 0)
            assert starts[0] == 0
            assert starts[-1] < T

            ends = np.r_[starts[1:], T]

            expected_lexical = [
                i for i, value in enumerate(ids)
                if value != 0
            ]

            observed_lexical = [
                int(i) for i in states
                if ids[i] != 0
            ]

            expected_starts = np.r_[
                0, np.cumsum(occupancy)[:-1]
            ]

            expected_ends = np.cumsum(occupancy)

            intervals = []

            for s, start, end in zip(
                states, starts, ends
            ):
                s = int(s)
                start = int(start)
                end = int(end)

                intervals.append({
                    "occurrence_index": s,
                    "phone": fixture["sequence"][s],
                    "word_occurrence": (
                        fixture["word_mapping"][s]
                    ),
                    "start_frame": start,
                    "end_frame": end,
                    "start_delta_frames": (
                        start - int(expected_starts[s])
                    ),
                    "end_delta_frames": (
                        end - int(expected_ends[s])
                    )
                })

            actual_states = np.repeat(
                states, ends - starts
            )

            assert len(actual_states) == T

            lexical_complete = (
                expected_lexical == observed_lexical
            )

            test.update({
                "status": "returned",
                "lexical_occurrences_complete":
                    lexical_complete,
                "expected_lexical_occurrences":
                    expected_lexical,
                "observed_lexical_occurrences":
                    observed_lexical,
                "exact_frame_path_parity": bool(
                    np.array_equal(
                        actual_states, expected_states
                    )
                ),
                "frame_state_agreement": float(
                    np.mean(
                        actual_states == expected_states
                    )
                ),
                "skipped_states": sorted(
                    set(range(len(ids)))
                    - set(states.tolist())
                ),
                "expected_silence_frames": int(
                    np.sum(
                        ids[expected_states] == 0
                    )
                ),
                "actual_silence_frames": int(
                    np.sum(
                        ids[actual_states] == 0
                    )
                ),
                "intervals": intervals
            })

        except Exception as exc:
            test["status"] = "failed"
            test["error_type"] = type(exc).__name__

            with (
                OUT / "private-errors.log"
            ).open("a") as f:
                f.write(traceback.format_exc())

        results["tests"].append(test)

        print(
            fixture["name"],
            test["status"],
            "lexical_complete:",
            test.get("lexical_occurrences_complete"),
            "path_parity:",
            test.get("exact_frame_path_parity"),
            flush=True
        )

    results["returned_cases"] = sum(
        t["status"] == "returned"
        for t in results["tests"]
    )

    results["lexically_complete_cases"] = sum(
        t.get("lexical_occurrences_complete", False)
        for t in results["tests"]
    )

    results["exact_path_parity_cases"] = sum(
        t.get("exact_frame_path_parity", False)
        for t in results["tests"]
    )

    results["fixture_count"] = len(fixtures)

    results["limitations"] = [
        "Controlled emissions, not natural singing.",
        "Only six frozen fixtures.",
        "No actual acoustic model qualification.",
        "English pronunciation dictionary unresolved.",
        "Natural word mapping remains unqualified."
    ]

    status = (
        "executed"
        if results["returned_cases"] == len(fixtures)
        else "incomplete"
    )

except Exception as exc:
    results["fatal_error_type"] = type(exc).__name__

    with (OUT / "private-errors.log").open("a") as f:
        f.write(traceback.format_exc())

finally:
    results["scientific_status"] = status

    save("results.json", results)

    save("status.json", {
        "scientific_status": status
    })

    print("\n=== CORRECTED QUALIFICATION RESULTS ===")
    print(json.dumps(results, indent=2))

