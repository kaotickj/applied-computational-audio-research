#!/usr/bin/env python3
"""
GNB-SING-11B-PREP-08.
AI assistance: ChatGPT.

Replay previously captured SOFA emissions.

No model loading, new acoustic inference, downloads,
source separation or natural recording access.

Resource locations are supplied through command-line
arguments or the existing experiment journal registry.
"""

import argparse
import ast
import hashlib
import importlib.util
import itertools
import json
import math
import sys
import time
import traceback
import wave

from pathlib import Path

OUT = Path.cwd()

COMPACT_SHA = (
    "555973f5ef0989cccc36bb443adb2a8"
    "def9d0ff00aba5fb258685b3b39a09469"
)

BASELINE_SHA = (
    "6459f004b4e95398171c971dd67977449"
    "519d9984e3c82dcabfc1eb17a0a0290"
)

INVENTORY_SHA = (
    "46bfa9047608150579d92dc9690340a12285d9f2b937fd8c71a7d3f0511c18a0"
)

VOCAB_SHA = (
    "f2f255a1d945c51b4c798041f145f75b"
    "4554b30507b29fd0cb68954789ee3164"
)

ACTIVITY_SOURCE_SHA = (
    "4764ef6235116e64785a0ea6f95b5a79"
    "348d8715fb110ee80f8ec69ea959f6de"
)

INPUTS_SHA = (
    "667ac926590f70f916425c1341c7f7f"
    "3158970384f221fc59faa718ab8ec6db0"
)

PHONES = set(
    "aa ae ah ao aw ay b ch d dh eh er ey f g "
    "hh ih iy jh k l m n ng ow oy p r s sh "
    "t th uh uw v w y z zh".split()
)

DT = 0.0029024943310657597


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def verified(path, expected):
    require(
        path.is_file(),
        "Required resource unavailable"
    )

    actual = sha(path)

    require(
        actual == expected,
        f"Resource checksum mismatch: {path.name}; "
        f"expected={expected}; actual={actual}"
    )

    return path


def read(path):
    return json.loads(path.read_text())


def save(name, data):
    path = OUT / name
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    temp.replace(path)


def load_module(name, path, expected):
    verified(path, expected)

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def journal(root, experiment, revision, commit):
    key = (
        f"broadcast-station--{experiment}--{revision}"
    )

    directory = (
        root / "experiment-journals" / key
    )

    receipt = read(
        directory / "finalization.json"
    )

    require(
        receipt["academic"] == "verified"
        and receipt["commit"] == commit
        and receipt["outcome"] == "executed",
        "Unexpected parent receipt"
    )

    registration = read(
        directory / "registration.json"
    )

    return (
        directory,
        Path(registration["evidence_root"])
    )


def extract_activity(path, np):
    verified(path, ACTIVITY_SOURCE_SHA)

    tree = ast.parse(path.read_text())

    functions = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "activity_contribution"
    ]

    require(
        len(functions) == 1,
        "Frozen activity function unavailable"
    )

    namespace = {
        "np": np,
        "wave": wave,
        "require": require
    }

    exec(
        compile(
            ast.Module(
                body=functions,
                type_ignores=[]
            ),
            "<verified-frozen-activity>",
            "exec"
        ),
        namespace
    )

    return namespace["activity_contribution"]


def adapt_logits(raw, vocab, np):
    """
    Normalize all 40 acoustic emission classes.

    Explicitly map acoustic SP to graph label sp.
    CTC logits and boundary logits remain separate.
    """

    require(
        raw.ndim == 2
        and raw.shape[1] == 40,
        "Unexpected acoustic emission dimensions"
    )

    require(
        np.isfinite(raw).all(),
        "Nonfinite acoustic logits"
    )

    matrix = raw.astype(
        np.float64, copy=True
    )

    matrix -= matrix.max(
        axis=1, keepdims=True
    )

    matrix -= np.log(
        np.exp(matrix).sum(
            axis=1, keepdims=True
        )
    )

    require(
        np.allclose(
            np.exp(matrix).sum(axis=1),
            1.0,
            atol=1e-12,
            rtol=1e-12
        ),
        "Log-softmax normalization failed"
    )

    labels = {"sp": vocab["SP"]}

    labels.update({
        phone: vocab[phone]
        for phone in sorted(PHONES)
    })

    return matrix, labels


def independent_optimum(scores, np):
    """
    Independent segmental objective.

    Explicit lexical aa and iy are mandatory.
    Leading, internal and trailing SP are optional.

    Uses prefix sums and running maxima rather than
    graph state transitions or graph backpointers.
    """

    T = len(scores)

    prefix = np.vstack([
        np.zeros(3),
        np.cumsum(scores, axis=0)
    ])

    best = float("-inf")

    for leading, middle, trailing in itertools.product(
        (False, True), repeat=3
    ):
        states = (
            ([0] if leading else [])
            + [1]
            + ([0] if middle else [])
            + [2]
            + ([0] if trailing else [])
        )

        previous = np.full(T + 1, -np.inf)
        previous[0] = 0.0

        for state in states:
            current = np.full(T + 1, -np.inf)

            maximum = float("-inf")

            for stop in range(1, T + 1):
                start = stop - 1

                maximum = max(
                    maximum,
                    previous[start]
                    - prefix[start, state]
                )

                current[stop] = (
                    prefix[stop, state] + maximum
                )

            previous = current

        best = max(best, float(previous[T]))

    return best


def occupancy(segments):
    lexical = [
        s for s in segments
        if s["occurrence"] is not None
    ]

    require(
        len(lexical) == 2,
        "Unexpected lexical occurrence count"
    )

    total = segments[-1]["end_frame"]

    leading = lexical[0]["start_frame"]

    internal = (
        lexical[1]["start_frame"]
        - lexical[0]["end_frame"]
    )

    trailing = total - lexical[1]["end_frame"]

    lexical_frames = sum(
        s["end_frame"] - s["start_frame"]
        for s in lexical
    )

    require(
        leading + internal + trailing
        + lexical_frames == total,
        "Incomplete silence and lexical accounting"
    )

    return {
        "leading_sp_frames": leading,
        "internal_sp_frames": internal,
        "trailing_sp_frames": trailing,
        "total_sp_frames":
            leading + internal + trailing,
        "lexical_frames": lexical_frames,
        "complete_silence_collapse":
            leading + internal + trailing == 0
    }


def evaluate(
    compact,
    baseline,
    graph,
    scores,
    np
):
    emissions = [
        {
            "sp": float(row[0]),
            "aa": float(row[1]),
            "iy": float(row[2])
        }
        for row in scores
    ]

    candidate = compact.decode_compact(
        graph, emissions
    )

    require(
        candidate is not None,
        "Graph decode returned no feasible path"
    )

    expected = independent_optimum(
        scores, np
    )

    error = abs(
        candidate["score"] - expected
    )

    # Different accumulation orders can produce
    # small floating-point differences.
    require(
        math.isclose(
            candidate["score"],
            expected,
            rel_tol=1e-9,
            abs_tol=1e-6
        ),
        "Graph score differs from independent optimum"
    )

    segments = baseline.inspect_path(
        graph,
        candidate["path"],
        2
    )

    observed = occupancy(segments)

    lexical = [
        s for s in segments
        if s["occurrence"] is not None
    ]

    require(
        [s["phone"] for s in lexical]
        == ["aa", "iy"],
        "Lexical identity mismatch"
    )

    if candidate["runner_up_path"] is not None:
        runner = candidate["runner_up_path"]

        require(
            runner != candidate["path"],
            "Runner-up duplicates optimal path"
        )

        baseline.inspect_path(graph, runner, 2)

        score = sum(
            emissions[i][
                graph["states"][sid]["phone"]
            ]
            for i, sid in enumerate(runner)
        )

        require(
            math.isclose(
                score,
                candidate["runner_up_score"],
                rel_tol=1e-9,
                abs_tol=1e-6
            ),
            "Runner-up score reconstruction failed"
        )

    observed.update({
        "optimal_score_match": True,
        "optimal_score_error": error,
        "score_margin": candidate["score_margin"],
        "lexical_intervals_frames": [
            [
                s["start_frame"],
                s["end_frame"]
            ]
            for s in lexical
        ]
    })

    return observed


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--research-root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--vocab",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    started = time.perf_counter()

    report = {
        "experiment": "GNB-SING-11B-PREP-08",
        "revision": 3,
        "complete": False,
        "new_inference": False,
        "model_loaded": False,
        "gpu_used": False,
        "production_changes": False,
        "protected_holdouts_accessed": False,
        "activity_parameters_frozen": True,
        "frame_period_seconds": DT,
        "natural_song_adapter_qualified": False,
        "upstream_sofa_parity_established": False,
        "fixtures": [],
        "ai_assistance": "ChatGPT"
    }

    save("results.json", report)

    try:
        import numpy as np
        import yaml

        report["runtime"] = {
            "python": sys.version,
            "numpy": np.__version__,
            "yaml": yaml.__version__
        }

        compact = load_module(
            "compact_decoder",
            OUT / "compact.py",
            COMPACT_SHA
        )

        baseline = load_module(
            "baseline_decoder",
            OUT / "baseline.py",
            BASELINE_SHA
        )

        vocab = yaml.safe_load(
            verified(
                args.vocab,
                VOCAB_SHA
            ).read_text()
        )

        require(
            vocab["SP"] == 0,
            "Acoustic silence index mismatch"
        )

        require(
            vocab["<vocab_size>"] == 40,
            "Acoustic vocabulary size mismatch"
        )

        ids = [vocab["SP"]] + [
            vocab[phone]
            for phone in sorted(PHONES)
        ]

        require(
            sorted(ids) == list(range(40)),
            "Incomplete or duplicated phoneme IDs"
        )

        _, source = journal(
            args.research_root,
            "GNB-SING-10B",
            1,
            "ba240bab4b4ef7e62add2102fac473b29159afaa"
        )

        j10a, fixtures_source = journal(
            args.research_root,
            "GNB-SING-10A",
            2,
            "1fb383de653ada117a29a3f0e3cc0303d3b3ce5b"
        )

        j09, _ = journal(
            args.research_root,
            "GNB-SING-09",
            1,
            "a14d44d45e07deb68edb6692faf4b96c24d17741"
        )

        activity_function = extract_activity(
            j09 / "package/reproduce.py",
            np
        )

        inventory = read(verified(
            source / "emission-inventory.json",
            INVENTORY_SHA
        ))

        inputs = read(verified(
            j10a / "package/inputs.json",
            INPUTS_SHA
        ))

        input_index = {
            row["fixture"]: row
            for row in inputs
        }

        require(
            len(inventory) == 94
            and len(input_index) == 94,
            "Incomplete development cohort"
        )

        require(
            {row["fixture"] for row in inventory}
            == set(input_index),
            "Emission/input identity mismatch"
        )

        graph = baseline.build_graph([
            [["aa"]],
            [["iy"]]
        ])

        adapted = 0

        for index, row in enumerate(
            inventory, start=1
        ):
            name = row["fixture"]
            original = input_index[name]

            require(
                original["phonemes"] == ["aa", "iy"],
                "Unexpected lexical fixture"
            )

            require(
                original["audio_sha256"]
                == row["audio_sha256"],
                "Source identity mismatch"
            )

            path = verified(
                source / "private-emissions"
                / (name + ".npz"),
                row["sha256"]
            )

            with np.load(
                path, allow_pickle=False
            ) as frozen:
                frame = frozen["frame_logits"]
                edge = frozen["edge_logits"]
                ctc = frozen["ctc_logits"]

            T = int(row["frames"])

            require(
                len(frame) == len(edge) == len(ctc) == T,
                "Emission frame count mismatch"
            )

            require(
                np.isfinite(edge).all()
                and np.isfinite(ctc).all(),
                "Nonfinite auxiliary model emissions"
            )

            require(
                math.isclose(
                    row["frame_period_seconds"],
                    DT,
                    rel_tol=1e-12
                ),
                "Unexpected frame clock"
            )

            matrix, labels = adapt_logits(
                frame, vocab, np
            )

            # Select the exact three acoustic classes used
            # in the previous frozen activity experiments.
            selected_ids = [
                labels["sp"],
                labels["aa"],
                labels["iy"]
            ]

            selected = matrix[:, selected_ids]

            # Verify equivalent path-score ordering under
            # previous selected-class normalization.
            original_selected = frame[
                :, selected_ids
            ].astype(np.float64)

            original_selected -= (
                original_selected.max(
                    axis=1, keepdims=True
                )
            )

            original_selected -= np.log(
                np.exp(original_selected).sum(
                    axis=1, keepdims=True
                )
            )

            difference = (
                selected - original_selected
            )

            require(
                np.allclose(
                    difference,
                    difference[:, :1],
                    atol=1e-10,
                    rtol=1e-10
                ),
                "Normalization changes class preferences"
            )

            audio_path = verified(
                fixtures_source / "fixtures"
                / (name + ".wav"),
                original["audio_sha256"]
            )

            with wave.open(
                str(audio_path), "rb"
            ) as audio:
                require(
                    audio.getframerate() == 44100
                    and audio.getnchannels() == 1
                    and audio.getsampwidth() == 2,
                    "Unexpected waveform format"
                )

                samples = audio.getnframes()

            require(
                samples == original["duration_samples"],
                "Source sample count mismatch"
            )

            duration = samples / 44100
            decoded_duration = T * DT

            residual = (
                duration - decoded_duration
            )

            require(
                abs(residual) <= DT + 1e-9,
                "Source/frame clock disagreement"
            )

            activity, scale = activity_function(
                audio_path, T, DT
            )

            require(
                activity.shape == (T, 3)
                and np.isfinite(activity).all(),
                "Frozen activity interface mismatch"
            )

            require(
                np.array_equal(
                    activity[:, 1],
                    activity[:, 2]
                ),
                "Activity is not lexical-class neutral"
            )

            plain = evaluate(
                compact,
                baseline,
                graph,
                selected,
                np
            )

            assisted = evaluate(
                compact,
                baseline,
                graph,
                selected + activity,
                np
            )

            result = {
                "fixture_id": index,
                "frames": T,
                "frame_classes": frame.shape[1],
                "edge_dimensions": list(edge.shape),
                "ctc_dimensions": list(ctc.shape),
                "source_clock_residual_ms":
                    residual * 1000,
                "normalization_equivalence": True,
                "activity_rms_scale": scale,
                "unassisted": plain,
                "activity_assisted": assisted
            }

            report["fixtures"].append(result)
            adapted += 1

            report["adapted_fixtures"] = adapted

            save("results.json", report)

            print(
                f"{index}/94",
                "frames:", T,
                "plain SP:",
                plain["total_sp_frames"],
                "assisted SP:",
                assisted["total_sp_frames"],
                flush=True
            )

        require(
            adapted == 94,
            "Incomplete adapter qualification"
        )

        rows = report["fixtures"]

        report.update({
            "complete": True,
            "adapter_replay_qualification_passed": True,
            "adapted_fixtures": 94,
            "decoder_calls": 188,
            "independent_optimum_matches": 188,
            "acoustic_class_count": 40,
            "lexical_phone_count": 39,
            "silence_index": 0,
            "ctc_used_as_acoustic_silence": False,
            "edge_scores_used": False,
            "unassisted_complete_silence_collapses":
                sum(
                    r["unassisted"][
                        "complete_silence_collapse"
                    ]
                    for r in rows
                ),
            "assisted_complete_silence_collapses":
                sum(
                    r["activity_assisted"][
                        "complete_silence_collapse"
                    ]
                    for r in rows
                ),
            "maximum_clock_residual_ms":
                max(
                    abs(r["source_clock_residual_ms"])
                    for r in rows
                ),
            "maximum_optimum_score_error":
                max(
                    r[variant]["optimal_score_error"]
                    for r in rows
                    for variant in (
                        "unassisted",
                        "activity_assisted"
                    )
                ),
            "elapsed_seconds":
                time.perf_counter() - started,
            "limitations": [
                "Replay of exposed synthetic development evidence.",
                "Only two lexical phoneme identities decoded.",
                "No natural-song waveform conversion qualified.",
                "No model inference or full-song emission capture.",
                "No absolute acoustic timing accuracy established.",
                "Silence collapse remains a diagnostic outcome.",
                "Independent optimum checks best score, not second-best optimality.",
                "No upstream edge-transition objective parity."
            ]
        })

        save("results.json", report)

        save("status.json", {
            "scientific_status": "executed"
        })

        print(json.dumps({
            k: v
            for k, v in report.items()
            if k != "fixtures"
        }, indent=2), flush=True)

    except Exception as exc:
        report["complete"] = False
        report["error_type"] = type(exc).__name__

        # Detailed errors stay private.
        (OUT / "private-errors.log").write_text(
            traceback.format_exc()
        )

        save("results.json", report)

        save("status.json", {
            "scientific_status": "failed"
        })

        raise


if __name__ == "__main__":
    main()
