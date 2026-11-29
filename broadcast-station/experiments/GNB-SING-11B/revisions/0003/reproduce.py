#!/usr/bin/env python3
"""
GNB-SING-11B revision 2.

Natural known-text A/B/C/D graph alignment.

Reuse qualified acoustic emissions, pronunciation
alternatives, activity scoring and compact decoder.

AI assistance: ChatGPT.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import resource
import sys
import time
import traceback

from pathlib import Path

import numpy as np
import yaml

OUT = Path.cwd()

DT = 0.0029024943310657597

DIGESTS = {
    "compact":
        "555973f5ef0989cccc36bb443adb2a8def9d0ff00aba5fb258685b3b39a09469",
    "baseline":
        "6459f004b4e95398171c971dd67977449519d9984e3c82dcabfc1eb17a0a0290",
    "adapter":
        "802dc384edd6db6c2b00335afddac841d64e7aff45761c27642e797a4d8b3baa",
    "capture":
        "b43c63a2ab14f69559b47675036f4d7def5bca119b36cbd841b57f2883332221",
    "graphs":
        "37494b012bdb900b5ad8e42a0a72114094c6a053f37adee6678f9641e4e304ca",
    "activity":
        "4764ef6235116e64785a0ea6f95b5a79348d8715fb110ee80f8ec69ea959f6de",
    "vocab":
        "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
}

EXPECTED_WORDS = [242, 190, 189, 179, 166, 159]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(path, expected):
    path = Path(path)

    require(
        re.fullmatch(r"[0-9a-f]{64}", expected),
        "Malformed expected SHA256"
    )

    require(
        path.is_file(),
        f"Missing resource: {path}"
    )

    actual = sha(path)

    require(
        actual == expected,
        f"Checksum mismatch: {path}; "
        f"expected={expected}; actual={actual}"
    )

    return path


def read(path):
    return json.loads(Path(path).read_text())


def save(name, data):
    path = OUT / name
    tmp = path.with_suffix(".tmp")

    with tmp.open("w") as f:
        json.dump(
            data, f, indent=2,
            allow_nan=False,
            sort_keys=True
        )

        f.write("\n")
        f.flush()
        os.fsync(f.fileno())

    tmp.replace(path)


def load_module(name):
    path = verified(
        OUT / f"{name}.py",
        DIGESTS[name]
    )

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def parent(root, experiment, revision, commit):
    j = (
        root / "experiment-journals"
        / f"broadcast-station--{experiment}--{revision}"
    )

    receipt = read(j / "finalization.json")

    require(
        receipt["commit"] == commit
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        f"Parent receipt mismatch: {experiment}"
    )

    return (
        j,
        Path(read(
            j / "registration.json"
        )["evidence_root"])
    )


def walk(value):
    if isinstance(value, dict):
        yield value

        for item in value.values():
            yield from walk(item)

    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def parse_alternative(value, phones):
    if isinstance(value, dict):
        for key in (
            "phones",
            "phonemes",
            "sofa_phones",
            "pronunciation"
        ):
            if key in value:
                return parse_alternative(
                    value[key], phones
                )

        raise RuntimeError(
            "Unsupported pronunciation alternative schema"
        )

    require(
        isinstance(value, list)
        and bool(value)
        and all(isinstance(p, str) for p in value),
        "Invalid pronunciation alternative"
    )

    normalized = [
        re.sub(r"[012]$", "", p.lower())
        for p in value
    ]

    require(
        all(p in phones for p in normalized),
        "Unmapped pronunciation phoneme"
    )

    return normalized


def parse_words(document, rid, count, phones):
    candidates = [
        row for row in walk(document)
        if row.get("recording_id") == rid
        and isinstance(row.get("occurrences"), list)
    ]

    require(
        len(candidates) == 1,
        f"Ambiguous private graph record: {rid}"
    )

    record = candidates[0]
    occurrences = record["occurrences"]

    require(
        len(occurrences) == count,
        f"Word occurrence count mismatch: {rid}"
    )

    words = []

    for ordinal, occurrence in enumerate(occurrences):
        require(
            isinstance(occurrence, dict),
            "Invalid lexical occurrence record"
        )

        alternatives = None

        for key in (
            "alternatives",
            "pronunciations",
            "pronunciation_candidates",
            "candidates"
        ):
            if key in occurrence:
                alternatives = occurrence[key]
                break

        require(
            isinstance(alternatives, list)
            and bool(alternatives),
            f"Missing pronunciation alternatives: "
            f"{rid} occurrence {ordinal}"
        )

        parsed = [
            parse_alternative(value, phones)
            for value in alternatives
        ]

        words.append(parsed)

    return words


def load_emissions(item, adapter, vocab):
    path = verified(
        item["emission_path"],
        item["emission_sha256"]
    )

    with np.load(path, allow_pickle=False) as data:
        raw = data["frame_logits"]

        require(
            raw.shape == (item["frames"], 40),
            "Emission shape mismatch"
        )

        require(
            data["ctc_logits"].shape == raw.shape
            and data["edge_logits"].shape
                == (item["frames"],),
            "Cached auxiliary shape mismatch"
        )

        matrix, labels = adapter.adapt_logits(
            raw, vocab, np
        )

    return matrix, labels



def verify_natural_score(graph, emissions, path, score):
    require(
        len(path) == len(emissions),
        "Traceback frame count mismatch"
    )

    terms = [
        float(frame[graph["states"][state]["phone"]])
        for frame, state in zip(emissions, path)
    ]

    require(
        bool(terms)
        and all(math.isfinite(x) for x in terms)
        and math.isfinite(score),
        "Nonfinite traceback score"
    )

    # Reproduce the decoder's exact accumulation order.
    sequential = terms[0]

    for value in terms[1:]:
        sequential = sequential + value

    builtin = sum(terms)
    precise = math.fsum(terms)

    absolute_sum = math.fsum(
        abs(value) for value in terms
    )

    # Standard sequential floating-point error bound.
    unit_roundoff = sys.float_info.epsilon / 2
    additions = max(0, len(terms) - 1)

    factor = additions * unit_roundoff

    require(
        factor < 1,
        "Invalid numerical error bound"
    )

    gamma = factor / (1 - factor)

    bound = (
        gamma * absolute_sum
        + 2 * math.ulp(precise)
    )

    diagnostic = {
        "frames": len(terms),
        "decoder_score": score,
        "sequential_score": sequential,
        "builtin_sum_score": builtin,
        "high_precision_score": precise,
        "sequential_absolute_error":
            abs(sequential - score),
        "builtin_absolute_error":
            abs(builtin - score),
        "high_precision_absolute_error":
            abs(precise - score),
        "numerical_error_bound": bound,
        "sequential_exact_match":
            sequential == score,
        "high_precision_bound_pass":
            abs(precise - score) <= bound
    }

    return diagnostic


def preserve_raw_result(identity, graph, result):
    folder = OUT / "private-raw-paths"

    folder.mkdir(exist_ok=True)

    path = folder / (identity + ".json")

    require(
        not path.exists(),
        "Raw path destination already exists"
    )

    save(
        str(path.relative_to(OUT)),
        {
            "identity": identity,
            "graph": graph,
            "result": result,
            "validation_pending": True
        }
    )

    return path


def describe_path(
    baseline, compact, graph,
    emissions, count, identity
):
    started = time.perf_counter()

    result = compact.decode_compact(
        graph, emissions
    )

    require(
        result is not None,
        "No feasible natural alignment"
    )

    raw_path = preserve_raw_result(
        identity, graph, result
    )

    # Preserve both scores and numerical diagnostics
    # before asserting any verification outcome.
    best_check = verify_natural_score(
        graph,
        emissions,
        result["path"],
        result["score"]
    )

    runner_up_check = None

    if result["runner_up_path"] is not None:
        runner_up_check = verify_natural_score(
            graph,
            emissions,
            result["runner_up_path"],
            result["runner_up_score"]
        )

    verification = {
        "identity": identity,
        "best": best_check,
        "runner_up": runner_up_check,
        "raw_path_sha256": sha(raw_path)
    }

    save(
        f"private-raw-paths/{identity}-verification.json",
        verification
    )

    print(
        json.dumps(verification, indent=2),
        flush=True
    )

    for check in (
        best_check, runner_up_check
    ):
        if check is None:
            continue

        require(
            check["sequential_exact_match"],
            "Sequential traceback reconstruction mismatch"
        )

        require(
            check["high_precision_bound_pass"],
            "High-precision objective mismatch"
        )

    segments = baseline.inspect_path(
        graph, result["path"], count
    )

    if result["runner_up_path"] is not None:
        require(
            result["runner_up_path"] != result["path"],
            "Runner-up duplicates best path"
        )

        baseline.inspect_path(
            graph,
            result["runner_up_path"],
            count
        )

    words = []

    for occurrence in range(count):
        lexical = [
            row for row in segments
            if row["occurrence"] == occurrence
        ]

        require(
            bool(lexical),
            "Missing mandatory word occurrence"
        )

        words.append({
            "occurrence": occurrence,
            "start_frame": lexical[0]["start_frame"],
            "end_frame": lexical[-1]["end_frame"],
            "alternative": lexical[0]["alternative"],
            "phones": lexical
        })

    require(
        all(
            a["end_frame"] <= b["start_frame"]
            for a, b in zip(words, words[1:])
        ),
        "Overlapping word intervals"
    )

    silence = sum(
        row["end_frame"] - row["start_frame"]
        for row in segments
        if row["phone"] == "sp"
    )

    leading = words[0]["start_frame"]

    trailing = (
        len(emissions)
        - words[-1]["end_frame"]
    )

    durations = np.array([
        (row["end_frame"] - row["start_frame"])
        * DT * 1000
        for row in words
    ])

    public = {
        "word_occurrences": count,
        "complete_occurrence_coverage": True,
        "complete_frame_accounting": True,
        "invalid_intervals": 0,
        "frames": len(emissions),
        "leading_sp_frames": leading,
        "trailing_sp_frames": trailing,
        "internal_sp_frames":
            silence - leading - trailing,
        "total_sp_frames": silence,
        "silence_fraction":
            silence / len(emissions),
        "complete_silence_collapse": silence == 0,
        "lexical_phone_segments": sum(
            row["occurrence"] is not None
            for row in segments
        ),
        "word_duration_ms": {
            "minimum": float(durations.min()),
            "median": float(np.median(durations)),
            "maximum": float(durations.max()),
            "under_50ms": int((durations < 50).sum()),
            "over_2000ms": int((durations > 2000).sum())
        },
        "objective_score": result["score"],
        "runner_up_score": result["runner_up_score"],
        "score_margin": result["score_margin"],
        "decoder_metrics": result["metrics"],
        "numerical_verification": verification,
        "elapsed_seconds":
            time.perf_counter() - started,
        "peak_rss_kib": resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
    }

    private = {
        "words": words,
        "segments": segments,
        "score": result["score"],
        "runner_up_score": result["runner_up_score"]
    }

    return public, private


def compare(left, right):
    a = left["words"]
    b = right["words"]

    require(
        len(a) == len(b),
        "Unmatched word occurrence count"
    )

    output = {
        "matched_words": len(a),
        "pronunciation_agreement": sum(
            x["alternative"] == y["alternative"]
            for x, y in zip(a, b)
        )
    }

    for key in ("start_frame", "end_frame"):
        delta = np.array([
            (y[key] - x[key]) * DT * 1000
            for x, y in zip(a, b)
        ])

        absolute = np.abs(delta)

        output[key] = {
            "mean_signed_difference_ms":
                float(delta.mean()),
            "mean_absolute_difference_ms":
                float(absolute.mean()),
            "median_absolute_difference_ms":
                float(np.median(absolute)),
            "p95_absolute_difference_ms":
                float(np.percentile(absolute, 95)),
            "maximum_absolute_difference_ms":
                float(absolute.max()),
            "within_50ms": int((absolute <= 50).sum()),
            "within_100ms": int((absolute <= 100).sum()),
            "over_250ms": int((absolute > 250).sum())
        }

    phone_deltas = []

    for x, y in zip(a, b):
        if x["alternative"] != y["alternative"]:
            continue

        require(
            len(x["phones"]) == len(y["phones"]),
            "Matched pronunciation length differs"
        )

        for p, q in zip(x["phones"], y["phones"]):
            require(
                p["phone"] == q["phone"],
                "Matched phone identity differs"
            )

            phone_deltas.extend([
                abs(q["start_frame"] - p["start_frame"])
                * DT * 1000,
                abs(q["end_frame"] - p["end_frame"])
                * DT * 1000
            ])

    output["matched_phone_boundaries"] = len(phone_deltas)

    if phone_deltas:
        values = np.asarray(phone_deltas)

        output["phone_boundary_consistency"] = {
            "mean_absolute_difference_ms":
                float(values.mean()),
            "p95_absolute_difference_ms":
                float(np.percentile(values, 95)),
            "within_50ms":
                int((values <= 50).sum())
        }

    return output


def prepare(root, model):
    jcap, ecap = parent(
        root, "GNB-SING-11B", 1,
        "936497bd1b97583db3d83263fe7f1da7c71c4328"
    )

    jgraph, egraph = parent(
        root, "GNB-SING-11B-PREP-05", 1,
        "5186859603283ccca1dd843ef5d26f24c592318d"
    )

    jactivity, _ = parent(
        root, "GNB-SING-09", 1,
        "a14d44d45e07deb68edb6692faf4b96c24d17741"
    )

    capture = read(verified(
        jcap / "package/results.json",
        DIGESTS["capture"]
    ))

    graphs = read(verified(
        jgraph / "package/results.json",
        DIGESTS["graphs"]
    ))

    require(
        capture["acoustic_capture_passed"]
        and capture["completed_captures"] == 12,
        "Natural acoustic capture unavailable"
    )

    require(
        graphs["graph_construction_verified"]
        and graphs["word_occurrences"] == 1125,
        "Pronunciation graph qualification unavailable"
    )

    baseline = load_module("baseline")
    compact = load_module("compact")
    adapter = load_module("adapter")

    vocab = yaml.safe_load(
        verified(
            model / "vocab.yaml",
            DIGESTS["vocab"]
        ).read_text()
    )

    activity_path = verified(
        jactivity / "package/reproduce.py",
        DIGESTS["activity"]
    )

    activity_function = adapter.extract_activity(
        activity_path, np
    )

    graph_document = read(
        egraph / "private-pronunciation-graphs.json"
    )

    inventory = read(
        ecap / "private-emission-inventory.json"
    )

    index = {
        (row["recording_id"], row["kind"]): row
        for row in inventory
    }

    require(
        len(inventory) == len(index) == 12,
        "Duplicate or incomplete emission inventory"
    )

    assignments = []

    for ordinal, count in enumerate(
        EXPECTED_WORDS, 1
    ):
        rid = f"recording-{ordinal:02d}"

        words = parse_words(
            graph_document, rid,
            count, adapter.PHONES
        )

        graph = baseline.build_graph(words)

        mix = index[(rid, "mix")]
        stem = index[(rid, "stem")]

        require(
            mix["frames"] == stem["frames"],
            "Paired native clock mismatch"
        )

        for row in (mix, stem):
            require(
                Path(row["emission_path"]).is_file()
                and Path(row["audio_path"]).is_file(),
                "Registered cache missing"
            )

            require(
                math.isclose(
                    row["frame_period_seconds"], DT,
                    rel_tol=1e-12
                ),
                "Unexpected native frame period"
            )

        assignments.append({
            "recording_id": rid,
            "words": words,
            "graph": graph,
            "mix": mix,
            "stem": stem
        })

        print(
            rid,
            f"words={count}",
            f"states={len(graph['states'])}",
            f"frames={mix['frames']}",
            flush=True
        )

    return (
        baseline, compact, adapter,
        vocab, activity_function, assignments
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--research-root",
        required=True, type=Path
    )

    parser.add_argument(
        "--model",
        required=True, type=Path
    )

    parser.add_argument(
        "--preflight",
        action="store_true"
    )

    args = parser.parse_args()

    if args.preflight:
        prepare(args.research_root, args.model)
        print("NATURAL ALIGNMENT PREFLIGHT PASSED")
        return

    started = time.perf_counter()
    phase = "preflight"

    report = {
        "experiment": "GNB-SING-11B",
        "revision": 3,
        "stage": "natural-decoding",
        "complete": False,
        "completed_alignments": 0,
        "planned_alignments": 24,
        "accuracy_objective_percent": 98,
        "absolute_timing_validation": False,
        "new_inference": False,
        "new_separation": False,
        "gpu_used": False,
        "protected_holdouts_accessed": False,
        "production_changes": False,
        "ai_assistance": "ChatGPT",
        "recordings": []
    }

    save("results.json", report)

    try:
        (
            baseline, compact, adapter,
            vocab, activity_function, assignments
        ) = prepare(
            args.research_root, args.model
        )

        private_folder = OUT / "private-alignments"
        private_folder.mkdir()

        for item in assignments:
            rid = item["recording_id"]
            graph = item["graph"]
            count = len(item["words"])

            phase = f"{rid}: emission verification"

            mix, labels = load_emissions(
                item["mix"], adapter, vocab
            )

            stem, stem_labels = load_emissions(
                item["stem"], adapter, vocab
            )

            require(
                labels == stem_labels
                and mix.shape == stem.shape,
                "Acoustic label or clock mismatch"
            )

            stem_audio = verified(
                item["stem"]["audio_path"],
                item["stem"]["audio_sha256"]
            )

            activity, scale = activity_function(
                stem_audio, len(stem), DT
            )

            require(
                activity.shape == (len(stem), 3)
                and np.isfinite(activity).all(),
                "Invalid frozen activity contribution"
            )

            require(
                np.array_equal(
                    activity[:, 1], activity[:, 2]
                ),
                "Unexpected lexical activity asymmetry"
            )

            active_labels = sorted({
                state["phone"]
                for state in graph["states"]
            })

            row = {
                "recording_id": rid,
                "word_occurrences": count,
                "graph_states": len(graph["states"]),
                "activity_rms_scale": float(scale),
                "conditions": {},
                "comparisons": {}
            }

            report["recordings"].append(row)

            private = {}

            for name, matrix, assisted in (
                ("A", mix, False),
                ("B", stem, False),
                ("C", mix, True),
                ("D", stem, True)
            ):
                phase = f"{rid}: condition {name}"

                print(
                    phase,
                    "DECODING",
                    flush=True
                )

                emissions = [
                    {
                        label: float(
                            matrix[t, labels[label]]
                            + (
                                activity[t, 0 if label == "sp" else 1]
                                if assisted else 0.0
                            )
                        )
                        for label in active_labels
                    }
                    for t in range(len(matrix))
                ]

                public, alignment = describe_path(
                    baseline, compact, graph,
                    emissions, count,
                    f"{rid}-{name}"
                )

                path = (
                    private_folder / f"{rid}-{name}.json"
                )

                save(
                    str(path.relative_to(OUT)),
                    alignment
                )

                public["private_alignment_sha256"] = sha(path)

                private[name] = alignment
                row["conditions"][name] = public

                report["completed_alignments"] += 1

                save("results.json", report)

                print(
                    f"{rid} {name}: "
                    f"{count}/{count} words; "
                    f"{public['elapsed_seconds']:.3f}s; "
                    f"silence={public['silence_fraction']:.4f}",
                    flush=True
                )

                del emissions

            for a, b in (
                ("A", "B"),
                ("A", "C"),
                ("B", "D"),
                ("C", "D")
            ):
                row["comparisons"][f"{a}-{b}"] = compare(
                    private[a], private[b]
                )

            save("results.json", report)

        require(
            report["completed_alignments"] == 24,
            "Incomplete natural alignment evaluation"
        )

        report["condition_totals"] = {}

        for name in ("A", "B", "C", "D"):
            rows = [
                row["conditions"][name]
                for row in report["recordings"]
            ]

            report["condition_totals"][name] = {
                "recordings": len(rows),
                "word_occurrences": sum(
                    r["word_occurrences"] for r in rows
                ),
                "total_frames": sum(
                    r["frames"] for r in rows
                ),
                "silence_frames": sum(
                    r["total_sp_frames"] for r in rows
                ),
                "complete_silence_collapses": sum(
                    r["complete_silence_collapse"]
                    for r in rows
                ),
                "invalid_intervals": sum(
                    r["invalid_intervals"] for r in rows
                ),
                "elapsed_seconds": sum(
                    r["elapsed_seconds"] for r in rows
                )
            }

        report.update({
            "complete": True,
            "matched_natural_evaluation_completed": True,
            "elapsed_seconds":
                time.perf_counter() - started,
            "maximum_peak_rss_kib":
                resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
            "limitations": [
                "Known-text alignment, not audio-only recognition.",
                "Exposed development recordings.",
                "Mandatory occurrence traversal does not prove acoustic correctness.",
                "Cross-condition boundary agreement is not absolute timing accuracy.",
                "Phone comparisons exclude differing pronunciation alternatives.",
                "Activity assistance remains experimental.",
                "No independent natural timing references scored.",
                "98 percent accuracy target not established by this evaluation."
            ]
        })

        save("results.json", report)

        save("status.json", {
            "scientific_status": "executed"
        })

        print(
            json.dumps(
                report["condition_totals"],
                indent=2
            ),
            flush=True
        )

    except Exception as exc:
        report.update({
            "complete": False,
            "failure_phase": phase,
            "error_type": type(exc).__name__,
            "elapsed_seconds":
                time.perf_counter() - started
        })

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
