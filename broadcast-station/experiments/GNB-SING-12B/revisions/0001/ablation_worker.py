import json
import math
import time

from pathlib import Path

WEIGHTS = {
    "A125": 0.125,
    "A250": 0.25
}


def run(args, host):
    import numpy as np
    import torch
    import reference

    OUT = Path.cwd()

    require = host.require
    read = host.read
    save = host.save
    sha = host.sha

    report = read(OUT / "results.json")

    started = time.perf_counter()

    report.update({
        "activity_weights": WEIGHTS,
        "planned_new_alignments": 24,
        "reused_control_alignments": 0,
        "completed_new_alignments": 0,
        "numerical_checks_passed": 0,
        "natural": [],
        "recordings": [],
        "absolute_natural_accuracy_established": False,
        "cross_condition_agreement_is_accuracy": False
    })

    save("results.json", report)

    # Verify the frozen scientific parent records.

    def parent(experiment, revision, commit, digest):
        key = (
            f"broadcast-station--"
            f"{experiment}--{revision}"
        )

        journal = (
            args.research_root
            / "experiment-journals"
            / key
        )

        receipt = read(
            journal / "finalization.json"
        )

        require(
            receipt["academic"] == "verified"
            and receipt["outcome"] == "executed"
            and receipt["commit"] == commit,
            "Parent receipt mismatch"
        )

        path = journal / "package/results.json"

        require(
            sha(path) == digest,
            "Parent result checksum mismatch"
        )

        return read(path)

    cpu_results = parent(
        "GNB-SING-11B", 3,
        "d98b1425faa8e9162518d95e35a4992e32355556",
        "9a1387da95055633fd0bf5a159e6a4c9d4c4ac2ab226c4e3b717c270594e6439"
    )

    gpu_results = parent(
        "GNB-SING-11C", 3,
        "0f7beb87fc082e83aa68a4551580683d9e784acb",
        "d9291c5cf1e47785849d40a23893d92497319e9a8c574561d8976425cfdafa06"
    )

    ablation = parent(
        "GNB-SING-12A", 1,
        "07cb4bd7baf93e14f8f3d166449a69ca87a37342",
        "ba6fc59ba529072edbf835eba00972e23ec72e381f1a23a5a643da22b415a797"
    )

    require(
        gpu_results["natural_exact_matches"] == 24
        and gpu_results["numerical_checks_passed"] == 48
        and gpu_results["controlled_exact_matches"] == 114,
        "GPU qualification unavailable"
    )

    require(
        ablation["completed_decodes"] == 564
        and ablation["variants"]["A125"] == 0.125
        and ablation["variants"]["A250"] == 0.25,
        "Frozen ablation candidate mismatch"
    )

    cpu_index = {
        row["recording_id"]: row["conditions"]
        for row in cpu_results["recordings"]
    }

    baseline, compact, adapter, vocab, activity_fn, assignments = (
        reference.prepare(
            args.research_root,
            args.model
        )
    )

    require(
        len(assignments) == 6,
        "Unexpected natural recording cohort"
    )

    (OUT / "private-gpu-paths").mkdir()
    (OUT / "private-alignments").mkdir()

    decoder = host.HIPDecoder(torch, np)

    report["gpu_runtime_initialized"] = True
    report["runtime"] = decoder.properties

    save("results.json", report)

    try:
        for item in assignments:
            rid = item["recording_id"]
            graph = item["graph"]
            count = len(item["words"])

            mix, labels = reference.load_emissions(
                item["mix"], adapter, vocab
            )

            stem, stem_labels = reference.load_emissions(
                item["stem"], adapter, vocab
            )

            require(
                labels == stem_labels
                and mix.shape == stem.shape,
                "Acoustic cache mismatch"
            )

            audio = reference.verified(
                item["stem"]["audio_path"],
                item["stem"]["audio_sha256"]
            )

            activity, scale = activity_fn(
                audio, len(stem), reference.DT
            )

            require(
                activity.shape == (len(stem), 3)
                and np.isfinite(activity).all()
                and np.array_equal(
                    activity[:, 1],
                    activity[:, 2]
                ),
                "Activity interface mismatch"
            )

            row = {
                "recording_id": rid,
                "conditions": {},
                "comparisons": {}
            }

            private = {}

            # Reuse the verified historical controls.
            for old, new in (
                ("A", "A0-M"),
                ("B", "A0-S"),
                ("C", "A1000-M"),
                ("D", "A1000-S")
            ):
                control = cpu_index[rid][old]

                path = (
                    args.cpu_reference
                    / "private-alignments"
                    / f"{rid}-{old}.json"
                )

                require(
                    sha(path) ==
                    control["private_alignment_sha256"],
                    "Historical alignment checksum mismatch"
                )

                alignment = read(path)

                require(
                    len(alignment["words"]) == count,
                    "Historical occurrence count mismatch"
                )

                private[new] = alignment

                row["conditions"][new] = {
                    **control,
                    "reused_control": True
                }

                report["reused_control_alignments"] += 1

            active_labels = sorted({
                state["phone"]
                for state in graph["states"]
            })

            for variant, weight in WEIGHTS.items():
                for suffix, matrix in (
                    ("M", mix),
                    ("S", stem)
                ):
                    name = f"{variant}-{suffix}"
                    identity = f"{rid}-{name}"

                    print(
                        "GPU DECODING", identity,
                        flush=True
                    )

                    emissions = [
                        {
                            label: float(
                                matrix[t, labels[label]]
                                + weight * activity[
                                    t,
                                    0 if label == "sp" else 1
                                ]
                            )
                            for label in active_labels
                        }
                        for t in range(len(matrix))
                    ]

                    report["gpu_used"] = True

                    save("results.json", report)

                    result, metrics = decoder.decode(
                        graph, emissions
                    )

                    raw_name = (
                        f"private-gpu-paths/{identity}.json"
                    )

                    save(raw_name, {
                        "identity": identity,
                        "result": result,
                        "metrics": metrics
                    })

                    require(
                        result is not None,
                        "No feasible alignment"
                    )

                    require(
                        result["runner_up_path"] is not None
                        and result["runner_up_path"]
                            != result["path"],
                        "Missing or duplicate runner-up"
                    )

                    checks = {}

                    for path_key, score_key in (
                        ("path", "score"),
                        ("runner_up_path", "runner_up_score")
                    ):
                        baseline.inspect_path(
                            graph, result[path_key], count
                        )

                        check = (
                            reference.verify_natural_score(
                                graph,
                                emissions,
                                result[path_key],
                                result[score_key]
                            )
                        )

                        require(
                            check["sequential_exact_match"]
                            and check["high_precision_bound_pass"],
                            "Numerical verification failed"
                        )

                        checks[path_key] = check

                        report["numerical_checks_passed"] += 1

                    segments = baseline.inspect_path(
                        graph, result["path"], count
                    )

                    words = []

                    for occurrence in range(count):
                        lexical = [
                            segment for segment in segments
                            if segment["occurrence"]
                                == occurrence
                        ]

                        require(
                            bool(lexical),
                            "Missing mandatory word"
                        )

                        words.append({
                            "occurrence": occurrence,
                            "start_frame":
                                lexical[0]["start_frame"],
                            "end_frame":
                                lexical[-1]["end_frame"],
                            "alternative":
                                lexical[0]["alternative"],
                            "phones": lexical
                        })

                    require(
                        all(
                            a["end_frame"] <= b["start_frame"]
                            for a, b in zip(
                                words, words[1:]
                            )
                        ),
                        "Overlapping word intervals"
                    )

                    durations = np.array([
                        (
                            word["end_frame"]
                            - word["start_frame"]
                        ) * reference.DT * 1000
                        for word in words
                    ])

                    silence = sum(
                        segment["end_frame"]
                        - segment["start_frame"]
                        for segment in segments
                        if segment["phone"] == "sp"
                    )

                    alignment = {
                        "words": words,
                        "segments": segments,
                        "score": result["score"],
                        "runner_up_score":
                            result["runner_up_score"]
                    }

                    private[name] = alignment

                    filename = (
                        f"private-alignments/{identity}.json"
                    )

                    save(filename, alignment)

                    public = {
                        "reused_control": False,
                        "word_occurrences": count,
                        "frames": len(emissions),
                        "invalid_intervals": 0,
                        "complete_occurrence_coverage": True,
                        "complete_frame_accounting": True,
                        "total_sp_frames": silence,
                        "silence_fraction":
                            silence / len(emissions),
                        "complete_silence_collapse":
                            silence == 0,
                        "word_duration_ms": {
                            "minimum":
                                float(durations.min()),
                            "median":
                                float(np.median(durations)),
                            "maximum":
                                float(durations.max()),
                            "under_50ms":
                                int((durations < 50).sum()),
                            "over_2000ms":
                                int((durations > 2000).sum())
                        },
                        "activity_weight": weight,
                        "score_margin":
                            result["score_margin"],
                        "numerical_verification": checks,
                        "decoder_metrics": metrics,
                        "raw_gpu_path_sha256":
                            sha(OUT / raw_name),
                        "private_alignment_sha256":
                            sha(OUT / filename)
                    }

                    row["conditions"][name] = public

                    report["natural"].append({
                        "identity": identity,
                        **public
                    })

                    report["completed_new_alignments"] += 1

                    save("results.json", report)

                    print(
                        identity,
                        "VERIFIED",
                        f"{metrics['elapsed_seconds']:.3f}s",
                        flush=True
                    )

                    del emissions

            pairs = []

            # Mix/stem consistency at each fixed weight.
            for weight in (
                "A0", "A125", "A250", "A1000"
            ):
                pairs.append((
                    f"{weight}-M",
                    f"{weight}-S"
                ))

            # Same-input changes caused by weighting.
            for suffix in ("M", "S"):
                for weight in ("A125", "A250"):
                    pairs.extend([
                        (
                            f"A0-{suffix}",
                            f"{weight}-{suffix}"
                        ),
                        (
                            f"{weight}-{suffix}",
                            f"A1000-{suffix}"
                        )
                    ])

            for a, b in pairs:
                row["comparisons"][f"{a}__{b}"] = (
                    reference.compare(
                        private[a], private[b]
                    )
                )

            report["recordings"].append(row)

            save("results.json", report)

        require(
            report["completed_new_alignments"] == 24
            and report["reused_control_alignments"] == 24
            and report["numerical_checks_passed"] == 48,
            "Incomplete natural evaluation"
        )

        totals = {}

        for name in (
            "A0-M", "A0-S",
            "A125-M", "A125-S",
            "A250-M", "A250-S",
            "A1000-M", "A1000-S"
        ):
            rows = [
                item["conditions"][name]
                for item in report["recordings"]
            ]

            words = sum(
                row["word_occurrences"]
                for row in rows
            )

            require(
                words == 1125,
                "Unexpected word occurrence total"
            )

            frames = sum(
                row["frames"] for row in rows
            )

            silence = sum(
                row["total_sp_frames"]
                for row in rows
            )

            totals[name] = {
                "word_occurrences": words,
                "frames": frames,
                "silence_fraction": silence / frames,
                "complete_silence_collapses": sum(
                    row["complete_silence_collapse"]
                    for row in rows
                ),
                "invalid_intervals": sum(
                    row["invalid_intervals"]
                    for row in rows
                ),
                "words_under_50ms": sum(
                    row["word_duration_ms"]["under_50ms"]
                    for row in rows
                ),
                "words_over_2000ms": sum(
                    row["word_duration_ms"]["over_2000ms"]
                    for row in rows
                ),
                "maximum_word_duration_ms": max(
                    row["word_duration_ms"]["maximum"]
                    for row in rows
                )
            }

        comparisons = {}

        for key in report["recordings"][0]["comparisons"]:
            rows = [
                item["comparisons"][key]
                for item in report["recordings"]
            ]

            n = sum(
                row["matched_words"]
                for row in rows
            )

            summary = {
                "matched_words": n,
                "pronunciation_agreement": sum(
                    row["pronunciation_agreement"]
                    for row in rows
                )
            }

            for boundary in (
                "start_frame", "end_frame"
            ):
                summary[boundary] = {
                    "weighted_mean_absolute_difference_ms":
                        sum(
                            row["matched_words"]
                            * row[boundary][
                                "mean_absolute_difference_ms"
                            ]
                            for row in rows
                        ) / n,
                    "within_100ms": sum(
                        row[boundary]["within_100ms"]
                        for row in rows
                    ),
                    "within_50ms": sum(
                        row[boundary]["within_50ms"]
                        for row in rows
                    ),
                    "over_250ms": sum(
                        row[boundary]["over_250ms"]
                        for row in rows
                    )
                }

            phone_count = sum(
                row["matched_phone_boundaries"]
                for row in rows
            )

            summary["matched_phone_boundaries"] = (
                phone_count
            )

            summary["phone_boundaries_within_50ms"] = sum(
                row.get(
                    "phone_boundary_consistency", {}
                ).get("within_50ms", 0)
                for row in rows
            )

            comparisons[key] = summary

        report.update({
            "complete": True,
            "condition_totals": totals,
            "comparison_totals": comparisons,
            "new_word_occurrences": 4500,
            "reused_word_occurrences": 4500,
            "gpu_decode_seconds": sum(
                row["decoder_metrics"]["elapsed_seconds"]
                for row in report["natural"]
            ),
            "worker_elapsed_seconds":
                time.perf_counter() - started,
            "limitations": [
                "Exposed natural development recordings.",
                "Known-text alignment only.",
                "No independent natural timing reference.",
                "Agreement does not establish accuracy.",
                "No production candidate selected."
            ]
        })

        save("results.json", report)

    finally:
        decoder.close()
