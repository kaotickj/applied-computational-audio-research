import hashlib
import json
import math
import shutil
import sys
import time
import traceback

from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

SR = 44100

PARENT_COMMIT = (
    "7a753faceda42bdbdc4096d4fe5ef6301004b383"
)

PARENT_JOB = (
    "broadcast-station--GNB-SING-15B--1"
)

PROFILES = {
    "C0_D0": (0, 0, "acoustic"),
    "C16_D0": (16, 0, "acoustic"),
    "C0_D16": (0, 16, "acoustic"),
    "C16_D16": (16, 16, "acoustic"),
    "U16_D16": (16, 16, "uniform")
}

STOPS = {"b", "d", "t", "k"}

REPORT = {
    "experiment": "GNB-SING-15C",
    "revision": 1,
    "complete": False,
    "diagnostic_only": True,
    "new_inference": False,
    "new_decoding": False,
    "new_separation": False,
    "reference_conditioned_decoding": False,
    "gpu_used": False,
    "production_changes": False,
    "natural_recordings_accessed": False,
    "protected_holdouts_accessed": False,
    "ai_assistance": "ChatGPT"
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(name, value):
    path = OUT/name
    temporary = path.with_name(
        path.name+".tmp"
    )

    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            allow_nan=False
        )+"\n"
    )

    temporary.replace(path)

def verified(path, expected):
    require(
        Path(path).is_file(),
        "Required evidence unavailable"
    )

    require(
        sha(path) == expected,
        "Evidence checksum mismatch: "
        + Path(path).name
    )

    return Path(path)

def frozen_package():
    journal = (
        ROOT/"experiment-journals"/PARENT_JOB
    )

    receipt = read(
        journal/"finalization.json"
    )

    require(
        receipt["key"] == PARENT_JOB
        and receipt["commit"] == PARENT_COMMIT
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        "Unexpected 15B scientific receipt"
    )

    package = journal/"package"

    manifest = read(package/"manifest.json")

    require(
        manifest["source"]["repository_id"]
        == 1471026644,
        "Parent application identity mismatch"
    )

    for entry in manifest["files"]:
        verified(
            package/entry["path"],
            entry["sha256"]
        )

    results = read(verified(
        package/"results.json",
        "1b37d361cec061b82223b8bf045d17e309a8f45310b75a44fdf9fe0a2d5ae713"
    ))

    require(
        results["complete"]
        and results["completed_decodes"] == 120
        and results["scored_occurrences"] == 620,
        "Parent results incomplete"
    )

    reporting = read(
        ROOT/"experiment-journals"
        /"broadcast-station--GNB-SING-15B-REPORT--1"
        /"finalization.json"
    )

    require(
        reporting["academic"] == "verified"
        and reporting["commit"] ==
            "e277a10553d6f1c78a146609f0503d69156f57e7"
        and reporting["application_update"]["commit"] ==
            "cab6a8b7610bb741a962b456b319a094e1c016cc",
        "Parent reporting reconciliation incomplete"
    )

    source_files = {
        "adapter.py":
            "802dc384edd6db6c2b00335afddac841d64e7aff45761c27642e797a4d8b3baa",
        "baseline.py":
            "6459f004b4e95398171c971dd67977449519d9984e3c82dcabfc1eb17a0a0290",
        "compact.py":
            "555973f5ef0989cccc36bb443adb2a8def9d0ff00aba5fb258685b3b39a09469",
        "segmental.py":
            "cfd29a62ce2fcb544d2786875097963df3e56bab6c911170674bf1912b7f547e",
        "duration_objective.py":
            "db44fa550bb02a469020e891dc5321034cab06c89e7c9fc9787738e944ba4f39",
        "anchor_objective.py":
            "e4db372701d843f43db543ae5c3941e19cfc511e3093acd96b7b551ab599e3fd",
        "anchor_decoder.py":
            "46734826f95a96cb6aadfaaf2556fd12a34b0bc6ebfad120920ea37fec0976ce",
        "posterior.py":
            "6b1634162f2c567569143edfe311b79da7864ea5818d0bc1ed4e3858d70b05d7"
    }

    for name, expected in source_files.items():
        shutil.copy2(
            verified(package/name, expected),
            OUT/name
        )

    shutil.copy2(
        verified(
            package/"reproduce.py",
            "a9f732a30046843020a279285c260922ca5b2cb147f4281a5524254477dfd5e6"
        ),
        OUT/"source15b.py"
    )

    private = Path(
        read(
            journal/"registration.json"
        )["evidence_root"]
    )

    freeze = read(verified(
        package/"prediction-freeze.json",
        "f016cc2b0a84302ddf333d53406a113287cba517f99fbea5f0de9b7162509145"
    ))

    require(
        freeze["prediction_count"] == 120,
        "Incomplete prediction freeze"
    )

    prediction_path = verified(
        private/"private-predictions.json",
        freeze["prediction_sha256"]
    )

    require(
        freeze["prediction_sha256"] ==
        "67bf2db396a9aa069c06912fadefa3cd4c2936dec20119343481f9cd2b671c10",
        "Unexpected frozen predictions"
    )

    cohort = read(verified(
        package/"cohort-freeze.json",
        "bc334cdb7982095dc37364128b39e11b5f22245ddd54d90b3f5d419ca627382a"
    ))

    inputs = read(verified(
        package/"inputs.json",
        cohort["inputs_sha256"]
    ))

    references = read(verified(
        package/"reference-index.json",
        cohort["references_sha256"]
    ))

    emissions = read(verified(
        package/"emission-inventory.json",
        freeze["emission_inventory_sha256"]
    ))

    predictions = read(prediction_path)

    require(
        len(inputs) == len(references)
        == len(emissions) == 24,
        "Incomplete frozen inventory"
    )

    require(
        len(predictions) == 120,
        "Incomplete prediction inventory"
    )

    return (
        private,
        inputs,
        references,
        emissions,
        predictions
    )

def frame_statistics(
    acoustic,
    ids,
    target,
    frames,
    reverse_labels
):
    if not len(frames):
        return None

    matrix = acoustic[frames]

    full_top = matrix.argmax(axis=1)

    allowed = sorted(set(ids))

    restricted_top = np.asarray(allowed)[
        matrix[:, allowed].argmax(axis=1)
    ]

    competing = matrix.copy()
    competing[:, target] = -np.inf

    best_other = competing.max(axis=1)

    margins = (
        matrix[:, target]-best_other
    )

    rank = (
        matrix > matrix[:, target, None]
    ).sum(axis=1)+1

    confusion = Counter(
        reverse_labels[int(i)]
        for i in full_top
    )

    restricted_confusion = Counter(
        reverse_labels[int(i)]
        for i in restricted_top
    )

    return {
        "frames": len(frames),
        "full_top1_correct":
            int((full_top == target).sum()),
        "restricted_top1_correct":
            int((restricted_top == target).sum()),
        "true_log_score_sum":
            float(matrix[:, target].sum()),
        "margin_sum":
            float(margins.sum()),
        "rank_sum":
            int(rank.sum()),
        "full_confusion":
            dict(confusion),
        "restricted_confusion":
            dict(restricted_confusion)
    }

def lexical_states(graph):
    return [
        state for state in graph["states"]
        if state["occurrence"] is not None
    ]

def fill_path(graph, intervals, T, baseline, words):
    """
    Reconstruct a complete graph path.

    Lexical intervals are given; unoccupied
    intervals must correspond to legal SP states.
    No path optimization is performed.
    """

    path = np.full(T, -1, dtype=np.int32)

    states = lexical_states(graph)

    require(
        len(states) == len(intervals),
        "Lexical interval count mismatch"
    )

    for state, (start, end) in zip(
        states, intervals
    ):
        require(
            0 <= start < end <= T,
            "Invalid lexical interval"
        )

        require(
            (path[start:end] == -1).all(),
            "Overlapping lexical intervals"
        )

        path[start:end] = state["id"]

    cursor = 0

    while cursor < T:
        if path[cursor] >= 0:
            cursor += 1
            continue

        start = cursor

        while cursor < T and path[cursor] < 0:
            cursor += 1

        end = cursor

        left = (
            int(path[start-1])
            if start else None
        )

        right = (
            int(path[end])
            if end < T else None
        )

        candidates = []

        for state in graph["states"]:
            if state["occurrence"] is not None:
                continue

            sid = state["id"]

            legal_left = (
                sid in graph["starts"]
                if left is None
                else sid in graph["successors"][left]
            )

            legal_right = (
                sid in graph["ends"]
                if right is None
                else right in graph["successors"][sid]
            )

            if legal_left and legal_right:
                candidates.append(sid)

        require(
            len(candidates) == 1,
            "Unoccupied frames have no unique legal silence state"
        )

        path[start:end] = candidates[0]

    segments = baseline.inspect_path(
        graph,
        tuple(map(int, path)),
        len(words)
    )

    return path, segments

def score_path(
    graph,
    segments,
    acoustic,
    labels,
    masses,
    aw,
    dw,
    segmental
):
    T = len(acoustic)

    prior = segmental.make_prior(T, dw)

    lexical_index = {
        state["id"]: index
        for index, state in enumerate(
            lexical_states(graph)
        )
    }

    scores = {
        "acoustic": 0.0,
        "anchor": 0.0,
        "duration": 0.0
    }

    occurrences = []

    for segment in segments:
        a = segment["start_frame"]
        b = segment["end_frame"]

        phone = segment["phone"]

        acoustic_score = math.fsum(
            map(
                float,
                acoustic[a:b, labels[phone]]
            )
        )

        anchor_score = 0.0
        duration_score = 0.0

        if segment["occurrence"] is not None:
            index = lexical_index[
                segment["state"]
            ]

            anchor_score = float(
                aw*masses[index, a]
            )

            if phone in segmental.VOWELS:
                duration_score = float(
                    prior[b-a]
                )

            occurrences.append({
                "occurrence": index,
                "phone": phone,
                "start_frame": a,
                "end_frame": b,
                "acoustic": acoustic_score,
                "anchor": anchor_score,
                "duration": duration_score
            })

        scores["acoustic"] += acoustic_score
        scores["anchor"] += anchor_score
        scores["duration"] += duration_score

    scores["total"] = math.fsum(
        scores.values()
    )

    return scores, occurrences

def aggregate_frames(rows):
    count = sum(
        row["frames"] for row in rows
    )

    require(count > 0, "Empty frame aggregate")

    confusion = Counter()

    restricted_confusion = Counter()

    for row in rows:
        confusion.update(
            row["full_confusion"]
        )

        restricted_confusion.update(
            row["restricted_confusion"]
        )

    return {
        "frames": count,
        "full_top1_percent": 100*sum(
            row["full_top1_correct"]
            for row in rows
        )/count,
        "restricted_top1_percent": 100*sum(
            row["restricted_top1_correct"]
            for row in rows
        )/count,
        "mean_true_log_score": sum(
            row["true_log_score_sum"]
            for row in rows
        )/count,
        "mean_true_minus_best_other": sum(
            row["margin_sum"]
            for row in rows
        )/count,
        "mean_true_rank": sum(
            row["rank_sum"]
            for row in rows
        )/count,
        "full_confusion":
            dict(confusion.most_common()),
        "restricted_confusion":
            dict(restricted_confusion.most_common())
    }

def aggregate_ctc(rows):
    error = np.asarray([
        r["median_error_ms"]
        for r in rows
    ])

    return {
        "occurrences": len(rows),
        "median_entry_mae_ms":
            float(np.abs(error).mean()),
        "median_entry_bias_ms":
            float(error.mean()),
        "within_50ms":
            int((np.abs(error) <= 50).sum()),
        "mean_reference_window_mass":
            float(np.mean([
                r["reference_window_mass"]
                for r in rows
            ]))
    }

def main():
    started = time.perf_counter()

    save("results.json", REPORT)

    (
        private,
        inputs,
        reference_index,
        emission_index,
        predictions
    ) = frozen_package()

    import yaml
    import adapter
    import baseline
    import posterior
    import segmental
    import source15b

    vocab_path = (
        Path.home()
        /"Land of Misfit Models"
        /"SOFA-combined/vocab.yaml"
    )

    vocab = yaml.safe_load(
        verified(
            vocab_path,
            "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
        ).read_text()
    )

    require(
        vocab["SP"] == 0
        and vocab["<vocab_size>"] == 40,
        "Unexpected frozen vocabulary"
    )

    refs = {
        r["fixture"]: r
        for r in reference_index
    }

    emissions = {
        r["fixture"]: r
        for r in emission_index
    }

    prediction_map = {
        (r["fixture"], r["variant"]): r
        for r in predictions
    }

    require(
        len(prediction_map) == 120,
        "Duplicate frozen prediction identity"
    )

    acoustic_rows = []
    ctc_rows = []
    objective_rows = []
    contribution_rows = []

    posterior_checks = 0

    repeated_occurrences = 0

    for item in inputs:
        name = item["fixture"]

        ref = read(verified(
            private/"references"/(name+".json"),
            refs[name]["reference_sha256"]
        ))

        entry = emissions[name]

        require(
            ref["audio_sha256"]
            == item["audio_sha256"]
            == entry["audio_sha256"],
            "Audio/reference/emission identity mismatch"
        )

        require(
            [s["phone"] for s in ref["segments"]]
            == item["phones"],
            "Structural phone sequence mismatch"
        )

        dt = entry["frame_period_seconds"]
        T = entry["frames"]

        require(
            abs(dt-adapter.DT) <= 1e-12,
            "Unexpected emission clock"
        )

        with np.load(
            verified(
                private/"private-emissions"/(name+".npz"),
                entry["emission_sha256"]
            ),
            allow_pickle=False
        ) as captured:
            acoustic, labels = (
                adapter.adapt_logits(
                    captured["frame_logits"],
                    vocab,
                    np
                )
            )

            ctc_logp = source15b.log_softmax(
                captured["ctc_logits"]
            )

        require(
            acoustic.shape == (T, 40)
            and ctc_logp.shape == (T, 40),
            "Unexpected emission dimensions"
        )

        reverse = {
            identity: phone
            for phone, identity
            in labels.items()
        }

        require(
            len(reverse) == 40,
            "Vocabulary identity mismatch"
        )

        ids = [
            labels[p]
            for p in set(item["phones"]) | {"sp"}
        ]

        target = tuple(
            vocab[p] for p in item["phones"]
        )

        distributions = {}

        for kind, matrix in (
            ("acoustic", ctc_logp),
            ("uniform", np.zeros_like(ctc_logp))
        ):
            result = posterior.forward_backward(
                matrix,
                target
            )

            require(
                result is not None,
                "Infeasible conditional CTC posterior"
            )

            posterior_checks += 1

            distributions[kind] = {
                "entry": result["entry"],
                "mass": source15b.window_mass(
                    result["entry"]
                )
            }

        centers = (
            np.arange(T)+.5
        )*dt*SR

        truth_labels = np.full(
            T, labels["sp"],
            dtype=np.int32
        )

        graph = baseline.build_graph(
            item["words"]
        )

        reference_intervals = []

        for occurrence, segment in enumerate(
            ref["segments"]
        ):
            phone = segment["phone"]

            a = segment["start_sample"]
            b = segment["end_sample"]

            frames = np.flatnonzero(
                (centers >= a)
                & (centers < b)
            )

            require(
                len(frames) > 0,
                "Structural occurrence has no frame centers"
            )

            require(
                (truth_labels[frames]
                    == labels["sp"]).all(),
                "Overlapping reference intervals"
            )

            truth_labels[frames] = labels[phone]

            reference_intervals.append((
                int(frames[0]),
                int(frames[-1])+1
            ))

            repeated = (
                occurrence > 0
                and item["phones"][occurrence-1]
                    == phone
            ) or (
                occurrence+1 < len(item["phones"])
                and item["phones"][occurrence+1]
                    == phone
            )

            repeated_occurrences += int(repeated)

            groups = {
                "complete_phone": frames
            }

            if phone in STOPS:
                # Exact structural release fraction
                # used by the 15B generator.

                release = max(
                    1, int((b-a)*.30)
                )

                release_start = b-release

                groups["stop_closure"] = frames[
                    centers[frames] < release_start
                ]

                groups["stop_release"] = frames[
                    centers[frames] >= release_start
                ]

            if phone in segmental.VOWELS:
                groups["vowel_interior"] = frames[
                    (centers[frames] >= a+.020*SR)
                    & (centers[frames] < b-.020*SR)
                ]

            for region, selected in groups.items():
                stats = frame_statistics(
                    acoustic,
                    ids,
                    labels[phone],
                    selected,
                    reverse
                )

                if stats is not None:
                    acoustic_rows.append({
                        "fixture": name,
                        "condition": ref["condition"],
                        "configuration":
                            ref["base_configuration"],
                        "occurrence": occurrence,
                        "phone": phone,
                        "region": region,
                        "repeated_label": repeated,
                        **stats
                    })

            reference_frame = int(
                np.clip(
                    round((a/SR)/dt),
                    0, T-1
                )
            )

            for kind, distribution in (
                distributions.items()
            ):
                event = distribution[
                    "entry"
                ][occurrence]

                summary = posterior.summarize_pmf(
                    event
                )

                ctc_rows.append({
                    "fixture": name,
                    "condition": ref["condition"],
                    "configuration":
                        ref["base_configuration"],
                    "phone": phone,
                    "occurrence": occurrence,
                    "repeated_label": repeated,
                    "posterior": kind,
                    "reference_onset_ms":
                        1000*a/SR,
                    "median_error_ms":
                        1000*(
                            summary["median_frame"]*dt
                            -a/SR
                        ),
                    "reference_window_mass":
                        float(
                            distribution["mass"][
                                occurrence,
                                reference_frame
                            ]
                        ),
                    "posterior_summary": summary
                })

        silence = np.flatnonzero(
            truth_labels == labels["sp"]
        )

        if len(silence):
            acoustic_rows.append({
                "fixture": name,
                "condition": ref["condition"],
                "configuration":
                    ref["base_configuration"],
                "phone": "sp",
                "region": "structural_silence",
                "occurrence": None,
                "repeated_label": False,
                **frame_statistics(
                    acoustic,
                    ids,
                    labels["sp"],
                    silence,
                    reverse
                )
            })

        reference_path, reference_segments = fill_path(
            graph,
            reference_intervals,
            T,
            baseline,
            item["words"]
        )

        for variant, (aw, dw, kind) in (
            PROFILES.items()
        ):
            frozen = prediction_map[
                (name, variant)
            ]

            require(
                frozen["frames"] == T
                and frozen["audio_sha256"]
                    == item["audio_sha256"],
                "Frozen path identity mismatch"
            )

            require(
                [s["phone"] for s in frozen["segments"]]
                    == item["phones"],
                "Frozen lexical sequence mismatch"
            )

            intervals = [
                (
                    s["start_frame"],
                    s["end_frame"]
                )
                for s in frozen["segments"]
            ]

            predicted_path, predicted_segments = fill_path(
                graph,
                intervals,
                T,
                baseline,
                item["words"]
            )

            require(
                sum(
                    s["end_frame"]-s["start_frame"]
                    for s in predicted_segments
                    if s["occurrence"] is None
                ) == frozen["silence_frames"],
                "Frozen silence occupancy mismatch"
            )

            masses = distributions[kind]["mass"]

            predicted_score, predicted_parts = score_path(
                graph,
                predicted_segments,
                acoustic,
                labels,
                masses,
                aw, dw,
                segmental
            )

            reference_score, reference_parts = score_path(
                graph,
                reference_segments,
                acoustic,
                labels,
                masses,
                aw, dw,
                segmental
            )

            delta = {
                field:
                    predicted_score[field]
                    -reference_score[field]
                for field in (
                    "acoustic",
                    "anchor",
                    "duration",
                    "total"
                )
            }

            require(
                delta["total"] >= -1e-6,
                "Frozen best path scores below legal reference projection"
            )

            predicted_labels = np.asarray([
                labels[
                    graph["states"][int(sid)]["phone"]
                ]
                for sid in predicted_path
            ])

            lexical_mask = (
                truth_labels != labels["sp"]
            )

            objective_rows.append({
                "fixture": name,
                "condition": ref["condition"],
                "configuration":
                    ref["base_configuration"],
                "variant": variant,
                "frames": T,
                "reference_lexical_frames":
                    int(lexical_mask.sum()),
                "lexical_label_correct": int(
                    (
                        (predicted_labels == truth_labels)
                        & lexical_mask
                    ).sum()
                ),
                "lexical_state_correct": int(
                    (
                        (predicted_path == reference_path)
                        & lexical_mask
                    ).sum()
                ),
                "same_label_wrong_occurrence_frames": int(
                    (
                        (predicted_labels == truth_labels)
                        & (predicted_path != reference_path)
                        & lexical_mask
                    ).sum()
                ),
                "predicted_score": predicted_score,
                "reference_projected_score":
                    reference_score,
                "predicted_minus_reference":
                    delta
            })

            for truth, predicted in zip(
                reference_parts,
                predicted_parts
            ):
                require(
                    truth["occurrence"]
                    == predicted["occurrence"]
                    and truth["phone"]
                    == predicted["phone"],
                    "Objective contribution identity mismatch"
                )

                contribution_rows.append({
                    "fixture": name,
                    "configuration":
                        ref["base_configuration"],
                    "condition": ref["condition"],
                    "variant": variant,
                    "occurrence":
                        truth["occurrence"],
                    "phone": truth["phone"],
                    "reference_frames":
                        truth["end_frame"]
                        -truth["start_frame"],
                    "predicted_frames":
                        predicted["end_frame"]
                        -predicted["start_frame"],
                    "reference": truth,
                    "predicted": predicted,
                    "delta": {
                        field:
                            predicted[field]
                            -truth[field]
                        for field in (
                            "acoustic",
                            "anchor",
                            "duration"
                        )
                    }
                })

        save(
            "acoustic-diagnostics.json",
            acoustic_rows
        )

        save(
            "ctc-diagnostics.json",
            ctc_rows
        )

        save(
            "objective-diagnostics.json",
            objective_rows
        )

        save(
            "occurrence-contributions.json",
            contribution_rows
        )

        print(
            f"{name}: frozen evidence diagnosed",
            flush=True
        )

    require(
        len(objective_rows) == 120
        and len(contribution_rows) == 620
        and len(ctc_rows) == 248
        and posterior_checks == 48,
        "Incomplete diagnostic coverage"
    )

    complete_phones = [
        row for row in acoustic_rows
        if row["region"] == "complete_phone"
    ]

    require(
        len(complete_phones) == 124,
        "Incomplete acoustic occurrence coverage"
    )

    phone_summary = {
        phone: aggregate_frames([
            row for row in complete_phones
            if row["phone"] == phone
        ])
        for phone in sorted({
            row["phone"] for row in complete_phones
        })
    }

    condition_summary = {
        condition: aggregate_frames([
            row for row in complete_phones
            if row["condition"] == condition
        ])
        for condition in sorted({
            row["condition"] for row in complete_phones
        })
    }

    configuration_summary = {
        str(configuration): aggregate_frames([
            row for row in complete_phones
            if row["configuration"] == configuration
        ])
        for configuration in range(1, 7)
    }

    region_summary = {
        region: aggregate_frames([
            row for row in acoustic_rows
            if row["region"] == region
        ])
        for region in sorted({
            row["region"] for row in acoustic_rows
        })
    }

    ctc_summary = {}

    for kind in ("acoustic", "uniform"):
        rows = [
            row for row in ctc_rows
            if row["posterior"] == kind
        ]

        ctc_summary[kind] = {
            "all": aggregate_ctc(rows),
            "repeated_labels": aggregate_ctc([
                r for r in rows
                if r["repeated_label"]
            ]),
            "other_labels": aggregate_ctc([
                r for r in rows
                if not r["repeated_label"]
            ]),
            "by_configuration": {
                str(c): aggregate_ctc([
                    r for r in rows
                    if r["configuration"] == c
                ])
                for c in range(1, 7)
            }
        }

    objective_summary = {}

    for variant in PROFILES:
        rows = [
            row for row in objective_rows
            if row["variant"] == variant
        ]

        denominator = sum(
            row["reference_lexical_frames"]
            for row in rows
        )

        objective_summary[variant] = {
            "fixtures": len(rows),
            "label_agreement_percent":
                100*sum(
                    r["lexical_label_correct"]
                    for r in rows
                )/denominator,
            "state_agreement_percent":
                100*sum(
                    r["lexical_state_correct"]
                    for r in rows
                )/denominator,
            "same_label_wrong_occurrence_frames":
                sum(
                    r["same_label_wrong_occurrence_frames"]
                    for r in rows
                ),
            "mean_objective_advantage": {
                field: float(np.mean([
                    r["predicted_minus_reference"][field]
                    for r in rows
                ]))
                for field in (
                    "acoustic",
                    "anchor",
                    "duration",
                    "total"
                )
            },
            "minimum_total_advantage": min(
                r["predicted_minus_reference"]["total"]
                for r in rows
            )
        }

    targeted = {}

    for truth, competitor in (
        ("uw", "eh"),
        ("ao", "ow")
    ):
        rows = [
            r for r in complete_phones
            if r["phone"] == truth
        ]

        total = sum(
            r["frames"] for r in rows
        )

        target_count = sum(
            r["full_confusion"].get(
                competitor, 0
            )
            for r in rows
        )

        targeted[f"{truth}_as_{competitor}"] = {
            "reference_frames": total,
            "competitor_top1_frames": target_count,
            "competitor_top1_percent":
                100*target_count/total
        }

    REPORT.update({
        "complete": True,
        "analyzed_fixtures": 24,
        "analyzed_occurrences": 124,
        "frozen_paths_verified": 120,
        "objective_contributions_verified": 620,
        "posterior_packages_recomputed": 48,
        "repeated_label_occurrences":
            repeated_occurrences,
        "structural_frame_clock":
            "center=(frame+0.5)*frame_period",
        "acoustic_all":
            aggregate_frames(complete_phones),
        "acoustic_by_phone":
            phone_summary,
        "acoustic_by_condition":
            condition_summary,
        "acoustic_by_configuration":
            configuration_summary,
        "acoustic_by_region":
            region_summary,
        "ctc_summary": ctc_summary,
        "objective_summary":
            objective_summary,
        "targeted_confusions":
            targeted,
        "elapsed_seconds":
            time.perf_counter()-started,
        "limitations": [
            "Post-hoc diagnosis of exposed synthetic recordings.",
            "Reference projection is an explanatory comparator.",
            "No reference-derived candidate predictions.",
            "Frame centers approximate structural sample intervals.",
            "Stop closures are structural labels, not human annotation.",
            "Repeated identical labels can be acoustically ambiguous.",
            "Synthetic waveform fidelity and model weakness remain confounded.",
            "No recognition, natural accuracy or production claim."
        ]
    })

    save("results.json", REPORT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== FROZEN ACOUSTIC DIAGNOSTICS ===")

    print(json.dumps({
        "acoustic_all": REPORT["acoustic_all"],
        "targeted_confusions": targeted,
        "ctc_summary": ctc_summary,
        "objective_summary": objective_summary,
        "elapsed_seconds": REPORT["elapsed_seconds"]
    }, indent=2), flush=True)

if __name__ == "__main__":
    try:
        main()

    except BaseException as exc:
        REPORT.update({
            "complete": False,
            "error_type": type(exc).__name__
        })

        save("results.json", REPORT)

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT/"private-error.log").write_text(
            traceback.format_exc()
        )

        raise
