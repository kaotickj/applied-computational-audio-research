"""False silence and floor contamination diagnostics.

AI-assisted research.
Frozen emissions only. No inference or parameter tuning.
"""

import ast
import hashlib
import json
import sys
import wave
import itertools
from pathlib import Path

import numpy as np
import yaml

root, model, out = map(Path, sys.argv[1:4])

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def verified(path, digest):
    require(
        sha(path) == digest,
        "Checksum mismatch: " + path.name
    )
    return path

def read(path):
    return json.loads(path.read_text())

def save(name, data):
    (out / name).write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

def journal(number, revision, commit):
    path = (
        root / "experiment-journals"
        / f"broadcast-station--GNB-SING-{number}--{revision}"
    )

    receipt = read(path / "finalization.json")

    require(
        receipt["commit"] == commit
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        "Parent receipt mismatch: " + number
    )

    return path, Path(
        read(path / "registration.json")["evidence_root"]
    )

def extract(path, names, constants=()):
    tree = ast.parse(path.read_text())

    selected = []
    functions_found = set()
    constants_found = set()

    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name in names
        ):
            selected.append(node)
            functions_found.add(node.name)

        elif isinstance(node, ast.Assign):
            targets = {
                t.id for t in node.targets
                if isinstance(t, ast.Name)
            }

            if targets.intersection(constants):
                require(
                    targets.issubset(constants),
                    "Unexpected constant assignment"
                )

                ast.literal_eval(node.value)
                selected.append(node)
                constants_found.update(targets)

    require(
        functions_found == set(names)
        and constants_found == set(constants),
        "Frozen source extraction mismatch"
    )

    namespace = {
        "np": np,
        "wave": wave,
        "require": require,
        "itertools": itertools
    }

    exec(
        compile(
            ast.Module(
                body=selected,
                type_ignores=[]
            ),
            str(path),
            "exec"
        ),
        namespace
    )

    return namespace

def quantiles(values):
    values = np.asarray(values, dtype=float)

    if not len(values):
        return None

    return {
        str(p): float(np.percentile(values, p))
        for p in (0, 5, 10, 25, 50, 75, 90, 95, 100)
    }

def labels(intervals, T, dt):
    bounds = np.rint(
        np.asarray(intervals) / dt
    ).astype(int)

    require(
        bounds.shape == (2, 2)
        and np.allclose(
            bounds * dt,
            intervals,
            atol=1e-8,
            rtol=0
        ),
        "Frame grid mismatch"
    )

    a,b = bounds[0]
    c,d = bounds[1]

    require(
        0 <= a < b <= c < d <= T,
        "Invalid frozen alignment"
    )

    result = np.zeros(T, dtype=np.int32)

    result[a:b] = 1
    result[c:d] = 2

    return result

def selected_scores(scores, path):
    return scores[
        np.arange(len(path)), path
    ]

def compare_paths(logp, auxiliary, old, new):
    frame_delta = (
        selected_scores(logp, new)
        - selected_scores(logp, old)
    )

    auxiliary_delta = (
        selected_scores(auxiliary, new)
        - selected_scores(auxiliary, old)
    )

    def summarize(mask):
        return {
            "frames": int(mask.sum()),
            "frame_score_delta": float(
                frame_delta[mask].sum()
            ),
            "auxiliary_score_delta": float(
                auxiliary_delta[mask].sum()
            ),
            "combined_score_delta": float(
                (
                    frame_delta[mask]
                    + auxiliary_delta[mask]
                ).sum()
            )
        }

    return {
        "all": summarize(
            np.ones(len(old), dtype=bool)
        ),
        "lexical_to_silence": summarize(
            (old != 0) & (new == 0)
        ),
        "silence_to_lexical": summarize(
            (old == 0) & (new != 0)
        ),
        "lexical_identity_changes": summarize(
            (old != 0)
            & (new != 0)
            & (old != new)
        )
    }

VARIANTS = (
    "baseline",
    "original_activity",
    "floor_subtraction",
    "reliability_weighted"
)

report = {
    "experiment": "GNB-SING-10F",
    "revision": 1,
    "new_inference": False,
    "gpu_used": False,
    "parameter_search": False,
    "decoder_modified": False,
    "production_changes": False,
    "independent_validation": False,
    "numpy_version": np.__version__
}

diagnostics = []
reference_diagnostics = []

save("results.json", report)
save("diagnostics.json", diagnostics)
save("reference-diagnostics.json",
     reference_diagnostics)

try:
    j10e_a, e10e_a = journal(
        "10E-A", 1,
        "9ec6e1a6b95eb664bf879bb579e9c11b172ec6ad"
    )

    j10e_b, e10e_b = journal(
        "10E-B", 1,
        "5028ec8709934b05697623368f6388d2ad8e6cb6"
    )

    j10d, _ = journal(
        "10D", 1,
        "ea49f1539305340c957c6228df9cfd6eeacf8119"
    )

    j10c, _ = journal(
        "10C", 1,
        "ff325626bd13400946fc7ee16705e3d96f520a57"
    )

    j08, _ = journal(
        "08", 1,
        "8575890bb4e358eba2f5c77618ec8d585fbbb6cb"
    )

    j09, _ = journal(
        "09", 1,
        "a14d44d45e07deb68edb6692faf4b96c24d17741"
    )

    inputs = read(verified(
        j10e_a / "package/inputs.json",
        "7d17e7762fab9c1ffb5872e85034394ffd64eeeb7e1e460fe5546ba8d8c69163"
    ))

    predictions = read(verified(
        j10e_b / "package/predictions.json",
        "1f7eebf0fd98f2ccee8aa1838512b983f36bcca8dffacf5a90d5ec3f0432de7b"
    ))

    emissions = read(verified(
        j10e_b / "package/emission-inventory.json",
        "0c2ce345489fa27e7c698b10ea0194db0beab5cacfe9805a35fbbf7709da887a"
    ))

    prior_diagnostics = read(verified(
        j10e_b / "package/diagnostics.json",
        "1a1d819f89feb7b286177dd3d2800f344b9b09459135ad13158eeb930913ef06"
    ))

    verified(
        j10d / "package/protocol.json",
        "7ab9c26e8dbf75b52b6e54c9e2feed9f0999facf80b1a046e5159d459fa7b65b"
    )

    source08 = verified(
        j08 / "package/reproduce.py",
        "98e6fb0c97886e15f1527d2a73b00b0866a3858ee837648e409cf8e3c9bce774"
    )

    source09 = verified(
        j09 / "package/reproduce.py",
        "4764ef6235116e64785a0ea6f95b5a79348d8715fb110ee80f8ec69ea959f6de"
    )

    source10c = verified(
        j10c / "package/reproduce.py",
        "9904550ead81468d5996eedcfbc98a790505b759a5dc5a13e78c81a125a7015b"
    )

    source10d = verified(
        j10d / "package/reproduce.py",
        "8df9f2181d96e1ae6702bfe8551c08bcd1164f163076a39aad9009589c8aecdb"
    )

    decoder = extract(
        source08,
        {"baseline_decode"}
    )["baseline_decode"]

    original_activity = extract(
        source09,
        {"activity_contribution"}
    )["activity_contribution"]

    rms_profile = extract(
        source10c,
        {"rms_profile"}
    )["rms_profile"]

    frozen = extract(
        source10d,
        {
            "activity_from_rms",
            "corrections",
            "geometry"
        },
        {
            "MIDPOINT",
            "SLOPE",
            "CLIP_LOW",
            "CLIP_HIGH"
        }
    )

    corrections = frozen["corrections"]

    vocab = yaml.safe_load(verified(
        model / "vocab.yaml",
        "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
    ).read_text())

    require(vocab["SP"] == 0,
            "Silence index mismatch")

    ids = [
        vocab[x] for x in ("SP", "aa", "iy")
    ]

    input_index = {
        r["fixture"]: r for r in inputs
    }

    prediction_index = {
        r["fixture"]: r for r in predictions
    }

    emission_index = {
        r["fixture"]: r for r in emissions
    }

    prior_index = {
        r["fixture"]: r for r in prior_diagnostics
    }

    require(
        len(inputs)
        == len(predictions)
        == len(emissions)
        == len(prior_diagnostics)
        == 96
        and len(input_index) == 96
        and set(input_index)
            == set(prediction_index)
            == set(emission_index)
            == set(prior_index),
        "Parent inventory mismatch"
    )

    private = out / "private-diagnostics"
    private.mkdir()

    private_inventory = []

    # Stage 1: reference-independent analysis.
    for index, name in enumerate(
        sorted(input_index), start=1
    ):
        item = input_index[name]
        prediction = prediction_index[name]
        emission = emission_index[name]
        prior = prior_index[name]

        require(
            emission["audio_sha256"]
                == item["audio_sha256"],
            "Emission provenance mismatch"
        )

        audio_path = verified(
            e10e_a / "fixtures" / (name + ".wav"),
            item["audio_sha256"]
        )

        emission_path = verified(
            e10e_b / "private-emissions"
            / (name + ".npz"),
            emission["sha256"]
        )

        T = emission["frames"]
        dt = emission["frame_period_seconds"]

        with np.load(
            emission_path,
            allow_pickle=False
        ) as data:
            frame = data["frame_logits"]

        require(
            frame.ndim == 2
            and len(frame) == T
            and np.isfinite(frame).all(),
            "Invalid frozen emissions"
        )

        selected = frame[:, ids].astype(np.float64)

        selected -= selected.max(
            axis=1, keepdims=True
        )

        logp = selected - np.log(
            np.exp(selected).sum(
                axis=1, keepdims=True
            )
        )

        activity, scale = original_activity(
            audio_path, T, dt
        )

        rms, relative, unclipped, rms_scale = (
            rms_profile(audio_path, T, dt)
        )

        require(
            abs(scale - rms_scale) < 1e-10,
            "RMS profile mismatch"
        )

        rebuilt, _ = frozen[
            "activity_from_rms"
        ](rms)

        require(
            np.allclose(
                activity,
                rebuilt,
                atol=1e-10,
                rtol=0
            ),
            "Original activity parity failed"
        )

        floor_scores, weighted_scores, details = (
            corrections(rms, activity)
        )

        require(
            abs(
                details["floor_ratio"]
                - prior["correction"]["floor_ratio"]
            ) < 1e-10,
            "Parent floor-ratio mismatch"
        )

        auxiliaries = {
            "baseline": np.zeros_like(logp),
            "original_activity": activity,
            "floor_subtraction": floor_scores,
            "reliability_weighted": weighted_scores
        }

        paths = {}

        for variant in VARIANTS:
            decoded = decoder(
                logp + auxiliaries[variant], dt
            )

            require(
                np.allclose(
                    decoded,
                    prediction["variants"][variant],
                    atol=1e-8,
                    rtol=0
                ),
                "Frozen path parity failure: "
                + name + "/" + variant
            )

            paths[variant] = labels(
                decoded, T, dt
            )

        comparisons = {}

        for control in (
            "baseline",
            "original_activity"
        ):
            comparison = compare_paths(
                logp,
                floor_scores,
                paths[control],
                paths["floor_subtraction"]
            )

            require(
                comparison["all"]
                    ["combined_score_delta"]
                    >= -1e-6,
                "Floor objective ranking mismatch"
            )

            comparisons[control] = comparison

        floor = details["floor"]

        corrected = np.sqrt(
            np.maximum(
                rms * rms - floor * floor,
                0
            )
        )

        low_energy = rms <= floor

        new_silence = (
            (paths["original_activity"] != 0)
            & (paths["floor_subtraction"] == 0)
        )

        diagnostics.append({
            "fixture": name,
            "frames": T,
            "frame_period_seconds": dt,
            "all_four_paths_reproduced": True,
            "correction": details,
            "rms_quantiles": quantiles(rms),
            "corrected_rms_quantiles":
                quantiles(corrected),
            "floor_support_frames":
                int(low_energy.sum()),
            "floor_support_fraction":
                float(low_energy.mean()),
            "zero_corrected_rms_frames":
                int((corrected == 0).sum()),
            "new_silence_vs_original_frames":
                int(new_silence.sum()),
            "new_silence_at_floor_frames":
                int((new_silence & low_energy).sum()),
            "floor_path_comparisons": comparisons
        })

        path = private / (name + ".npz")

        np.savez_compressed(
            path,
            rms=rms,
            corrected_rms=corrected,
            logp=logp,
            activity=activity,
            floor_scores=floor_scores,
            baseline=paths["baseline"],
            original=paths["original_activity"],
            floor=paths["floor_subtraction"],
            weighted=paths["reliability_weighted"]
        )

        private_inventory.append({
            "fixture": name,
            "sha256": sha(path)
        })

        save("diagnostics.json", diagnostics)
        save("private-inventory.json",
             private_inventory)

        print(
            f"[{index}/96] {name}: "
            "four paths and objective scores verified",
            flush=True
        )

    require(
        len(diagnostics) == 96,
        "Incomplete diagnostic cohort"
    )

    report["reference_free_diagnostics_sha256"] = sha(
        out / "diagnostics.json"
    )

    report["private_inventory_sha256"] = sha(
        out / "private-inventory.json"
    )

    report["diagnostic_freeze_completed"] = True

    save("results.json", report)

    # Stage 2: reference-relative analysis.
    refs = read(verified(
        j10e_a / "package/references.json",
        "151acde5f6ef0cf588fb04655578890210bcbcdeb669e74bfd2bd31ae6b7c196"
    ))

    silence_metrics = read(verified(
        j10e_b / "package/silence-metrics.json",
        "c05d44e42883343ebe1c5d24aa9a1dc7cb881c00c65fde051fb71fd04768cde1"
    ))

    ref_index = {
        r["fixture"]: r for r in refs
    }

    private_index = {
        r["fixture"]: r for r in private_inventory
    }

    silence_index = {
        (r["fixture"], r["variant"]): r
        for r in silence_metrics
    }

    require(
        len(ref_index) == 96
        and set(ref_index) == set(input_index)
        and len(silence_index) == 384,
        "Reference inventory mismatch"
    )

    for diagnostic in diagnostics:
        name = diagnostic["fixture"]
        entry = ref_index[name]

        ref = read(verified(
            e10e_a / "references"
            / (name + ".json"),
            entry["reference_sha256"]
        ))

        require(
            ref["audio_sha256"]
                == input_index[name]["audio_sha256"]
            and len(ref["segments"]) == 2,
            "Reference provenance mismatch"
        )

        path = verified(
            private / (name + ".npz"),
            private_index[name]["sha256"]
        )

        with np.load(
            path,
            allow_pickle=False
        ) as data:
            frozen_data = {
                key: data[key]
                for key in data.files
            }

        T = diagnostic["frames"]
        dt = diagnostic["frame_period_seconds"]

        frame_starts = np.arange(T) * dt
        frame_ends = frame_starts + dt

        # Fractional frame occupancy avoids rounding
        # short reference gaps to binary labels.
        lexical_fraction = np.zeros(T)

        for segment in ref["segments"]:
            a = segment["start_sample"] / 44100
            b = segment["end_sample"] / 44100

            lexical_fraction += np.maximum(
                0,
                np.minimum(frame_ends, b)
                - np.maximum(frame_starts, a)
            ) / dt

        lexical_fraction = np.clip(
            lexical_fraction, 0, 1
        )

        audio_end = (
            ref["duration_samples"] / 44100
        )

        valid_fraction = np.clip(
            (audio_end - frame_starts) / dt,
            0, 1
        )

        lexical_fraction = np.minimum(
            lexical_fraction,
            valid_fraction
        )

        rms = frozen_data["rms"]
        floor_value = diagnostic["correction"]["floor"]

        support = rms <= floor_value

        floor_path = frozen_data["floor"]
        original_path = frozen_data["original"]

        inserted = (
            (original_path != 0)
            & (floor_path == 0)
        )

        false_silence = (
            lexical_fraction * (floor_path == 0)
        )

        false_silence_ms = float(
            false_silence.sum() * dt * 1000
        )

        parent_silence = silence_index[
            (name, "floor_subtraction")
        ]

        require(
            abs(
                false_silence_ms
                - parent_silence[
                    "false_silence_inserted_ms"
                ]
            ) < 1e-5,
            "Reference-overlap parity mismatch"
        )

        support_valid = float(
            valid_fraction[support].sum()
        )

        support_lexical = float(
            lexical_fraction[support].sum()
        )

        # Floor support is descriptive, not a true
        # isolated background-noise estimate.
        contamination = (
            support_lexical / support_valid
            if support_valid > 0 else None
        )

        changed_frame_score = (
            selected_scores(
                frozen_data["logp"], floor_path
            )
            - selected_scores(
                frozen_data["logp"], original_path
            )
        )

        changed_activity_score = (
            selected_scores(
                frozen_data["floor_scores"],
                floor_path
            )
            - selected_scores(
                frozen_data["floor_scores"],
                original_path
            )
        )

        lexical_inserted_weights = (
            lexical_fraction * inserted
        )

        duty = float(
            entry["vocal_duty_cycle"]
        )

        stratum = (
            "low" if duty < 0.70
            else "medium" if duty < 0.95
            else "high"
        )

        reference_diagnostics.append({
            "fixture": name,
            "condition": entry["condition"],
            "base_configuration":
                entry["base_configuration"],
            "vocal_duty_cycle": duty,
            "duty_stratum": stratum,
            "fully_contiguous":
                bool(abs(duty - 1) < 1e-12),
            "floor_ratio":
                diagnostic["correction"]["floor_ratio"],
            "floor_support_lexical_fraction":
                contamination,
            "floor_support_lexical_ms":
                support_lexical * dt * 1000,
            "floor_support_valid_ms":
                support_valid * dt * 1000,
            "false_silence_ms":
                false_silence_ms,
            "new_lexical_silence_ms": float(
                lexical_inserted_weights.sum()
                * dt * 1000
            ),
            "false_silence_at_floor_ms": float(
                false_silence[support].sum()
                * dt * 1000
            ),
            "false_silence_above_floor_ms": float(
                false_silence[~support].sum()
                * dt * 1000
            ),
            "lexical_to_silence_weighted_frame_delta":
                float(np.sum(
                    changed_frame_score
                    * lexical_inserted_weights
                )),
            "lexical_to_silence_weighted_activity_delta":
                float(np.sum(
                    changed_activity_score
                    * lexical_inserted_weights
                )),
            "reference_overlap_parity": True
        })

        save(
            "reference-diagnostics.json",
            reference_diagnostics
        )

    require(
        len(reference_diagnostics) == 96,
        "Incomplete reference diagnostics"
    )

    def summarize(rows):
        contamination = [
            r["floor_support_lexical_fraction"]
            for r in rows
            if r["floor_support_lexical_fraction"]
                is not None
        ]

        return {
            "fixtures": len(rows),
            "floor_ratio_quantiles": quantiles([
                r["floor_ratio"] for r in rows
            ]),
            "floor_support_lexical_fraction_quantiles":
                quantiles(contamination),
            "false_silence_total_ms": sum(
                r["false_silence_ms"]
                for r in rows
            ),
            "false_silence_quantiles_ms":
                quantiles([
                    r["false_silence_ms"]
                    for r in rows
                ]),
            "false_silence_at_floor_ms": sum(
                r["false_silence_at_floor_ms"]
                for r in rows
            ),
            "false_silence_above_floor_ms": sum(
                r["false_silence_above_floor_ms"]
                for r in rows
            ),
            "new_lexical_silence_ms": sum(
                r["new_lexical_silence_ms"]
                for r in rows
            ),
            "weighted_frame_delta": sum(
                r[
                    "lexical_to_silence_weighted_frame_delta"
                ]
                for r in rows
            ),
            "weighted_activity_delta": sum(
                r[
                    "lexical_to_silence_weighted_activity_delta"
                ]
                for r in rows
            )
        }

    groups = {
        "all": summarize(reference_diagnostics),
        "by_condition": {},
        "by_base": {},
        "by_duty_stratum": {},
        "by_contiguity": {}
    }

    for field, destination in (
        ("condition", "by_condition"),
        ("base_configuration", "by_base"),
        ("duty_stratum", "by_duty_stratum"),
        ("fully_contiguous", "by_contiguity")
    ):
        for value in sorted({
            r[field] for r in reference_diagnostics
        }):
            rows = [
                r for r in reference_diagnostics
                if r[field] == value
            ]

            groups[destination][str(value)] = (
                summarize(rows)
            )

    expected_false_silence = sum(
        r["false_silence_inserted_ms"]
        for r in silence_metrics
        if r["variant"] == "floor_subtraction"
    )

    require(
        abs(
            groups["all"]["false_silence_total_ms"]
            - expected_false_silence
        ) < 1e-5,
        "Aggregate false-silence parity failed"
    )

    report.update({
        "result": "diagnostics_completed",
        "fixtures": 96,
        "frozen_paths_reproduced": 384,
        "reference_overlap_checks": 96,
        "conditions": 16,
        "groups": groups,
        "reference_diagnostics_sha256":
            sha(out / "reference-diagnostics.json"),
        "limitations": [
            "Previously exposed synthetic development cohort",
            "Floor support means frames at or below p10",
            "Lexical occupancy is not isolated vocal power",
            "Fractional occupancy uses dry-source timing",
            "Reference-relative diagnostics are evaluation-only",
            "Score differences explain ranking of frozen paths",
            "No claim of optimal constrained alternatives",
            "No parameter selection or production promotion",
            "No natural singing or lexical recognition validation"
        ]
    })

    save("results.json", report)

    save("status.json", {
        "scientific_status": "executed"
    })

except Exception as exc:
    report["result"] = "incomplete"
    report["exception_type"] = type(exc).__name__

    report["diagnostic"] = str(exc).replace(
        str(Path.home()), "$HOME"
    )

    save("results.json", report)

    save("status.json", {
        "scientific_status": "incomplete"
    })

    raise

print(json.dumps(report, indent=2), flush=True)
