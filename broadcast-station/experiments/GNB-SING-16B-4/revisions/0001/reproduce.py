import hashlib
import itertools
import json
import math
import shutil
import sys
import time
import traceback

from collections import Counter
from pathlib import Path

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

SR = 44100
ALT_DT = 0.020
ALT_CENTER = 199.5/16000

RESULT = {
    "experiment": "GNB-SING-16B-4",
    "revision": 1,
    "complete": False,
    "new_inference": False,
    "new_waveforms": False,
    "decoder_tuning": False,
    "reference_conditioned_decoding": False,
    "natural_audio_accessed": False,
    "production_changes": False,
    "ai_assistance": "ChatGPT"
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(
            handle, "sha256"
        ).hexdigest()

def save(name, value):
    path = OUT/name
    tmp = path.with_suffix(path.suffix+".tmp")

    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )+"\n"
    )

    tmp.replace(path)

def verified(path, expected):
    require(
        Path(path).is_file(),
        "Required evidence missing"
    )

    require(
        sha(path) == expected,
        "Evidence checksum mismatch: "+Path(path).name
    )

    return Path(path)

def journal(experiment):
    return (
        ROOT/"experiment-journals"
        /f"broadcast-station--{experiment}--1"
    )

def package(experiment):
    p = journal(experiment)/"package"

    manifest = read(p/"manifest.json")

    for entry in manifest["files"]:
        verified(
            p/entry["path"],
            entry["sha256"]
        )

    return p

def private(experiment):
    return Path(
        read(
            journal(experiment)/"registration.json"
        )["evidence_root"]
    )

def log_softmax(raw, np):
    matrix = raw.astype(np.float64, copy=True)

    matrix -= matrix.max(axis=1, keepdims=True)

    matrix -= np.log(
        np.exp(matrix).sum(axis=1, keepdims=True)
    )

    return matrix

def alternatives(phones, mapping):
    result = []

    for phone in phones:
        choices = sorted({
            tuple(option["ids"])
            for option in mapping[phone]
        })

        require(bool(choices), "Unmapped phoneme")
        require(all(choices), "Empty token sequence")

        result.append(choices)

    return result

def mixture(logp, choices, blank, posterior, np):
    """
    Exact marginalization over pronunciation hypotheses.

    Every occurrence retains its own token boundaries.
    Hypotheses have equal prior mass.
    Identical flattened sequences may have different
    occurrence assignments; retain these explicitly.
    """

    count = math.prod(map(len, choices))

    require(count > 0, "No pronunciation hypotheses")

    # Qualified posterior implementation uses blank ID 0.
    # Compact vocabulary remapping preserves emissions.

    labels = sorted({
        token
        for options in choices
        for option in options
        for token in option
    })

    require(blank not in labels, "Blank inside lexical target")

    order = [blank]+labels
    remap = {old: new for new, old in enumerate(order)}
    matrix = logp[:, order]

    hypotheses = []
    cache = {}
    flattened_counts = Counter()

    for selected in itertools.product(*choices):
        target = tuple(
            token
            for sequence in selected
            for token in sequence
        )

        flattened_counts[target] += 1

        if target not in cache:
            remapped = tuple(
                remap[token] for token in target
            )

            cache[target] = posterior.forward_backward(
                matrix, remapped
            )

        fit = cache[target]

        if fit is None:
            continue

        first = []
        last = []
        cursor = 0

        for sequence in selected:
            first.append(cursor)
            cursor += len(sequence)
            last.append(cursor-1)

        hypotheses.append({
            "choices": selected,
            "first": first,
            "last": last,
            "target": target,
            "logz": fit["log_partition"]
        })

    require(bool(hypotheses), "No feasible pronunciation path")

    values = np.asarray([
        row["logz"]-math.log(count)
        for row in hypotheses
    ])

    logz = float(np.logaddexp.reduce(values))
    weights = np.exp(values-logz)

    require(
        abs(float(weights.sum())-1.0) <= 1e-8,
        "Hypothesis normalization mismatch"
    )

    T = len(logp)
    N = len(choices)

    entry = np.zeros((N, T+1))
    exit = np.zeros_like(entry)

    option_mass = [
        {option: 0.0 for option in options}
        for options in choices
    ]

    for hypothesis, weight in zip(hypotheses, weights):
        fit = cache[hypothesis["target"]]

        for occurrence in range(N):
            entry[occurrence] += (
                weight*fit["entry"][
                    hypothesis["first"][occurrence]
                ]
            )

            exit[occurrence] += (
                weight*fit["exit"][
                    hypothesis["last"][occurrence]
                ]
            )

            option_mass[occurrence][
                hypothesis["choices"][occurrence]
            ] += float(weight)

    residual = max(
        float(np.max(np.abs(entry.sum(axis=1)-1))),
        float(np.max(np.abs(exit.sum(axis=1)-1))),
        max(
            abs(sum(options.values())-1)
            for options in option_mass
        )
    )

    require(
        residual <= 1e-8,
        "Occurrence normalization mismatch"
    )

    return {
        "entry": entry,
        "exit": exit,
        "log_partition": logz,
        "hypotheses": count,
        "feasible_hypotheses": len(hypotheses),
        "unique_flattened_targets": len(cache),
        "duplicate_flattened_hypotheses":
            count-len(cache),
        "normalization_residual": residual,
        "alternative_posteriors": [
            [
                {
                    "ids": list(option),
                    "posterior": weight
                }
                for option, weight in options.items()
            ]
            for options in option_mass
        ]
    }

def oracle(logp, choices, blank, np):
    """
    Independent tiny raw-path enumeration.

    Evaluate every pronunciation hypothesis against
    every raw CTC label path, retaining occurrence identity.
    """

    T, C = logp.shape
    N = len(choices)

    records = []

    for selected in itertools.product(*choices):
        target = tuple(
            token
            for option in selected
            for token in option
        )

        first = []
        last = []
        cursor = 0

        for option in selected:
            first.append(cursor)
            cursor += len(option)
            last.append(cursor-1)

        for raw in itertools.product(range(C), repeat=T):
            sequence = []
            starts = []
            ends = []

            previous = blank

            for t, token in enumerate(raw):
                if token != blank:
                    if token != previous:
                        sequence.append(token)
                        starts.append(t)
                        ends.append(t+1)
                    else:
                        ends[-1] = t+1

                previous = token

            if tuple(sequence) != target:
                continue

            score = math.fsum(
                float(logp[t, token])
                for t, token in enumerate(raw)
            )

            records.append((
                score,
                [starts[i] for i in first],
                [ends[i] for i in last]
            ))

    if not records:
        return None

    partition = float(np.logaddexp.reduce([
        row[0] for row in records
    ]))

    entry = np.zeros((N, T+1))
    exit = np.zeros_like(entry)

    for score, starts, ends in records:
        weight = math.exp(score-partition)

        for occurrence in range(N):
            entry[occurrence, starts[occurrence]] += weight
            exit[occurrence, ends[occurrence]] += weight

    return {
        "entry": entry,
        "exit": exit,
        "log_partition": (
            partition
            -math.log(math.prod(map(len, choices)))
        )
    }

def qualify_mixture(posterior, np):
    rng = np.random.default_rng(20261130)

    cases = [
        [[(1,)]],
        [[(1,)], [(1,)]],
        [[(1,)], [(2,)]],
        [[(1,), (2,)], [(1,)]],
        [[(1,), (1, 2)], [(2,)]],
        [[(1,), (1, 2)], [(2, 1), (1,)]],
        [[(1, 1)], [(2,)]],
        [[(0,)], [(0, 1)]]
    ]

    count = 0
    feasible = 0
    impossible = 0
    maximum = 0.0

    for index, choices in enumerate(cases):
        blank = 2 if index == len(cases)-1 else 0

        for frames in range(1, 6):
            raw = log_softmax(
                rng.normal(size=(frames, 3)), np
            )

            for matrix in (raw, np.zeros_like(raw)):
                expected = oracle(
                    matrix, choices, blank, np
                )

                try:
                    actual = mixture(
                        matrix, choices,
                        blank, posterior, np
                    )
                except RuntimeError as exc:
                    if str(exc) != "No feasible pronunciation path":
                        raise

                    actual = None

                count += 1

                require(
                    (actual is None) == (expected is None),
                    "Oracle feasibility mismatch"
                )

                if actual is None:
                    impossible += 1
                    continue

                feasible += 1

                residual = max(
                    abs(
                        actual["log_partition"]
                        -expected["log_partition"]
                    ),
                    float(np.max(np.abs(
                        actual["entry"]-expected["entry"]
                    ))),
                    float(np.max(np.abs(
                        actual["exit"]-expected["exit"]
                    )))
                )

                require(
                    residual <= 1e-10,
                    "Mixture oracle mismatch"
                )

                maximum = max(maximum, residual)

    require(count == 80, "Incomplete oracle suite")

    return {
        "comparisons": count,
        "passed": count,
        "feasible": feasible,
        "impossible": impossible,
        "maximum_absolute_residual": maximum
    }

def pmf_metrics(pmf, clock, reference, np):
    require(
        abs(float(pmf.sum())-1) <= 1e-8,
        "Invalid entry distribution"
    )

    p = pmf/pmf.sum()

    cdf = np.cumsum(p)
    cdf[-1] = 1.0

    def quantile(q):
        index = int(
            np.searchsorted(cdf, q, side="left")
        )

        return float(clock[index])

    median = quantile(.5)
    lower = quantile(.05)
    upper = quantile(.95)

    positive = p[p > 0]

    return {
        "median_entry_ms": median*1000,
        "signed_entry_error_ms":
            (median-reference)*1000,
        "absolute_entry_error_ms":
            abs(median-reference)*1000,
        "central_90_width_ms":
            (upper-lower)*1000,
        "reference_inside_central_90":
            lower <= reference <= upper,
        "reference_50ms_mass":
            float(p[np.abs(clock-reference) <= .050].sum()),
        "reference_100ms_mass":
            float(p[np.abs(clock-reference) <= .100].sum()),
        "entry_entropy_nats":
            float(-np.sum(positive*np.log(positive))),
        "peak_probability": float(p.max())
    }

def summarize(rows, np):
    result = {}

    for kind in (
        "sofa_acoustic",
        "sofa_uniform",
        "alternate_acoustic",
        "alternate_uniform"
    ):
        selected = [
            row for row in rows if row["kind"] == kind
        ]

        if not selected:
            continue

        errors = np.asarray([
            row["absolute_entry_error_ms"]
            for row in selected
        ])

        result[kind] = {
            "occurrences": len(selected),
            "entry_mae_ms": float(errors.mean()),
            "entry_median_error_ms":
                float(np.median(errors)),
            "entry_p95_error_ms":
                float(np.percentile(errors, 95)),
            "entry_bias_ms": float(np.mean([
                row["signed_entry_error_ms"]
                for row in selected
            ])),
            "within_50ms":
                int((errors <= 50).sum()),
            "within_100ms":
                int((errors <= 100).sum()),
            "mean_90_interval_width_ms":
                float(np.mean([
                    row["central_90_width_ms"]
                    for row in selected
                ])),
            "reference_90_interval_coverage":
                float(np.mean([
                    row["reference_inside_central_90"]
                    for row in selected
                ])),
            "mean_reference_50ms_mass":
                float(np.mean([
                    row["reference_50ms_mass"]
                    for row in selected
                ])),
            "mean_reference_100ms_mass":
                float(np.mean([
                    row["reference_100ms_mass"]
                    for row in selected
                ]))
        }

    return result

def paired(rows, np):
    indexed = {
        (
            row["fixture"],
            row["occurrence"],
            row["kind"]
        ): row
        for row in rows
    }

    result = {}

    comparisons = [
        ("alternate_acoustic", "alternate_uniform"),
        ("sofa_acoustic", "sofa_uniform"),
        ("alternate_acoustic", "sofa_acoustic")
    ]

    occurrences = sorted({
        (row["fixture"], row["occurrence"])
        for row in rows
    })

    for first, second in comparisons:
        differences = np.asarray([
            indexed[(fixture, occurrence, first)][
                "absolute_entry_error_ms"
            ]
            -indexed[(fixture, occurrence, second)][
                "absolute_entry_error_ms"
            ]
            for fixture, occurrence in occurrences
        ])

        result[first+"_vs_"+second] = {
            "occurrences": len(differences),
            "mae_difference_ms":
                float(differences.mean()),
            "improved":
                int((differences < -1e-6).sum()),
            "worsened":
                int((differences > 1e-6).sum()),
            "tied":
                int((np.abs(differences) <= 1e-6).sum()),
            "regressions_over_100ms":
                int((differences > 100).sum())
        }

    return result

def main():
    import numpy as np
    import yaml

    started = time.monotonic()

    save("results.json", RESULT)

    p15 = package("GNB-SING-15B")
    p16 = package("GNB-SING-16B-3")

    old = private("GNB-SING-15B")
    new = private("GNB-SING-16B-3")

    source = verified(
        p15/"posterior.py",
        "6b1634162f2c567569143edfe311b79da7864ea5818d0bc1ed4e3858d70b05d7"
    )

    shutil.copy2(source, OUT/"posterior.py")

    sys.path.insert(0, str(OUT))

    import posterior

    qualification = posterior.qualify()

    require(
        qualification["passed"] == 150,
        "Existing posterior qualification failed"
    )

    RESULT["base_posterior_qualification"] = qualification

    mixture_qualification = qualify_mixture(
        posterior, np
    )

    RESULT["mixture_qualification"] = mixture_qualification

    print(
        "Posterior oracle comparisons:",
        150+mixture_qualification["passed"],
        flush=True
    )

    cohort = read(verified(
        p15/"cohort-freeze.json",
        "bc334cdb7982095dc37364128b39e11b5f22245ddd54d90b3f5d419ca627382a"
    ))

    freeze15 = read(verified(
        p15/"prediction-freeze.json",
        "f016cc2b0a84302ddf333d53406a113287cba517f99fbea5f0de9b7162509145"
    ))

    inputs = read(verified(
        p15/"inputs.json",
        cohort["inputs_sha256"]
    ))

    old_index = {
        row["fixture"]: row
        for row in read(verified(
            p15/"emission-inventory.json",
            freeze15["emission_inventory_sha256"]
        ))
    }

    freeze16 = read(
        p16/"alternate-emission-freeze.json"
    )

    new_index = {
        row["fixture"]: row
        for row in read(verified(
            p16/"alternate-emission-inventory.json",
            freeze16["inventory_sha256"]
        ))
    }

    mapping_record = read(verified(
        p16/"mapping-freeze.json",
        freeze16["mapping_sha256"]
    ))

    mapping = mapping_record["candidate_mappings"]
    blank = mapping_record["ctc_blank_id"]

    vocab_path = verified(
        Path.home()/"Land of Misfit Models"
        /"SOFA-combined/vocab.yaml",
        "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
    )

    vocab = yaml.safe_load(vocab_path.read_text())

    require(
        len(inputs) == len(old_index)
        == len(new_index) == 24,
        "Incomplete frozen source cohort"
    )

    require(
        sum(len(item["phones"]) for item in inputs) == 124,
        "Occurrence count mismatch"
    )

    require(vocab["SP"] == 0, "Unexpected SOFA blank identity")

    posterior_dir = OUT/"private-occurrence-posteriors"
    posterior_dir.mkdir()

    inventory = []
    diagnostics = []

    # References are not opened during this phase.
    # Only known token sequences and frozen emissions are used.

    for item in inputs:
        fixture = item["fixture"]

        old_row = old_index[fixture]
        new_row = new_index[fixture]

        require(
            item["audio_sha256"]
            == old_row["audio_sha256"]
            == new_row["source_sha256"],
            "Frozen source audio mismatch"
        )

        with np.load(
            verified(
                old/"private-emissions"/(fixture+".npz"),
                old_row["emission_sha256"]
            ),
            allow_pickle=False
        ) as captured:
            sofa = log_softmax(
                captured["ctc_logits"], np
            )

        with np.load(
            verified(
                new/"private-alternate-emissions"
                /(fixture+".npz"),
                new_row["emission_sha256"]
            ),
            allow_pickle=False
        ) as captured:
            alternate = log_softmax(
                captured["logits"], np
            )

        require(
            sofa.shape == (old_row["frames"], 40)
            and alternate.shape == (new_row["frames"], 392),
            "Unexpected emission dimensions"
        )

        require(
            np.isfinite(sofa).all()
            and np.isfinite(alternate).all(),
            "Nonfinite frozen emissions"
        )

        target = tuple(
            vocab[phone] for phone in item["phones"]
        )

        choices = alternatives(
            item["phones"], mapping
        )

        sofa_acoustic = posterior.forward_backward(
            sofa, target
        )

        sofa_uniform = posterior.forward_backward(
            np.zeros_like(sofa), target
        )

        require(
            sofa_acoustic is not None
            and sofa_uniform is not None,
            "Infeasible SOFA posterior"
        )

        alternate_acoustic = mixture(
            alternate, choices,
            blank, posterior, np
        )

        alternate_uniform = mixture(
            np.zeros_like(alternate), choices,
            blank, posterior, np
        )

        fits = {
            "sofa_acoustic": sofa_acoustic,
            "sofa_uniform": sofa_uniform,
            "alternate_acoustic": alternate_acoustic,
            "alternate_uniform": alternate_uniform
        }

        destination = posterior_dir/(fixture+".npz")

        arrays = {}

        for kind, fit in fits.items():
            arrays[kind+"_entry"] = fit["entry"]
            arrays[kind+"_exit"] = fit["exit"]

        np.savez_compressed(destination, **arrays)

        inventory.append({
            "fixture": fixture,
            "audio_sha256": item["audio_sha256"],
            "posterior_sha256": sha(destination),
            "occurrences": len(target),
            "sofa_frame_period_seconds":
                old_row["frame_period_seconds"],
            "alternate_frame_period_seconds": ALT_DT,
            "alternate_first_center_seconds": ALT_CENTER
        })

        diagnostics.append({
            "fixture": fixture,
            "hypotheses": alternate_acoustic["hypotheses"],
            "feasible_hypotheses":
                alternate_acoustic["feasible_hypotheses"],
            "unique_flattened_targets":
                alternate_acoustic["unique_flattened_targets"],
            "duplicate_flattened_hypotheses":
                alternate_acoustic["duplicate_flattened_hypotheses"],
            "normalization_residual": max(
                alternate_acoustic["normalization_residual"],
                alternate_uniform["normalization_residual"]
            ),
            "acoustic_alternative_posteriors":
                alternate_acoustic["alternative_posteriors"],
            "uniform_alternative_posteriors":
                alternate_uniform["alternative_posteriors"]
        })

        save("posterior-inventory.json", inventory)
        save("pronunciation-diagnostics.json", diagnostics)

        print(
            f"{len(inventory)}/24 posterior packages frozen",
            flush=True
        )

    require(len(inventory) == 24, "Incomplete posterior freeze")

    save("posterior-freeze.json", {
        "inventory_sha256":
            sha(OUT/"posterior-inventory.json"),
        "pronunciation_diagnostics_sha256":
            sha(OUT/"pronunciation-diagnostics.json"),
        "mapping_sha256": freeze16["mapping_sha256"],
        "reference_intervals_opened": False,
        "pronunciation_prior":
            "Equal mass per complete pronunciation hypothesis",
        "uniform_control":
            "Zero log emission weights, identical hypothesis prior",
        "entry_clock":
            "First occupied token frame; native frame centers"
    })

    RESULT["posterior_packages"] = len(inventory)

    # Only after the complete posterior freeze
    # are construction-defined timestamps opened.

    references = {
        row["fixture"]: row
        for row in read(verified(
            p15/"reference-index.json",
            cohort["references_sha256"]
        ))
    }

    indexed = {
        item["fixture"]: item for item in inventory
    }

    rows = []

    for item in inputs:
        fixture = item["fixture"]

        reference = read(verified(
            old/"references"/(fixture+".json"),
            references[fixture]["reference_sha256"]
        ))

        require(
            reference["audio_sha256"]
            == item["audio_sha256"],
            "Reference audio identity mismatch"
        )

        require(
            [s["phone"] for s in reference["segments"]]
            == item["phones"],
            "Reference occurrence identity mismatch"
        )

        info = indexed[fixture]

        with np.load(
            verified(
                posterior_dir/(fixture+".npz"),
                info["posterior_sha256"]
            ),
            allow_pickle=False
        ) as captured:

            for occurrence, segment in enumerate(
                reference["segments"]
            ):
                phone = segment["phone"]

                repeated = (
                    occurrence > 0
                    and item["phones"][occurrence-1] == phone
                ) or (
                    occurrence+1 < len(item["phones"])
                    and item["phones"][occurrence+1] == phone
                )

                onset = segment["start_sample"]/SR

                for kind in (
                    "sofa_acoustic",
                    "sofa_uniform",
                    "alternate_acoustic",
                    "alternate_uniform"
                ):
                    pmf = captured[
                        kind+"_entry"
                    ][occurrence]

                    require(
                        abs(float(pmf[-1])) <= 1e-12,
                        "Impossible terminal entry"
                    )

                    if kind.startswith("sofa"):
                        dt = info[
                            "sofa_frame_period_seconds"
                        ]

                        clock = (
                            np.arange(len(pmf))+.5
                        )*dt

                    else:
                        clock = (
                            ALT_CENTER
                            +np.arange(len(pmf))*ALT_DT
                        )

                    metrics = pmf_metrics(
                        pmf, clock, onset, np
                    )

                    rows.append({
                        "fixture": fixture,
                        "condition": reference["condition"],
                        "configuration":
                            reference["base_configuration"],
                        "occurrence": occurrence,
                        "phone": phone,
                        "repeated_label": repeated,
                        "kind": kind,
                        "reference_onset_ms": onset*1000,
                        **metrics
                    })

    require(
        len(rows) == 496,
        "Incomplete occurrence scoring"
    )

    frozen = read(OUT/"posterior-freeze.json")

    require(
        frozen["inventory_sha256"]
        == sha(OUT/"posterior-inventory.json")
        and frozen["pronunciation_diagnostics_sha256"]
        == sha(OUT/"pronunciation-diagnostics.json"),
        "Frozen posterior evidence changed"
    )

    save("occurrence-metrics.json", rows)

    RESULT.update({
        "complete": True,
        "scored_occurrences_per_condition": 124,
        "total_metric_rows": len(rows),
        "overall": summarize(rows, np),
        "paired_comparisons": paired(rows, np),
        "by_phone": {
            phone: summarize([
                row for row in rows
                if row["phone"] == phone
            ], np)
            for phone in sorted({
                row["phone"] for row in rows
            })
        },
        "by_condition": {
            condition: summarize([
                row for row in rows
                if row["condition"] == condition
            ], np)
            for condition in sorted({
                row["condition"] for row in rows
            })
        },
        "repeated_occurrences": summarize([
            row for row in rows
            if row["repeated_label"]
        ], np),
        "total_pronunciation_hypotheses": sum(
            row["hypotheses"]
            for row in diagnostics
        ),
        "duplicate_flattened_hypotheses": sum(
            row["duplicate_flattened_hypotheses"]
            for row in diagnostics
        ),
        "maximum_normalization_residual": max(
            row["normalization_residual"]
            for row in diagnostics
        ),
        "elapsed_seconds": time.monotonic()-started,
        "limitations": [
            "Known phoneme sequences supplied.",
            "Synthetic structural reference intervals only.",
            "CTC entry time is not physical phoneme onset.",
            "Pronunciation alternatives are not acoustically validated.",
            "Uniform path controls depend on target topology.",
            "Equal hypothesis priors are not pronunciation frequency estimates.",
            "Alternative sequence lengths affect CTC partition mass.",
            "No absolute recognition accuracy established.",
            "No production promotion."
        ]
    })

    save("results.json", RESULT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== OCCURRENCE POSTERIOR COMPARISON ===")

    print(json.dumps({
        "overall": RESULT["overall"],
        "paired_comparisons": RESULT["paired_comparisons"],
        "elapsed_seconds": RESULT["elapsed_seconds"]
    }, indent=2))

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT/"private-error.log").write_text(
            traceback.format_exc()
        )

        raise
