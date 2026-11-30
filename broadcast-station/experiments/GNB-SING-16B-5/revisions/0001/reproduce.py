import hashlib
import json
import math
import time
import traceback

from pathlib import Path

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

SR = 44100
BIN_SECONDS = .020

KINDS = (
    "sofa_acoustic",
    "sofa_uniform",
    "alternate_acoustic",
    "alternate_uniform"
)

RESULT = {
    "experiment": "GNB-SING-16B-5",
    "revision": 1,
    "complete": False,
    "diagnostic_only": True,
    "new_inference": False,
    "new_decoding": False,
    "new_posteriors_computed": False,
    "bias_correction_fitted": False,
    "fusion_weights_fitted": False,
    "production_changes": False,
    "natural_audio_accessed": False,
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

def journal(experiment):
    return (
        ROOT/"experiment-journals"
        /f"broadcast-station--{experiment}--1"
    )

def package(experiment):
    path = journal(experiment)/"package"

    manifest = read(path/"manifest.json")

    for entry in manifest["files"]:
        verified(
            path/entry["path"],
            entry["sha256"]
        )

    return path

def private(experiment):
    return Path(
        read(
            journal(experiment)/"registration.json"
        )["evidence_root"]
    )

def normalize(pmf, np):
    p = np.asarray(pmf, dtype=np.float64)

    require(
        np.isfinite(p).all()
        and (p >= 0).all(),
        "Invalid posterior probability"
    )

    require(
        abs(float(p.sum())-1) <= 1e-8,
        "Posterior normalization mismatch"
    )

    return p/p.sum()

def clock_for(info, kind, count, np):
    if kind.startswith("sofa"):
        return (
            np.arange(count)+.5
        )*info["sofa_frame_period_seconds"]

    return (
        info["alternate_first_center_seconds"]
        +np.arange(count)
        *info["alternate_frame_period_seconds"]
    )

def quantile(p, clock, q, np):
    cdf = np.cumsum(p)
    cdf[-1] = 1.0

    index = int(
        np.searchsorted(cdf, q, side="left")
    )

    return float(clock[index])

def metrics(p, clock, reference, np):
    p = normalize(p, np)

    median = quantile(p, clock, .5, np)
    lower = quantile(p, clock, .05, np)
    upper = quantile(p, clock, .95, np)

    mode = float(clock[int(p.argmax())])

    mean = float(np.dot(p, clock))

    positive = p[p > 0]

    return {
        "median_ms": median*1000,
        "mode_ms": mode*1000,
        "mean_ms": mean*1000,
        "signed_error_ms":
            (median-reference)*1000,
        "absolute_error_ms":
            abs(median-reference)*1000,
        "mode_error_ms":
            abs(mode-reference)*1000,
        "mean_error_ms":
            abs(mean-reference)*1000,
        "lower_90_ms": lower*1000,
        "upper_90_ms": upper*1000,
        "width_90_ms": (upper-lower)*1000,
        "reference_covered":
            lower <= reference <= upper,
        "mass_within_50ms":
            float(p[
                np.abs(clock-reference) <= .050
            ].sum()),
        "mass_within_100ms":
            float(p[
                np.abs(clock-reference) <= .100
            ].sum()),
        "entropy_nats":
            float(-np.sum(
                positive*np.log(positive)
            )),
        "peak_probability": float(p.max())
    }

def common_bins(p, clock, count, np):
    # Preserve mass instead of interpolating density.
    indices = np.floor(
        clock/BIN_SECONDS+1e-10
    ).astype(np.int64)

    require(
        indices.min() >= 0
        and indices.max() < count,
        "Common-clock projection overflow"
    )

    output = np.bincount(
        indices,
        weights=p,
        minlength=count
    ).astype(np.float64)

    require(
        abs(float(output.sum())-1) <= 1e-8,
        "Common-clock projection lost mass"
    )

    return output/output.sum()

def kl(p, q, np):
    positive = p > 0

    require(
        (q[positive] > 0).all(),
        "Invalid KL support"
    )

    return float(np.sum(
        p[positive]*np.log(
            p[positive]/q[positive]
        )
    ))

def compare(p, x, q, y, np):
    count = int(math.floor(
        max(float(x[-1]), float(y[-1]))
        /BIN_SECONDS
    ))+3

    a = common_bins(p, x, count, np)
    b = common_bins(q, y, count, np)

    m = (a+b)/2

    js = .5*kl(a, m, np)+.5*kl(b, m, np)

    overlap = float(np.minimum(a, b).sum())

    # Discrete 1-Wasserstein distance on shared bins.
    wasserstein = float(np.abs(
        np.cumsum(a)-np.cumsum(b)
    ).sum())*BIN_SECONDS*1000

    require(
        -1e-10 <= js <= math.log(2)+1e-10,
        "Jensen-Shannon bound violated"
    )

    return {
        "overlap": overlap,
        "jensen_shannon_nats": max(0.0, js),
        "wasserstein_ms": wasserstein
    }

def qualify_projection(np):
    p = np.array([.25, .75])
    x = np.array([.005, .025])

    identical = compare(p, x, p, x, np)

    require(
        abs(identical["overlap"]-1) <= 1e-12
        and identical["jensen_shannon_nats"] <= 1e-12
        and identical["wasserstein_ms"] <= 1e-12,
        "Identical distribution control failed"
    )

    a = np.array([1.0])
    b = np.array([1.0])

    disjoint = compare(
        a, np.array([.005]),
        b, np.array([.045]), np
    )

    require(
        abs(disjoint["overlap"]) <= 1e-12
        and abs(
            disjoint["jensen_shannon_nats"]
            -math.log(2)
        ) <= 1e-12
        and abs(
            disjoint["wasserstein_ms"]-40
        ) <= 1e-10,
        "Disjoint distribution control failed"
    )

    symmetric = compare(
        p, x,
        np.array([.6, .4]),
        np.array([.005, .045]), np
    )

    reverse = compare(
        np.array([.6, .4]),
        np.array([.005, .045]),
        p, x, np
    )

    require(
        all(
            abs(symmetric[k]-reverse[k]) <= 1e-12
            for k in symmetric
        ),
        "Posterior comparison symmetry failed"
    )

    return {
        "passed": 3,
        "common_bin_ms": BIN_SECONDS*1000
    }

def summarize(rows, np):
    require(bool(rows), "Empty aggregate")

    output = {
        "occurrences": len(rows)
    }

    for kind in KINDS:
        values = [row[kind] for row in rows]

        signed = np.asarray([
            value["signed_error_ms"]
            for value in values
        ])

        errors = np.abs(signed)

        output[kind] = {
            "mae_ms": float(errors.mean()),
            "median_absolute_error_ms":
                float(np.median(errors)),
            "median_signed_bias_ms":
                float(np.median(signed)),
            "mean_signed_bias_ms":
                float(signed.mean()),
            "signed_error_p10_ms":
                float(np.percentile(signed, 10)),
            "signed_error_p90_ms":
                float(np.percentile(signed, 90)),
            "late_occurrences": int((signed > 0).sum()),
            "early_occurrences": int((signed < 0).sum()),
            "within_50ms": int((errors <= 50).sum()),
            "within_100ms": int((errors <= 100).sum()),
            "reference_covered": sum(
                value["reference_covered"]
                for value in values
            ),
            "mean_90_width_ms": float(np.mean([
                value["width_90_ms"]
                for value in values
            ])),
            "narrow_interval_reference_miss": sum(
                value["width_90_ms"] <= 100
                and not value["reference_covered"]
                for value in values
            ),
            "confident_wrong_over_100ms": sum(
                value["width_90_ms"] <= 100
                and value["absolute_error_ms"] > 100
                for value in values
            )
        }

    s = np.asarray([
        row["sofa_acoustic"]["absolute_error_ms"]
        for row in rows
    ])

    a = np.asarray([
        row["alternate_acoustic"]["absolute_error_ms"]
        for row in rows
    ])

    oracle = np.minimum(s, a)

    output["complementarity"] = {
        "sofa_better":
            int((s < a-1e-6).sum()),
        "alternate_better":
            int((a < s-1e-6).sum()),
        "tied":
            int((np.abs(s-a) <= 1e-6).sum()),
        "both_within_50ms":
            int(((s <= 50) & (a <= 50)).sum()),
        "either_within_50ms":
            int(((s <= 50) | (a <= 50)).sum()),
        "both_within_100ms":
            int(((s <= 100) & (a <= 100)).sum()),
        "either_within_100ms":
            int(((s <= 100) | (a <= 100)).sum()),
        "neither_within_100ms":
            int(((s > 100) & (a > 100)).sum()),
        "reference_informed_oracle_mae_ms":
            float(oracle.mean()),
        "oracle_is_deployable": False,
        "mean_median_disagreement_ms":
            float(np.mean([
                abs(
                    row["sofa_acoustic"]["median_ms"]
                    -row["alternate_acoustic"]["median_ms"]
                )
                for row in rows
            ])),
        "mean_posterior_overlap":
            float(np.mean([
                row["posterior_comparison"]["overlap"]
                for row in rows
            ])),
        "mean_jensen_shannon_nats":
            float(np.mean([
                row["posterior_comparison"][
                    "jensen_shannon_nats"
                ]
                for row in rows
            ])),
        "mean_wasserstein_ms":
            float(np.mean([
                row["posterior_comparison"][
                    "wasserstein_ms"
                ]
                for row in rows
            ]))
    }

    return output

def duration_group(ms):
    if ms < 150:
        return "under_150ms"

    if ms < 500:
        return "150_to_499ms"

    if ms < 1000:
        return "500_to_999ms"

    return "1000ms_or_longer"

def main():
    import numpy as np

    started = time.monotonic()

    save("results.json", RESULT)

    RESULT["projection_qualification"] = (
        qualify_projection(np)
    )

    p15 = package("GNB-SING-15B")
    p16 = package("GNB-SING-16B-4")

    old = private("GNB-SING-15B")
    current = private("GNB-SING-16B-4")

    previous = read(p16/"results.json")

    require(
        previous["complete"]
        and previous["posterior_packages"] == 24
        and previous["total_metric_rows"] == 496
        and previous["mixture_qualification"]["passed"] == 80
        and previous["base_posterior_qualification"]["passed"] == 150,
        "Parent posterior qualification incomplete"
    )

    frozen = read(p16/"posterior-freeze.json")

    inventory = read(verified(
        p16/"posterior-inventory.json",
        frozen["inventory_sha256"]
    ))

    verified(
        p16/"pronunciation-diagnostics.json",
        frozen["pronunciation_diagnostics_sha256"]
    )

    cohort = read(verified(
        p15/"cohort-freeze.json",
        "bc334cdb7982095dc37364128b39e11b5f22245ddd54d90b3f5d419ca627382a"
    ))

    inputs = read(verified(
        p15/"inputs.json",
        cohort["inputs_sha256"]
    ))

    references = {
        row["fixture"]: row
        for row in read(verified(
            p15/"reference-index.json",
            cohort["references_sha256"]
        ))
    }

    indexed = {
        row["fixture"]: row
        for row in inventory
    }

    original_metrics = {
        (
            row["fixture"],
            row["occurrence"],
            row["kind"]
        ): row
        for row in read(
            p16/"occurrence-metrics.json"
        )
    }

    require(
        len(inputs) == len(indexed)
        == len(references) == 24,
        "Incomplete frozen cohort"
    )

    require(
        len(original_metrics) == 496,
        "Incomplete parent metrics"
    )

    rows = []
    ordering = []

    maximum_metric_residual = 0.0

    for item in inputs:
        fixture = item["fixture"]
        info = indexed[fixture]

        reference = read(verified(
            old/"references"/(fixture+".json"),
            references[fixture]["reference_sha256"]
        ))

        require(
            item["audio_sha256"]
            == reference["audio_sha256"]
            == info["audio_sha256"],
            "Frozen recording identity mismatch"
        )

        require(
            [s["phone"] for s in reference["segments"]]
            == item["phones"],
            "Occurrence identity mismatch"
        )

        path = verified(
            current/"private-occurrence-posteriors"
            /(fixture+".npz"),
            info["posterior_sha256"]
        )

        with np.load(
            path, allow_pickle=False
        ) as captured:

            arrays = {}
            clocks = {}

            for kind in KINDS:
                raw = captured[kind+"_entry"]

                require(
                    len(raw) == len(item["phones"]),
                    "Posterior occurrence count mismatch"
                )

                arrays[kind] = [
                    normalize(p, np) for p in raw
                ]

                clocks[kind] = clock_for(
                    info, kind, raw.shape[1], np
                )

                require(
                    np.max(raw[:, -1]) <= 1e-12,
                    "Impossible terminal entry mass"
                )

            for occurrence, segment in enumerate(
                reference["segments"]
            ):
                phone = segment["phone"]

                onset = segment["start_sample"]/SR

                duration = (
                    segment["end_sample"]
                    -segment["start_sample"]
                )/SR*1000

                repeated = (
                    occurrence > 0
                    and item["phones"][occurrence-1] == phone
                ) or (
                    occurrence+1 < len(item["phones"])
                    and item["phones"][occurrence+1] == phone
                )

                row = {
                    "fixture": fixture,
                    "configuration":
                        reference["base_configuration"],
                    "condition": reference["condition"],
                    "occurrence": occurrence,
                    "phone": phone,
                    "repeated_label": repeated,
                    "duration_ms": duration,
                    "duration_group": duration_group(duration),
                    "reference_onset_ms": onset*1000,
                    "position": (
                        "first" if occurrence == 0
                        else "last" if occurrence ==
                            len(item["phones"])-1
                        else "interior"
                    )
                }

                for kind in KINDS:
                    value = metrics(
                        arrays[kind][occurrence],
                        clocks[kind],
                        onset, np
                    )

                    parent = original_metrics[
                        (fixture, occurrence, kind)
                    ]

                    residual = abs(
                        value["absolute_error_ms"]
                        -parent["absolute_entry_error_ms"]
                    )

                    maximum_metric_residual = max(
                        maximum_metric_residual,
                        residual
                    )

                    require(
                        residual <= 1e-8,
                        "Parent metric reproduction mismatch"
                    )

                    row[kind] = value

                row["posterior_comparison"] = compare(
                    arrays["sofa_acoustic"][occurrence],
                    clocks["sofa_acoustic"],
                    arrays["alternate_acoustic"][occurrence],
                    clocks["alternate_acoustic"],
                    np
                )

                rows.append(row)

            # Audit marginal ordering.
            # This is not a joint pairwise probability.

            for occurrence in range(len(item["phones"])-1):
                repeated_pair = (
                    item["phones"][occurrence]
                    == item["phones"][occurrence+1]
                )

                for kind in KINDS:
                    first = arrays[kind][occurrence]
                    second = arrays[kind][occurrence+1]
                    clock = clocks[kind]

                    cdf_first = np.cumsum(first)
                    cdf_second = np.cumsum(second)

                    violation = float(max(
                        0.0,
                        np.max(cdf_second-cdf_first)
                    ))

                    require(
                        violation <= 1e-8,
                        "Occurrence marginal ordering violated"
                    )

                    gap = 1000*(
                        quantile(second, clock, .5, np)
                        -quantile(first, clock, .5, np)
                    )

                    ordering.append({
                        "fixture": fixture,
                        "kind": kind,
                        "first_occurrence": occurrence,
                        "repeated_pair": repeated_pair,
                        "median_entry_gap_ms": gap,
                        "maximum_cdf_order_violation":
                            violation
                    })

        print("Audited", fixture, flush=True)

    require(len(rows) == 124, "Incomplete occurrence audit")

    require(
        len(ordering) == (124-24)*4,
        "Incomplete adjacent-occurrence audit"
    )

    def grouped(field):
        return {
            str(value): summarize([
                row for row in rows
                if row[field] == value
            ], np)
            for value in sorted({
                row[field] for row in rows
            })
        }

    save("occurrence-audit.json", rows)
    save("ordering-audit.json", ordering)

    RESULT.update({
        "complete": True,
        "recordings": 24,
        "occurrences": len(rows),
        "reproduced_parent_metrics":
            len(original_metrics),
        "maximum_parent_metric_residual_ms":
            maximum_metric_residual,
        "overall": summarize(rows, np),
        "by_phone": grouped("phone"),
        "by_condition": grouped("condition"),
        "by_configuration": grouped("configuration"),
        "by_duration": grouped("duration_group"),
        "by_position": grouped("position"),
        "by_repetition": grouped("repeated_label"),
        "ordering": {
            "adjacent_pair_checks": len(ordering),
            "repeated_pair_checks": sum(
                row["repeated_pair"]
                for row in ordering
            ),
            "maximum_cdf_order_violation": max(
                row["maximum_cdf_order_violation"]
                for row in ordering
            ),
            "negative_median_gaps": sum(
                row["median_entry_gap_ms"] < -1e-6
                for row in ordering
            )
        },
        "elapsed_seconds": time.monotonic()-started,
        "limitations": [
            "Previously exposed synthetic cohort.",
            "Four conditions per shared base configuration.",
            "Occurrences are not independent samples.",
            "CTC entry is not physical onset.",
            "Common-bin overlap depends on chosen bin width.",
            "Posterior intervals are not calibrated onset intervals.",
            "Oracle selection uses reference timing.",
            "No production selector or fusion mechanism fitted.",
            "No independent natural singing validation."
        ]
    })

    save("results.json", RESULT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== TEMPORAL BIAS AUDIT COMPLETE ===")

    print(json.dumps({
        "overall": RESULT["overall"],
        "ordering": RESULT["ordering"]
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
