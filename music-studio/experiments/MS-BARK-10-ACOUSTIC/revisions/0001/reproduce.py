import os
import json
import hashlib
import math
from pathlib import Path

import numpy as np
import scipy
from scipy.io import wavfile
from scipy.signal import find_peaks

OUT = Path(__file__).resolve().parent

RATE = 24000
WINDOW = 3 * RATE

GEN = Path(os.environ["GEN"])
COND = Path(os.environ["COND"])

EPS = 1e-12

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def save(name, value):

    path = OUT / name

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    temp.replace(path)

def rms(x):

    x = np.asarray(x, dtype=np.float64)

    return float(
        np.sqrt(np.mean(x * x))
    )

def frames(x, length, hop):

    x = np.asarray(
        x,
        dtype=np.float64
    )

    if len(x) < length:
        return np.empty(
            (0, length),
            dtype=np.float64
        )

    return np.lib.stride_tricks.sliding_window_view(
        x, length
    )[::hop]

def distribution_distance(a, b):

    # Hellinger distance between normalized
    # nonnegative distributions.

    if a is None or b is None:
        return None

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if a.sum() <= EPS or b.sum() <= EPS:
        return None

    a = a / a.sum()
    b = b / b.sum()

    return float(
        np.linalg.norm(
            np.sqrt(a) - np.sqrt(b)
        ) / np.sqrt(2)
    )

def spectrum(x):

    nfft = 4096

    f = frames(
        x,
        nfft,
        480
    )

    if len(f) == 0:
        return None, None

    f = f - f.mean(
        axis=1,
        keepdims=True
    )

    f = f * np.hanning(nfft)

    power = np.mean(
        np.abs(
            np.fft.rfft(
                f,
                axis=1
            )
        ) ** 2,
        axis=0
    )

    frequencies = np.fft.rfftfreq(
        nfft,
        1.0 / RATE
    )

    if power.sum() <= EPS:
        return None, None

    return frequencies, power

def spectral_profile(x):

    frequency, power = spectrum(x)

    if frequency is None:
        return None

    # Log-spaced frequency bands.
    # This is a full-mix spectral descriptor,
    # not a vocal identity representation.

    edges = np.geomspace(
        55,
        12000,
        49
    )

    bands = np.histogram(
        frequency,
        bins=edges,
        weights=power
    )[0]

    if bands.sum() <= EPS:
        return None

    return bands / bands.sum()

def chroma_profile(x):

    frequency, power = spectrum(x)

    if frequency is None:
        return None

    valid = (
        (frequency >= 65)
        & (frequency <= 4000)
    )

    f = frequency[valid]
    p = power[valid]

    if p.sum() <= EPS:
        return None

    midi = np.rint(
        69 + 12 * np.log2(f / 440.0)
    ).astype(int)

    chroma = np.bincount(
        midi % 12,
        weights=p,
        minlength=12
    ).astype(np.float64)

    return chroma / chroma.sum()

def pitch_profile(x):

    length = 2048

    f = frames(
        x,
        length,
        480
    )

    min_lag = int(
        np.ceil(RATE / 1200)
    )

    max_lag = int(
        np.floor(RATE / 65)
    )

    values = []

    for frame in f:

        frame = (
            frame - frame.mean()
        )

        if rms(frame) <= 1e-6:
            continue

        # FFT-based autocorrelation.

        transform = np.fft.rfft(
            frame,
            n=2 * length
        )

        ac = np.fft.irfft(
            transform * transform.conj()
        )[:length]

        if ac[0] <= EPS:
            continue

        ac = ac / ac[0]

        candidates, _ = find_peaks(
            ac
        )

        candidates = candidates[
            (candidates >= min_lag)
            & (candidates <= max_lag)
        ]

        if candidates.size == 0:
            continue

        strongest = float(
            ac[candidates].max()
        )

        if strongest < 0.65:
            continue

        acceptable = candidates[
            ac[candidates] >= (
                0.90 * strongest
            )
        ]

        lag = int(
            acceptable.min()
        )

        # Sub-sample peak interpolation.

        left = float(ac[lag - 1])
        center = float(ac[lag])
        right = float(ac[lag + 1])

        denominator = (
            left - 2 * center + right
        )

        correction = 0.0

        if abs(denominator) > EPS:

            correction = (
                0.5 * (left - right)
                / denominator
            )

            correction = float(
                np.clip(
                    correction,
                    -0.5,
                    0.5
                )
            )

        values.append(
            RATE / (lag + correction)
        )

    coverage = (
        len(values) / len(f)
        if len(f)
        else 0.0
    )

    if not values or coverage < 0.5:

        return {
            "median_hz": None,
            "coverage": float(coverage),
            "iqr_cents": None
        }

    values = np.asarray(values)

    cents = (
        1200 * np.log2(values / 440.0)
    )

    return {
        "median_hz": float(
            np.median(values)
        ),
        "coverage": float(coverage),
        "iqr_cents": float(
            np.percentile(cents, 75)
            - np.percentile(cents, 25)
        )
    }

def rhythm_profile(x):

    f = frames(
        x,
        960,
        240
    )

    if len(f) < 126:
        return None

    envelope = np.sqrt(
        np.mean(f * f, axis=1)
    )

    mean_level = float(
        envelope.mean()
    )

    if mean_level <= EPS:
        return None

    # Require measurable envelope variation.

    if (
        envelope.std() / mean_level
    ) < 0.02:
        return None

    envelope = (
        envelope - envelope.mean()
    )

    values = []

    # 100 envelope samples per second.
    # Compare periodicity over 0.25–1.25 s.

    for lag in range(25, 126):

        first = envelope[:-lag]
        second = envelope[lag:]

        denominator = (
            np.linalg.norm(first)
            * np.linalg.norm(second)
        )

        if denominator <= EPS:
            return None

        values.append(
            float(
                np.dot(first, second)
                / denominator
            )
        )

    return np.asarray(values)

def rhythm_distance(a, b):

    if a is None or b is None:
        return None

    return float(
        np.sqrt(
            np.mean((a - b) ** 2)
        )
    )

def pitch_distance(a, b):

    first = a["median_hz"]
    second = b["median_hz"]

    if first is None or second is None:
        return None

    return float(
        abs(
            1200 * np.log2(
                second / first
            )
        )
    )

def extract(x):

    assert len(x) == WINDOW

    assert np.isfinite(x).all()

    return {
        "spectral": spectral_profile(x),
        "chroma": chroma_profile(x),
        "pitch": pitch_profile(x),
        "rhythm": rhythm_profile(x)
    }

def compare(a, b):

    assert len(a) >= WINDOW
    assert len(b) >= WINDOW

    tail = a[-WINDOW:]
    head = b[:WINDOW]

    level_a = rms(tail[-RATE:])
    level_b = rms(head[:RATE])

    level_difference = None

    if level_a > EPS and level_b > EPS:

        level_difference = float(
            20 * np.log10(
                level_b / level_a
            )
        )

    aa = extract(tail)
    bb = extract(head)

    return {
        "level_difference_db": level_difference,
        "boundary_sample_jump": float(
            abs(head[0] - tail[-1])
        ),
        "dc_difference": float(
            head[:2400].mean()
            - tail[-2400:].mean()
        ),
        "spectral_distance": (
            distribution_distance(
                aa["spectral"],
                bb["spectral"]
            )
        ),
        "chroma_distance": (
            distribution_distance(
                aa["chroma"],
                bb["chroma"]
            )
        ),
        "pitch_difference_cents": (
            pitch_distance(
                aa["pitch"],
                bb["pitch"]
            )
        ),
        "pitch_coverage_A": (
            aa["pitch"]["coverage"]
        ),
        "pitch_coverage_B": (
            bb["pitch"]["coverage"]
        ),
        "rhythm_distance": (
            rhythm_distance(
                aa["rhythm"],
                bb["rhythm"]
            )
        )
    }

def load_waveform(path, expected):

    assert digest(path) == expected

    rate, audio = wavfile.read(path)

    assert rate == RATE
    assert audio.ndim == 1

    assert audio.dtype.kind == "f"

    audio = audio.astype(
        np.float64
    )

    assert np.isfinite(audio).all()
    assert len(audio) >= WINDOW

    return audio

def availability(features):

    return {
        "spectral_available": (
            features["spectral"] is not None
        ),
        "chroma_available": (
            features["chroma"] is not None
        ),
        "pitch_available": (
            features["pitch"]["median_hz"]
            is not None
        ),
        "pitch_coverage": (
            features["pitch"]["coverage"]
        ),
        "rhythm_available": (
            features["rhythm"] is not None
        )
    }



import statistics

SELECTIVE = Path(os.environ["SELECTIVE"])
PREP = Path(os.environ["PREP"])
BASE = Path(os.environ["BASE"])
ASR = Path(os.environ["ASR"])

SEEDS = (
    41004,
    41005,
    41006
)

CONFIGURATIONS = (
    "independent",
    "fine-only",
    "coarse-fine",
    "full_history"
)

results = {
    "experiment": "MS-BARK-10-ACOUSTIC",
    "revision": 1,
    "status": "started",
    "new_generations": 0,
    "new_recognition_runs": 0,
    "model_weights_loaded": False,
    "gpu_usage": False,
    "versions": {
        "numpy": np.__version__,
        "scipy": scipy.__version__
    },
    "verified_recordings": [],
    "transitions": [],
    "paired_comparisons": []
}

def verified_json(path, expected):

    assert digest(path) == expected

    return json.loads(
        path.read_text()
    )

def distance_view(measurement):

    level = measurement[
        "level_difference_db"
    ]

    dc = measurement[
        "dc_difference"
    ]

    return {
        "absolute_level_difference_db": (
            abs(level)
            if level is not None
            else None
        ),
        "boundary_sample_jump":
            measurement["boundary_sample_jump"],
        "absolute_dc_difference": (
            abs(dc)
            if dc is not None
            else None
        ),
        "spectral_distance":
            measurement["spectral_distance"],
        "chroma_distance":
            measurement["chroma_distance"],
        "pitch_difference_cents":
            measurement["pitch_difference_cents"],
        "rhythm_distance":
            measurement["rhythm_distance"]
    }

def compare_metric(baseline, candidate):

    if baseline is None or candidate is None:

        return {
            "baseline": baseline,
            "candidate": candidate,
            "difference": None,
            "comparison_available": False,
            "direction": "unavailable"
        }

    difference = float(
        candidate - baseline
    )

    if math.isclose(
        candidate,
        baseline,
        rel_tol=0,
        abs_tol=1e-12
    ):

        direction = "numerically_equal"

    elif difference < 0:

        direction = "lower"

    else:

        direction = "higher"

    return {
        "baseline": baseline,
        "candidate": candidate,
        "difference": difference,
        "comparison_available": True,
        "direction": direction
    }

try:

    qualification = verified_json(
        PREP / "results.json",
        "a72c5c40ac5d26eb7ddae0c0b64c349ede1ebf740a48cf5f37a687f0e8d864b5"
    )

    assert qualification["status"] == "executed"

    assert qualification[
        "qualified_for_comparative_testing"
    ]

    assert qualification[
        "synthetic_checks_passed"
    ] == 19

    assert qualification["versions"] == (
        results["versions"]
    )

    qualified_source = (
        PREP / "reproduce.py"
    )

    assert digest(qualified_source) == (
        "6384424f680af6b62750c62cee074c37636567e46799ed8ccfce664f9781716d"
    )

    original = qualified_source.read_text()

    prefix = original[
        :original.index('\nresults = {\n')
    ]

    assert (
        OUT / "reproduce.py"
    ).read_text().startswith(
        prefix + "\n\n"
    )

    results[
        "qualified_functions_preserved"
    ] = True

    independent = verified_json(
        GEN / "results.json",
        "b01448580af6403c634182c47f56ec3994dc7a64daa83d6cba4117ed4b3f6c06"
    )

    full = verified_json(
        COND / "results.json",
        "27c243dcb4ef207a1193fb1d4fa5431d961a446c4e4f41aa1a36864032be5c50"
    )

    selective = verified_json(
        SELECTIVE / "results.json",
        "df95269e53a4491807d42d2dd38c446b52ab093f0369899716d82efc474c0204"
    )

    historical = verified_json(
        BASE / "results.json",
        "2085ecec1ac2acc05064e8a2b2b0b17acc205230bda134a4258b774c6ad9012c"
    )

    lexical = verified_json(
        ASR / "results.json",
        "07194116499cdd6354df5b605a7b3d502ddf1b70a5adb5ce8f881a9e90145a90"
    )

    for item in (
        independent,
        full,
        selective,
        historical,
        lexical
    ):

        assert item["status"] == "executed"

    assert selective[
        "all_stage_isolation_checks_passed"
    ]

    assert historical[
        "qualified_functions_preserved"
    ]

    assert historical[
        "all_source_waveforms_unchanged"
    ]

    assert lexical[
        "all_native_waveforms_unchanged"
    ]

    audio = {}
    metadata = {}

    print(
        "=== VERIFY ALL FIFTEEN SOURCE RECORDINGS ===",
        flush=True
    )

    for directory, generation in (
        (GEN, independent),
        (COND, full),
        (SELECTIVE, selective)
    ):

        for row in generation["conditions"]:

            label = row["id"]

            assert row["status"] == "generated"
            assert label not in audio

            path = (
                directory
                / "private-audio"
                / (label + ".wav")
            )

            waveform = load_waveform(
                path,
                row["wav_sha256"]
            )

            assert len(waveform) == (
                row["samples"]
            )

            audio[label] = waveform

            metadata[label] = {
                "path": path,
                "seed": row["seed"],
                "wav_sha256": row["wav_sha256"]
            }

            record = {
                "id": label,
                "seed": row["seed"],
                "wav_sha256": row["wav_sha256"],
                "samples": len(waveform),
                "duration_seconds": (
                    len(waveform) / RATE
                ),
                "native_peak_absolute": float(
                    np.max(np.abs(waveform))
                ),
                "native_full_scale_samples": int(
                    np.count_nonzero(
                        np.abs(waveform) >= 1
                    )
                )
            }

            results[
                "verified_recordings"
            ].append(record)

    assert len(audio) == 15

    assert set(audio) == {
        label
        for seed in SEEDS
        for label in (
            f"phrase-A-{seed}",
            f"phrase-B-{seed}",
            f"conditioned-B-{seed}",
            f"fine-only-B-{seed}",
            f"coarse-fine-B-{seed}"
        )
    }

    # Historical controls must refer to the exact
    # same original waveforms.

    for row in historical[
        "verified_recordings"
    ]:

        assert metadata[row["id"]][
            "wav_sha256"
        ] == row["wav_sha256"]

    transitions = {}

    for row in historical["transitions"]:

        seed = row["seed"]

        name = (
            "full_history"
            if row["configuration"] == "conditioned"
            else row["configuration"]
        )

        assert name in (
            "independent",
            "full_history"
        )

        assert row["preceding_sha256"] == (
            metadata[row["preceding_id"]][
                "wav_sha256"
            ]
        )

        assert row["following_sha256"] == (
            metadata[row["following_id"]][
                "wav_sha256"
            ]
        )

        key = (seed, name)

        assert key not in transitions

        transitions[key] = {
            **row,
            "configuration": name,
            "measurement_origin":
                "verified_historical_MS-BARK-09"
        }

    assert len(transitions) == 6

    results["historical_transitions_reused"] = 6

    save("results.json", results)

    print(
        "=== SIX NEW SELECTIVE TRANSITIONS ===",
        flush=True
    )

    for seed in SEEDS:

        a_id = f"phrase-A-{seed}"

        for name in (
            "fine-only",
            "coarse-fine"
        ):

            b_id = f"{name}-B-{seed}"

            measurement = compare(
                audio[a_id],
                audio[b_id]
            )

            # Verify that the unchanged A tail
            # retains its historical pitch coverage.

            historical_a_coverage = (
                transitions[
                    (seed, "independent")
                ]["measurements"][
                    "pitch_coverage_A"
                ]
            )

            assert math.isclose(
                measurement["pitch_coverage_A"],
                historical_a_coverage,
                abs_tol=1e-12
            )

            record = {
                "seed": seed,
                "configuration": name,
                "preceding_id": a_id,
                "following_id": b_id,
                "preceding_sha256":
                    metadata[a_id]["wav_sha256"],
                "following_sha256":
                    metadata[b_id]["wav_sha256"],
                "measurement_origin":
                    "new_selective_measurement",
                "measurements": measurement
            }

            transitions[(seed, name)] = record

            results["transitions"] = list(
                transitions.values()
            )

            save("results.json", results)

            print(
                json.dumps(record),
                flush=True
            )

    assert len(transitions) == 12

    results["new_transition_measurements"] = 6

    results["transitions"] = [
        transitions[(seed, configuration)]
        for seed in SEEDS
        for configuration in CONFIGURATIONS
    ]

    # Compare each selective strategy against
    # both established reference strategies.

    for seed in SEEDS:

        for candidate_name in (
            "fine-only",
            "coarse-fine"
        ):

            candidate = distance_view(
                transitions[
                    (seed, candidate_name)
                ]["measurements"]
            )

            for baseline_name in (
                "independent",
                "full_history"
            ):

                baseline = distance_view(
                    transitions[
                        (seed, baseline_name)
                    ]["measurements"]
                )

                comparison = {
                    name: compare_metric(
                        baseline[name],
                        candidate[name]
                    )
                    for name in baseline
                }

                results[
                    "paired_comparisons"
                ].append({
                    "seed": seed,
                    "candidate": candidate_name,
                    "baseline": baseline_name,
                    "metrics": comparison
                })

    assert len(
        results["paired_comparisons"]
    ) == 12

    names = list(
        results["paired_comparisons"][0][
            "metrics"
        ]
    )

    summaries = []

    for candidate in (
        "fine-only",
        "coarse-fine"
    ):

        for baseline in (
            "independent",
            "full_history"
        ):

            for metric in names:

                subset = [
                    row["metrics"][metric]
                    for row in results[
                        "paired_comparisons"
                    ]
                    if row["candidate"] == candidate
                    and row["baseline"] == baseline
                ]

                assert len(subset) == 3

                available = [
                    item for item in subset
                    if item["comparison_available"]
                ]

                differences = [
                    item["difference"]
                    for item in available
                ]

                summaries.append({
                    "candidate": candidate,
                    "baseline": baseline,
                    "metric": metric,
                    "available_matched_seeds":
                        len(available),
                    "unavailable_matched_seeds":
                        3 - len(available),
                    "candidate_lower": sum(
                        item["direction"] == "lower"
                        for item in available
                    ),
                    "candidate_higher": sum(
                        item["direction"] == "higher"
                        for item in available
                    ),
                    "numerically_equal": sum(
                        item["direction"]
                        == "numerically_equal"
                        for item in available
                    ),
                    "median_paired_difference": (
                        statistics.median(differences)
                        if differences
                        else None
                    ),
                    "minimum_paired_difference": (
                        min(differences)
                        if differences
                        else None
                    ),
                    "maximum_paired_difference": (
                        max(differences)
                        if differences
                        else None
                    )
                })

    results["metric_summaries"] = summaries

    # Keep the lexical evidence separate.
    # Do not combine it with acoustic distances.

    lexical_by_seed = {}

    for row in lexical["seed_summaries"]:

        seed = row["seed"]

        name = row["configuration"]

        for configuration, key in (
            ("independent", "independent_B"),
            ("full_history", "full_history_B"),
            (name, "selective_B")
        ):

            value = {
                "errors": row[key]["errors"],
                "reference_words":
                    row[key]["reference_words"],
                "wer": row[key]["wer"],
                "exact_matches":
                    row[key]["exact_matches"]
            }

            index = (
                seed,
                configuration
            )

            if index in lexical_by_seed:

                assert lexical_by_seed[index] == (
                    value
                )

            lexical_by_seed[index] = value

    assert len(lexical_by_seed) == 12

    results["lexical_context"] = [
        {
            "seed": seed,
            "configuration": configuration,
            **lexical_by_seed[
                (seed, configuration)
            ]
        }
        for seed in SEEDS
        for configuration in CONFIGURATIONS
    ]

    results["lexical_aggregate"] = []

    for configuration in CONFIGURATIONS:

        subset = [
            lexical_by_seed[(seed, configuration)]
            for seed in SEEDS
        ]

        errors = sum(
            item["errors"]
            for item in subset
        )

        denominator = sum(
            item["reference_words"]
            for item in subset
        )

        assert denominator == 54

        results["lexical_aggregate"].append({
            "configuration": configuration,
            "errors": errors,
            "reference_words": denominator,
            "wer": errors / denominator,
            "exact_matches": sum(
                item["exact_matches"]
                for item in subset
            )
        })

    # Preserve source integrity after execution.

    for label, entry in metadata.items():

        assert digest(entry["path"]) == (
            entry["wav_sha256"]
        )

    results[
        "all_source_waveforms_unchanged"
    ] = True

    results["interpretation"] = (
        "Matched full-mix acoustic similarity "
        "diagnostics and separately preserved "
        "historical lexical measurements. "
        "Lower distance indicates greater "
        "similarity under the descriptor, not "
        "necessarily better musical quality. "
        "No imputation, composite quality score "
        "or perceptual preference claim."
    )

    results["status"] = "executed"

    save("results.json", results)

    save("status.json", {
        "scientific_status": "executed"
    })

except BaseException as exc:

    results["status"] = "failed"

    results["failure_type"] = (
        type(exc).__name__
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": "failed"
    })

    raise
