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

PREP = Path(os.environ["PREP"])
ASR = Path(os.environ["ASR"])

results = {
    "experiment": "MS-BARK-09",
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

def distance_view(measurements):

    # Preserve signed measurements in the original
    # transition record. For comparisons, distance
    # from zero is used for level and DC differences.

    level = measurements[
        "level_difference_db"
    ]

    dc = measurements[
        "dc_difference"
    ]

    return {
        "absolute_level_difference_db": (
            abs(level)
            if level is not None
            else None
        ),
        "boundary_sample_jump": measurements[
            "boundary_sample_jump"
        ],
        "absolute_dc_difference": (
            abs(dc)
            if dc is not None
            else None
        ),
        "spectral_distance": measurements[
            "spectral_distance"
        ],
        "chroma_distance": measurements[
            "chroma_distance"
        ],
        "pitch_difference_cents": measurements[
            "pitch_difference_cents"
        ],
        "rhythm_distance": measurements[
            "rhythm_distance"
        ]
    }

def compare_metric(control, conditioned):

    if control is None or conditioned is None:

        return {
            "independent": control,
            "conditioned": conditioned,
            "difference": None,
            "comparison_available": False,
            "direction": "unavailable"
        }

    delta = float(
        conditioned - control
    )

    # Numerical tie tolerance only.
    # Not a perceptual significance threshold.

    if math.isclose(
        control,
        conditioned,
        rel_tol=0.0,
        abs_tol=1e-12
    ):
        direction = "numerically_equal"

    elif delta < 0:
        direction = "lower"

    else:
        direction = "higher"

    return {
        "independent": control,
        "conditioned": conditioned,
        "difference": delta,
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

    assert qualification[
        "recording_smoke_tests_completed"
    ] == 9

    assert qualification["versions"] == (
        results["versions"]
    )

    # Confirm the measurement prefix is still
    # identical to the qualified implementation.

    qualified_source = (
        PREP / "reproduce.py"
    )

    assert digest(qualified_source) == (
        "6384424f680af6b62750c62cee074c37636567e46799ed8ccfce664f9781716d"
    )

    original_text = (
        qualified_source.read_text()
    )

    original_prefix = original_text[
        :original_text.index('\nresults = {\n')
    ]

    current_source = (
        OUT / "reproduce.py"
    ).read_text()

    assert current_source.startswith(
        original_prefix + "\n\n"
    )

    results["qualified_functions_preserved"] = True

    independent = verified_json(
        GEN / "results.json",
        "b01448580af6403c634182c47f56ec3994dc7a64daa83d6cba4117ed4b3f6c06"
    )

    conditioned = verified_json(
        COND / "results.json",
        "27c243dcb4ef207a1193fb1d4fa5431d961a446c4e4f41aa1a36864032be5c50"
    )

    lexical = verified_json(
        ASR / "results.json",
        "9fb56dc60b5ea233d8e42a83f74c123b717b0a8e632452c989a78c058f8b6d19"
    )

    assert independent["status"] == "executed"
    assert conditioned["status"] == "executed"
    assert lexical["status"] == "executed"

    assert conditioned[
        "history_delivery_verified"
    ]

    qualification_rows = {
        r["id"]: r
        for r in qualification[
            "recording_smoke_tests"
        ]
    }

    audio = {}
    metadata = {}

    for directory, generation in (
        (GEN, independent),
        (COND, conditioned)
    ):

        for row in generation["conditions"]:

            label = row["id"]

            assert label not in audio

            qualified = (
                qualification_rows[label]
            )

            assert row["wav_sha256"] == (
                qualified["wav_sha256"]
            )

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

            assert qualified["source_unchanged"]

            audio[label] = waveform

            metadata[label] = {
                "path": path,
                "seed": row["seed"],
                "wav_sha256": row["wav_sha256"]
            }

            results["verified_recordings"].append({
                "id": label,
                "seed": row["seed"],
                "wav_sha256": row["wav_sha256"],
                "samples": len(waveform),
                "duration_seconds": (
                    len(waveform) / RATE
                )
            })

    assert len(audio) == 9

    assert set(audio) == {
        label
        for seed in (41004, 41005, 41006)
        for label in (
            f"phrase-A-{seed}",
            f"phrase-B-{seed}",
            f"conditioned-B-{seed}"
        )
    }

    save("results.json", results)

    print(
        "=== MATCHED A-TO-B TRANSITIONS ===",
        flush=True
    )

    for seed in (41004, 41005, 41006):

        a_id = f"phrase-A-{seed}"

        independent_id = (
            f"phrase-B-{seed}"
        )

        conditioned_id = (
            f"conditioned-B-{seed}"
        )

        preceding = audio[a_id]

        control_measurements = compare(
            preceding,
            audio[independent_id]
        )

        conditioned_measurements = compare(
            preceding,
            audio[conditioned_id]
        )

        for condition, b_id, measurement in (
            (
                "independent",
                independent_id,
                control_measurements
            ),
            (
                "conditioned",
                conditioned_id,
                conditioned_measurements
            )
        ):

            # Check pitch availability against the
            # already recorded smoke-test results.

            expected_a = qualification_rows[
                a_id
            ]["tail_availability"]

            expected_b = qualification_rows[
                b_id
            ]["head_availability"]

            assert math.isclose(
                measurement["pitch_coverage_A"],
                expected_a["pitch_coverage"],
                abs_tol=1e-12
            )

            assert math.isclose(
                measurement["pitch_coverage_B"],
                expected_b["pitch_coverage"],
                abs_tol=1e-12
            )

            pitch_available = (
                expected_a["pitch_available"]
                and expected_b["pitch_available"]
            )

            assert (
                measurement[
                    "pitch_difference_cents"
                ] is not None
            ) == pitch_available

            results["transitions"].append({
                "seed": seed,
                "configuration": condition,
                "preceding_id": a_id,
                "following_id": b_id,
                "preceding_sha256": (
                    metadata[a_id]["wav_sha256"]
                ),
                "following_sha256": (
                    metadata[b_id]["wav_sha256"]
                ),
                "measurements": measurement
            })

        control = distance_view(
            control_measurements
        )

        candidate = distance_view(
            conditioned_measurements
        )

        comparisons = {
            name: compare_metric(
                control[name],
                candidate[name]
            )
            for name in control
        }

        paired = {
            "seed": seed,
            "metrics": comparisons
        }

        results[
            "paired_comparisons"
        ].append(paired)

        save("results.json", results)

        print(
            json.dumps(
                paired,
                indent=2,
                allow_nan=False
            ),
            flush=True
        )

    assert len(results["transitions"]) == 6

    assert len(
        results["paired_comparisons"]
    ) == 3

    metric_names = list(
        results["paired_comparisons"][0][
            "metrics"
        ]
    )

    summaries = []

    for name in metric_names:

        all_pairs = [
            row["metrics"][name]
            for row in results[
                "paired_comparisons"
            ]
        ]

        available = [
            row for row in all_pairs
            if row["comparison_available"]
        ]

        changes = [
            row["difference"]
            for row in available
        ]

        summary = {
            "metric": name,
            "available_matched_seeds": len(
                available
            ),
            "unavailable_matched_seeds": (
                3 - len(available)
            ),
            "conditioned_lower": sum(
                row["direction"] == "lower"
                for row in available
            ),
            "conditioned_higher": sum(
                row["direction"] == "higher"
                for row in available
            ),
            "numerically_equal": sum(
                row["direction"]
                == "numerically_equal"
                for row in available
            ),
            "median_paired_difference": (
                statistics.median(changes)
                if changes
                else None
            ),
            "minimum_paired_difference": (
                min(changes)
                if changes
                else None
            ),
            "maximum_paired_difference": (
                max(changes)
                if changes
                else None
            )
        }

        summaries.append(summary)

    results["metric_summaries"] = summaries

    # Preserve lexical evidence as a separate
    # research dimension. Do not combine lexical
    # and acoustic measurements into a score.

    lexical_rows = lexical["paired_comparisons"]

    assert len(lexical_rows) == 9

    lexical_by_seed = []

    for seed in (41004, 41005, 41006):

        rows = [
            row for row in lexical_rows
            if row["seed"] == seed
        ]

        assert len(rows) == 3

        old = sum(
            row["independent_B"][
                "edit_distance"
            ]
            for row in rows
        )

        new = sum(
            row["conditioned_B"][
                "edit_distance"
            ]
            for row in rows
        )

        lexical_by_seed.append({
            "seed": seed,
            "correlated_reference_assessments": 18,
            "independent_B_errors": old,
            "conditioned_B_errors": new,
            "error_difference": new - old
        })

    results["lexical_context"] = {
        "source_commit":
            "9731c7aa36f1201d6015899401b81122398c9459",
        "independent_B_errors": sum(
            row["independent_B_errors"]
            for row in lexical_by_seed
        ),
        "conditioned_B_errors": sum(
            row["conditioned_B_errors"]
            for row in lexical_by_seed
        ),
        "by_seed": lexical_by_seed,
        "interpretation": (
            "Previously recorded intended-text "
            "recognition evidence, not a new "
            "recognition experiment."
        )
    }

    # Reverify all original source waveforms.

    for label, entry in metadata.items():

        assert digest(entry["path"]) == (
            entry["wav_sha256"]
        )

    results["all_source_waveforms_unchanged"] = True

    results["interpretation"] = (
        "Matched descriptive acoustic diagnostics. "
        "Lower distances indicate greater similarity "
        "under the respective descriptor, not "
        "necessarily better musical continuity. "
        "No imputation, composite score, production "
        "threshold or perceptual preference claim."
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
