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

results = {
    "experiment": "MS-BARK-09-PREP",
    "revision": 1,
    "status": "started",
    "new_generations": 0,
    "model_weights_loaded": False,
    "gpu_usage": False,
    "versions": {
        "numpy": np.__version__,
        "scipy": scipy.__version__
    },
    "synthetic_checks": [],
    "recording_smoke_tests": []
}

def check(name, passed, observed):

    record = {
        "name": name,
        "passed": bool(passed),
        "observed": observed
    }

    results["synthetic_checks"].append(
        record
    )

    save("results.json", results)

    print(
        json.dumps(record),
        flush=True
    )

try:

    print(
        "=== SYNTHETIC CONTROL QUALIFICATION ===",
        flush=True
    )

    t = np.arange(
        WINDOW,
        dtype=np.float64
    ) / RATE

    sine = (
        0.30 * np.sin(
            2 * np.pi * 220 * t
        )
    )

    gain = sine * 0.5

    shifted = sine + 0.20

    higher_pitch = (
        0.30 * np.sin(
            2 * np.pi * 330 * t
        )
    )

    octave = (
        0.30 * np.sin(
            2 * np.pi * 440 * t
        )
    )

    harmonic = (
        0.12 * np.sin(
            2 * np.pi * 220 * t
        )
        + 0.28 * np.sin(
            2 * np.pi * 440 * t
        )
    )

    rhythm_2 = sine * (
        0.60 + 0.35 * np.sin(
            2 * np.pi * 2 * t
        )
    )

    rhythm_3 = sine * (
        0.60 + 0.35 * np.sin(
            2 * np.pi * 3 * t
        )
    )

    silence = np.zeros_like(
        sine
    )

    identical = compare(
        sine,
        sine
    )

    half_gain = compare(
        sine,
        gain
    )

    dc_shift = compare(
        sine,
        shifted
    )

    pitch_change = compare(
        sine,
        higher_pitch
    )

    octave_change = compare(
        sine,
        octave
    )

    timbre_change = compare(
        sine,
        harmonic
    )

    rhythm_same = compare(
        rhythm_2,
        rhythm_2
    )

    rhythm_gain = compare(
        rhythm_2,
        rhythm_2 * 0.5
    )

    rhythm_change = compare(
        rhythm_2,
        rhythm_3
    )

    silent_control = compare(
        sine,
        silence
    )

    # Predetermined synthetic-control acceptance
    # criteria. These are not production thresholds.

    check(
        "identical_signal_level",
        abs(
            identical["level_difference_db"]
        ) < 1e-8,
        identical["level_difference_db"]
    )

    check(
        "known_half_gain",
        abs(
            half_gain["level_difference_db"]
            - 20 * math.log10(0.5)
        ) < 0.01,
        half_gain["level_difference_db"]
    )

    check(
        "known_dc_offset",
        abs(
            dc_shift["dc_difference"] - 0.20
        ) < 0.001,
        dc_shift["dc_difference"]
    )

    check(
        "boundary_jump_detection",
        (
            dc_shift["boundary_sample_jump"]
            - identical["boundary_sample_jump"]
        ) > 0.19,
        {
            "control": identical[
                "boundary_sample_jump"
            ],
            "perturbed": dc_shift[
                "boundary_sample_jump"
            ]
        }
    )

    check(
        "spectral_identity",
        identical["spectral_distance"] < 1e-8,
        identical["spectral_distance"]
    )

    check(
        "spectral_gain_invariance",
        half_gain["spectral_distance"] < 1e-8,
        half_gain["spectral_distance"]
    )

    check(
        "spectral_harmonic_sensitivity",
        timbre_change["spectral_distance"] > 0.30,
        timbre_change["spectral_distance"]
    )

    check(
        "chroma_identity",
        identical["chroma_distance"] < 1e-8,
        identical["chroma_distance"]
    )

    check(
        "chroma_gain_invariance",
        half_gain["chroma_distance"] < 1e-8,
        half_gain["chroma_distance"]
    )

    check(
        "chroma_pitch_class_sensitivity",
        pitch_change["chroma_distance"] > 0.50,
        pitch_change["chroma_distance"]
    )

    check(
        "chroma_octave_tolerance",
        (
            octave_change["chroma_distance"]
            < pitch_change["chroma_distance"]
        ),
        {
            "octave": octave_change[
                "chroma_distance"
            ],
            "changed_pitch_class": pitch_change[
                "chroma_distance"
            ]
        }
    )

    check(
        "pitch_identity",
        identical["pitch_difference_cents"]
        is not None
        and identical[
            "pitch_difference_cents"
        ] < 1.0,
        identical["pitch_difference_cents"]
    )

    check(
        "pitch_gain_invariance",
        half_gain["pitch_difference_cents"]
        is not None
        and half_gain[
            "pitch_difference_cents"
        ] < 1.0,
        half_gain["pitch_difference_cents"]
    )

    expected_cents = (
        1200 * math.log2(330 / 220)
    )

    check(
        "known_pitch_interval",
        pitch_change["pitch_difference_cents"]
        is not None
        and abs(
            pitch_change[
                "pitch_difference_cents"
            ] - expected_cents
        ) < 30,
        {
            "expected": expected_cents,
            "observed": pitch_change[
                "pitch_difference_cents"
            ]
        }
    )

    check(
        "known_octave_interval",
        octave_change["pitch_difference_cents"]
        is not None
        and abs(
            octave_change[
                "pitch_difference_cents"
            ] - 1200
        ) < 30,
        octave_change["pitch_difference_cents"]
    )

    check(
        "rhythm_identity",
        rhythm_same["rhythm_distance"]
        is not None
        and rhythm_same[
            "rhythm_distance"
        ] < 1e-8,
        rhythm_same["rhythm_distance"]
    )

    check(
        "rhythm_gain_invariance",
        rhythm_gain["rhythm_distance"]
        is not None
        and rhythm_gain[
            "rhythm_distance"
        ] < 1e-8,
        rhythm_gain["rhythm_distance"]
    )

    check(
        "rhythm_rate_sensitivity",
        rhythm_change["rhythm_distance"]
        is not None
        and rhythm_change[
            "rhythm_distance"
        ] > 0.30,
        rhythm_change["rhythm_distance"]
    )

    check(
        "silence_unavailable_evidence",
        all(
            silent_control[name] is None
            for name in (
                "level_difference_db",
                "spectral_distance",
                "chroma_distance",
                "pitch_difference_cents",
                "rhythm_distance"
            )
        ),
        silent_control
    )

    print(
        "=== FROZEN RECORDING SMOKE TESTS ===",
        flush=True
    )

    # Verify feature extraction on existing audio.
    # Do not compare A/B continuity or choose
    # preferred generation methods in this experiment.

    expected = {
        GEN:
            "b01448580af6403c634182c47f56ec3994dc7a64daa83d6cba4117ed4b3f6c06",
        COND:
            "27c243dcb4ef207a1193fb1d4fa5431d961a446c4e4f41aa1a36864032be5c50"
    }

    seen = set()

    for root, checksum in expected.items():

        result_path = root / "results.json"

        assert digest(result_path) == checksum

        generation = json.loads(
            result_path.read_text()
        )

        assert generation["status"] == "executed"

        for row in generation["conditions"]:

            label = row["id"]

            assert label not in seen
            seen.add(label)

            path = (
                root / "private-audio"
                / (label + ".wav")
            )

            audio = load_waveform(
                path,
                row["wav_sha256"]
            )

            assert len(audio) == row["samples"]

            head = extract(
                audio[:WINDOW]
            )

            tail = extract(
                audio[-WINDOW:]
            )

            record = {
                "id": label,
                "wav_sha256": row["wav_sha256"],
                "duration_seconds": (
                    len(audio) / RATE
                ),
                "head_availability":
                    availability(head),
                "tail_availability":
                    availability(tail),
                "source_unchanged": (
                    digest(path) == row["wav_sha256"]
                )
            }

            assert record["source_unchanged"]

            results[
                "recording_smoke_tests"
            ].append(record)

            save("results.json", results)

            print(
                json.dumps(record),
                flush=True
            )

    assert len(seen) == 9

    passed = sum(
        row["passed"]
        for row in results[
            "synthetic_checks"
        ]
    )

    total = len(
        results["synthetic_checks"]
    )

    results["synthetic_checks_passed"] = passed

    results["synthetic_checks_total"] = total

    results["recording_smoke_tests_completed"] = len(
        results["recording_smoke_tests"]
    )

    results["all_metrics_qualified"] = (
        passed == total
    )

    results["qualified_for_comparative_testing"] = (
        passed == total
        and len(seen) == 9
    )

    results["status"] = "executed"

    results["interpretation"] = (
        "Synthetic perturbation qualification and "
        "frozen-recording feature availability only. "
        "A successful execution does not imply all "
        "metrics passed. No Bark continuity comparison, "
        "voice identity or perceptual quality claim."
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": "executed"
    })

except BaseException as exc:

    results["status"] = "failed"

    results["failure_type"] = type(exc).__name__

    save("results.json", results)

    save("status.json", {
        "scientific_status": "failed"
    })

    raise
