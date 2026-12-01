import os
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import scipy
import librosa
import soundfile as sf

OUT = Path(__file__).resolve().parent
GEN = Path(os.environ["GEN"])
LISTEN = Path(os.environ["LISTEN"])

SPEC = json.loads(
    (OUT / "spec.json").read_text()
)

CONDITIONS = SPEC["public_context"]["conditions"]

NFFT = 1024
HOP = 240
EPS = 1e-12

def save(name, data):
    path = OUT / name
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    temp.replace(path)

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def summary(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if not values.size:
        return None

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90))
    }

def longest_run(mask):
    mask = np.asarray(mask, dtype=np.int8)
    edges = np.diff(
        np.concatenate(([0], mask, [0]))
    )
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    if not starts.size:
        return 0

    return int(np.max(ends - starts))

def analyze(c):
    started = time.monotonic()

    path = (
        GEN / "private-audio"
        / (c["id"] + ".wav")
    )

    assert sha256(path) == c["sha256"]

    y, sr = sf.read(
        path,
        dtype="float64",
        always_2d=False
    )

    assert sr == c["sample_rate"]
    assert y.ndim == 1
    assert y.size == c["samples"]
    assert np.isfinite(y).all()

    rms = float(np.sqrt(np.mean(y * y)))
    peak = float(np.max(np.abs(y)))

    D = librosa.stft(
        y,
        n_fft=NFFT,
        hop_length=HOP,
        center=False
    )

    magnitude = np.abs(D)
    power = magnitude ** 2

    frequencies = librosa.fft_frequencies(
        sr=sr,
        n_fft=NFFT
    )

    frame_rms = librosa.feature.rms(
        y=y,
        frame_length=NFFT,
        hop_length=HOP,
        center=False
    )[0]

    threshold = (
        float(np.max(frame_rms)) * 0.01
    )

    active = frame_rms > max(threshold, EPS)

    flatness = librosa.feature.spectral_flatness(
        S=magnitude
    )[0]

    centroid = librosa.feature.spectral_centroid(
        S=magnitude,
        sr=sr,
        n_fft=NFFT
    )[0]

    rolloff = librosa.feature.spectral_rolloff(
        S=magnitude,
        sr=sr,
        n_fft=NFFT,
        roll_percent=0.85
    )[0]

    harmonic, percussive = librosa.decompose.hpss(
        D,
        kernel_size=31
    )

    h_energy = float(
        np.sum(np.abs(harmonic) ** 2)
    )

    p_energy = float(
        np.sum(np.abs(percussive) ** 2)
    )

    total_energy = float(
        np.sum(power[:, active])
    )

    hf_energy = float(
        np.sum(
            power[frequencies >= 6000][:, active]
        )
    )

    normalized = magnitude / np.maximum(
        np.sum(magnitude, axis=0, keepdims=True),
        EPS
    )

    flux = np.sqrt(
        np.sum(
            np.diff(normalized, axis=1) ** 2,
            axis=0
        )
    )

    flux_active = active[:-1] & active[1:]

    # pYIN is a monophonic pitch estimator.
    # Its output is not a singing classifier.
    f0, voiced, probability = librosa.pyin(
        y,
        fmin=65,
        fmax=1200,
        sr=sr,
        frame_length=2048,
        hop_length=HOP,
        center=False
    )

    pitch_valid = (
        np.isfinite(f0)
        & np.asarray(voiced, dtype=bool)
    )

    semitones = np.full(
        f0.shape, np.nan, dtype=np.float64
    )

    semitones[pitch_valid] = (
        12 * np.log2(f0[pitch_valid] / 440)
    )

    adjacent = (
        pitch_valid[:-1] & pitch_valid[1:]
    )

    pitch_steps = np.abs(
        np.diff(semitones)[adjacent]
    )

    results = {
        "id": c["id"],
        "seed": c["seed"],
        "sha256": c["sha256"],
        "sample_rate": sr,
        "duration_seconds": float(y.size / sr),
        "peak": peak,
        "rms": rms,
        "crest_factor_db": float(
            20 * np.log10(
                max(peak, EPS) / max(rms, EPS)
            )
        ),
        "full_scale_samples": int(
            np.count_nonzero(np.abs(y) >= 1)
        ),
        "active_frame_fraction": float(
            np.mean(active)
        ),
        "relative_silence_fraction": float(
            np.mean(~active)
        ),
        "longest_silence_approx_seconds": float(
            longest_run(~active) * HOP / sr
        ),
        "spectral_flatness_active": summary(
            flatness[active]
        ),
        "spectral_centroid_active_hz": summary(
            centroid[active]
        ),
        "spectral_rolloff_active_hz": summary(
            rolloff[active]
        ),
        "high_frequency_energy_fraction": (
            hf_energy / max(total_energy, EPS)
        ),
        "harmonic_energy_fraction_hpss": (
            h_energy / max(h_energy + p_energy, EPS)
        ),
        "spectral_flux_active": summary(
            flux[flux_active]
        ),
        "pitch_voiced_frame_fraction": float(
            np.mean(pitch_valid)
        ),
        "pitch_hz": summary(f0[pitch_valid]),
        "pitch_estimator_voicing_probability": (
            summary(probability)
        ),
        "adjacent_voiced_pitch_step_semitones": (
            summary(pitch_steps)
        ),
        "analysis_seconds": (
            time.monotonic() - started
        )
    }

    assert sha256(path) == c["sha256"]

    return results

results = {
    "experiment": "MS-BARK-06A",
    "revision": 1,
    "status": "started",
    "new_generations": 0,
    "conditions": []
}

features = []

try:
    for c in CONDITIONS:
        print("Analyzing:", c["id"], flush=True)

        features.append(analyze(c))

        save("features.json", features)

    # Freeze acoustic features before joining
    # previously recorded human assessments.
    features_digest = sha256(
        OUT / "features.json"
    )

    assessment = json.loads(
        (LISTEN / "results.json").read_text()
    )

    scores = {}

    for row in assessment["pairs"]:
        mapping = assessment["mapping"][
            str(row["pair"])
        ]

        for label, score in row["scores"].items():
            scores[mapping[label]] = score

    assert set(scores) == {
        row["id"] for row in features
    }

    for row in features:
        results["conditions"].append({
            **row,
            "historical_assessment": scores[row["id"]]
        })

    keys = {
        "spectral_flatness_median": (
            lambda x:
                x["spectral_flatness_active"]["median"]
                if x["spectral_flatness_active"]
                else None
        ),
        "harmonic_energy_fraction": (
            lambda x:
                x["harmonic_energy_fraction_hpss"]
        ),
        "pitch_voiced_fraction": (
            lambda x:
                x["pitch_voiced_frame_fraction"]
        ),
        "high_frequency_energy_fraction": (
            lambda x:
                x["high_frequency_energy_fraction"]
        ),
        "spectral_flux_median": (
            lambda x:
                x["spectral_flux_active"]["median"]
                if x["spectral_flux_active"]
                else None
        ),
        "relative_silence_fraction": (
            lambda x:
                x["relative_silence_fraction"]
        )
    }

    index = {
        row["id"]: row for row in features
    }

    paired = []

    for seed in (41004, 41005, 41006):
        default = index[f"default-{seed}"]
        preferred = index[f"preferred-{seed}"]

        metrics = {}

        for name, getter in keys.items():
            a = getter(default)
            b = getter(preferred)

            metrics[name] = {
                "default": a,
                "candidate": b,
                "candidate_minus_default": (
                    b - a
                    if a is not None and b is not None
                    else None
                )
            }

        paired.append({
            "seed": seed,
            "metrics": metrics
        })

    results.update({
        "status": "executed",
        "features_sha256": features_digest,
        "paired_comparisons": paired,
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "librosa": librosa.__version__,
            "soundfile": sf.__version__
        },
        "interpretation": (
            "Exploratory descriptive diagnostics. "
            "No validated perceptual quality prediction."
        )
    })

    save("results.json", results)

    save("status.json", {
        "scientific_status": "executed"
    })

except BaseException:
    results["status"] = "incomplete"
    results["completed_features"] = len(features)

    save("results.json", results)
    save("status.json", {
        "scientific_status": "incomplete"
    })

    raise
