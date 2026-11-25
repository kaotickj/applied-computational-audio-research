import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import sys
import json
import hashlib
import time
import wave

from pathlib import Path
from collections import Counter

import numpy as np

HOME = Path.home()
ROOT = HOME / "instrumental-validation-exp32"
OUT = ROOT / "experiment-32d"
OUT.mkdir(exist_ok=True)

INPUTS = ROOT / "blind-catalog/inputs.json"

A = ROOT / "experiment-32a-gpu/blind-results.json"
B = ROOT / "experiment-32b/blind-results.json"
C = ROOT / "experiment-32c/blind-results.json"

SR = 16000
FRAME = 1024
HOP = 512
BATCH = 256
FMIN = 70
FMAX = 500
EPS = 1e-12

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )

    tmp.replace(path)

a = read(A)
b = read(B)
c = read(C)
inputs = read(INPUTS)

assert len(inputs) == 70

assert sha(INPUTS) == a["config"]["inputs_sha256"]
assert sha(A) == b["config"]["experiment32a_sha256"]
assert sha(A) == c["config"]["experiment32a_sha256"]
assert sha(B) == c["config"]["experiment32b_sha256"]

aa = {r["id"]: r for r in a["results"]}
bb = {r["id"]: r for r in b["results"]}
cc = {r["id"]: r for r in c["results"]}

assert len(aa) == len(bb) == len(cc) == 70
assert set(aa) == set(bb) == set(cc)
assert set(aa) == {r["id"] for r in inputs}

protocol = {
    "experiment": "32D",
    "script_sha256": sha(__file__),
    "inputs_sha256": sha(INPUTS),
    "experiment32a_sha256": sha(A),
    "experiment32b_sha256": sha(B),
    "experiment32c_sha256": sha(C),
    "numpy_version": np.__version__,
    "sample_rate": SR,
    "frame_samples": FRAME,
    "hop_samples": HOP,
    "pitch_search_hz": [FMIN, FMAX],
    "periodicity_threshold": 0.7,
    "pitch_continuity_semitones": 1.0,
    "relative_activity_thresholds_db": [-30, -20, -10],
    "reference_active_floor": 0.00001,
    "reference_relative_peak_floor": 0.01,
    "execution_device": "cpu",
    "ground_truth_consulted_during_extraction": False
}

manifest = OUT / "protocol.json"

if manifest.exists():
    assert read(manifest) == protocol, (
        "Frozen configuration changed"
    )
else:
    save(manifest, protocol)

def audio(path):
    with wave.open(str(path), "rb") as f:
        assert f.getframerate() == SR
        assert f.getnchannels() == 1
        assert f.getsampwidth() == 2

        pcm = f.readframes(f.getnframes())

    return (
        np.frombuffer(pcm, dtype="<i2")
        .astype(np.float32) / 32768.0
    )

def frame_view(samples):
    return np.lib.stride_tricks.sliding_window_view(
        samples, FRAME
    )[::HOP]

def longest_run(flags):
    best = current = 0

    for flag in flags:
        current = current + 1 if flag else 0
        best = max(best, current)

    return best

def fraction(flags, denominator):
    return float(np.count_nonzero(flags) / denominator)

def quantile(values, q):
    if len(values) == 0:
        return None

    return float(np.quantile(values, q))

def median(values):
    return quantile(values, 0.5)

HANN = np.hanning(FRAME).astype(np.float32)

FREQUENCIES = np.fft.rfftfreq(
    FRAME, d=1 / SR
)

SPECTRAL_BAND = (
    (FREQUENCIES >= 80)
    & (FREQUENCIES <= 7500)
)

LAGS = np.arange(
    int(np.ceil(SR / FMAX)),
    int(np.floor(SR / FMIN)) + 1
)

def periodicity_pitch(frames):
    # Normalized autocorrelation.
    # Pitch estimates are proxies, not proof of voice.

    centered = frames - frames.mean(
        axis=1, keepdims=True
    )

    spectrum = np.fft.rfft(
        centered, n=FRAME * 2, axis=1
    )

    ac = np.fft.irfft(
        np.abs(spectrum) ** 2,
        n=FRAME * 2,
        axis=1
    )[:, LAGS]

    cumulative = np.concatenate([
        np.zeros((len(frames), 1)),
        np.cumsum(
            centered.astype(np.float64) ** 2,
            axis=1
        )
    ], axis=1)

    left = cumulative[:, FRAME - LAGS]

    right = (
        cumulative[:, -1, None]
        - cumulative[:, LAGS]
    )

    denominator = np.sqrt(
        np.maximum(left * right, EPS)
    )

    corr = np.clip(
        ac / denominator, 0.0, 1.0
    )

    index = corr.argmax(axis=1)

    periodicity = corr[
        np.arange(len(frames)), index
    ]

    pitch = SR / LAGS[index]

    pitch = np.where(
        periodicity >= 0.7,
        pitch,
        0.0
    )

    return periodicity, pitch

def analyze(original, stem):
    x = audio(original)
    y = audio(stem)

    difference = abs(len(x) - len(y))

    assert difference <= int(SR * 0.05), (
        f"Audio length mismatch: {difference} samples"
    )

    n = min(len(x), len(y))

    x = x[:n]
    y = y[:n]

    assert n >= FRAME

    xf = frame_view(x)
    yf = frame_view(y)

    total = len(xf)

    names = [
        "original_rms",
        "stem_rms",
        "energy_ratio_db",
        "periodicity",
        "pitch_hz",
        "spectral_flatness",
        "spectral_centroid_hz",
        "spectral_similarity",
        "waveform_similarity"
    ]

    arrays = {
        name: [] for name in names
    }

    for start in range(0, total, BATCH):
        p = xf[start:start + BATCH]
        q = yf[start:start + BATCH]

        pe = np.mean(
            p.astype(np.float64) ** 2,
            axis=1
        )

        qe = np.mean(
            q.astype(np.float64) ** 2,
            axis=1
        )

        ratio = 10 * np.log10(
            (qe + EPS) / (pe + EPS)
        )

        periodicity, pitch = periodicity_pitch(q)

        pm = np.abs(
            np.fft.rfft(p * HANN, axis=1)
        )[:, SPECTRAL_BAND]

        qm = np.abs(
            np.fft.rfft(q * HANN, axis=1)
        )[:, SPECTRAL_BAND]

        power = qm ** 2

        flatness = (
            np.exp(
                np.mean(
                    np.log(power + EPS),
                    axis=1
                )
            )
            / (power.mean(axis=1) + EPS)
        )

        centroid = (
            (power * FREQUENCIES[SPECTRAL_BAND])
            .sum(axis=1)
            / (power.sum(axis=1) + EPS)
        )

        spectral_similarity = (
            (pm * qm).sum(axis=1)
            / (
                np.linalg.norm(pm, axis=1)
                * np.linalg.norm(qm, axis=1)
                + EPS
            )
        )

        pc = p - p.mean(axis=1, keepdims=True)
        qc = q - q.mean(axis=1, keepdims=True)

        waveform_similarity = np.abs(
            (pc * qc).sum(axis=1)
            / (
                np.linalg.norm(pc, axis=1)
                * np.linalg.norm(qc, axis=1)
                + EPS
            )
        )

        values = [
            np.sqrt(pe),
            np.sqrt(qe),
            ratio,
            periodicity,
            pitch,
            flatness,
            centroid,
            spectral_similarity,
            waveform_similarity
        ]

        for name, value in zip(names, values):
            arrays[name].append(
                value.astype(np.float32)
            )

    arrays = {
        name: np.concatenate(parts)
        for name, parts in arrays.items()
    }

    for name, values in arrays.items():
        assert len(values) == total, name
        assert np.isfinite(values).all(), name

    reference_floor = max(
        0.00001,
        float(arrays["original_rms"].max()) * 0.01
    )

    active = (
        arrays["original_rms"] >= reference_floor
    )

    active_count = int(active.sum())

    assert active_count > 0, "Silent reference audio"

    stem_active = (
        active
        & (arrays["energy_ratio_db"] >= -30)
        & (arrays["stem_rms"] >= 0.00001)
    )

    voiced = (
        stem_active
        & (arrays["periodicity"] >= 0.7)
        & (arrays["pitch_hz"] > 0)
    )

    pitch = arrays["pitch_hz"]

    pitch_pairs = voiced[:-1] & voiced[1:]

    semitones = np.zeros(
        total - 1, dtype=np.float32
    )

    semitones[pitch_pairs] = np.abs(
        12 * np.log2(
            pitch[1:][pitch_pairs]
            / pitch[:-1][pitch_pairs]
        )
    )

    continuous = (
        pitch_pairs & (semitones <= 1.0)
    )

    active_pairs = active[:-1] & active[1:]
    pair_count = int(active_pairs.sum())

    original_energy = np.mean(
        x.astype(np.float64) ** 2
    )

    stem_energy = np.mean(
        y.astype(np.float64) ** 2
    )

    summary = {
        "duration_seconds": n / SR,
        "length_difference_samples": difference,
        "frames": total,
        "active_reference_frames": active_count,
        "reference_active_floor": reference_floor,

        "global_energy_ratio_db": float(
            10 * np.log10(
                (stem_energy + EPS)
                / (original_energy + EPS)
            )
        ),

        "energy_ratio_q10_db": quantile(
            arrays["energy_ratio_db"][active], 0.10
        ),

        "energy_ratio_median_db": median(
            arrays["energy_ratio_db"][active]
        ),

        "energy_ratio_q90_db": quantile(
            arrays["energy_ratio_db"][active], 0.90
        ),

        "periodic_frame_fraction": fraction(
            voiced, active_count
        ),

        "pitch_continuity_fraction": (
            fraction(continuous, pair_count)
            if pair_count else 0.0
        ),

        "longest_periodic_run_seconds": (
            longest_run(voiced) * HOP / SR
        ),

        "median_periodicity": median(
            arrays["periodicity"][stem_active]
        ),

        "median_pitch_hz": median(
            pitch[voiced]
        ),

        "median_spectral_flatness": median(
            arrays["spectral_flatness"][stem_active]
        ),

        "median_spectral_centroid_hz": median(
            arrays["spectral_centroid_hz"][stem_active]
        ),

        "median_spectral_similarity": median(
            arrays["spectral_similarity"][stem_active]
        ),

        "median_waveform_similarity": median(
            arrays["waveform_similarity"][stem_active]
        )
    }

    for threshold in (-30, -20, -10):
        flag = (
            active
            & (arrays["energy_ratio_db"] >= threshold)
            & (arrays["stem_rms"] >= 0.00001)
        )

        name = abs(threshold)

        summary[f"activity_fraction_{name}db"] = (
            fraction(flag, active_count)
        )

        summary[f"longest_activity_{name}db_seconds"] = (
            longest_run(flag) * HOP / SR
        )

    arrays["reference_active"] = active
    arrays["stem_active"] = stem_active
    arrays["periodic"] = voiced

    return summary, arrays

def summarize():
    rows = []

    for item in inputs:
        path = OUT / item["id"] / "result.json"

        if path.exists():
            rows.append(read(path))

    save(OUT / "blind-results.json", {
        "experiment": "32D",
        "config": protocol,
        "results": rows
    })

    return rows

def extract():
    print("=== EXPERIMENT 32D ===")
    print("70 recordings; catalog labels withheld")

    try:
        for index, item in enumerate(inputs, 1):
            rid = item["id"]
            dest = OUT / rid
            dest.mkdir(exist_ok=True)

            result_path = dest / "result.json"
            frames_path = dest / "frames.npz"

            if result_path.exists():
                previous = read(result_path)

                assert sha(frames_path) == (
                    previous["frames_sha256"]
                )

                print(
                    f"[{index}/70] {rid}: cached"
                )
                continue

            print(f"\n[{index}/70] {rid}")

            started = time.monotonic()

            full = Path(item["mono_audio"])
            stem = Path(aa[rid]["stem_16k_path"])

            full_hash = sha(full)
            stem_hash = sha(stem)

            assert full_hash == item["mono_sha256"]
            assert stem_hash == aa[rid]["stem_16k_sha256"]

            assert full_hash == cc[rid]["full"]["audio_sha256"]
            assert stem_hash == cc[rid]["stem"]["audio_sha256"]

            features, arrays = analyze(full, stem)

            np.savez_compressed(
                frames_path, **arrays
            )

            result = {
                "id": rid,
                "original_sha256": full_hash,
                "stem_sha256": stem_hash,
                "frames_sha256": sha(frames_path),
                "features": features,
                "prediction32b": bb[rid]["prediction"],
                "extended_voice_full":
                    cc[rid]["full"]["groups"]
                    ["extended_voice"]["detected"],
                "extended_voice_stem":
                    cc[rid]["stem"]["groups"]
                    ["extended_voice"]["detected"],
                "wall_seconds":
                    time.monotonic() - started
            }

            save(result_path, result)

            print(
                "  Energy ratio:",
                round(features["global_energy_ratio_db"], 2),
                "dB"
            )

            print(
                "  Periodic frames:",
                round(
                    features["periodic_frame_fraction"]
                    * 100, 2
                ),
                "%"
            )

            print(
                "  Processing time:",
                round(result["wall_seconds"], 2),
                "seconds"
            )

            summarize()

    finally:
        rows = summarize()

        print("\n=== EXTRACTION SUMMARY ===")
        print(f"Completed: {len(rows)}/70")
        print("No catalog labels consulted.")
        print("Results:", OUT / "blind-results.json")

def auc(instrumental, vocal):
    # Probability that a vocal recording receives
    # a higher score than an instrumental recording.
    comparisons = (
        vocal[:, None] - instrumental[None, :]
    )

    return float(
        np.mean(
            (comparisons > 0)
            + 0.5 * (comparisons == 0)
        )
    )

def score():
    blind = read(OUT / "blind-results.json")
    rows = blind["results"]

    assert len(rows) == 70
    assert blind["config"] == protocol

    # Ground truth is accessed only during scoring.
    acquisition = read(
        ROOT / "provenance/acquisition-report.json"
    )

    catalog = {
        r["id"]: r
        for r in acquisition
    }

    labels = []

    for row in rows:
        reference = catalog[row["id"]]

        assert reference["mono_sha256"] == (
            row["original_sha256"]
        )

        label = reference["catalog_label"]

        assert label in ("instrumental", "vocal")

        labels.append(label)

    assert Counter(labels) == {
        "instrumental": 50,
        "vocal": 20
    }

    is_vocal = np.asarray([
        label == "vocal"
        for label in labels
    ])

    analyses = []

    excluded_features = {
        "duration_seconds",
        "frames",
        "length_difference_samples",
        "active_reference_frames",
        "reference_active_floor"
    }

    for feature in rows[0]["features"]:
        if feature in excluded_features:
            continue

        values = [
            r["features"][feature]
            for r in rows
        ]

        if any(v is None for v in values):
            analyses.append({
                "feature": feature,
                "status": "incomplete",
                "missing_values": sum(
                    v is None for v in values
                )
            })
            continue

        values = np.asarray(values, dtype=float)

        # Both directions are examined retrospectively.
        for direction in (1, -1):
            oriented = values * direction

            instrumentals = oriented[~is_vocal]
            vocals = oriented[is_vocal]

            # Rule: score below threshold = instrumental.
            # This threshold excludes every vocal control.
            safe_threshold = float(vocals.min())

            predicted_instrumental = (
                oriented < safe_threshold
            )

            correct_safe = int(np.count_nonzero(
                predicted_instrumental & ~is_vocal
            ))

            # Smallest inclusive threshold that would
            # identify at least 49 of 50 instrumentals.
            target_threshold = float(
                np.sort(instrumentals)[48]
            )

            target_prediction = (
                oriented <= target_threshold
            )

            target_correct = int(np.count_nonzero(
                target_prediction & ~is_vocal
            ))

            target_vocals_lost = int(np.count_nonzero(
                target_prediction & is_vocal
            ))

            analyses.append({
                "feature": feature,
                "status": "evaluated",
                "direction": direction,
                "auc": auc(instrumentals, vocals),

                "instrumental_median": float(
                    np.median(values[~is_vocal])
                ),

                "vocal_median": float(
                    np.median(values[is_vocal])
                ),

                "zero_vocal_loss": {
                    "threshold": safe_threshold,
                    "comparison": "<",
                    "correct_instrumentals": correct_safe,
                    "vocal_losses": 0,
                    "instrumental_ids": [
                        row["id"]
                        for row, flag in zip(
                            rows, predicted_instrumental
                        )
                        if flag
                    ]
                },

                "target_98_percent": {
                    "threshold": target_threshold,
                    "comparison": "<=",
                    "correct_instrumentals": target_correct,
                    "vocal_losses": target_vocals_lost,
                    "vocal_loss_ids": [
                        row["id"]
                        for row, flag, vocal in zip(
                            rows, target_prediction, is_vocal
                        )
                        if flag and vocal
                    ]
                }
            })

    evaluated = [
        r for r in analyses
        if r["status"] == "evaluated"
    ]

    ranked = sorted(
        evaluated,
        key=lambda r: (
            r["zero_vocal_loss"]["correct_instrumentals"],
            r["auc"]
        ),
        reverse=True
    )

    score_report = {
        "experiment": "32D",
        "blind_results_sha256": sha(
            OUT / "blind-results.json"
        ),
        "instrumental_count": 50,
        "vocal_count": 20,
        "labels_independently_audio_verified": False,
        "exploratory_analysis": True,
        "thresholds_fit_to_existing_corpus": True,
        "independent_validation": False,
        "analyses": analyses,
        "ranked_zero_vocal_loss": ranked,
        "labels": [
            {
                "id": row["id"],
                "label": label,
                "title": catalog[row["id"]]["title"]
            }
            for row, label in zip(rows, labels)
        ]
    }

    save(OUT / "scored-results.json", score_report)

    print("\n=== EXPERIMENT 32D SCORING ===")
    print("Catalog labels: 50 instrumental, 20 vocal")
    print("\nTop features with zero vocal suppression:")

    for r in ranked[:10]:
        print(
            r["feature"],
            "direction:", r["direction"],
            "AUC:", round(r["auc"], 4),
            "instrumentals:",
            r["zero_vocal_loss"]["correct_instrumentals"],
            "/50",
            "vocal losses at 98%:",
            r["target_98_percent"]["vocal_losses"]
        )

    print("\nExploratory results only.")
    print("Independent validation remains required.")
    print("Results:", OUT / "scored-results.json")

if __name__ == "__main__":
    if sys.argv[1:] == ["--score"]:
        score()
    elif not sys.argv[1:]:
        extract()
    else:
        raise SystemExit("Unsupported arguments")
