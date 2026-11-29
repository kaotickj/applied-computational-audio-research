import os, sys, json, hashlib, secrets
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import soundfile as sf

os.umask(0o077)

source = Path(sys.argv[1])
work = Path(sys.argv[2])
home = Path.home()

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

summary = json.loads((source / "summary.json").read_text())

assert summary["conditions_completed"] == 4
assert summary["latent_unchanged"]
assert summary["new_ar_generations"] == 0
assert summary["new_diffusion_generations"] == 0

save(work / "assignment.json", {
    "assignment": "MS-03-RESIDUAL-ANALYSIS",
    "started_at": datetime.now(timezone.utc).isoformat(),
    "source_summary_sha256": sha(source / "summary.json"),
    "academic_capture_commit":
        "3ea33d8ddff3b39cbb41606aafb4901e9789a185",
    "gpu_requested": False,
    "new_generation": False
})

paths = {}
hashes = {}

for row in summary["results"]:
    name = row["condition"]
    paths[name] = source / name / "recording.wav"
    hashes[name] = row["wav_sha256"]

paths["historical"] = home / (
    "Documents/Codex/2026-11-22/sax-minimax-ace-ab/"
    "minimax/leave-the-radio-on.wav"
)

hashes["historical"] = (
    "387a37040df7f3c94ab31fb118bb7835b4f36726eb8efe1863221696b7a1ff2d"
)

audio = {}
inventory = []

for name, path in paths.items():
    assert sha(path) == hashes[name], str(path)

    x, rate = sf.read(
        path, dtype="float32", always_2d=True
    )

    assert rate == 44100
    assert x.shape == (872960, 2)
    assert np.isfinite(x).all()

    # Hash decoded PCM separately from the WAV container.
    pcm_hash = hashlib.sha256(
        np.asarray(x, dtype="<f4", order="C").tobytes()
    ).hexdigest()

    audio[name] = x.astype(np.float64)

    inventory.append({
        "recording": name,
        "wav_sha256": hashes[name],
        "pcm_sha256": pcm_hash,
        "sample_rate": rate,
        "samples_per_channel": len(x),
        "sample_peak": float(np.max(np.abs(x))),
        "rms": float(np.sqrt(np.mean(audio[name] ** 2))),
        "near_full_scale_samples": int(
            np.count_nonzero(np.abs(x) >= 0.999)
        )
    })

    print(name, "PCM:", pcm_hash, flush=True)

def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))

def db_ratio(a, b):
    if a <= 0 or b <= 0:
        return None

    return float(20 * np.log10(a / b))

def metrics(reference, comparison):
    delta = comparison - reference

    ref_rms = rms(reference)
    residual_rms = rms(delta)

    return {
        "samples_per_channel": len(reference),
        "exact_sample_equality": bool(
            np.array_equal(reference, comparison)
        ),
        "different_channel_samples": int(
            np.count_nonzero(delta)
        ),
        "maximum_absolute_difference": float(
            np.max(np.abs(delta))
        ),
        "reference_rms": ref_rms,
        "residual_rms": residual_rms,
        "residual_relative_db": db_ratio(
            residual_rms, ref_rms
        )
    }

# Actual overlap regions, calculated from observed tile shapes.
rate = 44100
length = 872960

regions = {
    "A": (1472 * 512, 1536 * 512),
    "C": (1280 * 512, 1536 * 512)
}

def residual_regions(ref, other, condition):
    start, end = regions[condition]

    intervals = [
        ("before_overlap", 0, start),
        ("within_overlap", start, end),
        ("after_overlap", end, length)
    ]

    result = []

    for name, a, b in intervals:
        result.append({
            "region": name,
            "start_sample": a,
            "end_sample_exclusive": b,
            "start_seconds": a / rate,
            "end_seconds": b / rate,
            **metrics(ref[a:b], other[a:b])
        })

    return result

# Spectral residual relative to reference energy.
# These are diagnostic ratios, not perceptual distortion scores.
bands = [
    (20, 80), (80, 250), (250, 500),
    (500, 2000), (2000, 4000),
    (4000, 8000), (8000, 12000),
    (12000, 20000)
]

def spectral_residual(ref, other):
    window = np.hanning(len(ref))[:, None]
    freqs = np.fft.rfftfreq(len(ref), 1 / rate)

    reference = np.fft.rfft(ref * window, axis=0)
    residual = np.fft.rfft(
        (other - ref) * window, axis=0
    )

    result = []

    for low, high in bands:
        mask = (freqs >= low) & (freqs < high)

        rp = float(np.sum(
            np.abs(reference[mask]) ** 2
        ))

        dp = float(np.sum(
            np.abs(residual[mask]) ** 2
        ))

        result.append({
            "frequency_band_hz": [low, high],
            "residual_relative_db": (
                float(10 * np.log10(dp / rp))
                if dp > 0 and rp > 0 else None
            )
        })

    return result

comparisons = []

for ref, other in (
    ("A", "A2"),
    ("B", "A"),
    ("B", "C"),
    ("A", "C"),
    ("historical", "A")
):
    row = {
        "reference": ref,
        "comparison": other,
        **metrics(audio[ref], audio[other]),
        "spectral_residual": spectral_residual(
            audio[ref], audio[other]
        )
    }

    if ref == "B" and other in regions:
        row["overlap_regions"] = residual_regions(
            audio[ref], audio[other], other
        )

    comparisons.append(row)

    print(
        ref, "versus", other,
        "exact:", row["exact_sample_equality"],
        "residual dB:", row["residual_relative_db"],
        flush=True
    )

# Do not burden the listener with identical experimental audio.
identical = all(
    np.array_equal(audio["A"], audio[n])
    for n in ("A2", "B", "C")
)

listening = {
    "prepared": False,
    "reason": "All four experimental waveforms are identical"
}

if not identical:
    blind = work / "blind-listening"
    blind.mkdir()

    conditions = ["A", "A2", "B", "C"]
    secrets.SystemRandom().shuffle(conditions)

    # Match full-recording pooled RMS, not integrated LUFS.
    # Use a common target with sample-peak headroom.
    target_rms = min(
        0.1,
        *[
            0.891 * rms(audio[n])
            / float(np.max(np.abs(audio[n])))
            for n in conditions
        ]
    )

    mapping = []

    for i, condition in enumerate(conditions, 1):
        x = audio[condition]
        gain = target_rms / rms(x)

        y = (x * gain).astype(np.float32)

        filename = f"sample-{i:02d}.wav"
        destination = blind / filename

        assert not destination.exists()

        sf.write(
            destination, y, rate, subtype="FLOAT"
        )

        mapping.append({
            "file": filename,
            "condition": condition,
            "gain": float(gain),
            "sha256": sha(destination)
        })

    save(work / "blind-key.json", mapping)

    listening = {
        "prepared": True,
        "directory": "blind-listening",
        "sample_count": 4,
        "matching_method": "full-recording pooled RMS",
        "target_rms": target_rms,
        "key_sha256": sha(work / "blind-key.json"),
        "formal_perceptual_results": "pending"
    }

for name, path in paths.items():
    assert sha(path) == hashes[name]

report = {
    "assignment": "MS-03-RESIDUAL-ANALYSIS",
    "completed_at": datetime.now(timezone.utc).isoformat(),
    "recordings": inventory,
    "comparisons": comparisons,
    "all_experimental_pcm_identical": identical,
    "blind_listening": listening,
    "original_audio_unchanged": True,
    "gpu_requested": False,
    "new_inference": False,
    "academic_sync": "pending review",
    "limitations": [
        "Only one frozen musical latent.",
        "Waveform residuals are not perceptual quality scores.",
        "Null residual dB denotes a zero numerator or denominator.",
        "Spectral ratios use a full-recording Hann window.",
        "Listening copies use RMS matching, not LUFS matching."
    ]
}

save(work / "residual-report.json", report)

compact = {
    **report,
    "comparisons": [
        {
            k: v for k, v in row.items()
            if k != "spectral_residual"
        }
        for row in comparisons
    ],
    "report_sha256": sha(work / "residual-report.json"),
    "evidence": str(work)
}

print("\n=== MS-03 RESIDUAL ANALYSIS SUMMARY ===")
print(json.dumps(compact, indent=2, allow_nan=False))
