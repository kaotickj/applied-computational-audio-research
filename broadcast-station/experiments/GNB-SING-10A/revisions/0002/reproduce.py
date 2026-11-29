"""Acoustic robustness cohort generation. AI-assisted research."""

import hashlib
import itertools
import json
import sys
import wave
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
SR = 44100
SEED = 20261129

audio_dir = out / "fixtures"
ref_dir = out / "references"

audio_dir.mkdir(exist_ok=False)
ref_dir.mkdir(exist_ok=False)

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, data):
    (out / name).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

def rms(x):
    return float(np.sqrt(np.mean(x * x)))

def db(value):
    return 10 ** (value / 20)

def vowel(duration, formants, pitch):
    n = round(duration * SR)

    if pitch == "stepped":
        pitches = np.array([180., 220., 260., 220.])
        f0 = pitches[
            np.minimum(np.arange(n) * 4 // n, 3)
        ]

    elif pitch == "glide":
        f0 = np.linspace(180, 260, n)

    else:
        f0 = np.full(n, 220.)

    phase = 2 * np.pi * np.cumsum(f0) / SR

    signal = np.zeros(n)

    # Original GNB-SING-02 harmonic formant method.
    for h in range(1, 41):
        frequency = h * f0

        amplitude = sum(
            np.exp(-0.5 * ((frequency - f) / bw)**2)
            for f, bw in formants
        ) / h

        signal += amplitude * np.sin(h * phase)

    fade = min(round(0.01 * SR), n // 2)

    envelope = np.ones(n)
    envelope[:fade] = np.linspace(0, 1, fade)
    envelope[-fade:] = np.linspace(1, 0, fade)

    signal *= envelope
    signal *= 0.65 / np.max(np.abs(signal))

    return signal

def construct(duration, pitch, gap):
    first = vowel(
        duration,
        [(730, 90), (1090, 120), (2440, 180)],
        pitch
    )

    second = vowel(
        0.75,
        [(270, 80), (2290, 130), (3010, 180)],
        "constant"
    )

    a = SR // 2
    b = a + len(first)
    c = b + round(gap * SR)
    d = c + len(second)

    signal = np.concatenate([
        np.zeros(a),
        first,
        np.zeros(c - b),
        second,
        np.zeros(SR // 2)
    ])

    return signal, (a, b, c, d)

conditions = [
    ("clean", {}),
    ("gain_minus_12", {"gain_db": -12}),
    ("gain_minus_24", {"gain_db": -24}),
    ("quiet_first", {"first_gain_db": -24}),
    ("quiet_second", {"second_gain_db": -24}),
    ("slow_attack", {"attack_seconds": 0.25}),
    ("slow_decay", {"decay_seconds": 0.50}),
    ("gap_0", {"gap_seconds": 0}),
    ("gap_25", {"gap_seconds": 0.025}),
    ("gap_50", {"gap_seconds": 0.050}),
    ("gap_100", {"gap_seconds": 0.100}),
    ("gap_500", {"gap_seconds": 0.500}),
    ("noise_30db", {"noise_snr_db": 30}),
    ("noise_15db", {"noise_snr_db": 15}),
    ("noise_5db", {"noise_snr_db": 5}),
    ("tone_20db", {"tone_snr_db": 20}),
    ("tone_10db", {"tone_snr_db": 10}),
    ("tone_0db", {"tone_snr_db": 0}),
    ("matched_gap_burst", {"gap_burst": True}),
    ("breath_like", {"breath_like": True}),
    ("short_reverb", {"reverb_rt60": 0.20}),
    ("long_reverb", {"reverb_rt60": 0.60}),
    ("pitch_glide", {"pitch": "glide"}),
    ("compression", {"compression": True})
]

configs = list(itertools.product(
    (1.0, 4.0),
    ("constant", "stepped")
))

inputs = []
references = []
observations = []
seen_hashes = set()
aliases = []
expected_aliases = {
    "robust-02-23": "robust-01-23",
    "robust-04-23": "robust-03-23"
}

report = {
    "experiment": "GNB-SING-10A",
    "revision": 2,
    "sample_rate": SR,
    "seed": SEED,
    "numpy_version": np.__version__,
    "expected_fixtures": 94,
    "nominal_condition_instances": 96,
    "expected_aliases": 2,
    "parent_failed_commit":
        "954d2f4baed00918d1bb7b30eea6636b777b274a",
    "new_inference": False,
    "natural_singing": False,
    "independent_validation": False,
    "reference_type":
        "Construction-defined dry-source intervals"
}

save("results.json", report)
save("inputs.json", inputs)
save("references.json", references)
save("observations.json", observations)
save("aliases.json", aliases)

try:
    for base_index, (duration, base_pitch) in enumerate(
        configs, start=1
    ):
        for condition_index, (condition, options) in enumerate(
            conditions, start=1
        ):
            name = (
                f"robust-{base_index:02d}-"
                f"{condition_index:02d}"
            )

            rng = np.random.default_rng(
                SEED + base_index * 100 + condition_index
            )

            pitch = options.get("pitch", base_pitch)
            gap = options.get("gap_seconds", 0.25)

            audio, bounds = construct(
                duration, pitch, gap
            )

            a, b, c, d = bounds

            audio[a:b] *= db(
                options.get("first_gain_db", 0)
            )

            audio[c:d] *= db(
                options.get("second_gain_db", 0)
            )

            if "attack_seconds" in options:
                n = min(
                    round(options["attack_seconds"] * SR),
                    b - a
                )

                audio[a:a+n] *= np.linspace(
                    0, 1, n
                ) ** 2

            if "decay_seconds" in options:
                n = min(
                    round(options["decay_seconds"] * SR),
                    b - a
                )

                audio[b-n:b] *= np.geomspace(
                    1, 0.01, n
                )

            audio *= db(options.get("gain_db", 0))

            vocal_rms = rms(
                np.r_[audio[a:b], audio[c:d]]
            )

            require(vocal_rms > 0, "Empty vocal signal")

            dry = audio.copy()

            if "noise_snr_db" in options:
                noise = rng.normal(size=len(audio))

                noise *= (
                    vocal_rms
                    / db(options["noise_snr_db"])
                    / rms(noise)
                )

                audio += noise

            if "tone_snr_db" in options:
                t = np.arange(len(audio)) / SR

                tone = (
                    np.sin(2*np.pi*110*t)
                    + 0.5*np.sin(2*np.pi*165*t)
                    + 0.3*np.sin(2*np.pi*330*t)
                )

                tone *= (
                    vocal_rms
                    / db(options["tone_snr_db"])
                    / rms(tone)
                )

                audio += tone

            if options.get("gap_burst"):
                n = c - b
                t = np.arange(n) / SR

                burst = (
                    np.sin(2*np.pi*146.83*t)
                    + 0.4*np.sin(2*np.pi*293.66*t)
                )

                burst *= np.hanning(n)
                burst *= vocal_rms / rms(burst)

                audio[b:c] += burst

            if options.get("breath_like"):
                n = c - b

                breath = rng.normal(size=n)

                # High-pass-like noise surrogate.
                breath = np.diff(
                    np.r_[0, breath]
                )

                breath *= np.hanning(n)

                breath *= (
                    vocal_rms * db(-18)
                    / rms(breath)
                )

                audio[b:c] += breath

            if "reverb_rt60" in options:
                rt60 = options["reverb_rt60"]

                # Deterministic sparse reflection surrogate.
                reflected = np.zeros_like(audio)

                for delay in np.arange(
                    0.025, rt60 + 0.001, 0.025
                ):
                    samples = round(delay * SR)

                    gain = np.exp(
                        -np.log(1000) * delay / rt60
                    ) * 0.35

                    reflected[samples:] += (
                        dry[:-samples] * gain
                    )

                audio += reflected

            if options.get("compression"):
                threshold = 0.12
                magnitude = np.abs(audio)

                compressed = np.where(
                    magnitude > threshold,
                    threshold
                    + (magnitude - threshold) / 4,
                    magnitude
                )

                audio = np.sign(audio) * compressed

            require(
                np.isfinite(audio).all(),
                "Nonfinite audio"
            )

            peak = float(np.max(np.abs(audio)))

            # Prevent clipping without normalizing quiet
            # conditions upward.
            output_gain = min(
                1.0, 0.95 / max(peak, 1e-12)
            )

            audio *= output_gain

            pcm = np.round(
                audio * 32767
            ).astype("<i2")

            path = audio_dir / (name + ".wav")

            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes(pcm.tobytes())

            # Verify actual persisted PCM.
            with wave.open(str(path), "rb") as w:
                require(
                    (
                        w.getframerate(),
                        w.getnchannels(),
                        w.getsampwidth(),
                        w.getnframes()
                    ) == (SR, 1, 2, len(pcm)),
                    "Persisted audio format mismatch"
                )

                require(
                    w.readframes(len(pcm)) == pcm.tobytes(),
                    "Persisted PCM mismatch"
                )

            digest = sha(path)

            if digest in seen_hashes:
                matches = [
                    row for row in inputs
                    if row["audio_sha256"] == digest
                ]

                require(
                    len(matches) == 1,
                    "Ambiguous duplicate waveform: " + name
                )

                canonical = matches[0]["fixture"]

                require(
                    expected_aliases.get(name) == canonical,
                    "Unexpected duplicate waveform: " + name
                )

                previous = json.loads(
                    (ref_dir / (canonical + ".json"))
                    .read_text()
                )

                previous_bounds = tuple(
                    value
                    for segment in previous["segments"]
                    for value in (
                        segment["start_sample"],
                        segment["end_sample"]
                    )
                )

                require(
                    previous_bounds == (a, b, c, d)
                    and previous["duration_samples"] == len(pcm),
                    "Duplicate reference mismatch: " + name
                )

                aliases.append({
                    "fixture": name,
                    "canonical_fixture": canonical,
                    "audio_sha256": digest,
                    "condition": condition,
                    "base_configuration": base_index,
                    "base_pitch": base_pitch,
                    "effective_pitch": pitch,
                    "reference_intervals_identical": True,
                    "reason":
                        "Pitch glide overrides base pitch trajectory"
                })

                save("aliases.json", aliases)

                # Keep one physical recording per unique waveform.
                path.unlink()

                print(
                    name, "verified alias of", canonical,
                    flush=True
                )

                continue

            require(
                name not in expected_aliases,
                "Expected alias was not identical: " + name
            )

            seen_hashes.add(digest)

            require(
                0 < a < b <= c < d < len(pcm),
                "Invalid reference intervals"
            )

            reference = {
                "fixture": name,
                "sample_rate": SR,
                "duration_samples": len(pcm),
                "synthetic": True,
                "reference_type": "dry_source",
                "condition": condition,
                "base_configuration": base_index,
                "pitch_condition": pitch,
                "sustain_seconds": duration,
                "gap_seconds": gap,
                "audio_sha256": digest,
                "segments": [
                    {
                        "text": "ah",
                        "phoneme": "aa",
                        "start_sample": a,
                        "end_sample": b
                    },
                    {
                        "text": "ee",
                        "phoneme": "iy",
                        "start_sample": c,
                        "end_sample": d
                    }
                ]
            }

            ref_path = ref_dir / (name + ".json")

            ref_path.write_text(
                json.dumps(reference, indent=2) + "\n"
            )

            # Input inventory excludes reference timestamps
            # and acoustic condition labels.
            inputs.append({
                "fixture": name,
                "audio_sha256": digest,
                "sample_rate": SR,
                "duration_samples": len(pcm),
                "phonemes": ["aa", "iy"]
            })

            references.append({
                "fixture": name,
                "reference_sha256": sha(ref_path),
                "condition": condition,
                "base_configuration": base_index,
                "parameters": options
            })

            observations.append({
                "fixture": name,
                "condition": condition,
                "output_gain": output_gain,
                "peak": float(np.max(np.abs(audio))),
                "whole_audio_rms": rms(audio),
                "first_region_rms": rms(audio[a:b]),
                "second_region_rms": rms(audio[c:d]),
                "gap_rms":
                    rms(audio[b:c]) if c > b else None,
                "leading_rms": rms(audio[:a]),
                "trailing_rms": rms(audio[d:]),
                "clipped_samples": int(
                    (np.abs(audio) >= 1).sum()
                )
            })

            save("inputs.json", inputs)
            save("references.json", references)
            save("observations.json", observations)

            print(name, condition, "verified", flush=True)

    require(len(inputs) == 94, "Incomplete input inventory")
    require(len(references) == 94, "Incomplete references")
    require(len(seen_hashes) == 94, "Duplicate audio")

    require(
        len(aliases) == 2
        and {
            row["fixture"]: row["canonical_fixture"]
            for row in aliases
        } == expected_aliases,
        "Alias inventory mismatch"
    )

    require(
        len(inputs) + len(aliases) == 96,
        "Nominal condition count mismatch"
    )

    require(
        len(list(audio_dir.glob("*.wav"))) == 94
        and len(list(ref_dir.glob("*.json"))) == 94,
        "Persisted file count mismatch"
    )
    require(
        all(r["clipped_samples"] == 0 for r in observations),
        "Unexpected clipping"
    )

    report.update({
        "result": "cohort_generated_and_verified",
        "fixture_count": len(inputs),
        "segment_count": 188,
        "alias_count": len(aliases),
        "nominal_condition_instances": 96,
        "aliases_sha256": sha(out / "aliases.json"),
        "condition_count": len(conditions),
        "base_configuration_count": len(configs),
        "unique_audio_hashes": len(seen_hashes),
        "inputs_sha256": sha(out / "inputs.json"),
        "references_sha256": sha(out / "references.json"),
        "observations_sha256": sha(out / "observations.json"),
        "generator_sha256": sha(Path(__file__)),
        "limitations": [
            "Synthetic harmonic formant signals",
            "Two equivalent pitch-glide instances deduplicated",
            "Aliases must not receive duplicate aggregate weight",
            "Noise and tonal accompaniment surrogates",
            "Breath-like noise is not natural breathing",
            "Sparse reflections are not measured room responses",
            "Compression is a static amplitude transformation",
            "Reference intervals describe the dry source",
            "No model inference or alignment accuracy evaluated",
            "Not independent natural singing validation"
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
