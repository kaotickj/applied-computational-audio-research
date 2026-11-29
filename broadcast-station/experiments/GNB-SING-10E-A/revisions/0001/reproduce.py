"""Fresh synthetic robustness cohort.

AI-assisted research.
No inference or parameter optimization.
"""

import ast
import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np

root, out = map(Path, sys.argv[1:3])

SR = 44100
SEED = 20261130

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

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

def rms(x):
    return float(np.sqrt(np.mean(x * x)))

def gain(db):
    return 10 ** (db / 20)

def verified(path, digest):
    require(
        sha(path) == digest,
        "Checksum mismatch: " + path.name
    )
    return path

PROTOCOL = {
    "experiment": "GNB-SING-10E-A",
    "seed": SEED,
    "sample_rate": SR,
    "reference_convention":
        "Construction-defined dry lexical intervals",
    "fresh_synthetic_development_cohort": True,
    "independent_natural_validation": False,
    "candidate_protocol_parent":
        "ea49f1539305340c957c6228df9cfd6eeacf8119",
    "frozen_candidate_protocol_sha256":
        "7ab9c26e8dbf75b52b6e54c9e2feed9f0999facf80b1a046e5159d459fa7b65b",
    "candidate_parameters_changed": False,
    "mix_ratio_definition":
        "Dry vocal RMS / interference RMS over lexical samples",
    "shared_mix_gain":
        "Attenuate entire mix only when needed for headroom"
}

# Each configuration has unique durations,
# pitch parameters and silence geometry.
BASES = [
    {
        "first_seconds": 0.65,
        "second_seconds": 0.85,
        "leading_seconds": 0.75,
        "gap_seconds": 0.35,
        "trailing_seconds": 0.65,
        "f0": 145,
        "modulation": 0.025
    },
    {
        "first_seconds": 1.35,
        "second_seconds": 0.95,
        "leading_seconds": 0.50,
        "gap_seconds": 0.12,
        "trailing_seconds": 0.45,
        "f0": 175,
        "modulation": 0.045
    },
    {
        "first_seconds": 3.20,
        "second_seconds": 0.80,
        "leading_seconds": 0.25,
        "gap_seconds": 0.08,
        "trailing_seconds": 0.20,
        "f0": 205,
        "modulation": 0.035
    },
    {
        "first_seconds": 4.60,
        "second_seconds": 1.25,
        "leading_seconds": 0.04,
        "gap_seconds": 0.025,
        "trailing_seconds": 0.04,
        "f0": 235,
        "modulation": 0.055
    },
    {
        "first_seconds": 2.70,
        "second_seconds": 1.40,
        "leading_seconds": 0.0,
        "gap_seconds": 0.0,
        "trailing_seconds": 0.0,
        "f0": 265,
        "modulation": 0.040
    },
    {
        "first_seconds": 5.10,
        "second_seconds": 1.80,
        "leading_seconds": 0.015,
        "gap_seconds": 0.015,
        "trailing_seconds": 0.015,
        "f0": 190,
        "modulation": 0.065
    }
]

CONDITIONS = [
    ("clean", {}),
    ("clean_gain_minus_18", {"gain_db": -18}),
    ("stationary_noise_12db", {
        "background": "white",
        "snr_db": 12
    }),
    ("stationary_noise_3db", {
        "background": "white",
        "snr_db": 3
    }),
    ("changing_noise_12db", {
        "background": "changing_noise",
        "snr_db": 12
    }),
    ("changing_noise_3db", {
        "background": "changing_noise",
        "snr_db": 3
    }),
    ("correlated_harmonics_12db", {
        "background": "harmonic",
        "snr_db": 12
    }),
    ("correlated_harmonics_0db", {
        "background": "harmonic",
        "snr_db": 0
    }),
    ("changing_harmonics_6db", {
        "background": "changing_harmonic",
        "snr_db": 6
    }),
    ("quiet_first_with_noise", {
        "first_gain_db": -18,
        "background": "white",
        "snr_db": 12
    }),
    ("quiet_second_with_harmonics", {
        "second_gain_db": -18,
        "background": "harmonic",
        "snr_db": 12
    }),
    ("transient_mix", {
        "background": "transients",
        "snr_db": 6
    }),
    ("slow_tail_with_noise", {
        "slow_decay": True,
        "background": "white",
        "snr_db": 12
    }),
    ("reverb_with_harmonics", {
        "reverb": True,
        "background": "harmonic",
        "snr_db": 12
    }),
    ("noise_and_harmonics", {
        "background": "combined",
        "snr_db": 6
    }),
    ("noise_and_harmonics_gain_minus_18", {
        "background": "combined",
        "snr_db": 6,
        "gain_db": -18
    })
]

PROTOCOL["bases"] = BASES
PROTOCOL["conditions"] = [
    {"name": name, "parameters": parameters}
    for name, parameters in CONDITIONS
]

# Fixed nonstationary envelope.
def changing_envelope(t):
    return (
        0.15
        + 0.85 * (
            0.5 + 0.5 * np.sin(
                2 * np.pi * 0.73 * t + 0.4
            )
        ) ** 2
    )

def vowel(duration, formants, f0, modulation):
    n = round(duration * SR)
    t = np.arange(n) / SR

    trajectory = f0 * (
        1
        + modulation * np.sin(2*np.pi*4.7*t)
        + 0.08 * np.sin(
            np.pi * t / duration
        )
    )

    phase = 2*np.pi*np.cumsum(trajectory)/SR

    signal = np.zeros(n)

    for harmonic in range(1, 41):
        frequency = harmonic * trajectory

        amplitude = sum(
            np.exp(
                -0.5*((frequency-f)/bw)**2
            )
            for f, bw in formants
        ) / harmonic

        signal += amplitude * np.sin(
            harmonic * phase
        )

    fade = min(round(0.008*SR), n//2)

    envelope = (
        0.82
        + 0.18*np.sin(
            2*np.pi*0.91*t + 0.8
        )
    )

    envelope[:fade] *= np.linspace(
        0, 1, fade
    )

    envelope[-fade:] *= np.linspace(
        1, 0, fade
    )

    signal *= envelope

    require(
        np.max(np.abs(signal)) > 0,
        "Empty synthetic vowel"
    )

    return signal * (
        0.62 / np.max(np.abs(signal))
    )

def construct(base, options):
    first = vowel(
        base["first_seconds"],
        [(730,90),(1090,120),(2440,180)],
        base["f0"],
        base["modulation"]
    )

    second = vowel(
        base["second_seconds"],
        [(270,80),(2290,130),(3010,180)],
        base["f0"] * 1.11,
        base["modulation"]
    )

    first *= gain(
        options.get("first_gain_db", 0)
    )

    second *= gain(
        options.get("second_gain_db", 0)
    )

    if options.get("slow_decay"):
        n = min(
            round(0.40*SR),
            len(first)
        )

        first[-n:] *= np.geomspace(
            1, 0.015, n
        )

    a = round(base["leading_seconds"]*SR)
    b = a + len(first)
    c = b + round(base["gap_seconds"]*SR)
    d = c + len(second)

    vocal = np.concatenate([
        np.zeros(a),
        first,
        np.zeros(c-b),
        second,
        np.zeros(
            round(base["trailing_seconds"]*SR)
        )
    ])

    return vocal, (a,b,c,d)

def background(kind, length, f0, rng):
    t = np.arange(length)/SR

    white = rng.normal(size=length)

    harmonic = (
        np.sin(2*np.pi*f0*t + 0.3)
        + 0.55*np.sin(
            2*np.pi*2*f0*t + 0.7
        )
        + 0.30*np.sin(
            2*np.pi*3*f0*t + 1.2
        )
        + 0.18*np.sin(
            2*np.pi*4*f0*t
        )
    )

    if kind == "white":
        return white

    if kind == "changing_noise":
        return white * changing_envelope(t)

    if kind == "harmonic":
        return harmonic

    if kind == "changing_harmonic":
        return harmonic * changing_envelope(t)

    if kind == "combined":
        return (
            0.55 * white / rms(white)
            + 0.45 * harmonic / rms(harmonic)
        ) * changing_envelope(t)

    if kind == "transients":
        signal = np.zeros(length)

        for onset in np.arange(
            0.075,
            length/SR,
            0.37
        ):
            start = round(onset*SR)

            n = min(
                round(0.12*SR),
                length-start
            )

            if n <= 0:
                continue

            local_t = np.arange(n)/SR

            pulse = (
                0.6*np.sin(
                    2*np.pi*110*local_t
                )
                + 0.4*rng.normal(size=n)
            )

            pulse *= np.exp(
                -local_t/0.025
            )

            signal[start:start+n] += pulse

        return signal

    raise RuntimeError(
        "Unknown background: " + kind
    )

def add_reverb(vocal):
    wet = vocal.copy()

    for delay, amplitude in (
        (0.023, 0.25),
        (0.047, 0.18),
        (0.081, 0.13),
        (0.137, 0.09),
        (0.219, 0.05),
        (0.331, 0.025)
    ):
        n = round(delay*SR)

        if n < len(vocal):
            wet[n:] += vocal[:-n]*amplitude

    return wet

def write_audio(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())

    with wave.open(str(path), "rb") as w:
        require(
            (
                w.getframerate(),
                w.getnchannels(),
                w.getsampwidth(),
                w.getnframes()
            ) == (SR,1,2,len(pcm)),
            "Persisted waveform format mismatch"
        )

        require(
            w.readframes(len(pcm))
                == pcm.tobytes(),
            "Persisted PCM mismatch"
        )

inputs = []
references = []
observations = []

report = {
    "experiment": "GNB-SING-10E-A",
    "revision": 1,
    "new_inference": False,
    "gpu_used": False,
    "parameter_search": False,
    "natural_singing": False,
    "independent_validation": False,
    "numpy_version": np.__version__,
    "expected_unique_fixtures": 96
}

save("protocol.json", PROTOCOL)
save("results.json", report)
save("inputs.json", inputs)
save("references.json", references)
save("observations.json", observations)

try:
    journal_root = root / "experiment-journals"

    j10d = (
        journal_root
        /"broadcast-station--GNB-SING-10D--1"
    )

    receipt = read(
        j10d/"finalization.json"
    )

    require(
        receipt["commit"] ==
        "ea49f1539305340c957c6228df9cfd6eeacf8119"
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        "Frozen candidate receipt mismatch"
    )

    verified(
        j10d/"package/protocol.json",
        PROTOCOL[
            "frozen_candidate_protocol_sha256"
        ]
    )

    j10a = (
        journal_root
        /"broadcast-station--GNB-SING-10A--2"
    )

    old_inputs = read(verified(
        j10a/"package/inputs.json",
        "667ac926590f70f916425c1341c7f7f3158970384f221fc59faa718ab8ec6db0"
    ))

    previous_hashes = {
        r["audio_sha256"]
        for r in old_inputs
    }

    audio_dir = out/"fixtures"
    ref_dir = out/"references"

    audio_dir.mkdir()
    ref_dir.mkdir()

    seen = set()

    for base_index, base in enumerate(
        BASES, start=1
    ):
        for condition_index, (
            condition, options
        ) in enumerate(
            CONDITIONS, start=1
        ):
            name = (
                f"fresh-{base_index:02d}-"
                f"{condition_index:02d}"
            )

            # Matched stochastic backgrounds for
            # the mixed global-gain control pair.
            seed_index = (
                15 if condition_index == 16
                else condition_index
            )

            rng = np.random.default_rng(
                SEED
                + base_index*100
                + seed_index
            )

            dry, bounds = construct(
                base, options
            )

            a,b,c,d = bounds

            lexical = np.zeros(
                len(dry), dtype=bool
            )

            lexical[a:b] = True
            lexical[c:d] = True

            require(
                0 <= a < b <= c < d <= len(dry),
                "Invalid construction boundaries"
            )

            vocal_rms = rms(dry[lexical])

            require(
                vocal_rms > 0,
                "Empty lexical signal"
            )

            vocal = (
                add_reverb(dry)
                if options.get("reverb")
                else dry.copy()
            )

            interference = np.zeros_like(dry)
            achieved_snr = None

            if "background" in options:
                interference = background(
                    options["background"],
                    len(dry),
                    base["f0"],
                    rng
                )

                initial_rms = rms(
                    interference[lexical]
                )

                require(
                    initial_rms > 0,
                    "Empty interference signal"
                )

                interference *= (
                    vocal_rms
                    / gain(options["snr_db"])
                    / initial_rms
                )

                achieved_snr = float(
                    20*np.log10(
                        vocal_rms
                        / rms(interference[lexical])
                    )
                )

                require(
                    abs(
                        achieved_snr
                        - options["snr_db"]
                    ) < 1e-8,
                    "Mix ratio verification failed"
                )

            mix = vocal + interference

            peak_before = float(
                np.max(np.abs(mix))
            )

            common_headroom = min(
                1,
                0.95/max(peak_before,1e-12)
            )

            # Apply gain after common headroom,
            # preserving scalar-gain controls.
            global_gain = gain(
                options.get("gain_db",0)
            )

            mix *= common_headroom * global_gain

            require(
                np.isfinite(mix).all()
                and np.max(np.abs(mix)) < 1,
                "Invalid or clipped waveform"
            )

            pcm = np.round(
                mix*32767
            ).astype("<i2")

            path = audio_dir/(name+".wav")

            write_audio(path,pcm)

            digest = sha(path)

            require(
                digest not in seen,
                "Duplicate fresh waveform: "+name
            )

            require(
                digest not in previous_hashes,
                "Previously exposed waveform: "+name
            )

            seen.add(digest)

            duty = float(lexical.mean())

            reference = {
                "fixture": name,
                "sample_rate": SR,
                "duration_samples": len(pcm),
                "synthetic": True,
                "reference_type": "dry_source",
                "condition": condition,
                "base_configuration": base_index,
                "audio_sha256": digest,
                "vocal_duty_cycle": duty,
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

            ref_path = ref_dir/(name+".json")

            ref_path.write_text(
                json.dumps(
                    reference,indent=2
                )+"\n"
            )

            inputs.append({
                "fixture": name,
                "audio_sha256": digest,
                "sample_rate": SR,
                "duration_samples": len(pcm),
                "phonemes": ["aa","iy"]
            })

            references.append({
                "fixture": name,
                "reference_sha256": sha(ref_path),
                "condition": condition,
                "base_configuration": base_index,
                "vocal_duty_cycle": duty,
                "parameters": options
            })

            observations.append({
                "fixture": name,
                "condition": condition,
                "vocal_duty_cycle": duty,
                "dry_lexical_rms": vocal_rms,
                "achieved_lexical_snr_db":
                    achieved_snr,
                "common_headroom_gain":
                    common_headroom,
                "global_gain": global_gain,
                "peak": float(
                    np.max(np.abs(mix))
                ),
                "whole_audio_rms": rms(mix),
                "clipped_samples": int(
                    (np.abs(mix)>=1).sum()
                ),
                "has_leading_silence": a>0,
                "has_internal_silence": c>b,
                "has_trailing_silence":
                    d<len(mix)
            })

            save("inputs.json",inputs)
            save("references.json",references)
            save("observations.json",observations)

            print(
                name,
                condition,
                f"duty={duty:.4f}",
                "verified",
                flush=True
            )

    require(
        len(inputs)==96
        and len(references)==96
        and len(observations)==96
        and len(seen)==96,
        "Incomplete unique cohort"
    )

    require(
        not seen.intersection(previous_hashes),
        "Previous cohort overlap"
    )

    require(
        all(
            r["clipped_samples"]==0
            for r in observations
        ),
        "Unexpected clipping"
    )

    require(
        len(list(audio_dir.glob("*.wav")))==96
        and len(list(ref_dir.glob("*.json")))==96,
        "Persisted inventory mismatch"
    )

    def load_pcm(name):
        with wave.open(
            str(audio_dir/(name+".wav")),
            "rb"
        ) as w:
            return np.frombuffer(
                w.readframes(w.getnframes()),
                dtype="<i2"
            ).astype(float)

    gain_controls = []

    for base_index in range(1,7):
        for normal, quiet in (
            (1,2),
            (15,16)
        ):
            normal_name = (
                f"fresh-{base_index:02d}-{normal:02d}"
            )

            quiet_name = (
                f"fresh-{base_index:02d}-{quiet:02d}"
            )

            original = load_pcm(normal_name)
            attenuated = load_pcm(quiet_name)

            require(
                original.shape == attenuated.shape,
                "Gain control shape mismatch"
            )

            residual = (
                attenuated
                - original*gain(-18)
            )

            max_residual = float(
                np.max(np.abs(residual))
            )

            # Bound expected PCM quantization error.
            require(
                max_residual <= 1.0,
                "Scalar-gain control mismatch"
            )

            gain_controls.append({
                "original": normal_name,
                "attenuated": quiet_name,
                "gain_db": -18,
                "maximum_quantization_residual":
                    max_residual,
                "verified": True
            })

    save(
        "gain-controls.json",
        gain_controls
    )

    report.update({
        "result":
            "fresh_cohort_generated_and_verified",
        "fixture_count": 96,
        "segment_count": 192,
        "base_configurations": len(BASES),
        "condition_count": len(CONDITIONS),
        "unique_audio_hashes": len(seen),
        "previous_cohort_hash_overlap": 0,
        "gain_control_pairs_verified":
            len(gain_controls),
        "vocal_duty_cycle_minimum": float(
            min(
                r["vocal_duty_cycle"]
                for r in observations
            )
        ),
        "vocal_duty_cycle_maximum": float(
            max(
                r["vocal_duty_cycle"]
                for r in observations
            )
        ),
        "fully_contiguous_fixtures": sum(
            not r["has_leading_silence"]
            and not r["has_internal_silence"]
            and not r["has_trailing_silence"]
            for r in observations
        ),
        "protocol_sha256":
            sha(out/"protocol.json"),
        "inputs_sha256":
            sha(out/"inputs.json"),
        "references_sha256":
            sha(out/"references.json"),
        "observations_sha256":
            sha(out/"observations.json"),
        "gain_controls_sha256":
            sha(out/"gain-controls.json"),
        "generator_sha256":
            sha(Path(__file__)),
        "limitations": [
            "Synthetic two-vowel lexical sequences",
            "Fresh development data, not natural singing",
            "Noise and harmonic accompaniment surrogates",
            "Sparse reflections, not measured room responses",
            "Reverberant tails may extend beyond crop",
            "No unvoiced lexical phoneme evaluation",
            "Reference boundaries describe dry source",
            "No model inference or accuracy claim"
        ]
    })

    save("results.json",report)

    save("status.json",{
        "scientific_status":"executed"
    })

except Exception as exc:
    report["result"] = "incomplete"
    report["exception_type"] = type(exc).__name__

    report["diagnostic"] = str(exc).replace(
        str(Path.home()),"$HOME"
    )

    save("results.json",report)

    save("status.json",{
        "scientific_status":"incomplete"
    })

    raise

print(json.dumps(report,indent=2),flush=True)
