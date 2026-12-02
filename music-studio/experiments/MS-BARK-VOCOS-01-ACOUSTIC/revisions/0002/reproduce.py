import os
import json
import time
import hashlib
import traceback
from pathlib import Path

import numpy as np
import scipy

from scipy.io.wavfile import read
from scipy.signal import welch, correlate

OUT = Path(__file__).resolve().parent

GEN = Path(os.environ["GEN"])
ASR = Path(os.environ["ASR"])

RATE = 24000

EXPECTED_GEN = (
    "2079e1b2bb7a579ecf167dd2624cc2015"
    "fef47955cb6225c5778eaa2916f259c"
)

EXPECTED_ASR = (
    "4d523d662f3ae67e1c90bb299713a6fb"
    "6c5298438e63323086a77dcbd61da64e"
)

EXPECTED_CONTROL = (
    "2461fbfabaad5fba4a847d00be8e1ce0d"
    "29e3a3f49fa4bbac56404f37067fd44"
)

BANDS = (
    (0, 250),
    (250, 1000),
    (1000, 4000),
    (4000, 8000),
    (8000, 12000)
)

def digest(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def json_scalar(value):

    if isinstance(value, np.generic):

        converted = value.item()

        if isinstance(
            converted,
            (bool, int, float, str)
        ):
            return converted

    raise TypeError(
        "Unsupported JSON object type: "
        + type(value).__name__
    )

def save(name, value):

    path = OUT / name
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
            default=json_scalar
        ) + "\n"
    )

    temp.replace(path)

def rms(x):

    x = np.asarray(x, dtype=np.float64)

    return float(
        np.sqrt(np.mean(x ** 2))
    )

def amplitude(x):

    x = np.asarray(x, dtype=np.float64)

    energy = rms(x)
    peak = float(np.max(np.abs(x)))
    dc = float(np.mean(x))

    return {
        "samples": int(x.size),
        "peak_absolute": peak,
        "rms": energy,
        "dc_mean": dc,
        "relative_absolute_dc": (
            abs(dc) / energy
            if energy > 0
            else None
        ),
        "crest_factor": (
            peak / energy
            if energy > 0
            else None
        ),
        "crest_factor_db": (
            float(20 * np.log10(peak / energy))
            if energy > 0 and peak > 0
            else None
        ),
        "absolute_p99_over_rms": (
            float(
                np.quantile(np.abs(x), 0.99)
                / energy
            )
            if energy > 0
            else None
        ),
        "absolute_p999_over_rms": (
            float(
                np.quantile(np.abs(x), 0.999)
                / energy
            )
            if energy > 0
            else None
        ),
        "samples_outside_full_scale": int(
            np.count_nonzero(np.abs(x) > 1)
        )
    }

def spectral(x):

    x = np.asarray(x, dtype=np.float64)

    frequencies, psd = welch(
        x,
        fs=RATE,
        window="hann",
        nperseg=2048,
        noverlap=1024,
        detrend="constant",
        scaling="density"
    )

    total = float(psd.sum())

    if total <= 0:

        return {
            "band_fractions": None,
            "spectral_flatness": None,
            "high_frequency_fraction": None
        }

    fractions = {}

    for low, high in BANDS:

        upper = (
            frequencies <= high
            if high == 12000
            else frequencies < high
        )

        mask = (
            (frequencies >= low)
            & upper
        )

        fractions[f"{low}-{high}"] = float(
            psd[mask].sum() / total
        )

    mask = (
        (frequencies >= 80)
        & (frequencies <= 11000)
    )

    region = psd[mask]

    floor = float(psd.max()) * 1e-12

    region = np.maximum(region, floor)

    flatness = float(
        np.exp(np.mean(np.log(region)))
        / np.mean(region)
    )

    return {
        "band_fractions": fractions,
        "spectral_flatness": flatness,
        "high_frequency_fraction": (
            fractions["4000-8000"]
            + fractions["8000-12000"]
        )
    }

def periodicity(x):

    x = np.asarray(x, dtype=np.float64)

    frame_size = 4096
    hop = 1024

    lags = np.arange(48, 370)

    frames = [
        x[i:i+frame_size]
        for i in range(
            0,
            len(x) - frame_size + 1,
            hop
        )
    ]

    if not frames:

        return {
            "median": None,
            "evaluated_frames": 0,
            "total_frames": 0
        }

    energies = np.array([
        rms(frame)
        for frame in frames
    ])

    maximum = float(energies.max())

    values = []

    if maximum > 0:

        for frame, energy in zip(
            frames, energies
        ):

            if energy < maximum * 0.01:
                continue

            y = frame - np.mean(frame)

            ac = correlate(
                y,
                y,
                mode="full",
                method="fft"
            )

            numerator = ac[
                frame_size - 1 + lags
            ]

            cumulative = np.concatenate([
                [0.0],
                np.cumsum(y * y)
            ])

            left_energy = cumulative[
                frame_size - lags
            ]

            right_energy = (
                cumulative[-1]
                - cumulative[lags]
            )

            denominator = np.sqrt(
                np.maximum(
                    left_energy * right_energy,
                    0
                )
            )

            valid = denominator > 0

            if not valid.any():
                continue

            coefficient = (
                numerator[valid]
                / denominator[valid]
            )

            values.append(
                float(
                    np.clip(
                        coefficient.max(),
                        -1,
                        1
                    )
                )
            )

    return {
        "median": (
            float(np.median(values))
            if values
            else None
        ),
        "evaluated_frames": len(values),
        "total_frames": len(frames)
    }

def metrics(x):

    return {
        **amplitude(x),
        **spectral(x),
        "periodicity": periodicity(x)
    }

def qualify():

    rng = np.random.default_rng(4114001)

    t = np.arange(RATE * 2) / RATE

    sine = 0.5 * np.sin(
        2 * np.pi * 200 * t
    )

    high = 0.5 * np.sin(
        2 * np.pi * 6000 * t
    )

    noise = rng.normal(
        0,
        0.1,
        size=t.size
    )

    shifted = sine + 0.05

    zero = np.zeros_like(sine)

    s = metrics(sine)
    h = metrics(high)
    n = metrics(noise)
    z = metrics(zero)

    a = metrics(shifted)
    b = metrics(shifted * 0.25)

    checks = {
        "known_sine_peak": (
            abs(s["peak_absolute"] - 0.5)
            < 1e-10
        ),
        "known_sine_rms": (
            abs(s["rms"] - 0.5 / np.sqrt(2))
            < 1e-10
        ),
        "known_crest_factor": (
            abs(s["crest_factor"] - np.sqrt(2))
            < 1e-10
        ),
        "low_frequency_band": (
            s["band_fractions"]["0-250"]
            > 0.99
        ),
        "high_frequency_band": (
            h["band_fractions"]["4000-8000"]
            > 0.99
        ),
        "band_energy_accounting": all(
            abs(
                sum(
                    m["band_fractions"].values()
                ) - 1
            ) < 1e-10
            for m in (s, h, n, a, b)
        ),
        "crest_scale_invariance": (
            abs(
                a["crest_factor"]
                - b["crest_factor"]
            ) < 1e-10
        ),
        "relative_dc_scale_invariance": (
            abs(
                a["relative_absolute_dc"]
                - b["relative_absolute_dc"]
            ) < 1e-10
        ),
        "spectral_scale_invariance": all(
            abs(
                a["band_fractions"][key]
                - b["band_fractions"][key]
            ) < 1e-10
            for key in a["band_fractions"]
        ),
        "flatness_scale_invariance": (
            abs(
                a["spectral_flatness"]
                - b["spectral_flatness"]
            ) < 1e-10
        ),
        "periodicity_scale_invariance": (
            abs(
                a["periodicity"]["median"]
                - b["periodicity"]["median"]
            ) < 1e-10
        ),
        "sine_periodicity": (
            s["periodicity"]["median"] > 0.99
        ),
        "noise_vs_sine_periodicity": (
            n["periodicity"]["median"]
            < s["periodicity"]["median"]
        ),
        "noise_vs_sine_flatness": (
            n["spectral_flatness"]
            > s["spectral_flatness"]
        ),
        "zero_signal_handling": (
            z["rms"] == 0
            and z["crest_factor"] is None
            and z["spectral_flatness"] is None
            and z["periodicity"]["median"] is None
        )
    }

    checks = {
        name: bool(value)
        for name, value in checks.items()
    }

    return {
        "checks": checks,
        "passed": all(checks.values()),
        "synthetic_metrics": {
            "sine": s,
            "high_frequency_sine": h,
            "noise": n,
            "zero": z
        }
    }

def load_native(path, expected):

    assert digest(path) == expected

    rate, x = read(path)

    assert rate == RATE
    assert x.dtype == np.float32
    assert x.ndim == 1
    assert x.size >= 4096
    assert np.isfinite(x).all()

    return x

results = {
    "experiment": "MS-BARK-VOCOS-01-ACOUSTIC",
    "revision": 2,
    "status": "started",
    "backend": "CPU",
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "new_generations": 0,
    "new_recognitions": 0,
    "new_decoder_inference": 0,
    "conditions": []
}

started = time.monotonic()

try:

    save("results.json", results)

    assert digest(
        GEN / "results.json"
    ) == EXPECTED_GEN

    assert digest(
        ASR / "results.json"
    ) == EXPECTED_ASR

    parent = json.loads(
        (GEN / "results.json").read_text()
    )

    lexical = json.loads(
        (ASR / "results.json").read_text()
    )

    assert parent["status"] == "executed"
    assert lexical["status"] == "executed"

    assert parent["summary"][
        "matched_recordings"
    ] == 6

    assert lexical["recognition_runs"] == 36

    print("=== QUALIFY JSON SERIALIZATION ===")

    serialization_fixture = {
        "boolean": np.bool_(True),
        "integer": np.int64(7),
        "float": np.float64(0.25),
        "nested": {
            "boolean": np.bool_(False)
        }
    }

    restored = json.loads(
        json.dumps(
            serialization_fixture,
            default=json_scalar,
            allow_nan=False
        )
    )

    assert restored == {
        "boolean": True,
        "integer": 7,
        "float": 0.25,
        "nested": {
            "boolean": False
        }
    }

    try:

        json.dumps(
            {"invalid": object()},
            default=json_scalar,
            allow_nan=False
        )

    except TypeError:

        pass

    else:

        raise AssertionError(
            "Unsupported object was accepted"
        )

    try:

        json.dumps(
            {"invalid": np.float64(np.nan)},
            default=json_scalar,
            allow_nan=False
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Nonfinite scalar was accepted"
        )

    results["serialization_qualification"] = {
        "numpy_scalar_round_trip": True,
        "unsupported_type_rejected": True,
        "nonfinite_value_rejected": True
    }

    save("results.json", results)

    print("=== QUALIFY ACOUSTIC DIAGNOSTICS ===")

    qualification = qualify()

    results["synthetic_qualification"] = (
        qualification
    )

    save("results.json", results)

    print(
        json.dumps(
            qualification["checks"],
            indent=2
        ),
        flush=True
    )

    assert qualification["passed"]

    matches = [
        p.parent
        for p in GEN.parent.glob(
            "MS-BARK-11-CONTROL-*/results.json"
        )
        if digest(p) == EXPECTED_CONTROL
    ]

    assert len(matches) == 1

    controls = matches[0]

    frozen_paths = []

    for condition in parent["conditions"]:

        ident = condition["id"]

        print(
            f"=== Acoustic comparison: {ident} ===",
            flush=True
        )

        paths = {
            "encodec": (
                controls
                / "private-audio"
                / (ident + ".wav")
            ),
            "vocos": (
                GEN
                / "private-audio"
                / (ident + "-vocos-native.wav")
            )
        }

        waveforms = {}

        for name, path in paths.items():

            checksum = condition[
                name + "_wav_sha256"
            ]

            waveforms[name] = load_native(
                path, checksum
            )

            frozen_paths.append(
                (path, checksum)
            )

        e = waveforms["encodec"]
        v = waveforms["vocos"]

        assert e.shape == v.shape

        em = metrics(e)
        vm = metrics(v)

        for name, m in (
            ("encodec", em),
            ("vocos", vm)
        ):

            previous = condition[name]

            assert m["samples"] == previous["samples"]

            assert (
                m["samples_outside_full_scale"]
                == previous[
                    "samples_outside_full_scale"
                ]
            )

            assert np.isclose(
                m["peak_absolute"],
                previous["peak_absolute"],
                rtol=1e-10,
                atol=1e-12
            )

            assert np.isclose(
                m["rms"],
                previous["rms"],
                rtol=1e-10,
                atol=1e-12
            )

        assert em["rms"] > 0
        assert vm["rms"] > 0

        # Analytical counterfactual:
        # Apply only a scalar gain to EnCodec,
        # matching the corresponding Vocos RMS.
        # No transformed waveform is saved.

        gain = vm["rms"] / em["rms"]

        scaled_e = (
            e.astype(np.float64) * gain
        )

        matched = amplitude(scaled_e)

        assert np.isclose(
            matched["rms"],
            vm["rms"],
            rtol=1e-10,
            atol=1e-12
        )

        row = {
            "id": ident,
            "encodec_wav_sha256": (
                condition["encodec_wav_sha256"]
            ),
            "vocos_wav_sha256": (
                condition["vocos_wav_sha256"]
            ),
            "encodec": em,
            "vocos": vm,
            "rms_matched_counterfactual": {
                "target_rms": vm["rms"],
                "encodec_linear_gain": gain,
                "encodec_gain_db": float(
                    20 * np.log10(gain)
                ),
                "scaled_encodec": matched,
                "scaled_encodec_overrange": (
                    matched[
                        "samples_outside_full_scale"
                    ]
                ),
                "native_vocos_overrange": (
                    vm[
                        "samples_outside_full_scale"
                    ]
                ),
                "overrange_difference_vocos_minus_scaled_encodec": (
                    vm[
                        "samples_outside_full_scale"
                    ]
                    - matched[
                        "samples_outside_full_scale"
                    ]
                )
            },
            "paired_differences": {
                key: vm[key] - em[key]
                for key in (
                    "crest_factor_db",
                    "absolute_p99_over_rms",
                    "absolute_p999_over_rms",
                    "relative_absolute_dc",
                    "spectral_flatness",
                    "high_frequency_fraction"
                )
                if (
                    vm[key] is not None
                    and em[key] is not None
                )
            }
        }

        row["paired_differences"][
            "band_fractions"
        ] = {
            key: (
                vm["band_fractions"][key]
                - em["band_fractions"][key]
            )
            for key in em["band_fractions"]
        }

        ep = em["periodicity"]["median"]
        vp = vm["periodicity"]["median"]

        row["paired_differences"][
            "periodicity_median"
        ] = (
            vp - ep
            if vp is not None and ep is not None
            else None
        )

        results["conditions"].append(row)

        save("results.json", results)

        print(json.dumps({
            "id": ident,
            "native_encodec_overrange":
                em["samples_outside_full_scale"],
            "rms_matched_encodec_overrange":
                matched["samples_outside_full_scale"],
            "native_vocos_overrange":
                vm["samples_outside_full_scale"],
            "paired_differences":
                row["paired_differences"]
        }, indent=2), flush=True)

    assert len(results["conditions"]) == 6

    assert len(frozen_paths) == 12

    for path, checksum in frozen_paths:

        assert digest(path) == checksum

    assert digest(
        GEN / "results.json"
    ) == EXPECTED_GEN

    assert digest(
        ASR / "results.json"
    ) == EXPECTED_ASR

    assert digest(
        controls / "results.json"
    ) == EXPECTED_CONTROL

    rows = results["conditions"]

    native_e = sum(
        row["encodec"][
            "samples_outside_full_scale"
        ]
        for row in rows
    )

    matched_e = sum(
        row["rms_matched_counterfactual"][
            "scaled_encodec_overrange"
        ]
        for row in rows
    )

    native_v = sum(
        row["vocos"][
            "samples_outside_full_scale"
        ]
        for row in rows
    )

    def paired_summary(key):

        differences = [
            row["paired_differences"].get(key)
            for row in rows
        ]

        valid = [
            x for x in differences
            if x is not None
        ]

        return {
            "evaluated_pairs": len(valid),
            "median_vocos_minus_encodec": (
                float(np.median(valid))
                if valid
                else None
            ),
            "vocos_lower": sum(
                x < 0 for x in valid
            ),
            "equal": sum(
                x == 0 for x in valid
            ),
            "vocos_higher": sum(
                x > 0 for x in valid
            )
        }

    results["summary"] = {
        "matched_pairs": len(rows),
        "native_waveforms_verified": 12,
        "synthetic_checks_passed": sum(
            qualification["checks"].values()
        ),
        "native_encodec_overrange": native_e,
        "rms_matched_encodec_overrange": matched_e,
        "native_vocos_overrange": native_v,
        "overrange_reduction_after_rms_matching": (
            (matched_e - native_v) / matched_e
            if matched_e > 0
            else None
        ),
        "paired_metrics": {
            key: paired_summary(key)
            for key in (
                "crest_factor_db",
                "absolute_p99_over_rms",
                "absolute_p999_over_rms",
                "relative_absolute_dc",
                "spectral_flatness",
                "high_frequency_fraction",
                "periodicity_median"
            )
        }
    }

    results["original_inputs_unchanged"] = True

    results["elapsed_seconds"] = (
        time.monotonic() - started
    )

    results["status"] = "executed"

    results["limitations"] = (
        "Descriptive acoustic diagnostics only. "
        "RMS matching is a scalar-gain counterfactual, "
        "not perceptual loudness matching. "
        "Spectral flatness and periodicity are not "
        "validated metallic-distortion measures. "
        "No perceptual superiority, singing quality "
        "or absolute fidelity conclusion."
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": "executed"
    })

    print(json.dumps(
        results["summary"],
        indent=2
    ), flush=True)

except BaseException as exc:

    original_traceback = traceback.format_exc()

    (OUT / "private-failure-traceback.txt").write_text(
        original_traceback
    )

    save("status.json", {
        "scientific_status": "failed"
    })

    results["status"] = "failed"

    results["failure_type"] = type(exc).__name__

    try:

        save("results.json", results)

    except Exception:

        # Preserve a minimal serializable failure record
        # without obscuring the original exception.

        (OUT / "private-reporting-traceback.txt").write_text(
            traceback.format_exc()
        )

        save("results.json", {
            "experiment": "MS-BARK-VOCOS-01-ACOUSTIC",
            "revision": 2,
            "status": "failed",
            "failure_type": type(exc).__name__,
            "completed_pairs": len(
                results.get("conditions", [])
            ),
            "detailed_result_serialization_failed": True,
            "new_generations": 0,
            "new_recognitions": 0,
            "new_decoder_inference": 0
        })

    raise
