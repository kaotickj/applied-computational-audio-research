import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
import wave

from pathlib import Path

import numpy as np

ROOT = Path.home() / "AgentShared/research"
OUT = Path.cwd()
MODEL = Path.home() / "Land of Misfit Models/SOFA-combined"

SR = 44100
SEED = 20261130

PROFILES = {
    "C0_D0": (0, 0, "acoustic"),
    "C16_D0": (16, 0, "acoustic"),
    "C0_D16": (0, 16, "acoustic"),
    "C16_D16": (16, 16, "acoustic"),
    "U16_D16": (16, 16, "uniform")
}

# Each tuple is a phone and its structural duration.
# Each nested list represents one word occurrence.

CONFIGS = [
    [
        [("m", .15), ("ae", .65), ("n", .18)],
        [("s", .18), ("iy", 1.1), ("t", .10)]
    ],
    [
        [("b", .09), ("ay", 1.6)],
        [("b", .09), ("ow", .8), ("t", .10)]
    ],
    [
        [("aa", .8), ("aa", 1.4)],
        [("iy", .7), ("iy", 1.2)]
    ],
    [
        [("sh", .22), ("uw", 4.5)],
        [("f", .18), ("eh", .6), ("d", .10)]
    ],
    [
        [("k", .10), ("ao", 2.4), ("l", .20)],
        [("n", .16), ("ow", 1.4)]
    ],
    [
        [("t", .08), ("ah", .35), ("m", .15)],
        [("m", .16), ("iy", 3.2), ("n", .18)]
    ]
]

CONDITIONS = (
    "clean",
    "noise_15db",
    "tone_10db",
    "long_reflection"
)

FORMANTS = {
    "aa": (730, 1090, 2440),
    "ae": (660, 1720, 2410),
    "ah": (520, 1190, 2390),
    "ao": (570, 840, 2410),
    "eh": (530, 1840, 2480),
    "iy": (270, 2290, 3010),
    "uw": (300, 870, 2240),
    "m": (250, 1000, 2200),
    "n": (280, 1700, 2500),
    "l": (350, 1300, 2600)
}

REPORT = {
    "experiment": "GNB-SING-15B",
    "revision": 1,
    "complete": False,
    "gpu_used": False,
    "new_inference": True,
    "natural_recordings_accessed": False,
    "protected_holdouts_accessed": False,
    "production_changes": False,
    "ai_assistance": "ChatGPT"
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, value):
    path = OUT / name
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            value, indent=2, sort_keys=True,
            allow_nan=False
        ) + "\n"
    )
    temporary.replace(path)

def read(path):
    return json.loads(Path(path).read_text())

def parent(experiment, revision, commit):
    directory = (
        ROOT / "experiment-journals"
        / f"broadcast-station--{experiment}--{revision}"
    )

    receipt = read(directory / "finalization.json")

    require(
        receipt["commit"] == commit
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        "Parent experiment not verified: " + experiment
    )

    return directory / "package"

def copy_verified(source, name, expected):
    path = source / name

    require(
        sha(path) == expected,
        "Frozen source mismatch: " + name
    )

    destination = OUT / name

    shutil.copy2(path, destination)

    return destination

def qualify_sources():
    previous = parent(
        "GNB-SING-15B-PREP01", 1,
        "53753c5a349c3995cb7789f39932893205e07ffd"
    )

    files = {
        "segmental.py":
            "cfd29a62ce2fcb544d2786875097963df3e56bab6c911170674bf1912b7f547e",
        "duration_objective.py":
            "db44fa550bb02a469020e891dc5321034cab06c89e7c9fc9787738e944ba4f39",
        "anchor_objective.py":
            "e4db372701d843f43db543ae5c3941e19cfc511e3093acd96b7b551ab599e3fd",
        "anchor_decoder.py":
            "46734826f95a96cb6aadfaaf2556fd12a34b0bc6ebfad120920ea37fec0976ce",
        "adapter.py":
            "802dc384edd6db6c2b00335afddac841d64e7aff45761c27642e797a4d8b3baa",
        "baseline.py":
            "6459f004b4e95398171c971dd67977449519d9984e3c82dcabfc1eb17a0a0290",
        "compact.py":
            "555973f5ef0989cccc36bb443adb2a8def9d0ff00aba5fb258685b3b39a09469"
    }

    for name, expected in files.items():
        copy_verified(previous, name, expected)

    posterior_source = parent(
        "GNB-SING-14B", 1,
        "028506027eff03f1a2e949447dc7930ac1a4299b"
    )

    copy_verified(
        posterior_source, "posterior.py",
        "6b1634162f2c567569143edfe311b79da7864ea5818d0bc1ed4e3858d70b05d7"
    )

    loader = parent(
        "GNB-SING-10B", 1,
        "ba240bab4b4ef7e62add2102fac473b29159afaa"
    ) / "reproduce.py"

    require(
        sha(loader) ==
        "2b3ad49c1333242e2102d2b3d1bb5bfac8a8eed27f3bbd12baa27f5c2edd6e7f",
        "Original SOFA loader hash mismatch"
    )

    shutil.copy2(loader, OUT / "frozen_loader.py")

    gate = parent(
        "GNB-SING-15B-PREP02", 1,
        "15bc32f6adeff3ae2d234de14f0b6a7b346d09ec"
    )

    require(
        sha(gate / "results.json") ==
        "9266182eced772b72edf10a6d06109f4a43e6a430f8364d655bfcfcf95125580",
        "Reference eligibility record mismatch"
    )

    require(
        read(gate / "results.json")[
            "independently_qualified_natural_references"
        ] == 0,
        "Reference eligibility changed"
    )

    reconciliation = parent(
        "GNB-REPORT-RECONCILE-01", 1,
        "e799c6790a31e0e1d415767423e4537a7d106af3"
    )

    require(
        read(reconciliation / "results.json")[
            "reconciled_records"
        ] == 31,
        "Reporting reconciliation incomplete"
    )

    print("FROZEN SOURCES VERIFIED", flush=True)

def rms(x):
    return float(np.sqrt(np.mean(x*x)))

def normalized(signal, peak):
    maximum = float(np.max(np.abs(signal)))

    require(maximum > 0, "Empty synthetic phone")

    return signal * (peak / maximum)

def voiced(phone, n, pitch):
    position = np.linspace(0, 1, n)

    if phone == "ay":
        start = np.asarray(FORMANTS["aa"])
        end = np.asarray(FORMANTS["iy"])
    elif phone == "ow":
        start = np.asarray(FORMANTS["ao"])
        end = np.asarray(FORMANTS["uw"])
    else:
        start = end = np.asarray(FORMANTS[phone])

    trajectory = np.clip(
        (position - .25) / .75, 0, 1
    )

    f0 = (
        pitch
        + 18*np.sin(2*np.pi*position)
    )

    phase = (
        2*np.pi*np.cumsum(f0) / SR
    )

    signal = np.zeros(n)

    for harmonic in range(1, 41):
        frequency = harmonic*f0
        amplitude = np.zeros(n)

        for index, width in enumerate(
            (90, 130, 180)
        ):
            center = (
                start[index]
                + trajectory
                * (end[index] - start[index])
            )

            amplitude += np.exp(
                -.5*((frequency-center)/width)**2
            )

        signal += (
            amplitude / harmonic
            * np.sin(harmonic*phase)
        )

    peak = .25 if phone in ("m", "n", "l") else .60

    return normalized(signal, peak)

def shaped_noise(n, rng, low, high):
    noise = rng.normal(size=n)

    frequencies = np.fft.rfftfreq(
        n, 1/SR
    )

    spectrum = np.fft.rfft(noise)

    mask = (
        (frequencies >= low)
        & (frequencies <= high)
    )

    return np.fft.irfft(
        spectrum*mask, n=n
    )

def phone_wave(phone, duration, pitch, rng):
    n = round(duration*SR)

    if phone in FORMANTS or phone in ("ay", "ow"):
        signal = voiced(phone, n, pitch)

    elif phone in ("s", "sh", "f"):
        bands = {
            "s": (4000, 10000),
            "sh": (1800, 6500),
            "f": (1000, 8000)
        }

        signal = normalized(
            shaped_noise(
                n, rng, *bands[phone]
            ), .25
        )

    elif phone in ("b", "d", "t", "k"):
        # Structural stop surrogate:
        # closure followed by a short release burst.
        signal = np.zeros(n)

        release = max(1, int(n*.30))

        burst = shaped_noise(
            release, rng,
            800 if phone == "b" else 1500,
            7000
        )

        signal[-release:] = (
            normalized(burst, .35)
            * np.hanning(release)
        )

    else:
        raise RuntimeError(
            "Unsupported synthetic phone: " + phone
        )

    fade = min(
        round(.008*SR), n//2
    )

    if fade:
        signal[:fade] *= np.linspace(
            0, 1, fade
        )

        signal[-fade:] *= np.linspace(
            1, 0, fade
        )

    require(
        np.isfinite(signal).all(),
        "Nonfinite synthetic audio"
    )

    return signal

def generate_cohort():
    audio_dir = OUT / "fixtures"
    reference_dir = OUT / "references"

    audio_dir.mkdir()
    reference_dir.mkdir()

    inputs = []
    reference_index = []
    seen = set()

    for base, words in enumerate(
        CONFIGS, 1
    ):
        rng = np.random.default_rng(
            SEED + base*100
        )

        pieces = [
            np.zeros(round(.4*SR))
        ]

        cursor = len(pieces[0])
        segments = []
        flat = []

        for word_index, word in enumerate(words):
            if word_index:
                gap = (
                    0 if base in (2, 3)
                    else round(.2*SR)
                )

                pieces.append(np.zeros(gap))
                cursor += gap

            for phone_index, (phone, duration) in enumerate(word):
                signal = phone_wave(
                    phone, duration,
                    165 + base*17 + phone_index*19,
                    rng
                )

                start = cursor
                cursor += len(signal)

                segments.append({
                    "occurrence": len(flat),
                    "word": word_index,
                    "phone_index": phone_index,
                    "phone": phone,
                    "start_sample": start,
                    "end_sample": cursor
                })

                flat.append(phone)
                pieces.append(signal)

        pieces.append(
            np.zeros(round(.75*SR))
        )

        dry = np.concatenate(pieces)

        active = np.concatenate([
            dry[s["start_sample"]:s["end_sample"]]
            for s in segments
        ])

        active_rms = rms(active)

        for condition_index, condition in enumerate(
            CONDITIONS, 1
        ):
            name = f"expanded-{base:02d}-{condition_index:02d}"

            audio = dry.copy()

            noise_rng = np.random.default_rng(
                SEED + base*100 + condition_index
            )

            if condition == "noise_15db":
                noise = noise_rng.normal(
                    size=len(audio)
                )

                audio += noise * (
                    active_rms
                    / (10**(15/20))
                    / rms(noise)
                )

            elif condition == "tone_10db":
                t = np.arange(len(audio))/SR

                tone = (
                    np.sin(2*np.pi*110*t)
                    + .5*np.sin(2*np.pi*165*t)
                    + .3*np.sin(2*np.pi*330*t)
                )

                audio += tone * (
                    active_rms
                    / (10**(10/20))
                    / rms(tone)
                )

            elif condition == "long_reflection":
                for delay in np.arange(
                    .025, .601, .025
                ):
                    samples = round(delay*SR)

                    gain = (
                        .35
                        * np.exp(
                            -np.log(1000)*delay/.6
                        )
                    )

                    audio[samples:] += (
                        dry[:-samples]*gain
                    )

            peak = float(np.max(np.abs(audio)))

            audio *= min(
                1.0, .95/max(peak, 1e-12)
            )

            pcm = np.round(
                audio*32767
            ).astype("<i2")

            path = audio_dir / (name + ".wav")

            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR)
                w.writeframes(pcm.tobytes())

            with wave.open(str(path), "rb") as w:
                require(
                    w.getframerate() == SR
                    and w.getnchannels() == 1
                    and w.getsampwidth() == 2
                    and w.getnframes() == len(pcm)
                    and w.readframes(len(pcm))
                        == pcm.tobytes(),
                    "Persisted waveform mismatch"
                )

            digest = sha(path)

            require(
                digest not in seen,
                "Unexpected duplicate waveform"
            )

            seen.add(digest)

            reference = {
                "fixture": name,
                "audio_sha256": digest,
                "condition": condition,
                "base_configuration": base,
                "sample_rate": SR,
                "duration_samples": len(pcm),
                "reference_type":
                    "construction-defined dry-source intervals",
                "segments": segments
            }

            ref_path = (
                reference_dir / (name + ".json")
            )

            ref_path.write_text(
                json.dumps(reference, indent=2)
            )

            inputs.append({
                "fixture": name,
                "audio_sha256": digest,
                "duration_samples": len(pcm),
                "phones": flat,
                "words": [
                    [[p for p, _ in word]]
                    for word in words
                ]
            })

            reference_index.append({
                "fixture": name,
                "reference_sha256": sha(ref_path)
            })

    require(
        len(inputs) == 24
        and len(seen) == 24,
        "Expanded cohort incomplete"
    )

    require(
        sum(len(row["phones"]) for row in inputs)
        == 124,
        "Unexpected phoneme inventory"
    )

    save("inputs.json", inputs)
    save("reference-index.json", reference_index)

    save("cohort-freeze.json", {
        "inputs_sha256": sha(OUT/"inputs.json"),
        "references_sha256":
            sha(OUT/"reference-index.json"),
        "unique_recordings": 24,
        "expected_occurrences": 124,
        "reference_type":
            "synthetic construction intervals",
        "seed": SEED
    })

    print("24 ACOUSTIC FIXTURES FROZEN", flush=True)

def load_sofa():
    # Reuse the exact verified 10B model-loading
    # and frontend code, without its old cohort
    # inference or scoring section.

    original = OUT / "frozen_loader.py"
    source = original.read_text()

    marker = "\n    import wave\n"

    require(
        source.count(marker) == 1,
        "Unexpected frozen loader structure"
    )

    prefix = source.split(marker, 1)[0]

    prefix += "\nexcept BaseException:\n    raise\n"

    loader_out = OUT / "private-loader"
    loader_out.mkdir()

    previous_argv = sys.argv[:]

    namespace = {
        "__name__": "frozen_sofa_loader",
        "__file__": str(original)
    }

    try:
        sys.argv = [
            str(original),
            str(ROOT),
            str(MODEL),
            str(loader_out)
        ]

        exec(
            compile(prefix, str(original), "exec"),
            namespace
        )

    finally:
        sys.argv = previous_argv

    return namespace

def log_softmax(raw):
    matrix = np.asarray(
        raw, dtype=np.float64
    ).copy()

    matrix -= matrix.max(
        axis=1, keepdims=True
    )

    matrix -= np.log(
        np.exp(matrix).sum(
            axis=1, keepdims=True
        )
    )

    return matrix

def window_mass(pmf):
    require(
        np.isfinite(pmf).all()
        and (pmf >= 0).all(),
        "Invalid occurrence-entry distribution"
    )

    require(
        np.allclose(
            pmf.sum(axis=1), 1,
            atol=1e-8, rtol=0
        ),
        "Unnormalized entry distribution"
    )

    T = pmf.shape[1]-1

    require(
        np.allclose(
            pmf[:, T], 0,
            atol=1e-12, rtol=0
        ),
        "Impossible terminal entry"
    )

    pmf = pmf / pmf.sum(
        axis=1, keepdims=True
    )

    prefix = np.column_stack([
        np.zeros(len(pmf)),
        np.cumsum(pmf, axis=1)
    ])

    frames = np.arange(T)

    low = np.maximum(0, frames-17)
    high = np.minimum(T, frames+18)

    masses = (
        prefix[:, high]
        - prefix[:, low]
    )

    require(
        masses.min() >= -1e-12
        and masses.max() <= 1+1e-12,
        "Invalid anchor window probability"
    )

    return np.clip(masses, 0, 1)

def summarize(rows):
    result = {
        "occurrences": len(rows)
    }

    for name in (
        "onset_error_ms",
        "offset_error_ms",
        "duration_error_ms"
    ):
        signed = np.asarray([
            r[name] for r in rows
        ])

        errors = np.abs(signed)

        result[name] = {
            "mae_ms": float(errors.mean()),
            "bias_ms": float(signed.mean()),
            "median_ms": float(np.median(errors)),
            "p95_ms":
                float(np.percentile(errors, 95)),
            "maximum_ms": float(errors.max()),
            "within_50ms":
                int((errors <= 50).sum()),
            "within_100ms":
                int((errors <= 100).sum())
        }

    result["joint_50ms"] = sum(
        abs(r["onset_error_ms"]) <= 50
        and abs(r["offset_error_ms"]) <= 50
        for r in rows
    )

    result["joint_100ms"] = sum(
        abs(r["onset_error_ms"]) <= 100
        and abs(r["offset_error_ms"]) <= 100
        for r in rows
    )

    return result

def main():
    started = time.perf_counter()

    save("results.json", REPORT)

    qualify_sources()

    import adapter
    import baseline
    import compact
    import segmental
    import posterior
    import anchor_objective

    qualification = posterior.qualify()

    require(
        qualification["passed"] == 150,
        "Posterior qualification failed"
    )

    REPORT["posterior_qualification"] = qualification

    generate_cohort()

    inputs = read(OUT/"inputs.json")

    # References remain closed throughout
    # acoustic inference and candidate decoding.

    loader = load_sofa()

    torch = loader["torch"]
    model = loader["model"]
    frontend = loader["frontend"]
    mel_config = loader["mel_config"]
    vocab = loader["vocab"]
    repeat = loader["repeat"]

    dt = mel_config["hop_length"] / (
        mel_config["sample_rate"]
        * mel_config["scale_factor"]
    )

    require(
        abs(dt-adapter.DT) <= 1e-12,
        "Unexpected SOFA frame clock"
    )

    require(
        vocab["SP"] == 0
        and vocab["<vocab_size>"] == 40,
        "Unexpected CTC vocabulary"
    )

    evidence = OUT/"private-emissions"
    evidence.mkdir()

    predictions = []
    emission_inventory = []

    zero_matches = 0
    reconstructions = 0
    posterior_checks = 0

    maximum_reconstruction_error = 0.0

    for item in inputs:
        name = item["fixture"]

        path = OUT/"fixtures"/(name+".wav")

        require(
            sha(path) == item["audio_sha256"],
            "Frozen audio mismatch"
        )

        with wave.open(str(path), "rb") as w:
            audio = np.frombuffer(
                w.readframes(w.getnframes()),
                dtype="<i2"
            ).astype(np.float32)/32768

        require(
            len(audio) == item["duration_samples"],
            "Audio clock mismatch"
        )

        with torch.inference_mode():
            mel = frontend(
                torch.from_numpy(audio)[None]
            )

            mel = (
                (mel-mel.mean())/mel.std()
            )

            mel = repeat(
                mel,
                "B C T -> B C (T N)",
                N=mel_config["scale_factor"]
            )

            outputs = model.forward(
                mel.transpose(1, 2)
            )

        T = int(
            (
                len(audio)/SR
                * mel_config["scale_factor"]
                * mel_config["sample_rate"]
                + .5
            ) / mel_config["hop_length"]
        )

        frame, edge, ctc = [
            output[0, :T].detach()
            .float().cpu().numpy().copy()
            for output in outputs
        ]

        require(
            frame.shape == (T, 40)
            and ctc.shape == (T, 40)
            and edge.shape == (T,),
            "Emission shape mismatch"
        )

        require(
            all(
                np.isfinite(x).all()
                for x in (frame, edge, ctc)
            ),
            "Nonfinite model emissions"
        )

        emission_path = evidence/(name+".npz")

        np.savez_compressed(
            emission_path,
            frame_logits=frame,
            edge_logits=edge,
            ctc_logits=ctc
        )

        emission_inventory.append({
            "fixture": name,
            "audio_sha256": item["audio_sha256"],
            "emission_sha256": sha(emission_path),
            "frames": T,
            "frame_period_seconds": dt
        })

        save(
            "emission-inventory.json",
            emission_inventory
        )

        with np.load(
            emission_path, allow_pickle=False
        ) as captured:
            acoustic, labels = adapter.adapt_logits(
                captured["frame_logits"],
                vocab, np
            )

            ctc_logp = log_softmax(
                captured["ctc_logits"]
            )

        phones = item["phones"]

        target = tuple(
            vocab[phone] for phone in phones
        )

        acoustic_posterior = (
            posterior.forward_backward(
                ctc_logp, target
            )
        )

        uniform_posterior = (
            posterior.forward_backward(
                np.zeros_like(ctc_logp),
                target
            )
        )

        require(
            acoustic_posterior is not None
            and uniform_posterior is not None,
            "Infeasible CTC sequence"
        )

        posterior_checks += 2

        masses = {
            "acoustic": window_mass(
                acoustic_posterior["entry"]
            ),
            "uniform": window_mass(
                uniform_posterior["entry"]
            )
        }

        # Exact compatibility with the two-occurrence
        # frozen 14C anchor window.

        test_pair = acoustic_posterior["entry"][:2]

        require(
            np.allclose(
                masses["acoustic"][:2].T,
                anchor_objective.window_mass(test_pair),
                atol=1e-12, rtol=0
            ),
            "Generalized anchor window mismatch"
        )

        graph = baseline.build_graph(
            item["words"]
        )

        used = sorted(
            set(phones) | {"sp"}
        )

        emissions = [
            {
                phone: float(
                    acoustic[t, labels[phone]]
                )
                for phone in used
            }
            for t in range(T)
        ]

        states = [
            state for state in graph["states"]
            if state["occurrence"] is not None
        ]

        require(
            [s["phone"] for s in states] == phones,
            "Lexical graph identity mismatch"
        )

        for variant, (
            anchor_weight,
            duration_weight,
            kind
        ) in PROFILES.items():
            anchors = {
                segmental.state_key(state):
                    anchor_weight*masses[kind][index]
                for index, state in enumerate(states)
            }

            result = segmental.decode(
                graph,
                emissions,
                anchors,
                duration_weight
            )

            require(
                result is not None,
                "Mandatory graph decoding failed"
            )

            score, segments = segmental.reconstruct(
                graph,
                emissions,
                anchors,
                duration_weight,
                result["path"],
                len(item["words"])
            )

            residual = abs(
                score-result["score"]
            )

            require(
                math.isclose(
                    score,
                    result["score"],
                    abs_tol=1e-6,
                    rel_tol=1e-9
                ),
                "Segmental objective reconstruction failed"
            )

            reconstructions += 1

            maximum_reconstruction_error = max(
                maximum_reconstruction_error,
                residual
            )

            if variant == "C0_D0":
                original = compact.decode_compact(
                    graph, emissions
                )

                require(
                    original is not None
                    and math.isclose(
                        original["score"],
                        result["score"],
                        abs_tol=1e-6,
                        rel_tol=1e-9
                    ),
                    "Zero-objective graph control mismatch"
                )

                zero_matches += 1

            lexical = [
                s for s in segments
                if s["occurrence"] is not None
            ]

            require(
                [s["phone"] for s in lexical]
                == phones,
                "Mandatory phoneme coverage lost"
            )

            predictions.append({
                "fixture": name,
                "variant": variant,
                "audio_sha256":
                    item["audio_sha256"],
                "frames": T,
                "segments": lexical,
                "silence_frames": sum(
                    s["end_frame"]-s["start_frame"]
                    for s in segments
                    if s["occurrence"] is None
                ),
                "reconstruction_residual":
                    residual
            })

        save(
            "private-predictions.json",
            predictions
        )

        print(
            f"{len(emission_inventory)}/24 recordings; "
            f"{len(predictions)}/120 decodes",
            flush=True
        )

    require(
        len(predictions) == 120
        and len(emission_inventory) == 24
        and zero_matches == 24
        and reconstructions == 120
        and posterior_checks == 48,
        "Incomplete acoustic evaluation"
    )

    prediction_hash = sha(
        OUT/"private-predictions.json"
    )

    save("prediction-freeze.json", {
        "prediction_sha256": prediction_hash,
        "prediction_count": 120,
        "emission_inventory_sha256":
            sha(OUT/"emission-inventory.json"),
        "references_opened_before_freeze": False,
        "profiles": PROFILES
    })

    # Only now open the independent structural
    # reference files for evaluation.

    reference_index = {
        r["fixture"]: r
        for r in read(OUT/"reference-index.json")
    }

    metrics = []

    for prediction in predictions:
        name = prediction["fixture"]

        path = OUT/"references"/(name+".json")

        require(
            sha(path) ==
            reference_index[name]["reference_sha256"],
            "Reference integrity mismatch"
        )

        reference = read(path)

        require(
            reference["audio_sha256"]
            == prediction["audio_sha256"],
            "Reference audio identity mismatch"
        )

        expected = reference["segments"]
        actual = prediction["segments"]

        require(
            len(expected) == len(actual),
            "Reference occurrence mismatch"
        )

        for truth, estimate in zip(
            expected, actual
        ):
            require(
                truth["phone"] == estimate["phone"],
                "Reference phone mismatch"
            )

            start = estimate["start_frame"]*dt
            end = estimate["end_frame"]*dt

            require(
                0 <= start < end
                <= reference["duration_samples"]/SR + dt,
                "Invalid predicted interval"
            )

            onset = 1000*(
                start-truth["start_sample"]/SR
            )

            offset = 1000*(
                end-truth["end_sample"]/SR
            )

            metrics.append({
                "fixture": name,
                "variant": prediction["variant"],
                "condition":
                    reference["condition"],
                "base_configuration":
                    reference["base_configuration"],
                "occurrence":
                    truth["occurrence"],
                "phone": truth["phone"],
                "phone_class": (
                    "vowel"
                    if truth["phone"]
                        in segmental.VOWELS
                    else "consonant"
                ),
                "reference_duration_ms":
                    1000*(
                        truth["end_sample"]
                        -truth["start_sample"]
                    )/SR,
                "predicted_duration_ms":
                    1000*(end-start),
                "onset_error_ms": onset,
                "offset_error_ms": offset,
                "duration_error_ms": offset-onset
            })

    require(
        len(metrics) == 620,
        "Incomplete scoring coverage"
    )

    require(
        sha(OUT/"private-predictions.json")
        == prediction_hash,
        "Frozen predictions changed"
    )

    save("metrics.json", metrics)

    summaries = {}

    for variant in PROFILES:
        rows = [
            r for r in metrics
            if r["variant"] == variant
        ]

        require(
            len(rows) == 124,
            "Incomplete variant coverage"
        )

        comparison = {
            (r["fixture"], r["occurrence"]): r
            for r in metrics
            if r["variant"] == "C0_D0"
        }

        paired = {}

        for field in (
            "onset_error_ms",
            "offset_error_ms",
            "duration_error_ms"
        ):
            differences = np.array([
                abs(r[field])-abs(
                    comparison[
                        r["fixture"],
                        r["occurrence"]
                    ][field]
                )
                for r in rows
            ])

            paired[field] = {
                "improved": int(
                    (differences < -.001).sum()
                ),
                "worsened": int(
                    (differences > .001).sum()
                ),
                "regressions_over_80ms": int(
                    (differences > 80).sum()
                ),
                "mae_change_ms":
                    float(differences.mean()),
                "maximum_regression_ms":
                    float(max(0, differences.max()))
            }

        summaries[variant] = {
            "all": summarize(rows),
            "by_condition": {
                c: summarize([
                    r for r in rows
                    if r["condition"] == c
                ])
                for c in CONDITIONS
            },
            "by_phone_class": {
                c: summarize([
                    r for r in rows
                    if r["phone_class"] == c
                ])
                for c in ("vowel", "consonant")
            },
            "by_phone": {
                p: summarize([
                    r for r in rows
                    if r["phone"] == p
                ])
                for p in sorted({
                    r["phone"] for r in rows
                })
            },
            "paired_vs_zero": paired,
            "complete_silence_collapses": sum(
                p["silence_frames"] == 0
                for p in predictions
                if p["variant"] == variant
            ),
            "predicted_durations_over_2s": sum(
                r["predicted_duration_ms"] > 2000
                for r in rows
            ),
            "predicted_durations_under_50ms": sum(
                r["predicted_duration_ms"] < 50
                for r in rows
            )
        }

    REPORT.update({
        "complete": True,
        "fixture_count": 24,
        "variant_count": 5,
        "completed_decodes": 120,
        "scored_occurrences": 620,
        "occurrences_per_variant": 124,
        "zero_objective_matches": zero_matches,
        "numerical_reconstruction_checks":
            reconstructions,
        "posterior_packages_verified":
            posterior_checks,
        "maximum_reconstruction_residual":
            maximum_reconstruction_error,
        "prediction_freeze_sha256":
            prediction_hash,
        "profiles": PROFILES,
        "summaries": summaries,
        "runtime": loader["report"]["runtime"],
        "elapsed_seconds":
            time.perf_counter()-started,
        "limitations": [
            "New controlled structural synthetic cohort.",
            "Consonant waveforms are acoustic surrogates.",
            "Repeated vowel transitions are constructed.",
            "Dry-source intervals are not human phonetic annotations.",
            "Known phoneme sequences supplied.",
            "No independent natural singing validation.",
            "No audio-only recognition accuracy claim.",
            "No parameter fitting or production promotion."
        ]
    })

    save("results.json", REPORT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== EXPANDED ACOUSTIC RESULTS ===")

    for variant, summary in summaries.items():
        print(json.dumps({
            "variant": variant,
            **summary["all"],
            "silence_collapses":
                summary["complete_silence_collapses"]
        }), flush=True)

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        REPORT.update({
            "complete": False,
            "error_type": type(exc).__name__
        })

        save("results.json", REPORT)

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT/"private-error.log").write_text(
            traceback.format_exc()
        )

        raise
