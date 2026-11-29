#!/usr/bin/env python3
"""Frozen SOFA emission diagnostics. AI-assisted research."""
import hashlib
import json
import sys
import wave
import re
from pathlib import Path

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(p):
    return json.loads(p.read_text())

def verify(p, expected):
    if sha(p) != expected:
        raise ValueError("Input hash mismatch: " + p.name)
    return p

def run(root, out, vocab):
    import numpy as np

    def softmax(x):
        z = np.exp(x - x.max(axis=-1, keepdims=True))
        return z / z.sum(axis=-1, keepdims=True)

    def save(name, data):
        (out / name).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )

    def journal(number, commit):
        j = (
            root / "experiment-journals"
            / ("broadcast-station--GNB-SING-" + number + "--1")
        )
        receipt = read(j / "finalization.json")

        if (
            receipt["commit"] != commit
            or receipt["academic"] != "verified"
        ):
            raise ValueError("Parent receipt mismatch")

        return j, Path(
            read(j / "registration.json")["evidence_root"]
        )

    j2, e2 = journal(
        "02", "8991d4ebf0e1a76d43bc7d159322054bcc38da56"
    )

    j5, e5 = journal(
        "05", "f163b9f37f86edaa1e2e25bab0b56146bc35c249"
    )

    fixtures = read(verify(
        j2 / "package/results.json",
        "058d7e19c5ae6a4f6b3f9218421fb369ff7184c3c6845554a3e35ce89df89513"
    ))["fixtures"]

    inventory = read(verify(
        j5 / "package/emission-inventory.json",
        "090e430d1845a62e16f719b9809496282fcdccd4397d6ea20dcbc016a5b48773"
    ))

    predictions = read(verify(
        j5 / "package/predictions.json",
        "a1e08c7b977327ca9bfff170ed15a8f1acb2c58c827b3412e03331119e994c43"
    ))

    inv = {r["fixture"]: r for r in inventory}
    pred = {r["fixture"]: r for r in predictions}

    if (
        len(fixtures) != 20
        or len(inv) != 20
        or len(pred) != 20
        or set(inv) != set(pred)
        or set(inv) != {r["fixture"] for r in fixtures}
    ):
        raise ValueError("Cohort mismatch")

    if not re.search(
        r"^SP:\s*0\s*$", vocab.read_text(), re.M
    ):
        raise ValueError("SP vocabulary mapping not verified")

    rows = []
    boundaries = []

    for fixture in fixtures:
        name = fixture["fixture"]
        q = inv[name]
        dt = q["frame_period_seconds"]
        p = pred[name]

        ref = read(verify(
            e2 / "fixtures" / (name + ".json"),
            fixture["reference_sha256"]
        ))

        audio_path = verify(
            e2 / "fixtures" / (name + ".wav"),
            fixture["audio_sha256"]
        )

        with wave.open(str(audio_path), "rb") as w:
            if (
                w.getframerate(),
                w.getnchannels(),
                w.getsampwidth(),
                w.getnframes()
            ) != (
                44100, 1, 2, fixture["duration_samples"]
            ):
                raise ValueError("Audio format mismatch")

            audio = np.frombuffer(
                w.readframes(w.getnframes()),
                dtype="<i2"
            ).astype(float) / 32768

        emission_path = verify(
            e5 / "private-emissions" / (name + ".npz"),
            q["sha256"]
        )

        with np.load(
            emission_path, allow_pickle=False
        ) as z:
            frame = z["frame_logits"].astype(float)
            edge = z["edge_logits"].astype(float)
            ctc = z["ctc_logits"].astype(float)

        T = q["frames"]

        if (
            frame.ndim != 2
            or ctc.shape != frame.shape
            or edge.shape != (T,)
            or len(frame) != T
            or dt <= 0
            or not all(
                np.isfinite(x).all()
                for x in (frame, edge, ctc)
            )
        ):
            raise ValueError("Invalid frozen emissions")

        t = np.arange(T) * dt

        # Unmasked probabilities, not forced-path occupancy.
        sp = softmax(frame)[:, 0]
        blank = softmax(ctc)[:, 0]
        greedy_blank = np.argmax(ctc, axis=1) == 0

        # Pinned upstream SOFA edge transformation.
        edge_prob = np.clip(
            (
                1 / (
                    1 + np.exp(-np.clip(edge, -700, 700))
                ) - 0.1
            ) / 0.8,
            0, 1
        )

        edge_prob = np.clip(
            edge_prob + np.r_[0, edge_prob[:-1]], 0, 1
        )

        # Independent 20 ms centered waveform RMS.
        energy = np.r_[0, np.cumsum(audio * audio)]
        centers = np.rint(t * 44100).astype(int)
        lo = np.clip(centers - 441, 0, len(audio))
        hi = np.clip(centers + 441, 0, len(audio))

        rms = np.sqrt(np.maximum(
            0,
            (energy[hi] - energy[lo])
            / np.maximum(1, hi - lo)
        ))

        seg = ref["segments"]

        regions = [
            ("leading", 0, seg[0]["start_sample"]),
            ("sustained",
             seg[0]["start_sample"],
             seg[0]["end_sample"]),
            ("gap",
             seg[0]["end_sample"],
             seg[1]["start_sample"]),
            ("following",
             seg[1]["start_sample"],
             seg[1]["end_sample"]),
            ("trailing",
             seg[1]["end_sample"], len(audio))
        ]

        for region, start, end in regions:
            mask = (
                (t >= start / 44100)
                & (t < end / 44100)
            )

            if not mask.any():
                continue

            rows.append({
                "fixture": name,
                "region": region,
                "gap_seconds": fixture["gap_seconds"],
                "pitch": fixture["pitch_condition"],
                "frames": int(mask.sum()),
                "sp_mean": float(sp[mask].mean()),
                "ctc_blank_mean": float(blank[mask].mean()),
                "ctc_greedy_blank_fraction": float(
                    greedy_blank[mask].mean()
                ),
                "rms_mean": float(rms[mask].mean())
            })

        for i, segment in enumerate(seg):
            for k, endpoint in enumerate(
                ("onset", "offset")
            ):
                truth = segment[
                    "start_sample" if k == 0
                    else "end_sample"
                ] / 44100

                window = np.flatnonzero(
                    abs(t - truth) <= 0.1
                )

                if not len(window):
                    raise ValueError("Empty boundary window")

                peak = window[
                    np.argmax(edge_prob[window])
                ]

                original = p["original_sofa"][i][k]
                plain = p["segmental"][i][k]

                boundaries.append({
                    "fixture": name,
                    "occurrence": i + 1,
                    "endpoint": endpoint,
                    "gap_seconds": fixture["gap_seconds"],
                    "pitch": fixture["pitch_condition"],
                    "sustain_seconds": fixture[
                        "sustain_seconds"
                    ],
                    "original_error_ms":
                        1000 * (original - truth),
                    "segmental_error_ms":
                        1000 * (plain - truth),
                    "disagreement_ms":
                        1000 * abs(original - plain),
                    "edge_peak_distance_ms":
                        1000 * (t[peak] - truth),
                    "edge_peak": float(edge_prob[peak])
                })

        save("regions.json", rows)
        save("boundaries.json", boundaries)

        print(name, "verified and analyzed", flush=True)

    def stats(values):
        a = np.array(values)
        return {
            "n": len(a),
            "bias": float(a.mean()),
            "mae": float(abs(a).mean()),
            "p95_absolute": float(
                np.percentile(abs(a), 95)
            ),
            "max_absolute": float(abs(a).max())
        }

    groups = {}

    for gap in (0, 0.25):
        for occurrence in (1, 2):
            for endpoint in ("onset", "offset"):
                subset = [
                    b for b in boundaries
                    if b["gap_seconds"] == gap
                    and b["occurrence"] == occurrence
                    and b["endpoint"] == endpoint
                ]

                groups[f"{gap}/{occurrence}/{endpoint}"] = {
                    key: stats([b[key] for b in subset])
                    for key in (
                        "original_error_ms",
                        "segmental_error_ms",
                        "edge_peak_distance_ms",
                        "disagreement_ms"
                    )
                }

    result = {
        "experiment": "GNB-SING-06",
        "fixtures": len(fixtures),
        "boundary_count": len(boundaries),
        "groups": groups,
        "new_inference": False,
        "independent_validation": False,
        "numpy_version": np.__version__,
        "vocabulary_sha256": sha(vocab),
        "ctc_occupancy_definition":
            "Unmasked greedy argmax; not forced path",
        "frame_sp_definition":
            "Unmasked softmax SP",
        "limitations": [
            "Synthetic development only",
            "Reference-centered edge windows are diagnostic",
            "No pitch-specific boundary or voicing analysis",
            "No calibrated uncertainty or causal attribution"
        ]
    }

    save("results.json", result)
    save("status.json", {"scientific_status": "executed"})
    print(json.dumps(result, indent=2), flush=True)

if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]))
