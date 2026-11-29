#!/usr/bin/env python3
"""
GNB-SING-11B-PREP-09.

Deterministic natural waveform conversion.
AI assistance: ChatGPT.

No acoustic inference or source separation.
Private recording identities and paths remain local.
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
import traceback
import wave

from pathlib import Path

import numpy as np

OUT = Path.cwd()

INPUT_RATE = 16000
OUTPUT_RATE = 44100

FRAME_PERIOD = 0.0029024943310657597

INVENTORY_SHA = (
    "d1e9d5f9a1d991c41c07d46888297d86f44f38c849fe0ed965b9fae36b5d5a40"
)

PREP05_SHA = (
    "37494b012bdb900b5ad8e42a0a72114094c6a053f37adee6678f9641e4e304ca"
)

PREP08_SHA = (
    "cebd28be3b720635a47086a398e9b4a7e51c2d7527452b394df3a22bac3edd86"
)

RESAMPLER = (
    "aresample=44100:"
    "resampler=swr:"
    "filter_size=32:"
    "phase_shift=10:"
    "linear_interp=1:"
    "exact_rational=1:"
    "dither_method=none:"
    "async=0"
)

def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def verified(path, expected):
    require(
        bool(re.fullmatch(r"[0-9a-f]{64}", expected)),
        "Malformed expected SHA-256"
    )

    require(
        path.is_file(),
        f"Required resource missing: {path}"
    )

    actual = sha(path)

    require(
        actual == expected,
        f"Checksum mismatch: {path}; "
        f"expected={expected}; actual={actual}"
    )

    return path


def read(path):
    return json.loads(path.read_text())


def save(name, data):
    path = OUT / name
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    temp.replace(path)


def parent(root, experiment, revision, commit):
    journal = (
        root / "experiment-journals"
        / f"broadcast-station--{experiment}--{revision}"
    )

    receipt = read(
        journal / "finalization.json"
    )

    require(
        receipt["commit"] == commit
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        f"Parent receipt mismatch: {experiment}"
    )

    registration = read(
        journal / "registration.json"
    )

    return (
        journal,
        Path(registration["evidence_root"])
    )


def walk(value):
    if isinstance(value, dict):
        yield value

        for item in value.values():
            yield from walk(item)

    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def inspect_wave(path, rate):
    with wave.open(str(path), "rb") as w:
        require(
            w.getnchannels() == 1
            and w.getsampwidth() == 2
            and w.getframerate() == rate
            and w.getcomptype() == "NONE",
            f"Unexpected PCM waveform format: {path}"
        )

        samples = w.getnframes()

        require(samples > 0, "Empty waveform")

        audio = np.frombuffer(
            w.readframes(samples),
            dtype="<i2"
        )

        require(
            len(audio) == samples,
            "Incomplete waveform data"
        )

    values = audio.astype(np.float64) / 32768

    return {
        "sample_rate": rate,
        "samples": samples,
        "duration_seconds": samples / rate,
        "peak": float(np.max(np.abs(values))),
        "rms": float(np.sqrt(np.mean(values * values))),
        "full_scale_samples": int(
            np.sum(
                (audio == 32767) | (audio == -32768)
            )
        )
    }


def convert(source, destination):
    require(
        not destination.exists(),
        "Destination already exists"
    )

    command = [
        "ffmpeg",
        "-v", "error",
        "-nostdin",
        "-n",
        "-i", str(source),
        "-map", "0:a:0",
        "-map_metadata", "-1",
        "-af", RESAMPLER,
        "-ar", str(OUTPUT_RATE),
        "-ac", "1",
        "-c:a", "pcm_s16le",
        "-fflags", "+bitexact",
        "-flags:a", "+bitexact",
        str(destination)
    ]

    subprocess.run(
        command,
        check=True,
        capture_output=True,
        timeout=180
    )

    return command


def write_wave(path, samples, rate):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(
            np.asarray(samples, dtype="<i2").tobytes()
        )


def controlled_clock_test(folder):
    """
    Known-position impulses qualify resampler timing.

    The same source is converted twice to test
    deterministic output under the installed runtime.
    """

    source = folder / "clock-input.wav"
    first = folder / "clock-output-a.wav"
    second = folder / "clock-output-b.wav"

    signal = np.zeros(
        INPUT_RATE * 3,
        dtype=np.int16
    )

    positions = [
        INPUT_RATE // 2,
        INPUT_RATE,
        INPUT_RATE * 2
    ]

    for position in positions:
        signal[position] = 16000

    write_wave(source, signal, INPUT_RATE)

    convert(source, first)
    convert(source, second)

    require(
        first.read_bytes() == second.read_bytes(),
        "Resampling is not byte deterministic"
    )

    with wave.open(str(first), "rb") as w:
        values = np.frombuffer(
            w.readframes(w.getnframes()),
            dtype="<i2"
        ).astype(np.float64)

    require(
        len(values) == OUTPUT_RATE * 3,
        "Controlled sample-count mismatch"
    )

    rows = []

    for position in positions:
        expected = position * OUTPUT_RATE / INPUT_RATE

        center = round(expected)

        lo = center - 64
        hi = center + 65

        observed = (
            lo + int(
                np.argmax(np.abs(values[lo:hi]))
            )
        )

        delta = observed - expected

        require(
            abs(delta) <= 1,
            "Controlled resampling clock shift"
        )

        rows.append({
            "expected_output_sample": expected,
            "observed_output_sample": observed,
            "delta_samples": delta,
            "delta_ms": delta / OUTPUT_RATE * 1000
        })

    return {
        "byte_deterministic": True,
        "clock_checks": rows,
        "output_samples": len(values),
        "maximum_absolute_clock_error_samples":
            max(abs(r["delta_samples"]) for r in rows)
    }


def resource_records(document):
    """
    Resolve the verified six-recording inventory schema.

    Preserve PREP-05 recording identity order.
    No filesystem discovery or historical single-recording
    selection is permitted.
    """

    expected_sources = [
        "a2f52fdbc9bb8f4e6b9516165473c7967f90c29e6a9f50787b609212901e5c9c",
        "8a28b6cacfc8d0e1f6aaaeda1e554b9d0631c28373119b41fbfedf1ad2a837c5",
        "5ad593fef472a9b64a10ca0b38cdc0b0bd071077e9733f9443b58d0b932f2849",
        "162fea0dc420719512e15d4da3efa5bb2177a9c71d9ea328c3b3e7a31b00b62b",
        "b2a95cc2130861f28ef12dbaa66498d3757690c01c5a102c3c5037db01eb47f3",
        "9b5b899512817f78fa917c9815bb19570271c6eb9fba65feea53cda3c09bfb6d"
    ]

    require(
        document["expected_paired_recordings"] == 6
        and document["verified_paired_recordings"] == 6
        and len(document["recordings"]) == 6
        and not document["unresolved"],
        "Inventory cohort verification mismatch"
    )

    index = {
        row["source_sha256"]: row
        for row in document["recordings"]
    }

    require(
        len(index) == 6
        and set(index) == set(expected_sources),
        "Frozen recording identities differ"
    )

    records = []

    for ordinal, source_hash in enumerate(expected_sources, 1):
        row = index[source_hash]

        require(
            row["verified"] is True
            and row["source_clock_offset_seconds"] == 0,
            "Unverified recording or nonzero source offset"
        )

        record = {
            "source_sha256": source_hash,
            "graph_recording_id": f"recording-{ordinal:02d}"
        }

        for kind, path_key, hash_key, format_key in (
            ("mix", "full_mix", "mix_sha256", "mix_format"),
            ("stem", "vocal_stem", "stem_sha256", "stem_format")
        ):
            path = Path(row[path_key]).expanduser()
            digest = row[hash_key]
            fmt = row[format_key]

            require(
                path.is_absolute() and path.is_file(),
                f"Missing registered {kind} waveform"
            )

            require(
                re.fullmatch(r"[0-9a-f]{64}", digest),
                "Malformed waveform digest"
            )

            require(
                fmt["sample_rate"] == 16000
                and fmt["channels"] == 1
                and fmt["sample_width"] == 2
                and fmt["frames"] > 0,
                "Registered waveform format mismatch"
            )

            record[kind] = {
                "path": str(path),
                "sha256": digest,
                "registered_format": fmt
            }

        require(
            record["mix"]["registered_format"]["frames"]
            == record["stem"]["registered_format"]["frames"],
            "Registered paired clock mismatch"
        )

        records.append(record)

    return records


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--research-root",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--inventory",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    started = time.perf_counter()
    phase = "initialization"

    report = {
        "experiment": "GNB-SING-11B-PREP-09",
        "revision": 2,
        "complete": False,
        "input_rate": INPUT_RATE,
        "output_rate": OUTPUT_RATE,
        "frame_period_seconds": FRAME_PERIOD,
        "new_inference": False,
        "model_loaded": False,
        "new_separation": False,
        "gpu_used": False,
        "production_changes": False,
        "protected_holdouts_accessed": False,
        "recordings": [],
        "ai_assistance": "ChatGPT"
    }

    save("results.json", report)

    try:
        phase = "static preflight"

        for digest in (
            INVENTORY_SHA,
            PREP05_SHA,
            PREP08_SHA
        ):
            require(
                bool(re.fullmatch(r"[0-9a-f]{64}", digest)),
                "Malformed static digest"
            )

        report["runtime"] = {
            "python": sys.version,
            "numpy": np.__version__,
            "ffmpeg": subprocess.check_output(
                ["ffmpeg", "-version"],
                text=True
            ).splitlines()[0]
        }

        report["resampler"] = RESAMPLER

        j05, _ = parent(
            args.research_root,
            "GNB-SING-11B-PREP-05",
            1,
            "5186859603283ccca1dd843ef5d26f24c592318d"
        )

        j08, _ = parent(
            args.research_root,
            "GNB-SING-11B-PREP-08",
            3,
            "3741a526b555c932b01e7e735b1e134ab3e8b10c"
        )

        graphs = read(verified(
            j05 / "package/results.json",
            PREP05_SHA
        ))

        adapter = read(verified(
            j08 / "package/results.json",
            PREP08_SHA
        ))

        require(
            graphs["graph_construction_verified"]
            and graphs["recording_count"] == 6,
            "Graph qualification missing"
        )

        require(
            adapter["adapter_replay_qualification_passed"]
            and adapter["independent_optimum_matches"] == 188,
            "Acoustic adapter qualification missing"
        )

        inventory = read(verified(
            args.inventory,
            INVENTORY_SHA
        ))

        phase = "registered resource selection"

        records = resource_records(inventory)

        require(
            len(records) == 6,
            "Expected exactly six registered mix/stem pairs; "
            f"resolved {len(records)}"
        )

        save("private-input-selection.json", records)

        phase = "controlled clock qualification"

        controls = OUT / "clock-control"
        controls.mkdir()

        report["clock_control"] = controlled_clock_test(
            controls
        )

        save("results.json", report)

        phase = "natural waveform conversion"

        cache = OUT / "private-waveforms"
        cache.mkdir()

        private_rows = []

        for index, pair in enumerate(records, start=1):
            label = f"pair-{index:02d}"

            folder = cache / label
            folder.mkdir()

            private = {
                "pair_id": label,
                "source_sha256": pair["source_sha256"],
                "graph_recording_id": pair["graph_recording_id"],
                "waveforms": {}
            }

            public = {
                "pair_id": label,
                "graph_recording_id": pair["graph_recording_id"],
                "waveforms": {}
            }

            for kind in ("mix", "stem"):
                item = pair[kind]

                source = verified(
                    Path(item["path"]),
                    item["sha256"]
                )

                before = inspect_wave(
                    source, INPUT_RATE
                )

                require(
                    before["samples"]
                    == item["registered_format"]["frames"],
                    "Actual waveform differs from registered clock"
                )

                destination = (
                    folder / f"{kind}-44100.wav"
                )

                begin = time.perf_counter()

                command = convert(
                    source, destination
                )

                after = inspect_wave(
                    destination, OUTPUT_RATE
                )

                expected = (
                    before["samples"]
                    * OUTPUT_RATE
                    / INPUT_RATE
                )

                sample_error = (
                    after["samples"] - expected
                )

                require(
                    abs(sample_error) <= 1,
                    "Unexpected resampling sample count"
                )

                native_frames = int(
                    after["duration_seconds"]
                    / FRAME_PERIOD
                )

                public["waveforms"][kind] = {
                    "input_samples": before["samples"],
                    "output_samples": after["samples"],
                    "sample_count_error": sample_error,
                    "duration_error_ms": (
                        after["duration_seconds"]
                        - before["duration_seconds"]
                    ) * 1000,
                    "estimated_sofa_frames":
                        native_frames,
                    "input_peak": before["peak"],
                    "output_peak": after["peak"],
                    "input_rms": before["rms"],
                    "output_rms": after["rms"],
                    "input_full_scale_samples":
                        before["full_scale_samples"],
                    "output_full_scale_samples":
                        after["full_scale_samples"],
                    "conversion_seconds":
                        time.perf_counter() - begin
                }

                private["waveforms"][kind] = {
                    "input_path": str(source),
                    "input_sha256": item["sha256"],
                    "output_path": str(destination),
                    "output_sha256": sha(destination),
                    "command": command,
                    "input": before,
                    "output": after
                }

            mix = public["waveforms"]["mix"]
            stem = public["waveforms"]["stem"]

            require(
                mix["input_samples"]
                == stem["input_samples"],
                "Original mix/stem clocks disagree"
            )

            require(
                mix["output_samples"]
                == stem["output_samples"],
                "Converted mix/stem clocks disagree"
            )

            public["paired_clock_verified"] = True

            private_rows.append(private)
            report["recordings"].append(public)

            save(
                "private-waveform-cache.json",
                private_rows
            )

            save("results.json", report)

            print(
                label,
                "samples:", mix["output_samples"],
                "estimated frames:",
                mix["estimated_sofa_frames"],
                "CLOCK PASS",
                flush=True
            )

        phase = "resource sizing"

        require(
            len(private_rows) == 6,
            "Incomplete waveform preparation"
        )

        # Report conservative dense backpointer sizing.
        # The exact graph-to-recording association will
        # be verified before natural acoustic decoding.
        #
        # PREP-05 graph edges plus one optional SP state
        # per word boundary give a conservative emitting
        # state count for separate pronunciation paths.

        state_upper_bound = max(
            r["graph_edges"]
            + r["word_occurrences"] + 1
            for r in graphs["recordings"]
        )

        max_frames = max(
            row["waveforms"]["mix"][
                "estimated_sofa_frames"
            ]
            for row in report["recordings"]
        )

        upper_bytes = (
            max_frames
            * state_upper_bound
            * 2
            * 4
        )

        report.update({
            "complete": True,
            "waveform_adapter_qualification_passed": True,
            "recording_pairs": 6,
            "converted_waveforms": 12,
            "paired_clock_matches": 6,
            "maximum_estimated_native_frames":
                max_frames,
            "conservative_emitting_state_bound":
                state_upper_bound,
            "conservative_backpointer_bytes":
                upper_bytes,
            "conservative_backpointer_mib":
                upper_bytes / (1024 ** 2),
            "maximum_absolute_duration_error_ms":
                max(
                    abs(w["duration_error_ms"])
                    for r in report["recordings"]
                    for w in r["waveforms"].values()
                ),
            "elapsed_seconds":
                time.perf_counter() - started,
            "limitations": [
                "Controlled clock qualification is not natural boundary validation.",
                "Equal sample clocks do not establish acoustic alignment accuracy.",
                "Native SOFA frame counts are estimates until model capture.",
                "Backpointer allocation is conservatively estimated, not measured.",
                "No natural acoustic inference or decoder execution.",
                "PCM conversion can alter peaks and introduce clipping; report observed full-scale samples.",
                "No absolute natural singing timing accuracy established."
            ]
        })

        save("results.json", report)

        save("status.json", {
            "scientific_status": "executed"
        })

        print(json.dumps({
            key: value
            for key, value in report.items()
            if key != "recordings"
        }, indent=2), flush=True)

    except Exception as exc:
        report["complete"] = False
        report["failure_phase"] = phase
        report["error_type"] = type(exc).__name__

        (OUT / "private-errors.log").write_text(
            traceback.format_exc()
        )

        save("results.json", report)

        save("status.json", {
            "scientific_status": "failed"
        })

        raise


if __name__ == "__main__":
    main()
