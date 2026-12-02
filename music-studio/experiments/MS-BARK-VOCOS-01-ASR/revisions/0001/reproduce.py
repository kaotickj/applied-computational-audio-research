import re

def normalize(text):
    text = text.lower().replace("’", "'")

    return re.findall(
        r"[a-z0-9]+(?:'[a-z0-9]+)*",
        text
    )

def edit_counts(reference, hypothesis):
    n = len(reference)
    m = len(hypothesis)

    table = [
        [None] * (m + 1)
        for _ in range(n + 1)
    ]

    # Entries are:
    # total cost, substitutions, deletions, insertions.
    table[0][0] = (0, 0, 0, 0)

    for i in range(1, n + 1):
        table[i][0] = (i, 0, i, 0)

    for j in range(1, m + 1):
        table[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):

            d, s, de, ins = table[i-1][j-1]

            mismatch = int(
                reference[i-1] != hypothesis[j-1]
            )

            diagonal = (
                d + mismatch,
                s + mismatch,
                de,
                ins
            )

            d, s, de, ins = table[i-1][j]

            deletion = (
                d + 1, s, de + 1, ins
            )

            d, s, de, ins = table[i][j-1]

            insertion = (
                d + 1, s, de, ins + 1
            )

            table[i][j] = min(
                (diagonal, deletion, insertion),
                key=lambda x: x[0]
            )

    distance, substitutions, deletions, insertions = (
        table[n][m]
    )

    return {
        "reference_words": n,
        "recognized_words": m,
        "edit_distance": distance,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "wer": distance / n if n else None
    }

import os
import sys
import json
import time
import random
import hashlib
import shutil
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent

GEN = Path(os.environ["GEN"])
EXPORT = Path(os.environ["EXPORT"])
HANDY = Path(os.environ["HANDY"])
CONTROLLER = Path(os.environ["CONTROLLER"])

PRIVATE = OUT / "private-recognition"
PRIVATE.mkdir(exist_ok=True)

SPEC = json.loads(
    (OUT / "spec.json").read_text()
)

CTX = SPEC["public_context"]

MODELS = CTX["models"]

REFERENCES = {
    key: normalize(text)
    for key, text in CTX["references"].items()
}

assert len(REFERENCES["A"]) == 7
assert len(REFERENCES["B"]) == 6

GAIN = CTX["protocol"]["common_gain"]

EXPECTED_GEN = (
    "2079e1b2bb7a579ecf167dd2624cc2015"
    "fef47955cb6225c5778eaa2916f259c"
)

EXPECTED_CONTROL = (
    "2461fbfabaad5fba4a847d00be8e1ce0d"
    "29e3a3f49fa4bbac56404f37067fd44"
)

EXPECTED_EXPORT = (
    "da890d30e80768aa8c50057ca34628e81"
    "b1cf59ed4e25c0d5bdbf0fc6e7b74aa"
)

def digest(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def save(path, value):

    path = Path(path)

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    tmp.replace(path)

def prepare_inputs():

    import numpy as np

    from scipy.io.wavfile import read

    assert digest(
        GEN / "results.json"
    ) == EXPECTED_GEN

    assert digest(
        EXPORT / "results.json"
    ) == EXPECTED_EXPORT

    parent = json.loads(
        (GEN / "results.json").read_text()
    )

    export = json.loads(
        (EXPORT / "results.json").read_text()
    )

    assert parent["status"] == "executed"

    assert parent["summary"][
        "matched_recordings"
    ] == 6

    assert parent["summary"][
        "playback_qualified"
    ]

    assert parent["common_playback_gain"][
        "linear_gain"
    ] == GAIN

    ffmpeg = shutil.which("ffmpeg")

    assert ffmpeg

    assert digest(Path(ffmpeg)) == (
        export["ffmpeg_binary_sha256"]
    )

    matches = [
        p.parent
        for p in GEN.parent.glob(
            "MS-BARK-11-CONTROL-*/results.json"
        )
        if digest(p) == EXPECTED_CONTROL
    ]

    assert len(matches) == 1

    controls = matches[0]

    conditions = []

    for row in parent["conditions"]:

        ident = row["id"]

        _, phrase, seed = ident.split("-")

        assert phrase in REFERENCES

        for decoder in ("encodec", "vocos"):

            label = f"{ident}-{decoder}"

            if decoder == "encodec":

                native_path = (
                    controls
                    / "private-audio"
                    / (ident + ".wav")
                )

            else:

                native_path = (
                    GEN
                    / "private-audio"
                    / (ident + "-vocos-native.wav")
                )

            expected = row[
                decoder + "_wav_sha256"
            ]

            assert digest(native_path) == expected

            rate, native = read(native_path)

            assert rate == 24000
            assert native.dtype == np.float32
            assert native.ndim == 1
            assert np.isfinite(native).all()

            scaled_path = (
                GEN
                / "private-playback"
                / (label + "-float.wav")
            )

            rate, scaled = read(scaled_path)

            assert rate == 24000
            assert scaled.dtype == np.float32

            reconstructed = (
                native.astype(np.float64)
                * GAIN
            ).astype(np.float32)

            assert np.array_equal(
                scaled.view(np.uint32),
                reconstructed.view(np.uint32)
            )

            pcm_path = (
                GEN
                / "private-playback"
                / (label + "-pcm16.wav")
            )

            assert digest(pcm_path) == (
                row["playback"][decoder]["sha256"]
            )

            target = PRIVATE / (
                label + "-16k.wav"
            )

            subprocess.run([
                ffmpeg,
                "-nostdin",
                "-v", "error",
                "-n",
                "-i", str(scaled_path),
                "-map", "0:a:0",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                str(target)
            ], check=True)

            rate, pcm = read(target)

            assert rate == 16000
            assert pcm.dtype == np.int16
            assert pcm.ndim == 1

            rail_count = int(
                np.count_nonzero(
                    (pcm == 32767)
                    | (pcm == -32768)
                )
            )

            record = {
                "id": label,
                "pair_id": ident,
                "phrase": phrase,
                "seed": int(seed),
                "decoder": decoder,
                "native_wav_sha256": expected,
                "scaled_float_sha256":
                    digest(scaled_path),
                "derived_audio_sha256":
                    digest(target),
                "derived_samples": int(pcm.size),
                "pcm_rail_samples": rail_count,
                "common_gain": GAIN,
                "native_samples": int(native.size)
            }

            conditions.append(record)

            save(
                PRIVATE / "conversion-index.json",
                conditions
            )

            print(
                f"Prepared {label}: "
                f"{pcm.size} samples, "
                f"{rail_count} rail samples",
                flush=True
            )

    assert len(conditions) == 12

    assert len({
        row["id"]
        for row in conditions
    }) == 12

    # If resampling causes unexpected excursions,
    # preserve the result and block recognition.
    # Never silently change the frozen gain.

    assert all(
        row["pcm_rail_samples"] == 0
        for row in conditions
    ), "Unexpected resampling rail values"

    return conditions

def recognize():

    conditions = json.loads(
        (
            PRIVATE / "conversion-index.json"
        ).read_text()
    )

    assert len(conditions) == 12

    assert all(
        row["pcm_rail_samples"] == 0
        for row in conditions
    )

    rng = random.Random(4113001)

    records = []

    for engine, model in MODELS.items():

        order = list(conditions)

        rng.shuffle(order)

        for condition in order:

            label = condition["id"]

            audio = PRIVATE / (
                label + "-16k.wav"
            )

            assert digest(audio) == (
                condition["derived_audio_sha256"]
            )

            print(
                f"Recognizing {label}: {engine}",
                flush=True
            )

            started = time.monotonic()

            proc = subprocess.run([
                str(HANDY),
                "--transcribe-file", str(audio),
                "--model", model,
                "--device-index", "0",
                "--json"
            ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True
            )

            raw = PRIVATE / (
                f"{label}-{engine}.json"
            )

            stderr = PRIVATE / (
                f"{label}-{engine}.stderr.txt"
            )

            raw.write_text(proc.stdout)
            stderr.write_text(proc.stderr)

            assert proc.returncode == 0

            result = json.loads(proc.stdout)

            assert result["model"] == model
            assert result["bound_backend"] == "Vulkan0"
            assert isinstance(result["text"], str)

            records.append({
                **condition,
                "engine": engine,
                "model": model,
                "bound_backend": "Vulkan0",
                "raw_result_sha256": digest(raw),
                "elapsed_seconds": (
                    time.monotonic() - started
                )
            })

            save(
                PRIVATE / "recognition-index.json",
                records
            )

    assert len(records) == 36

    save(
        PRIVATE / "recognition-complete.json",
        {
            "completed": 36,
            "index_sha256": digest(
                PRIVATE / "recognition-index.json"
            )
        }
    )

def score():

    index = PRIVATE / "recognition-index.json"

    complete = json.loads(
        (
            PRIVATE / "recognition-complete.json"
        ).read_text()
    )

    assert complete["completed"] == 36

    assert digest(index) == (
        complete["index_sha256"]
    )

    frozen = json.loads(index.read_text())

    assert len(frozen) == 36

    assert len({
        (row["id"], row["engine"])
        for row in frozen
    }) == 36

    rows = []

    transcripts = {}

    for entry in frozen:

        label = entry["id"]
        engine = entry["engine"]

        path = PRIVATE / (
            f"{label}-{engine}.json"
        )

        assert digest(path) == (
            entry["raw_result_sha256"]
        )

        audio = PRIVATE / (
            label + "-16k.wav"
        )

        assert digest(audio) == (
            entry["derived_audio_sha256"]
        )

        raw = json.loads(path.read_text())

        assert raw["model"] == MODELS[engine]
        assert raw["bound_backend"] == "Vulkan0"

        hypothesis = normalize(raw["text"])

        reference = REFERENCES[
            entry["phrase"]
        ]

        counts = edit_counts(
            reference,
            hypothesis
        )

        row = {
            **entry,
            **counts,
            "exact_match":
                hypothesis == reference,
            "empty_transcript":
                not hypothesis
        }

        rows.append(row)

        transcripts[
            (
                entry["pair_id"],
                entry["decoder"],
                engine
            )
        ] = hypothesis

    lookup = {
        (
            row["pair_id"],
            row["decoder"],
            row["engine"]
        ): row
        for row in rows
    }

    pair_ids = sorted({
        row["pair_id"]
        for row in rows
    })

    assert len(pair_ids) == 6

    pairs = []

    for ident in pair_ids:

        for engine in MODELS:

            before = lookup[
                (ident, "encodec", engine)
            ]

            after = lookup[
                (ident, "vocos", engine)
            ]

            pairs.append({
                "pair_id": ident,
                "phrase": before["phrase"],
                "seed": before["seed"],
                "engine": engine,
                "encodec_errors":
                    before["edit_distance"],
                "vocos_errors":
                    after["edit_distance"],
                "error_difference": (
                    after["edit_distance"]
                    - before["edit_distance"]
                ),
                "encodec_exact":
                    before["exact_match"],
                "vocos_exact":
                    after["exact_match"],
                "recognized_text_equal": (
                    transcripts[
                        (ident, "encodec", engine)
                    ]
                    == transcripts[
                        (ident, "vocos", engine)
                    ]
                )
            })

    assert len(pairs) == 18

    def summarize(subset):

        assert subset

        n = sum(
            row["reference_words"]
            for row in subset
        )

        errors = sum(
            row["edit_distance"]
            for row in subset
        )

        return {
            "recognitions": len(subset),
            "reference_words": n,
            "errors": errors,
            "wer": errors / n,
            "substitutions": sum(
                row["substitutions"]
                for row in subset
            ),
            "deletions": sum(
                row["deletions"]
                for row in subset
            ),
            "insertions": sum(
                row["insertions"]
                for row in subset
            ),
            "exact_matches": sum(
                row["exact_match"]
                for row in subset
            ),
            "empty_transcripts": sum(
                row["empty_transcript"]
                for row in subset
            )
        }

    summaries = {}

    for decoder in ("encodec", "vocos"):

        subset = [
            row for row in rows
            if row["decoder"] == decoder
        ]

        assert len(subset) == 18

        overall = summarize(subset)

        assert overall["reference_words"] == 117

        summaries[decoder] = {
            "overall": overall,
            "by_engine": {
                engine: summarize([
                    row for row in subset
                    if row["engine"] == engine
                ])
                for engine in MODELS
            },
            "by_phrase": {
                phrase: summarize([
                    row for row in subset
                    if row["phrase"] == phrase
                ])
                for phrase in REFERENCES
            },
            "by_seed": {
                str(seed): summarize([
                    row for row in subset
                    if row["seed"] == seed
                ])
                for seed in (
                    41101, 41102, 41103
                )
            }
        }

    def paired_summary(subset):

        differences = [
            row["error_difference"]
            for row in subset
        ]

        return {
            "comparisons": len(subset),
            "vocos_improved": sum(
                x < 0 for x in differences
            ),
            "tied": sum(
                x == 0 for x in differences
            ),
            "vocos_regressed": sum(
                x > 0 for x in differences
            ),
            "total_error_difference":
                sum(differences)
        }

    agreement = []

    for ident in pair_ids:

        phrase = ident.split("-")[1]

        for decoder in ("encodec", "vocos"):

            hypotheses = [
                transcripts[
                    (ident, decoder, engine)
                ]
                for engine in MODELS
            ]

            unanimous = all(
                value == hypotheses[0]
                for value in hypotheses[1:]
            )

            agreement.append({
                "pair_id": ident,
                "decoder": decoder,
                "unanimous_agreement": unanimous,
                "unanimous_exact": (
                    unanimous
                    and hypotheses[0]
                    == REFERENCES[phrase]
                ),
                "unanimous_empty": (
                    unanimous
                    and not hypotheses[0]
                )
            })

    # Recheck primary input files and conversion
    # evidence after all recognition has finished.

    conversion = json.loads(
        (
            PRIVATE / "conversion-index.json"
        ).read_text()
    )

    assert len(conversion) == 12

    control_matches = [
        p.parent
        for p in GEN.parent.glob(
            "MS-BARK-11-CONTROL-*/results.json"
        )
        if digest(p) == EXPECTED_CONTROL
    ]

    assert len(control_matches) == 1

    controls = control_matches[0]

    for row in conversion:

        ident = row["pair_id"]
        label = row["id"]

        if row["decoder"] == "encodec":

            native = (
                controls
                / "private-audio"
                / (ident + ".wav")
            )

        else:

            native = (
                GEN
                / "private-audio"
                / (ident + "-vocos-native.wav")
            )

        assert digest(native) == (
            row["native_wav_sha256"]
        )

        assert digest(
            GEN / "private-playback"
            / (label + "-float.wav")
        ) == row["scaled_float_sha256"]

        assert digest(
            PRIVATE / (label + "-16k.wav")
        ) == row["derived_audio_sha256"]

    assert digest(
        GEN / "results.json"
    ) == EXPECTED_GEN

    return {
        "experiment": "MS-BARK-VOCOS-01-ASR",
        "revision": 1,
        "status": "executed",
        "new_generations": 0,
        "recognition_runs": 36,
        "frozen_recognition_index_sha256":
            digest(index),
        "common_gain": GAIN,
        "handy_binary_sha256": digest(HANDY),
        "conditions": rows,
        "conversion_diagnostics": conversion,
        "decoder_summaries": summaries,
        "paired_comparisons": pairs,
        "paired_summary": paired_summary(pairs),
        "paired_by_engine": {
            engine: paired_summary([
                row for row in pairs
                if row["engine"] == engine
            ])
            for engine in MODELS
        },
        "cross_engine_agreement": agreement,
        "all_native_waveforms_unchanged": True,
        "interpretation": (
            "Matched intended-text recognition "
            "comparison. Recognizer assessments "
            "are correlated. Differences can reflect "
            "decoder effects on recognition rather "
            "than actual performed-text correctness. "
            "No perceptual or production acceptance."
        )
    }

if "--gpu-worker" in sys.argv:

    recognize()

    sys.exit(0)

started = time.monotonic()

try:

    # CPU conversion before GPU acquisition.

    prepare_inputs()

    subprocess.run([
        "/usr/bin/python3",
        str(CONTROLLER),
        "--evidence-root",
        str(OUT / "private-controller"),
        "--",
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--gpu-worker"
    ], check=True)

    # Scoring occurs after GPU release.

    results = score()

    results["elapsed_seconds"] = (
        time.monotonic() - started
    )

    save(
        OUT / "results.json",
        results
    )

    save(
        OUT / "status.json",
        {
            "scientific_status": "executed"
        }
    )

    print(json.dumps({
        "decoder_summaries":
            results["decoder_summaries"],
        "paired_summary":
            results["paired_summary"],
        "elapsed_seconds":
            results["elapsed_seconds"]
    }, indent=2))

except BaseException as exc:

    index = (
        PRIVATE / "recognition-index.json"
    )

    conversion = (
        PRIVATE / "conversion-index.json"
    )

    completed = (
        len(json.loads(index.read_text()))
        if index.is_file()
        else 0
    )

    conversion_records = (
        json.loads(conversion.read_text())
        if conversion.is_file()
        else []
    )

    save(OUT / "results.json", {
        "experiment": "MS-BARK-VOCOS-01-ASR",
        "revision": 1,
        "status": "incomplete",
        "failure_type": type(exc).__name__,
        "completed_recognition_runs": completed,
        "conversion_diagnostics":
            conversion_records,
        "new_generations": 0
    })

    save(OUT / "status.json", {
        "scientific_status": "incomplete"
    })

    raise
