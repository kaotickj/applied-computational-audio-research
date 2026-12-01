import os
import sys
import re
import json
import hashlib
import subprocess
import itertools
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
GEN = Path(os.environ["GEN"])
HANDY = Path(os.environ["HANDY"])
CONTROLLER = Path(os.environ["CONTROLLER"])
PYTHON = os.environ["PY"]

SPEC = json.loads(
    (OUT / "spec.json").read_text()
)

CONTEXT = SPEC["public_context"]

PRIVATE = OUT / "private-recognition"
PRIVATE.mkdir(exist_ok=True)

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

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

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

def recognize():
    frozen = []

    # Convert without modifying the originals.
    for c in CONTEXT["conditions"]:
        source = (
            GEN / "private-audio"
            / (c["id"] + ".wav")
        )

        assert digest(source) == c["wav_sha256"]

        target = PRIVATE / (
            c["id"] + "-16k.wav"
        )

        subprocess.run([
            "ffmpeg",
            "-nostdin",
            "-v", "error",
            "-n",
            "-i", str(source),
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(target)
        ], check=True)

        assert digest(source) == c["wav_sha256"]

    # All recognition is performed without lyrics
    # or lexical hints in the command.
    for engine, model in CONTEXT["models"].items():

        for c in CONTEXT["conditions"]:
            label = c["id"]

            audio = PRIVATE / (
                label + "-16k.wav"
            )

            print(
                f"Recognizing {label}: {engine}",
                flush=True
            )

            started = time.monotonic()

            command = [
                str(HANDY),
                "--transcribe-file", str(audio),
                "--model", model,
                "--device-index", "0",
                "--json"
            ]

            proc = subprocess.run(
                command,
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

            assert proc.returncode == 0, (
                f"Recognition failed: {label}/{engine}"
            )

            result = json.loads(proc.stdout)

            assert result["model"] == model
            assert result["bound_backend"] == "Vulkan0"
            assert isinstance(result["text"], str)

            frozen.append({
                "id": label,
                "seed": c["seed"],
                "engine": engine,
                "model": model,
                "bound_backend": (
                    result["bound_backend"]
                ),
                "derived_audio_sha256": digest(audio),
                "raw_result_sha256": digest(raw),
                "elapsed_seconds": (
                    time.monotonic() - started
                )
            })

            save(
                PRIVATE / "recognition-index.json",
                frozen
            )

    assert len(frozen) == 18

    save(
        PRIVATE / "recognition-complete.json",
        {
            "completed": 18,
            "index_sha256": digest(
                PRIVATE / "recognition-index.json"
            )
        }
    )


def score():

    index_path = PRIVATE / "recognition-index.json"

    completed = json.loads(
        (PRIVATE / "recognition-complete.json").read_text()
    )

    assert completed["completed"] == 18

    assert digest(index_path) == (
        completed["index_sha256"]
    )

    frozen = json.loads(
        index_path.read_text()
    )

    assert len(frozen) == 18

    # Introduce intended lyrics only after
    # freezing all audio-only transcripts.

    references = {
        "A": normalize(
            "I left my troubles by the river."
        ),
        "B": normalize(
            "Let the midnight carry them away."
        )
    }

    assert len(references["A"]) == 7
    assert len(references["B"]) == 6

    full_reference = (
        references["A"] + references["B"]
    )

    conditions = {
        c["id"]: c
        for c in CONTEXT["conditions"]
    }

    historical_path = (
        Path(os.environ["HIST"]) / "results.json"
    )

    assert digest(historical_path) == (
        CONTEXT["historical_results_sha256"]
    )

    historical = json.loads(
        historical_path.read_text()
    )

    controls = {
        (r["seed"], r["engine"]): r
        for r in historical["conditions"]
        if r["id"].startswith("default-")
    }

    assert len(controls) == 9

    rows = []
    transcripts = {}

    for entry in frozen:

        path = PRIVATE / (
            f'{entry["id"]}-{entry["engine"]}.json'
        )

        assert digest(path) == (
            entry["raw_result_sha256"]
        )

        raw = json.loads(
            path.read_text()
        )

        assert raw["bound_backend"] == "Vulkan0"
        assert raw["model"] == entry["model"]

        condition = conditions[entry["id"]]

        phrase = condition["phrase"]

        reference = references[phrase]

        hypothesis = normalize(raw["text"])

        key = (
            entry["seed"],
            entry["engine"],
            phrase
        )

        assert key not in transcripts

        transcripts[key] = hypothesis

        rows.append({
            **entry,
            "phrase": phrase,
            **edit_counts(reference, hypothesis),
            "exact_match": (
                reference == hypothesis
            ),
            "empty_transcript": not hypothesis
        })

    assert len(rows) == 18

    row_index = {
        (
            r["seed"],
            r["engine"],
            r["phrase"]
        ): r
        for r in rows
    }

    paired = []

    for seed in (41004, 41005, 41006):

        for engine in CONTEXT["models"]:

            a = row_index[(seed, engine, "A")]
            b = row_index[(seed, engine, "B")]

            old = controls[(seed, engine)]

            assert old["reference_words"] == 13

            assert old["model"] == (
                CONTEXT["models"][engine]
            )

            combined = {
                metric: a[metric] + b[metric]
                for metric in (
                    "substitutions",
                    "deletions",
                    "insertions",
                    "edit_distance",
                    "reference_words"
                )
            }

            assert combined["reference_words"] == 13

            assert combined["edit_distance"] == (
                combined["substitutions"]
                + combined["deletions"]
                + combined["insertions"]
            )

            combined["wer"] = (
                combined["edit_distance"] / 13
            )

            concatenated = edit_counts(
                full_reference,
                transcripts[(seed, engine, "A")]
                + transcripts[(seed, engine, "B")]
            )

            delta = (
                combined["edit_distance"]
                - old["edit_distance"]
            )

            paired.append({
                "seed": seed,
                "engine": engine,
                "phrase_A_wer": a["wer"],
                "phrase_B_wer": b["wer"],
                "both_phrases_exact": (
                    a["exact_match"]
                    and b["exact_match"]
                ),
                "historical_full_line": {
                    key: old[key]
                    for key in (
                        "wer",
                        "reference_words",
                        "edit_distance",
                        "substitutions",
                        "deletions",
                        "insertions"
                    )
                },
                "separately_scored_phrases": combined,
                "concatenated_hypotheses": concatenated,
                "paired_error_difference": delta,
                "paired_wer_difference": delta / 13,
                "segmentation_improved": delta < 0,
                "segmentation_tied": delta == 0,
                "segmentation_regressed": delta > 0
            })

    assert len(paired) == 9

    summaries = []

    for engine in CONTEXT["models"]:

        subset = [
            r for r in paired
            if r["engine"] == engine
        ]

        assert len(subset) == 3

        historical_errors = sum(
            r["historical_full_line"]["edit_distance"]
            for r in subset
        )

        segmented_errors = sum(
            r["separately_scored_phrases"]["edit_distance"]
            for r in subset
        )

        concatenated_errors = sum(
            r["concatenated_hypotheses"]["edit_distance"]
            for r in subset
        )

        summaries.append({
            "engine": engine,
            "matched_seeds": 3,
            "reference_words": 39,
            "historical_wer": historical_errors / 39,
            "segmented_wer": segmented_errors / 39,
            "concatenated_wer": concatenated_errors / 39,
            "absolute_wer_difference": (
                segmented_errors - historical_errors
            ) / 39,
            "historical_errors": historical_errors,
            "segmented_errors": segmented_errors,
            "improved_seeds": sum(
                r["segmentation_improved"]
                for r in subset
            ),
            "tied_seeds": sum(
                r["segmentation_tied"]
                for r in subset
            ),
            "regressed_seeds": sum(
                r["segmentation_regressed"]
                for r in subset
            ),
            "both_phrases_exact_count": sum(
                r["both_phrases_exact"]
                for r in subset
            ),
            "historical_sdi": {
                metric: sum(
                    r["historical_full_line"][metric]
                    for r in subset
                )
                for metric in (
                    "substitutions",
                    "deletions",
                    "insertions"
                )
            },
            "segmented_sdi": {
                metric: sum(
                    r["separately_scored_phrases"][metric]
                    for r in subset
                )
                for metric in (
                    "substitutions",
                    "deletions",
                    "insertions"
                )
            }
        })

    agreement = []

    for seed in (41004, 41005, 41006):

        for phrase in ("A", "B"):

            hypotheses = [
                transcripts[(seed, engine, phrase)]
                for engine in (
                    "qwen", "cohere", "canary"
                )
            ]

            unanimous = (
                hypotheses[0]
                == hypotheses[1]
                == hypotheses[2]
            )

            agreement.append({
                "seed": seed,
                "phrase": phrase,
                "unanimous_agreement": unanimous,
                "unanimous_exact_match": (
                    unanimous
                    and hypotheses[0] == references[phrase]
                ),
                "unanimous_empty": (
                    unanimous
                    and not hypotheses[0]
                )
            })

    save(OUT / "results.json", {
        "experiment": "MS-BARK-07-ASR",
        "revision": 1,
        "status": "executed",
        "new_generations": 0,
        "recognition_runs": len(rows),
        "frozen_recognition_index_sha256": (
            digest(index_path)
        ),
        "conditions": rows,
        "paired_comparisons": paired,
        "engine_summaries": summaries,
        "cross_engine_agreement": agreement,
        "exact_phrase_matches": sum(
            r["exact_match"] for r in rows
        ),
        "unanimous_exact_phrases": sum(
            r["unanimous_exact_match"]
            for r in agreement
        ),
        "interpretation": (
            "Intended-text adherence comparison, "
            "not independent performed-text ground "
            "truth or a perceptual quality measure."
        )
    })

if "--gpu-worker" in sys.argv:
    recognize()
    sys.exit(0)

try:
    # Controller supervises the dedicated
    # recognition process group.
    subprocess.run([
        "/usr/bin/python3",
        str(CONTROLLER),
        "--evidence-root",
        str(OUT / "private-controller"),
        "--",
        PYTHON,
        "-u",
        str(Path(__file__).resolve()),
        "--gpu-worker"
    ], check=True)

    # Scoring happens after recognition and
    # after the controller releases the GPU.
    score()

    save(OUT / "status.json", {
        "scientific_status": "executed"
    })

except BaseException:
    index = PRIVATE / "recognition-index.json"

    completed = (
        len(json.loads(index.read_text()))
        if index.is_file()
        else 0
    )

    save(OUT / "results.json", {
        "experiment": "MS-BARK-07-ASR",
        "revision": 1,
        "status": "incomplete",
        "completed_recognition_runs": completed,
        "new_generations": 0
    })

    save(OUT / "status.json", {
        "scientific_status": "incomplete"
    })

    raise
