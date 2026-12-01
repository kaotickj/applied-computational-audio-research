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

    assert len(frozen) == 9

    save(
        PRIVATE / "recognition-complete.json",
        {
            "completed": 9,
            "index_sha256": digest(
                PRIVATE / "recognition-index.json"
            )
        }
    )



def score():

    index_path = PRIVATE / "recognition-index.json"

    completed = json.loads(
        (PRIVATE / "recognition-complete.json")
        .read_text()
    )

    assert completed["completed"] == 9

    assert digest(index_path) == (
        completed["index_sha256"]
    )

    frozen = json.loads(index_path.read_text())

    assert len(frozen) == 9

    # References enter evaluation only after
    # all new recognition outputs are frozen.

    reference_a = normalize(
        "I left my troubles by the river."
    )

    reference_b = normalize(
        "Let the midnight carry them away."
    )

    assert len(reference_a) == 7
    assert len(reference_b) == 6

    full_reference = reference_a + reference_b

    history_root = Path(os.environ["HIST"])

    history_results = (
        history_root / "results.json"
    )

    assert digest(history_results) == (
        CONTEXT["historical_results_sha256"]
    )

    historical = json.loads(
        history_results.read_text()
    )

    history_private = (
        history_root / "private-recognition"
    )

    history_index = (
        history_private / "recognition-index.json"
    )

    assert digest(history_index) == (
        CONTEXT["historical_index_sha256"]
    )

    assert digest(history_index) == (
        historical["frozen_recognition_index_sha256"]
    )

    history_complete = json.loads(
        (
            history_private
            / "recognition-complete.json"
        ).read_text()
    )

    assert history_complete["completed"] == 18

    assert history_complete["index_sha256"] == (
        digest(history_index)
    )

    historical_frozen = json.loads(
        history_index.read_text()
    )

    assert len(historical_frozen) == 18

    historical_rows = {
        (r["id"], r["engine"]): r
        for r in historical["conditions"]
    }

    assert len(historical_rows) == 18

    old_rows = {}
    old_text = {}

    for entry in historical_frozen:

        key = (entry["id"], entry["engine"])

        row = historical_rows[key]

        path = history_private / (
            f'{entry["id"]}-{entry["engine"]}.json'
        )

        assert digest(path) == (
            entry["raw_result_sha256"]
        )

        assert digest(path) == (
            row["raw_result_sha256"]
        )

        raw = json.loads(path.read_text())

        assert raw["model"] == entry["model"]
        assert raw["bound_backend"] == "Vulkan0"

        assert raw["model"] == (
            CONTEXT["models"][entry["engine"]]
        )

        phrase = row["phrase"]

        reference = (
            reference_a
            if phrase == "A"
            else reference_b
        )

        hypothesis = normalize(raw["text"])

        counts = edit_counts(
            reference,
            hypothesis
        )

        for metric in (
            "substitutions",
            "deletions",
            "insertions",
            "edit_distance"
        ):
            assert counts[metric] == row[metric]

        key = (
            row["seed"],
            row["engine"],
            phrase
        )

        assert key not in old_rows

        old_rows[key] = row
        old_text[key] = hypothesis

    assert len(old_rows) == 18

    def bigrams(words):
        return set(zip(words, words[1:]))

    unique_a_words = (
        set(reference_a) - set(reference_b)
    )

    unique_a_bigrams = (
        bigrams(reference_a)
        - bigrams(reference_b)
    )

    def carryover(hypothesis):

        return {
            "a_specific_word_occurrences": sum(
                word in unique_a_words
                for word in hypothesis
            ),
            "a_specific_bigram_occurrences": sum(
                pair in unique_a_bigrams
                for pair in zip(
                    hypothesis,
                    hypothesis[1:]
                )
            ),
            "complete_a_phrase_present": any(
                hypothesis[i:i+len(reference_a)]
                == reference_a
                for i in range(
                    max(
                        0,
                        len(hypothesis)
                        - len(reference_a)
                        + 1
                    )
                )
            )
        }

    def combine(a, b):

        result = {
            key: a[key] + b[key]
            for key in (
                "reference_words",
                "substitutions",
                "deletions",
                "insertions",
                "edit_distance"
            )
        }

        assert result["reference_words"] == 13

        result["wer"] = (
            result["edit_distance"] / 13
        )

        return result

    rows = []
    paired = []
    transcripts = {}

    for entry in frozen:

        path = PRIVATE / (
            f'{entry["id"]}-{entry["engine"]}.json'
        )

        assert digest(path) == (
            entry["raw_result_sha256"]
        )

        raw = json.loads(path.read_text())

        assert raw["model"] == entry["model"]
        assert raw["bound_backend"] == "Vulkan0"

        seed = entry["seed"]
        engine = entry["engine"]

        key = (seed, engine)

        assert key not in transcripts

        hypothesis = normalize(raw["text"])

        transcripts[key] = hypothesis

        current = edit_counts(
            reference_b,
            hypothesis
        )

        old_a = old_rows[(seed, engine, "A")]
        old_b = old_rows[(seed, engine, "B")]

        old_a_text = old_text[(seed, engine, "A")]
        old_b_text = old_text[(seed, engine, "B")]

        current_carryover = carryover(hypothesis)

        control_carryover = carryover(old_b_text)

        rows.append({
            **entry,
            **current,
            "exact_match": (
                hypothesis == reference_b
            ),
            "empty_transcript": not hypothesis,
            "carryover": current_carryover
        })

        delta = (
            current["edit_distance"]
            - old_b["edit_distance"]
        )

        paired.append({
            "seed": seed,
            "engine": engine,
            "independent_B": {
                metric: old_b[metric]
                for metric in (
                    "reference_words",
                    "substitutions",
                    "deletions",
                    "insertions",
                    "edit_distance",
                    "wer",
                    "exact_match"
                )
            },
            "conditioned_B": {
                **current,
                "exact_match": (
                    hypothesis == reference_b
                )
            },
            "independent_combined_line": combine(
                old_a,
                old_b
            ),
            "conditioned_combined_line": combine(
                old_a,
                current
            ),
            "independent_concatenated": edit_counts(
                full_reference,
                old_a_text + old_b_text
            ),
            "conditioned_concatenated": edit_counts(
                full_reference,
                old_a_text + hypothesis
            ),
            "paired_error_difference": delta,
            "improved": delta < 0,
            "tied": delta == 0,
            "regressed": delta > 0,
            "independent_carryover":
                control_carryover,
            "conditioned_carryover":
                current_carryover
        })

    assert len(paired) == 9

    summaries = []

    for engine in CONTEXT["models"]:

        subset = [
            row for row in paired
            if row["engine"] == engine
        ]

        assert len(subset) == 3

        old_errors = sum(
            row["independent_B"]["edit_distance"]
            for row in subset
        )

        new_errors = sum(
            row["conditioned_B"]["edit_distance"]
            for row in subset
        )

        summaries.append({
            "engine": engine,
            "matched_seeds": 3,
            "reference_words": 18,
            "independent_B_errors": old_errors,
            "conditioned_B_errors": new_errors,
            "independent_B_wer": old_errors / 18,
            "conditioned_B_wer": new_errors / 18,
            "absolute_B_wer_difference": (
                new_errors - old_errors
            ) / 18,
            "independent_combined_wer": sum(
                row["independent_combined_line"][
                    "edit_distance"
                ]
                for row in subset
            ) / 39,
            "conditioned_combined_wer": sum(
                row["conditioned_combined_line"][
                    "edit_distance"
                ]
                for row in subset
            ) / 39,
            "improved_seeds": sum(
                row["improved"] for row in subset
            ),
            "tied_seeds": sum(
                row["tied"] for row in subset
            ),
            "regressed_seeds": sum(
                row["regressed"] for row in subset
            ),
            "independent_exact_B": sum(
                row["independent_B"]["exact_match"]
                for row in subset
            ),
            "conditioned_exact_B": sum(
                row["conditioned_B"]["exact_match"]
                for row in subset
            ),
            "independent_sdi": {
                metric: sum(
                    row["independent_B"][metric]
                    for row in subset
                )
                for metric in (
                    "substitutions",
                    "deletions",
                    "insertions"
                )
            },
            "conditioned_sdi": {
                metric: sum(
                    row["conditioned_B"][metric]
                    for row in subset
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

        hypotheses = [
            transcripts[(seed, engine)]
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
            "unanimous_agreement": unanimous,
            "unanimous_exact_match": (
                unanimous
                and hypotheses[0] == reference_b
            ),
            "unanimous_empty": (
                unanimous
                and not hypotheses[0]
            )
        })

    save(OUT / "results.json", {
        "experiment": "MS-BARK-08-ASR",
        "revision": 1,
        "status": "executed",
        "new_generations": 0,
        "recognition_runs": len(rows),
        "historical_transcripts_verified": len(
            old_text
        ),
        "frozen_recognition_index_sha256": (
            digest(index_path)
        ),
        "conditions": rows,
        "paired_comparisons": paired,
        "engine_summaries": summaries,
        "cross_engine_agreement": agreement,
        "exact_conditioned_B_matches": sum(
            row["exact_match"]
            for row in rows
        ),
        "unanimous_exact_conditioned_B": sum(
            row["unanimous_exact_match"]
            for row in agreement
        ),
        "interpretation": (
            "Matched history-conditioning intended-text "
            "adherence diagnostics. Lexical carryover "
            "indicators are exploratory. No independent "
            "performed-text or perceptual ground truth."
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
        "experiment": "MS-BARK-08-ASR",
        "revision": 1,
        "status": "incomplete",
        "completed_recognition_runs": completed,
        "new_generations": 0
    })

    save(OUT / "status.json", {
        "scientific_status": "incomplete"
    })

    raise
