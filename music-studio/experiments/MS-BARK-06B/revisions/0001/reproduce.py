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
    assert digest(index_path) == completed["index_sha256"]

    frozen = json.loads(index_path.read_text())

    # Intended text is introduced only after
    # all recognition outputs have been frozen.
    reference = normalize(
        "I left my troubles by the river, "
        "let the midnight carry them away."
    )

    rows = []
    transcripts = {}

    for entry in frozen:

        path = PRIVATE / (
            f'{entry["id"]}-{entry["engine"]}.json'
        )

        assert digest(path) == (
            entry["raw_result_sha256"]
        )

        result = json.loads(path.read_text())

        hypothesis = normalize(result["text"])

        transcripts[
            (entry["id"], entry["engine"])
        ] = hypothesis

        rows.append({
            **entry,
            **edit_counts(reference, hypothesis),
            "exact_match": (
                reference == hypothesis
            ),
            "empty_transcript": not hypothesis
        })

    disagreements = []

    for c in CONTEXT["conditions"]:
        label = c["id"]

        for a, b in itertools.combinations(
            CONTEXT["models"], 2
        ):

            first = transcripts[(label, a)]
            second = transcripts[(label, b)]

            counts = edit_counts(first, second)

            disagreements.append({
                "id": label,
                "engines": [a, b],
                "exact_agreement": first == second,
                "edit_distance": counts["edit_distance"],
                "normalized_disagreement": (
                    counts["edit_distance"]
                    / max(len(first), len(second), 1)
                )
            })

    summaries = []

    for engine in CONTEXT["models"]:

        for group in ("default", "preferred"):
            subset = [
                r for r in rows
                if r["engine"] == engine
                and r["id"].startswith(group + "-")
            ]

            assert len(subset) == 3

            words = sum(
                r["reference_words"] for r in subset
            )

            errors = sum(
                r["edit_distance"] for r in subset
            )

            summaries.append({
                "engine": engine,
                "configuration": group,
                "recordings": len(subset),
                "reference_words": words,
                "substitutions": sum(
                    r["substitutions"] for r in subset
                ),
                "deletions": sum(
                    r["deletions"] for r in subset
                ),
                "insertions": sum(
                    r["insertions"] for r in subset
                ),
                "aggregate_wer": errors / words,
                "exact_matches": sum(
                    r["exact_match"] for r in subset
                ),
                "empty_transcripts": sum(
                    r["empty_transcript"] for r in subset
                )
            })

    save(OUT / "results.json", {
        "experiment": "MS-BARK-06B",
        "revision": 1,
        "status": "executed",
        "new_generations": 0,
        "recognition_runs": len(rows),
        "frozen_recognition_index_sha256": (
            digest(index_path)
        ),
        "reference_word_count": len(reference),
        "conditions": rows,
        "engine_summaries": summaries,
        "cross_engine_disagreement": disagreements,
        "interpretation": (
            "Audio-only intended-lyric adherence "
            "diagnostics, not independently verified "
            "performed-text ground truth."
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
        "experiment": "MS-BARK-06B",
        "revision": 1,
        "status": "incomplete",
        "completed_recognition_runs": completed,
        "new_generations": 0
    })

    save(OUT / "status.json", {
        "scientific_status": "incomplete"
    })

    raise
