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

        import numpy as np
        from scipy.io import wavfile

        rate, native = wavfile.read(source)

        assert rate == 24000
        assert native.ndim == 1
        assert native.dtype.kind == "f"
        assert np.isfinite(native).all()

        assert int(
            np.count_nonzero(np.abs(native) >= 1)
        ) == c["native_full_scale_samples"]

        rate, converted = wavfile.read(target)

        assert rate == 16000
        assert converted.ndim == 1
        assert converted.dtype == np.int16

        conversion = {
            "id": c["id"],
            "native_wav_sha256": digest(source),
            "native_peak_absolute": float(
                np.max(np.abs(native))
            ),
            "native_full_scale_samples":
                c["native_full_scale_samples"],
            "derived_audio_sha256": digest(target),
            "derived_samples": int(converted.size),
            "pcm16_positive_limit_samples": int(
                np.count_nonzero(converted == 32767)
            ),
            "pcm16_negative_limit_samples": int(
                np.count_nonzero(converted == -32768)
            ),
            "pcm16_minimum": int(converted.min()),
            "pcm16_maximum": int(converted.max()),
            "normalization_applied": False
        }

        save(
            PRIVATE / (
                c["id"] + "-conversion.json"
            ),
            conversion
        )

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

    reference_a = normalize(
        "I left my troubles by the river."
    )

    reference_b = normalize(
        "Let the midnight carry them away."
    )

    assert len(reference_a) == 7
    assert len(reference_b) == 6

    full_reference = reference_a + reference_b

    metrics = (
        "reference_words",
        "recognized_words",
        "substitutions",
        "deletions",
        "insertions",
        "edit_distance",
        "wer"
    )

    def verify_index(directory, count, expected=None):

        index = (
            directory / "recognition-index.json"
        )

        complete = json.loads(
            (
                directory
                / "recognition-complete.json"
            ).read_text()
        )

        assert complete["completed"] == count

        checksum = digest(index)

        assert checksum == complete[
            "index_sha256"
        ]

        if expected is not None:

            assert checksum == expected

        rows = json.loads(index.read_text())

        assert len(rows) == count

        assert len({
            (row["id"], row["engine"])
            for row in rows
        }) == count

        return rows, checksum

    def read_transcript(directory, entry):

        path = directory / (
            f'{entry["id"]}-{entry["engine"]}.json'
        )

        assert digest(path) == (
            entry["raw_result_sha256"]
        )

        raw = json.loads(path.read_text())

        assert raw["model"] == entry["model"]

        assert raw["model"] == (
            CONTEXT["models"][entry["engine"]]
        )

        assert raw["bound_backend"] == "Vulkan0"

        assert entry["bound_backend"] == "Vulkan0"

        assert isinstance(raw["text"], str)

        audio_path = directory / (
            entry["id"] + "-16k.wav"
        )

        assert digest(audio_path) == (
            entry["derived_audio_sha256"]
        )

        return normalize(raw["text"])

    frozen, current_index_hash = verify_index(
        PRIVATE,
        18
    )

    historical = {}
    historical_text = {}
    historical_count = 0

    # Verify frozen historical evidence and
    # reproduce all recorded edit counts.

    for name, env_name in (
        ("independent", "INDEPENDENT"),
        ("full_history", "FULL")
    ):

        root = Path(os.environ[env_name])

        expected = CONTEXT[
            "historical_evidence"
        ][name]

        results_path = root / "results.json"

        assert digest(results_path) == (
            expected["results_sha256"]
        )

        old = json.loads(
            results_path.read_text()
        )

        assert old["status"] == "executed"

        private = root / "private-recognition"

        entries, checksum = verify_index(
            private,
            expected["recognition_runs"],
            expected["index_sha256"]
        )

        assert checksum == old[
            "frozen_recognition_index_sha256"
        ]

        old_rows = {
            (row["id"], row["engine"]): row
            for row in old["conditions"]
        }

        assert len(old_rows) == len(entries)

        for entry in entries:

            row = old_rows[
                (entry["id"], entry["engine"])
            ]

            assert row["raw_result_sha256"] == (
                entry["raw_result_sha256"]
            )

            assert row["derived_audio_sha256"] == (
                entry["derived_audio_sha256"]
            )

            hypothesis = read_transcript(
                private,
                entry
            )

            if name == "independent":

                phrase = row["phrase"]

                assert phrase in ("A", "B")

            else:

                phrase = "B"

            reference = (
                reference_a
                if phrase == "A"
                else reference_b
            )

            counts = edit_counts(
                reference,
                hypothesis
            )

            for metric in metrics:

                if metric in row:

                    assert counts[metric] == (
                        row[metric]
                    )

            for metric in (
                "substitutions",
                "deletions",
                "insertions",
                "edit_distance"
            ):

                assert counts[metric] == row[metric]

            key = (
                name,
                phrase,
                entry["seed"],
                entry["engine"]
            )

            assert key not in historical

            historical[key] = {
                **counts,
                "exact_match":
                    hypothesis == reference
            }

            historical_text[key] = hypothesis

            historical_count += 1

    assert historical_count == 27

    condition_map = {
        row["id"]: row
        for row in CONTEXT["conditions"]
    }

    conversion_records = []

    for condition in CONTEXT["conditions"]:

        path = PRIVATE / (
            condition["id"]
            + "-conversion.json"
        )

        conversion = json.loads(
            path.read_text()
        )

        assert conversion[
            "native_wav_sha256"
        ] == condition["wav_sha256"]

        assert digest(
            GEN / "private-audio"
            / (condition["id"] + ".wav")
        ) == condition["wav_sha256"]

        assert digest(
            PRIVATE
            / (condition["id"] + "-16k.wav")
        ) == conversion["derived_audio_sha256"]

        conversion_records.append(conversion)

    def carryover(hypothesis):

        unique_a = (
            set(reference_a)
            - set(reference_b)
        )

        a_bigrams = (
            set(zip(
                reference_a,
                reference_a[1:]
            ))
            - set(zip(
                reference_b,
                reference_b[1:]
            ))
        )

        return {
            "a_specific_word_occurrences": sum(
                word in unique_a
                for word in hypothesis
            ),
            "a_specific_bigram_occurrences": sum(
                pair in a_bigrams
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
                        - len(reference_a) + 1
                    )
                )
            )
        }

    def combined_counts(a, b):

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
    comparisons = []
    transcripts = {}

    for entry in frozen:

        condition = condition_map[
            entry["id"]
        ]

        seed = entry["seed"]
        engine = entry["engine"]

        configuration = condition[
            "configuration"
        ]

        hypothesis = read_transcript(
            PRIVATE,
            entry
        )

        key = (
            configuration,
            seed,
            engine
        )

        assert key not in transcripts

        transcripts[key] = hypothesis

        candidate = {
            **edit_counts(
                reference_b,
                hypothesis
            ),
            "exact_match":
                hypothesis == reference_b
        }

        old_a_key = (
            "independent",
            "A",
            seed,
            engine
        )

        old_b_key = (
            "independent",
            "B",
            seed,
            engine
        )

        full_b_key = (
            "full_history",
            "B",
            seed,
            engine
        )

        old_a = historical[old_a_key]
        old_b = historical[old_b_key]
        full_b = historical[full_b_key]

        rows.append({
            **entry,
            "configuration": configuration,
            **candidate,
            "empty_transcript": not hypothesis,
            "carryover": carryover(hypothesis)
        })

        comparisons.append({
            "configuration": configuration,
            "seed": seed,
            "engine": engine,
            "independent_B": old_b,
            "full_history_B": full_b,
            "selective_B": candidate,
            "difference_vs_independent": (
                candidate["edit_distance"]
                - old_b["edit_distance"]
            ),
            "difference_vs_full_history": (
                candidate["edit_distance"]
                - full_b["edit_distance"]
            ),
            "combined_line": {
                "independent": combined_counts(
                    old_a,
                    old_b
                ),
                "full_history": combined_counts(
                    old_a,
                    full_b
                ),
                "selective": combined_counts(
                    old_a,
                    candidate
                )
            },
            "concatenated_line": {
                "independent": edit_counts(
                    full_reference,
                    historical_text[old_a_key]
                    + historical_text[old_b_key]
                ),
                "full_history": edit_counts(
                    full_reference,
                    historical_text[old_a_key]
                    + historical_text[full_b_key]
                ),
                "selective": edit_counts(
                    full_reference,
                    historical_text[old_a_key]
                    + hypothesis
                )
            },
            "carryover": {
                "independent": carryover(
                    historical_text[old_b_key]
                ),
                "full_history": carryover(
                    historical_text[full_b_key]
                ),
                "selective": carryover(
                    hypothesis
                )
            }
        })

    assert len(rows) == 18

    def summarize(group):

        assert group

        result = {
            "recognition_comparisons": len(group)
        }

        for name in (
            "independent_B",
            "full_history_B",
            "selective_B"
        ):

            errors = sum(
                row[name]["edit_distance"]
                for row in group
            )

            reference_words = sum(
                row[name]["reference_words"]
                for row in group
            )

            result[name] = {
                "errors": errors,
                "reference_words": reference_words,
                "wer": errors / reference_words,
                "exact_matches": sum(
                    row[name]["exact_match"]
                    for row in group
                ),
                "substitutions": sum(
                    row[name]["substitutions"]
                    for row in group
                ),
                "deletions": sum(
                    row[name]["deletions"]
                    for row in group
                ),
                "insertions": sum(
                    row[name]["insertions"]
                    for row in group
                )
            }

        for baseline in (
            "independent",
            "full_history"
        ):

            values = [
                row[
                    "difference_vs_" + baseline
                ]
                for row in group
            ]

            result["vs_" + baseline] = {
                "improved": sum(
                    value < 0
                    for value in values
                ),
                "tied": sum(
                    value == 0
                    for value in values
                ),
                "regressed": sum(
                    value > 0
                    for value in values
                ),
                "error_difference": sum(values)
            }

        result["combined_line_wer"] = {}

        for name in (
            "independent",
            "full_history",
            "selective"
        ):

            errors = sum(
                row["combined_line"][name][
                    "edit_distance"
                ]
                for row in group
            )

            result["combined_line_wer"][name] = (
                errors / (13 * len(group))
            )

        return result

    configuration_summaries = []
    engine_summaries = []
    seed_summaries = []
    agreement = []

    for configuration in (
        "fine-only",
        "coarse-fine"
    ):

        subset = [
            row for row in comparisons
            if row["configuration"]
            == configuration
        ]

        assert len(subset) == 9

        configuration_summaries.append({
            "configuration": configuration,
            **summarize(subset)
        })

        for engine in CONTEXT["models"]:

            group = [
                row for row in subset
                if row["engine"] == engine
            ]

            assert len(group) == 3

            engine_summaries.append({
                "configuration": configuration,
                "engine": engine,
                **summarize(group)
            })

        for seed in (
            41004,
            41005,
            41006
        ):

            group = [
                row for row in subset
                if row["seed"] == seed
            ]

            assert len(group) == 3

            seed_summaries.append({
                "configuration": configuration,
                "seed": seed,
                **summarize(group)
            })

            hypotheses = [
                transcripts[
                    (configuration, seed, engine)
                ]
                for engine in (
                    "qwen",
                    "cohere",
                    "canary"
                )
            ]

            unanimous = (
                hypotheses[0]
                == hypotheses[1]
                == hypotheses[2]
            )

            agreement.append({
                "configuration": configuration,
                "seed": seed,
                "unanimous_agreement": unanimous,
                "unanimous_exact_match": (
                    unanimous
                    and hypotheses[0]
                    == reference_b
                ),
                "unanimous_empty": (
                    unanimous
                    and not hypotheses[0]
                )
            })

    for condition in CONTEXT["conditions"]:

        assert digest(
            GEN / "private-audio"
            / (condition["id"] + ".wav")
        ) == condition["wav_sha256"]

    save(OUT / "results.json", {
        "experiment": "MS-BARK-10-ASR",
        "revision": 1,
        "status": "executed",
        "new_generations": 0,
        "recognition_runs": 18,
        "historical_transcripts_verified": 27,
        "frozen_recognition_index_sha256":
            current_index_hash,
        "conditions": rows,
        "conversion_diagnostics":
            conversion_records,
        "paired_comparisons": comparisons,
        "configuration_summaries":
            configuration_summaries,
        "engine_summaries": engine_summaries,
        "seed_summaries": seed_summaries,
        "cross_engine_agreement": agreement,
        "all_native_waveforms_unchanged": True,
        "interpretation": (
            "Matched intended-text recognition "
            "comparisons with frozen independent "
            "and full-history controls. "
            "Recognizer assessments are correlated. "
            "PCM16 limit values are conversion "
            "diagnostics, not independent proof "
            "of audible clipping. No perceptual "
            "quality or performed-text ground "
            "truth claim."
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
        "experiment": "MS-BARK-10-ASR",
        "revision": 1,
        "status": "incomplete",
        "completed_recognition_runs": completed,
        "new_generations": 0
    })

    save(OUT / "status.json", {
        "scientific_status": "incomplete"
    })

    raise
