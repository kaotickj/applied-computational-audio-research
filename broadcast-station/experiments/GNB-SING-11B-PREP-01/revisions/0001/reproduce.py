import ast
import json
import hashlib
import traceback
from pathlib import Path
from types import SimpleNamespace

OUT = Path(__file__).resolve().parent

HOME = Path.home()

UPSTREAM = (
    HOME / "AgentShared/research/"
    "gnb-sing-01-r2-f9Sxxdck/upstream-sofa"
)

SOURCE = UPSTREAM / "modules/task/forced_alignment.py"

VOCAB = (
    HOME / "Land of Misfit Models/"
    "SOFA-combined/vocab.yaml"
)

EXPECTED_SOURCE = (
    "70be01ec99aa99cc080efd4aa3c134be0"
    "ccff85b743705e531db03006f433644"
)

EXPECTED_VOCAB = (
    "f2f255a1d945c51b4c798041f145f75"
    "b4554b30507b29fd0cb68954789ee3164"
)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def save(name, value):
    (OUT / name).write_text(
        json.dumps(value, indent=2) + "\n"
    )

results = {
    "experiment": "GNB-SING-11B-PREP-01",
    "audio_processed": False,
    "model_loaded": False,
    "model_inference": False,
    "source_separation": False,
    "tests": [],
    "limitations": [],
    "ai_assistance": "ChatGPT"
}

status = "incomplete"

try:
    import numpy as np
    import yaml

    assert sha(SOURCE) == EXPECTED_SOURCE
    assert sha(VOCAB) == EXPECTED_VOCAB

    results["source_verified"] = True
    results["vocabulary_verified"] = True
    results["numpy_version"] = np.__version__

    vocab = yaml.safe_load(VOCAB.read_text())

    assert vocab["<vocab_size>"] == 40
    assert vocab["SP"] == 0

    # Capture existing implementation interfaces privately.
    # Do not redistribute third-party dictionaries or code.

    g2p_sources = []

    for path in sorted(
        (UPSTREAM / "modules/g2p").glob("*.py")
    ):
        g2p_sources.append({
            "path": str(path),
            "sha256": sha(path),
            "source": path.read_text()
        })

    save("private-g2p-sources.json", g2p_sources)

    dictionaries = []

    for path in UPSTREAM.rglob("*"):
        if not path.is_file():
            continue
        if (
            "dict" in path.name.lower()
            or "lexicon" in path.name.lower()
        ):
            dictionaries.append({
                "path": str(path),
                "bytes": path.stat().st_size
            })

    save("private-dictionary-index.json", dictionaries)

    # Extract the exact existing decoder function.
    # Avoid model construction and acoustic inference.

    source_text = SOURCE.read_text()
    tree = ast.parse(source_text)

    decoder = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_decode"
    )

    decoder_source = ast.get_source_segment(
        source_text, decoder
    )

    save("private-decoder-interface.json", {
        "source": decoder_source,
        "line_start": decoder.lineno,
        "line_end": decoder.end_lineno
    })

    # Preserve source implementation without modifying it.

    module = ast.Module(
        body=[decoder],
        type_ignores=[]
    )

    namespace = {"np": np}

    exec(
        compile(
            module,
            "<verified-sofa-decoder>",
            "exec"
        ),
        namespace
    )

    decode = namespace["_decode"]

    context = SimpleNamespace(
        vocab=vocab
    )

    # Known controlled sequences, not sung audio.
    # Each lexical occurrence has distinct positional identity.

    fixtures = [
        {
            "name": "three_distinct_phones",
            "sequence": ["SP","b","ae","t","SP"],
            "occupancy": [5,7,11,7,5],
            "word_mapping": [-1,0,0,0,-1]
        },
        {
            "name": "two_words_with_silence",
            "sequence": [
                "SP","g","ow","SP","n","aw","SP"
            ],
            "occupancy": [5,6,10,8,6,10,5],
            "word_mapping": [-1,0,0,-1,1,1,-1]
        },
        {
            "name": "repeated_word",
            "sequence": [
                "SP","g","ow","SP","g","ow","SP"
            ],
            "occupancy": [5,6,10,8,6,10,5],
            "word_mapping": [-1,0,0,-1,1,1,-1]
        },
        {
            "name": "consecutive_identical_phones",
            "sequence": ["SP","s","s","ae","SP"],
            "occupancy": [5,8,8,12,5],
            "word_mapping": [-1,0,1,1,-1]
        },
        {
            "name": "optional_internal_silence",
            "sequence": [
                "SP","b","ae","t","SP","n","aw","SP"
            ],
            "occupancy": [5,6,9,6,0,6,9,5],
            "word_mapping": [-1,0,0,0,-1,1,1,-1]
        },
        {
            "name": "unvoiced_consonants",
            "sequence": [
                "SP","s","t","r","iy","t","SP"
            ],
            "occupancy": [5,8,5,6,12,6,5],
            "word_mapping": [-1,0,0,0,0,0,-1]
        }
    ]

    save("fixtures.json", fixtures)

    def describe(value):

        if isinstance(value, np.ndarray):
            return {
                "type": "ndarray",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "values": value.tolist()
            }

        if isinstance(value, (list, tuple)):
            return [describe(x) for x in value]

        if isinstance(value, np.generic):
            return value.item()

        if value is None or isinstance(
            value, (int, float, str, bool)
        ):
            return value

        return {
            "type": type(value).__name__
        }

    for fixture in fixtures:

        test = {
            "name": fixture["name"],
            "sequence": fixture["sequence"],
            "expected_occupancy": fixture["occupancy"],
            "word_mapping": fixture["word_mapping"]
        }

        try:
            ids = np.array([
                vocab[p] for p in fixture["sequence"]
            ], dtype=np.int64)

            frames = np.repeat(
                ids, fixture["occupancy"]
            )

            T = len(frames)

            probabilities = np.full(
                (T,40),
                0.001 / 39,
                dtype=np.float32
            )

            probabilities[
                np.arange(T), frames
            ] = 0.999

            edge = np.full(
                (T,2), 0.01,
                dtype=np.float32
            )

            boundaries = np.cumsum(
                fixture["occupancy"]
            )[:-1]

            for b in boundaries:
                if 0 < b < T:
                    edge[b,:] = 0.99

            result = decode(
                context,
                ids,
                np.log(probabilities),
                edge
            )

            test["decoder_return"] = describe(result)
            test["status"] = "returned"

        except Exception as exc:
            test["status"] = "failed"
            test["error_type"] = type(exc).__name__

            with (
                OUT / "private-errors.log"
            ).open("a") as f:
                f.write(traceback.format_exc())

        results["tests"].append(test)

        print(
            fixture["name"],
            test["status"],
            flush=True
        )

    results["returned_cases"] = sum(
        t["status"] == "returned"
        for t in results["tests"]
    )

    results["failed_cases"] = sum(
        t["status"] == "failed"
        for t in results["tests"]
    )

    results["fixture_count"] = len(fixtures)

    results["limitations"] = [
        "Controlled emissions only, not actual audio.",
        "Decoder return is not evidence of path correctness.",
        "Return contract must be interpreted before parity claims.",
        "G2P sources inspected but not runtime qualified.",
        "No natural singing or independent timing validation."
    ]

    # Do not mark full qualification complete merely
    # because the decoder returned without exception.

    status = "incomplete"

except Exception as exc:
    results["fatal_error_type"] = type(exc).__name__

    (OUT / "private-errors.log").write_text(
        traceback.format_exc()
    )

    status = "blocked"

finally:
    results["scientific_status"] = status

    save("results.json", results)

    save("status.json", {
        "scientific_status": status
    })

    print("\n=== QUALIFICATION RESULTS ===")
    print(json.dumps(results, indent=2))

