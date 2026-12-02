import os
import json
import time
import hashlib
import traceback
import importlib.util
import ast

from pathlib import Path
from collections import defaultdict

import numpy as np

OUT = Path(__file__).resolve().parent

ROOT = (
    Path.home()
    / "AgentShared/research/music-studio"
)

PARENT = Path(os.environ["PARENT"])
RECEIPTS = Path(os.environ["RECEIPTS"])

EXPECTED_PARENT = (
    "98ed664357e6ee0ded7de163910d14f527"
    "a4819102c2c1c011b25427eeb70f5d"
)

SOURCES = [
    (
        "MS-BARK-06C",
        "adce6b2a4660991ab4ac3bdca27d672431cc6506",
        "82e7fa657ff68ab6ebf2cb4e9bd8cbe3afc3d27ca5b504bed8edc77d9bc90e45",
        1
    ),
    (
        "MS-BARK-07",
        "b80c4bfe7b67cf50050b82f93024976b24ada043",
        "b01448580af6403c634182c47f56ec3994dc7a64daa83d6cba4117ed4b3f6c06",
        6
    ),
    (
        "MS-BARK-08",
        "ae4fb7b17765ab505281b55a664f95cd5ed9bf10",
        "27c243dcb4ef207a1193fb1d4fa5431d961a446c4e4f41aa1a36864032be5c50",
        3
    ),
    (
        "MS-BARK-10-EQUIV",
        "00329c528e48f90422878f906cbfab6ba8a144fd",
        "a37413a276f22326a8309290a79fd058d1aae282c659d30f6e617033fa12627e",
        1
    ),
    (
        "MS-BARK-10",
        "8f7f8ffc3735508589d5576f01f57a8511681e00",
        "df95269e53a4491807d42d2dd38c446b52ab093f0369899716d82efc474c0204",
        6
    ),
    (
        "MS-BARK-11-CONTROL",
        "9b33e0762f67191b7c29b9e4eaf47e3325fc3932",
        "2461fbfabaad5fba4a847d00be8e1ce0d29e3a3f49fa4bbac56404f37067fd44",
        6
    )
]

EXPECTED_COARSE_SOURCE = (
    "dd306660e4fee0e0c4c30a7b2de573c9a"
    "549f5d8041e8e7cf359b17eb9d91fc1"
)

EXPECTED_FINE_SOURCE = (
    "bba036775661de115c8e6e455278a09dea"
    "6767e8a7631dc1d00e6fe3e6e477f1"
)

def digest(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def git_blob(path):

    data = Path(path).read_bytes()

    return hashlib.sha1(
        f"blob {len(data)}\0".encode()
        + data
    ).hexdigest()

def save(name, data):

    path = OUT / name
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    temp.replace(path)

def count(mask):

    return int(
        np.count_nonzero(mask)
    )

def audit_coarse(array):

    assert array.dtype == np.int64

    assert array.ndim == 2
    assert array.shape[0] == 1
    assert array.shape[1] > 0
    assert array.shape[1] % 2 == 0

    x = array.reshape(-1)

    first = x[0::2]
    second = x[1::2]

    first_low = count(first < 10000)
    first_high = count(first >= 11024)

    second_low = count(second < 11024)
    second_high = count(second >= 12048)

    invalid = (
        first_low
        + first_high
        + second_low
        + second_high
    )

    return {
        "coarse_tokens": int(x.size),
        "codec_frames": int(first.size),
        "first_codebook_tokens": int(first.size),
        "second_codebook_tokens": int(second.size),
        "first_codebook_minimum": int(first.min()),
        "first_codebook_maximum": int(first.max()),
        "second_codebook_minimum": int(second.min()),
        "second_codebook_maximum": int(second.max()),
        "first_codebook_below_range": first_low,
        "first_codebook_above_range": first_high,
        "second_codebook_below_range": second_low,
        "second_codebook_above_range": second_high,
        "unexpected_tail_tokens": count(
            (x >= 12048) & (x < 12096)
        ),
        "outside_model_vocabulary": count(
            (x < 0) | (x >= 12096)
        ),
        "invalid_codebook_tokens": invalid,
        "valid_codebook_tokens": int(x.size) - invalid,
        "affected": invalid > 0
    }

def map_to_fine(array):

    # Source-derived Transformers fine-stage
    # remainder mapping.
    #
    # Input: [1, 2*T]
    # Output: [1, 2, T]
    #
    # This is a read-only analytical calculation.

    return np.remainder(
        array.reshape(1, -1, 2) - 10000,
        1024
    ).transpose(0, 2, 1)

def qualify():

    legal = np.array(
        [[10000, 11024, 11023, 12047]],
        dtype=np.int64
    )

    illegal = np.array(
        [[9999, 11023, 11024, 12048,
          12095, 12096]],
        dtype=np.int64
    )

    a = audit_coarse(legal)
    b = audit_coarse(illegal)

    alias_fixture = np.array(
        [[10000, 12048, 10047, 12095]],
        dtype=np.int64
    )

    aliases = map_to_fine(alias_fixture)

    checks = {
        "legal_boundary_tokens": (
            a["invalid_codebook_tokens"] == 0
        ),
        "alternating_position_violations": (
            b["invalid_codebook_tokens"] == 6
        ),
        "first_codebook_low": (
            b["first_codebook_below_range"] == 1
        ),
        "first_codebook_high": (
            b["first_codebook_above_range"] == 2
        ),
        "second_codebook_low": (
            b["second_codebook_below_range"] == 1
        ),
        "second_codebook_high": (
            b["second_codebook_above_range"] == 2
        ),
        "tail_detection": (
            b["unexpected_tail_tokens"] == 2
        ),
        "vocabulary_overflow_detection": (
            b["outside_model_vocabulary"] == 1
        ),
        "legal_remainder_mapping": bool(
            np.array_equal(
                map_to_fine(legal),
                np.array(
                    [[[0, 1023], [0, 1023]]]
                )
            )
        ),
        "tail_alias_mapping": bool(
            np.array_equal(
                aliases,
                np.array(
                    [[[0, 47], [0, 47]]]
                )
            )
        )
    }

    return {
        "checks": checks,
        "passed": all(checks.values())
    }

def load_capture(directory, condition, stage, experiment):

    entries = [
        (index, item)
        for index, item in enumerate(
            condition["captured_tokens"]
        )
        if item["stage"] == stage
    ]

    assert len(entries) == 1

    index, item = entries[0]

    assert item["output_index"] == 0

    token_root = directory / "private-tokens"

    # Verified historical storage layouts.
    # MS-BARK-06C has exactly one captured
    # condition and uses the original flat layout.
    # Later experiments use per-condition directories.

    if experiment == "MS-BARK-06C":

        assert condition["id"] == "B-instrumented"

    else:

        token_root = token_root / condition["id"]

    path = token_root / f"{index:03d}-{stage}-0.npy"

    assert path.is_file(), (
        f"Missing provenance-qualified capture: "
        f"{experiment}/{condition['id']}/{stage}"
    )

    assert digest(path) == item["sha256"]

    array = np.load(
        path,
        allow_pickle=False
    )

    assert list(array.shape) == item["shape"]

    assert str(array.dtype) == item["dtype"]

    assert array.size == item["element_count"]

    assert int(array.min()) == item["minimum"]
    assert int(array.max()) == item["maximum"]

    return path, array, item

def summarize(rows):

    fields = (
        "coarse_tokens",
        "codec_frames",
        "first_codebook_tokens",
        "second_codebook_tokens",
        "first_codebook_below_range",
        "first_codebook_above_range",
        "second_codebook_below_range",
        "second_codebook_above_range",
        "unexpected_tail_tokens",
        "outside_model_vocabulary",
        "invalid_codebook_tokens",
        "valid_codebook_tokens",
        "fine_mapping_mismatches"
    )

    result = {
        key: sum(row[key] for row in rows)
        for key in fields
    }

    result["captures"] = len(rows)

    result["affected_captures"] = sum(
        row["affected"]
        for row in rows
    )

    result["fine_mapping_exact_captures"] = sum(
        row["fine_mapping_mismatches"] == 0
        for row in rows
    )

    denominator = result["coarse_tokens"]

    result["invalid_token_fraction"] = (
        result["invalid_codebook_tokens"]
        / denominator
        if denominator
        else None
    )

    return result

results = {
    "experiment": "MS-BARK-SAMPLING-AUDIT",
    "revision": 2,
    "status": "started",
    "backend": "CPU",
    "numpy": np.__version__,
    "new_generations": 0,
    "new_neural_inference": 0,
    "conditions": [],
    "source_verification": []
}

started = time.monotonic()

try:

    save("results.json", results)

    assert digest(
        PARENT / "results.json"
    ) == EXPECTED_PARENT

    parent = json.loads(
        (PARENT / "results.json").read_text()
    )

    assert parent["status"] == "executed"

    assert parent["summary"][
        "all_qualification_checks_passed"
    ]

    print("=== VERIFY INSTALLED BARK SOURCE ===")

    # Locate Python source without importing Bark
    # or constructing any neural model.

    spec = importlib.util.find_spec("transformers")

    assert spec is not None
    assert spec.origin is not None

    modeling = (
        Path(spec.origin).parent
        / "models/bark/modeling_bark.py"
    )

    assert git_blob(modeling) == (
        "af57f7826734f7ae4bd5cdcac5c9ba3d29bbf969"
    )

    source = modeling.read_text()

    tree = ast.parse(source)

    fine_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "BarkFineModel"
    )

    fine_generate = next(
        node for node in fine_class.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "generate"
    )

    fine_source = ast.get_source_segment(
        source,
        fine_generate
    )

    assert (
        "torch.remainder(coarse_output - "
        "semantic_generation_config.semantic_vocab_size, "
        "codebook_size)"
    ) in fine_source

    results["installed_modeling_source"] = {
        "git_blob_sha1": git_blob(modeling),
        "sha256": digest(modeling),
        "fine_remainder_mapping_verified": True
    }

    print("=== QUALIFY TOKEN AUDIT ===")

    qualification = qualify()

    results["synthetic_qualification"] = (
        qualification
    )

    save("results.json", results)

    print(json.dumps(
        qualification,
        indent=2
    ), flush=True)

    assert qualification["passed"]

    frozen_files = []

    duplicates = defaultdict(list)

    unique_rows = {}

    for experiment, commit, expected, n in SOURCES:

        print(
            f"=== AUDIT {experiment} ===",
            flush=True
        )

        matches = [
            p.parent
            for p in ROOT.glob(
                experiment + "-*/results.json"
            )
            if digest(p) == expected
        ]

        assert len(matches) == 1, (
            f"Exact source result not found: {experiment}"
        )

        directory = matches[0]

        record = json.loads(
            (directory / "results.json").read_text()
        )

        assert record["status"] == "executed"

        assert record["experiment"] == experiment

        assert record["transformers"] == "4.57.3"

        frozen_files.append((
            directory / "results.json",
            expected
        ))

        receipt_key = (
            "music-studio--" + experiment + "--1"
        )

        receipt_path = (
            RECEIPTS / (receipt_key + ".json")
        )

        receipt_verified = False

        if receipt_path.is_file():

            r = json.loads(receipt_path.read_text())

            assert r["key"] == receipt_key

            assert r["repository_id"] == 1472274998

            assert r["commit"] == commit

            assert r["verified_at"]

            result_key = (
                "music-studio/experiments/"
                + experiment
                + "/revisions/0001/results.json"
            )

            assert r["files"][result_key] == expected

            receipt_verified = True

        eligible = [
            c for c in record["conditions"]
            if any(
                item["stage"] == "coarse"
                for item in c.get(
                    "captured_tokens", []
                )
            )
        ]

        assert len(eligible) == n

        source_row = {
            "experiment": experiment,
            "academic_commit": commit,
            "results_sha256": expected,
            "expected_captures": n,
            "local_receipt_verified": receipt_verified,
            "completed_captures": 0
        }

        results["source_verification"].append(
            source_row
        )

        save("results.json", results)

        for condition in eligible:

            assert condition["status"] == "generated"

            hashes = condition[
                "installed_source_hashes"
            ]

            assert hashes["coarse_generate"][
                "sha256"
            ] == EXPECTED_COARSE_SOURCE

            assert hashes["fine_generate"][
                "sha256"
            ] == EXPECTED_FINE_SOURCE

            coarse_path, coarse, coarse_meta = (
                load_capture(
                    directory,
                    condition,
                    "coarse",
                    experiment
                )
            )

            fine_path, fine, fine_meta = (
                load_capture(
                    directory,
                    condition,
                    "fine",
                    experiment
                )
            )

            frozen_files.extend([
                (
                    coarse_path,
                    coarse_meta["sha256"]
                ),
                (
                    fine_path,
                    fine_meta["sha256"]
                )
            ])

            metrics = audit_coarse(coarse)

            assert fine.dtype == np.int64

            assert fine.shape == (
                1,
                8,
                metrics["codec_frames"]
            )

            assert int(fine.min()) >= 0
            assert int(fine.max()) <= 1023

            mapped = map_to_fine(coarse)

            mismatches = count(
                mapped != fine[:, :2, :]
            )

            ident = (
                experiment + "/" + condition["id"]
            )

            row = {
                "source_experiment": experiment,
                "condition_id": condition["id"],
                "capture_id": ident,
                "seed": condition["seed"],
                "coarse_sha256":
                    coarse_meta["sha256"],
                "fine_sha256":
                    fine_meta["sha256"],
                **metrics,
                "fine_mapping_mismatches": mismatches,
                "fine_mapping_exact": mismatches == 0
            }

            results["conditions"].append(row)

            key = coarse_meta["sha256"]

            duplicates[key].append(ident)

            if key not in unique_rows:

                unique_rows[key] = row

            else:

                # Exact duplicate coarse sequences
                # must have identical range metrics.

                previous = unique_rows[key]

                for metric, value in metrics.items():

                    assert previous[metric] == value

            source_row["completed_captures"] += 1

            save("results.json", results)

            print(json.dumps({
                "capture": ident,
                "coarse_tokens":
                    row["coarse_tokens"],
                "invalid_codebook_tokens":
                    row["invalid_codebook_tokens"],
                "unexpected_tail_tokens":
                    row["unexpected_tail_tokens"],
                "fine_mapping_mismatches":
                    mismatches
            }), flush=True)

    rows = results["conditions"]

    assert len(rows) == 23

    all_summary = summarize(rows)

    assert all_summary["coarse_tokens"] == 28076

    unique = list(unique_rows.values())

    assert len(unique) == 19

    unique_summary = summarize(unique)

    assert unique_summary["coarse_tokens"] == 24150

    # Fine mapping is assessed across all captures,
    # because identical coarse sequences can have
    # different fine-stage generation conditions.

    unique_summary.pop("fine_mapping_mismatches")
    unique_summary.pop("fine_mapping_exact_captures")

    results["duplicate_groups"] = [
        {
            "coarse_sha256": key,
            "captures": identities,
            "count": len(identities)
        }
        for key, identities in duplicates.items()
        if len(identities) > 1
    ]

    for path, expected in frozen_files:

        assert digest(path) == expected

    assert digest(
        PARENT / "results.json"
    ) == EXPECTED_PARENT

    results["summary"] = {
        "source_experiments": len(SOURCES),
        "synthetic_checks_passed": sum(
            qualification["checks"].values()
        ),
        "all_captures": all_summary,
        "unique_coarse_arrays": unique_summary,
        "duplicate_captures": (
            len(rows) - len(unique)
        ),
        "local_source_receipts_verified": sum(
            row["local_receipt_verified"]
            for row in results["source_verification"]
        ),
        "by_experiment": {
            experiment: summarize([
                row for row in rows
                if row["source_experiment"] == experiment
            ])
            for experiment, _, _, _ in SOURCES
        }
    }

    results["all_original_inputs_unchanged"] = True

    results["elapsed_seconds"] = (
        time.monotonic() - started
    )

    results["status"] = "executed"

    results["limitations"] = (
        "Historical frozen captures only. "
        "Earlier uninstrumented generations "
        "and future conditions are not covered. "
        "Duplicate sequences and token positions "
        "are not independent observations. "
        "Absence of recorded invalid tokens would "
        "not disprove the qualified mask defect. "
        "No causal audio-quality conclusion."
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

    (OUT / "private-failure-traceback.txt").write_text(
        traceback.format_exc()
    )

    save("status.json", {
        "scientific_status": "failed"
    })

    results["status"] = "failed"
    results["failure_type"] = type(exc).__name__

    save("results.json", results)

    raise
