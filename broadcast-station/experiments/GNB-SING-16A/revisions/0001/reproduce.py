import hashlib
import json
import os
import re
import time
import traceback
import urllib.request

from pathlib import Path
from urllib.parse import quote

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

HF = "https://huggingface.co"

DATASET = "guey-khala-mari/NUS-48E"

MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"

REPORT = {
    "experiment": "GNB-SING-16A",
    "revision": 1,
    "complete": False,
    "metadata_only": True,
    "audio_downloaded": False,
    "weights_downloaded": False,
    "new_inference": False,
    "packages_installed": False,
    "license_accepted_on_owner_behalf": False,
    "production_changes": False,
    "ai_assistance": "ChatGPT"
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text())

def save(name, data):
    path = OUT/name
    temp = path.with_name(path.name+".tmp")

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
            allow_nan=False
        )+"\n"
    )

    temp.replace(path)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def fetch(url, maximum=2_000_000):
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent":
                "AppliedComputationalAudioResearch/1.0"
        }
    )

    with urllib.request.urlopen(
        request, timeout=60
    ) as response:
        data = response.read(maximum+1)

    require(
        len(data) <= maximum,
        "Metadata response exceeds permitted size"
    )

    return data

def api(kind, repository):
    raw = fetch(
        f"{HF}/api/{kind}/{repository}"
        "?blobs=true"
    )

    info = json.loads(raw)

    require(
        re.fullmatch(
            r"[0-9a-f]{40}", info["sha"]
        ),
        "Repository revision not established"
    )

    return info

def small_file(
    kind,
    repository,
    revision,
    filename
):
    prefix = (
        "/datasets"
        if kind == "datasets"
        else ""
    )

    return fetch(
        f"{HF}{prefix}/{repository}"
        f"/resolve/{revision}/"
        +quote(filename, safe="/"),
        maximum=500_000
    )

def parent_gate():
    for job, commit in (
        (
            "GNB-SING-15C--1",
            "e14a597d9d3f68ebd185269c919ea8f8720173d0"
        ),
        (
            "GNB-SING-15C-REPORT--1",
            "e04ab835846eed733d1b6bd32edb9bc3b40e35c6"
        )
    ):
        receipt = read(
            ROOT/"experiment-journals"
            /("broadcast-station--"+job)
            /"finalization.json"
        )

        require(
            receipt["commit"] == commit
            and receipt["academic"] == "verified"
            and receipt["outcome"] == "executed",
            "Previous research checkpoint unverified"
        )

def inventory(info):
    rows = []

    for item in info.get("siblings", []):
        rows.append({
            "filename": item["rfilename"],
            "bytes": item.get("size"),
            "blob_id": item.get("blobId"),
            "lfs_sha256":
                (item.get("lfs") or {}).get("sha256")
        })

    return rows

def qualify_dataset():
    info = api("datasets", DATASET)

    revision = info["sha"]

    files = inventory(info)

    names = {
        row["filename"] for row in files
    }

    require(
        bool(files),
        "Dataset inventory unavailable"
    )

    sung = sorted(
        name for name in names
        if name.startswith("corpus/")
        and "/sing/" in name.lower()
        and name.lower().endswith(".wav")
    )

    pairs = []

    for audio in sung:
        annotation = audio.rsplit(".", 1)[0]+".txt"

        if annotation in names:
            pairs.append({
                "audio": audio,
                "annotation": annotation
            })

    metadata = []

    for name in (
        "README.md",
        "LICENSE",
        "corpus/README.txt"
    ):
        if name not in names:
            continue

        raw = small_file(
            "datasets",
            DATASET,
            revision,
            name
        )

        destination = (
            OUT/("private-dataset-"
                 +name.replace("/", "-"))
        )

        destination.write_bytes(raw)

        metadata.append({
            "filename": name,
            "bytes": len(raw),
            "sha256": digest(raw)
        })

        if name == "corpus/README.txt":
            print(
                "\n=== CORPUS ORIGINAL README ===",
                flush=True
            )

            print(
                raw.decode("utf-8", errors="replace"),
                flush=True
            )

    save(
        "private-dataset-inventory.json",
        files
    )

    save(
        "private-candidate-pairs.json",
        pairs
    )

    card = info.get("cardData") or {}

    return {
        "repository": DATASET,
        "revision": revision,
        "official_distribution":
            "https://drive.google.com/drive/folders/"
            "12pP9uUl0HTVANU3IPLnumTJiRjPtVUMx",
        "mirror_license_metadata":
            card.get("license"),
        "original_readme_retrieved":
            any(
                row["filename"] == "corpus/README.txt"
                for row in metadata
            ),
        "metadata_files": metadata,
        "indexed_files": len(files),
        "sung_audio_candidates": len(sung),
        "paired_annotation_candidates": len(pairs),
        "annotation_contents_accessed": False,
        "mirror_redistribution_authority_verified":
            False,
        "acquisition_authorized_by_this_check":
            False,
        "upstream_benchmark_exposure": True,
        "pristine_holdout": False,
        "intended_use":
            "Natural acoustic development benchmark",
        "known_clock_issue":
            "ADIZ_09 requires independent clock audit"
    }

def qualify_model():
    info = api("models", MODEL)

    revision = info["sha"]

    files = inventory(info)

    names = {
        row["filename"] for row in files
    }

    metadata = {}

    configs = {}

    for name in (
        "README.md",
        "LICENSE",
        "config.json",
        "vocab.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "special_tokens_map.json"
    ):
        if name not in names:
            continue

        raw = small_file(
            "models",
            MODEL,
            revision,
            name
        )

        (
            OUT/("private-model-"+name)
        ).write_bytes(raw)

        metadata[name] = {
            "bytes": len(raw),
            "sha256": digest(raw)
        }

        if name.endswith(".json"):
            configs[name] = json.loads(raw)

    require(
        "config.json" in configs
        and "vocab.json" in configs
        and "preprocessor_config.json" in configs,
        "Required model metadata missing"
    )

    config = configs["config.json"]
    vocab = configs["vocab.json"]
    preprocessor = configs["preprocessor_config.json"]

    require(
        config.get("model_type") == "wav2vec2",
        "Unexpected acoustic architecture"
    )

    require(
        preprocessor.get("sampling_rate") == 16000,
        "Unexpected model sample rate"
    )

    require(
        all(
            isinstance(value, int)
            for value in vocab.values()
        ),
        "Invalid vocabulary identities"
    )

    require(
        len(set(vocab.values())) == len(vocab),
        "Duplicate phonetic token identities"
    )

    # Targeted cache lookup only.
    # No general model inventory or filesystem scan.

    cache = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            os.environ.get(
                "HUGGINGFACE_HUB_CACHE",
                str(
                    Path(
                        os.environ.get(
                            "HF_HOME",
                            str(Path.home()/".cache/huggingface")
                        )
                    )/"hub"
                )
            )
        )
    )

    snapshot = (
        cache
        /"models--facebook--wav2vec2-lv-60-espeak-cv-ft"
        /"snapshots"
        /revision
    )

    weights = [
        row for row in files
        if row["filename"].endswith(
            (".safetensors", ".bin")
        )
    ]

    cache_matches = []

    for entry in weights:
        path = snapshot/entry["filename"]

        if path.is_file():
            cache_matches.append({
                "filename": entry["filename"],
                "bytes": path.stat().st_size,
                "hash_verified": False
            })

    save(
        "private-model-inventory.json",
        files
    )

    card = info.get("cardData") or {}

    stride = 1

    for value in config.get("conv_stride", []):
        stride *= value

    return {
        "repository": MODEL,
        "revision": revision,
        "license_metadata":
            card.get("license"),
        "architecture":
            config.get("architectures"),
        "sample_rate": 16000,
        "vocabulary_size": len(vocab),
        "configured_vocabulary_size":
            config.get("vocab_size"),
        "nominal_frame_stride_samples":
            stride,
        "nominal_frame_stride_ms":
            1000*stride/16000,
        "metadata_files": metadata,
        "weight_candidates": weights,
        "targeted_cache_matches":
            cache_matches,
        "cache_lookup_exhaustive": False,
        "weight_identity_verified": False,
        "runtime_qualified": False,
        "arpabet_to_ipa_mapping_qualified": False,
        "model_training_domain": "Speech",
        "singing_accuracy_established": False
    }

def main():
    started = time.perf_counter()

    save("results.json", REPORT)

    parent_gate()

    dataset = qualify_dataset()

    REPORT["dataset"] = dataset

    save("results.json", REPORT)

    model = qualify_model()

    REPORT.update({
        "complete": True,
        "alternate_model": model,
        "elapsed_seconds":
            time.perf_counter()-started,
        "acquisition_disposition":
            "pending_rights_and_resource_qualification",
        "next_step": [
            "Review original corpus usage terms.",
            "Acquire a bounded natural singing pilot from an authorized source.",
            "Qualify exact IPA token mapping and acoustic frontend.",
            "Compare frozen SOFA and independent phonetic CTC evidence."
        ],
        "limitations": [
            "Mirror provenance not independently established.",
            "No pristine independent natural holdout established.",
            "Metadata checks are not runtime qualification.",
            "Nominal frame stride does not establish boundary clock accuracy.",
            "Targeted cache lookup does not prove model absence."
        ]
    })

    save("results.json", REPORT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== SOURCE QUALIFICATION RESULTS ===")

    print(
        json.dumps(REPORT, indent=2),
        flush=True
    )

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
