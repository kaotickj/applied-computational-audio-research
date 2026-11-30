import fcntl
import hashlib
import json
import os
import shutil
import time
import traceback
import urllib.request

from pathlib import Path

HOME = Path.home()
OUT = Path.cwd()

REPOSITORY = "facebook/wav2vec2-lv-60-espeak-cv-ft"
REVISION = "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"

STORE = HOME/"Land of Misfit Models"
MODEL = STORE/"wav2vec2-lv-60-espeak-cv-ft"/REVISION

PARENT = (
    HOME/"AgentShared/research"
    /"gnb-sing-16a-r1-fb0FCYQ5"
)

FILES = {
    "README.md": (
        3035,
        "81a55816a87034bcf0828d6181fa88abad32a0cbfcebc2ebc8b336664b69ba60"
    ),
    "config.json": (
        1856,
        "4609fb49b7e1d28aecb2840da1926c40bd915bc6f1120a940afacf7159bbfb13"
    ),
    "preprocessor_config.json": (
        212,
        "a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335"
    ),
    "special_tokens_map.json": (
        85,
        "bb7068de1150661a10b55f9e4b12a0e77af8bf91f5e45e1b58afaf1d0e17f675"
    ),
    "tokenizer_config.json": (
        321,
        "1273ec458332cc55226ec596904bae811420755ace7e5d69462b61c4f480b457"
    ),
    "vocab.json": (
        4637,
        "d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0"
    ),
    "pytorch_model.bin": (
        1263535127,
        "3173bde9e9ce490fa0f989e413c42f25bc1820c020adc1e6b9b87025b3cfcc5e"
    )
}

RESULT = {
    "experiment": "GNB-SING-16B-1",
    "revision": 1,
    "complete": False,
    "repository": REPOSITORY,
    "model_revision": REVISION,
    "license_metadata": "apache-2.0",
    "preferred_storage_used": False,
    "weight_identity_verified": False,
    "runtime_qualified": False,
    "new_inference": False,
    "model_loaded": False,
    "packages_installed": False,
    "audio_acquired": False,
    "production_changes": False,
    "files": [],
    "ai_assistance": "ChatGPT"
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def save(name, data):
    path = OUT/name
    temporary = path.with_suffix(path.suffix+".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False)+"\n"
    )

    temporary.replace(path)

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(
            handle, "sha256"
        ).hexdigest()

def verify(path, size, expected):
    require(path.is_file(), "Asset missing")
    require(path.stat().st_size == size, "Asset size mismatch")

    observed = digest(path)

    require(observed == expected, "Asset checksum mismatch")

    return observed

def acquire(name, size, expected):
    path = MODEL/name

    if path.exists() or path.is_symlink():
        observed = verify(path, size, expected)
        disposition = "existing_verified"

    else:
        staged = PARENT/("private-model-"+name)
        temporary = MODEL/("."+name+".partial")

        require(
            not temporary.exists(),
            "Existing partial transfer requires recovery review"
        )

        if staged.is_file():
            verify(staged, size, expected)

            with temporary.open("xb") as output:
                output.write(staged.read_bytes())
                output.flush()
                os.fsync(output.fileno())

            disposition = "reused_verified_metadata"

        else:
            request = urllib.request.Request(
                f"https://huggingface.co/{REPOSITORY}"
                f"/resolve/{REVISION}/{name}",
                headers={
                    "User-Agent":
                        "AppliedComputationalAudioResearch/1.0"
                }
            )

            count = 0
            last = 0
            sha = hashlib.sha256()

            print(
                f"Acquiring {name}: {size:,} bytes",
                flush=True
            )

            with urllib.request.urlopen(
                request, timeout=120
            ) as response, temporary.open("xb") as output:

                while True:
                    chunk = response.read(1024*1024)

                    if not chunk:
                        break

                    count += len(chunk)

                    require(
                        count <= size,
                        "Transfer exceeds expected size"
                    )

                    output.write(chunk)
                    sha.update(chunk)

                    if count-last >= 64*1024*1024:
                        print(
                            f"{name}: {count/size:.1%}",
                            flush=True
                        )
                        last = count

                output.flush()
                os.fsync(output.fileno())

            require(count == size, "Incomplete transfer")
            require(
                sha.hexdigest() == expected,
                "Download hash mismatch"
            )

            disposition = "downloaded_verified"

        verify(temporary, size, expected)

        os.link(temporary, path)
        temporary.unlink()

        observed = verify(path, size, expected)

    RESULT["files"].append({
        "filename": name,
        "bytes": size,
        "sha256": observed,
        "disposition": disposition
    })

    save("results.json", RESULT)

    print(name, "VERIFIED", flush=True)

def main():
    started = time.monotonic()

    save("results.json", RESULT)

    require(
        STORE.is_dir(),
        "Preferred model store unavailable"
    )

    require(
        MODEL.resolve().is_relative_to(STORE.resolve()),
        "Destination escaped preferred model storage"
    )

    MODEL.mkdir(parents=True, exist_ok=True)

    RESULT["preferred_storage_used"] = True

    save("private-storage.json", {
        "destination": str(MODEL),
        "resolved_destination": str(MODEL.resolve())
    })

    print("Model destination:", MODEL, flush=True)

    with (MODEL/".acquisition.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        needed = sum(
            size for name, (size, _) in FILES.items()
            if not (MODEL/name).exists()
        )

        require(
            shutil.disk_usage(MODEL).free >= needed,
            "Insufficient model-store capacity"
        )

        url = (
            "https://huggingface.co/api/models/"
            f"{REPOSITORY}/revision/{REVISION}?blobs=true"
        )

        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read(2_000_001)

        require(
            len(raw) <= 2_000_000,
            "Metadata response too large"
        )

        metadata = json.loads(raw)

        require(metadata["sha"] == REVISION, "Revision mismatch")

        require(
            metadata.get("cardData", {}).get("license")
            == "apache-2.0",
            "License metadata changed"
        )

        save("private-upstream-metadata.json", metadata)

        for name, (size, expected) in FILES.items():
            acquire(name, size, expected)

        config = json.loads(
            (MODEL/"config.json").read_text()
        )

        vocab = json.loads(
            (MODEL/"vocab.json").read_text()
        )

        processor = json.loads(
            (MODEL/"preprocessor_config.json").read_text()
        )

        require(
            config["model_type"] == "wav2vec2",
            "Model architecture mismatch"
        )

        require(
            config["vocab_size"] == 392,
            "Configured vocabulary mismatch"
        )

        require(len(vocab) == 392, "Vocabulary count mismatch")

        require(
            len(set(vocab.values())) == 392,
            "Duplicate token IDs"
        )

        require(
            processor["sampling_rate"] == 16000,
            "Sample rate mismatch"
        )

        stride = 1

        for value in config["conv_stride"]:
            stride *= value

        require(stride == 320, "Frame stride mismatch")

        RESULT.update({
            "complete": True,
            "weight_identity_verified": True,
            "vocabulary_size": len(vocab),
            "sample_rate": 16000,
            "nominal_frame_stride_samples": stride,
            "nominal_frame_stride_ms": 20.0,
            "elapsed_seconds": time.monotonic()-started,
            "next_step":
                "Runtime, phonetic mapping and frame-clock qualification"
        })

        save("results.json", RESULT)

        save("status.json", {
            "scientific_status": "executed"
        })

        print("\n=== MODEL ACQUISITION VERIFIED ===")
        print(json.dumps(RESULT, indent=2))

if __name__ == "__main__":
    try:
        main()

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT/"private-error.log").write_text(
            traceback.format_exc()
        )

        raise
