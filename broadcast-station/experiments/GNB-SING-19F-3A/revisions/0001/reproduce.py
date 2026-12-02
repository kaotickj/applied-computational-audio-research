import hashlib
import json
import pickletools
import re
import sys
import time
import traceback
import urllib.request
import zipfile

from collections import Counter
from pathlib import Path, PurePosixPath

OUT = Path.cwd()
HOME = Path.home()

EXP = "GNB-SING-19F-3A"

REPOSITORY = "jhuang448/LyricsAlignment-MTL"
REVISION = "dde51396875c65fd4fd4cc8f0c523fffec1002be"

BASE_URL = (
    "https://raw.githubusercontent.com/"
    + REPOSITORY + "/" + REVISION + "/"
)

SOURCES = {
    "LICENSE": (
        1069, "52ee0f284c95ab6f0b82c36a5e155845cb0a20df"
    ),
    "README.md": (
        5070, "80d118089e4154644e7d7711b3f09c6d292d2937"
    ),
    "model.py": (
        8103, "33669d6823ea84684f5888c73505f643230070e8"
    ),
    "utils.py": (
        15009, "f8274d0544610604b3c7d1d9f12658d0d88a8bfc"
    ),
    "wrapper.py": (
        5574, "1727822c1806726dfa5bf08fc97829f3e8ea6cd8"
    ),
    "test.py": (
        10680, "2db8095966196566a937d33840dc059c942e9887"
    ),
    "eval_bdr.py": (
        4283, "0bf067bc6b08d40b0aca038c84a93d820c3bbafb"
    ),
    "requirements.txt": (
        125, "d185e9a60f6bde30fd7a3ce8922ee73eb2fbdac6"
    ),
}

CHECKPOINTS = {
    "checkpoint_Baseline": (
        57289716, "f547d3e3b5968012e39411ce08552f989a4fa74f"
    ),
    "checkpoint_MTL": (
        68900020, "5fc7a6ec9ebae369229d215811451f3aa1d71b08"
    ),
    "checkpoint_BDR": (
        1858932, "d94b94d9bf90621d49d3be8feed1c0f3194611d0"
    ),
}

REFERENCES = [
    {
        "citation": (
            "Huang, J., Benetos, E., and Ewert, S. (2022). "
            "Improving Lyrics Alignment Through Joint Pitch Detection. "
            "ICASSP, pp. 451-455."
        ),
        "url": "https://arxiv.org/abs/2202.01646",
        "application": (
            "Joint phoneme recognition and pitch supervision."
        ),
    },
    {
        "citation": "Pinned author implementation",
        "url": "https://github.com/" + REPOSITORY + "/tree/" + REVISION,
        "application": (
            "Published baseline, multitask and boundary checkpoints."
        ),
    },
    {
        "citation": (
            "Meseguer-Brocal, Cohen-Hadria and Peeters (2020). "
            "Creating DALI, a Large Dataset of Synchronized "
            "Audio, Lyrics, and Notes."
        ),
        "url": "https://zenodo.org/records/2577915",
        "application": "Training corpus provenance and rights limitations.",
    },
]

PROTOCOL = {
    "experiment": EXP,
    "revision": 1,
    "repository": REPOSITORY,
    "upstream_revision": REVISION,
    "scope": "Private research acquisition and static inspection",
    "software_license": "MIT",
    "checkpoint_distribution": (
        "Author-published pretrained checkpoints with inference instructions"
    ),
    "training_corpus": "DALI v2",
    "training_corpus_rights": "Noncommercial research restrictions",
    "production_rights_qualified": False,
    "weight_redistribution_authorized": False,
    "checkpoint_identity": "Pinned size, Git blob SHA1 and computed SHA256",
    "nominal_sample_rate": 22050,
    "nominal_fft_size": 512,
    "nominal_mel_bands": 128,
    "nominal_frame_period_seconds": 768 / 22050,
    "nominal_clock_runtime_verified": False,
    "original_torch_dependency": "1.8.0",
    "safe_deserialization_qualified": False,
    "new_inference": False,
    "audio_read": False,
    "gpu_used": False,
    "production_changes": False,
    "references": REFERENCES,
    "ai_assistance": "ChatGPT",
}

RESULT = {
    "experiment": EXP,
    "revision": 1,
    "complete": False,
    "static_inspection_only": True,
    "new_inference": False,
    "model_loaded": False,
    "pickle_executed": False,
    "gpu_used": False,
    "production_changes": False,
    "checkpoints": [],
    "source_files": [],
    "references": REFERENCES,
    "ai_assistance": "ChatGPT",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(name, value):
    path = OUT / name
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )

    temporary.replace(path)


def identity(path, size, blob):
    require(path.is_file(), "Missing artifact")
    require(path.stat().st_size == size, "Artifact size mismatch")

    sha1 = hashlib.sha1()
    sha256 = hashlib.sha256()

    sha1.update(f"blob {size}\0".encode())

    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            sha1.update(chunk)
            sha256.update(chunk)

    require(
        sha1.hexdigest() == blob,
        "Upstream Git object identity mismatch",
    )

    return {
        "bytes": size,
        "git_blob": blob,
        "sha256": sha256.hexdigest(),
    }


def acquire(relative, destination, size, blob):
    destination.parent.mkdir(parents=True, exist_ok=True)

    require(
        not destination.exists(),
        "Unexpected existing destination",
    )

    temporary = destination.with_suffix(".part")

    request = urllib.request.Request(
        BASE_URL + relative,
        headers={"User-Agent": "AudioResearch-StaticQualification/1.0"},
    )

    total = 0

    with urllib.request.urlopen(request, timeout=60) as response:
        with temporary.open("xb") as output:
            while chunk := response.read(1024 * 1024):
                total += len(chunk)

                require(
                    total <= size,
                    "Remote artifact exceeded pinned size",
                )

                output.write(chunk)

    evidence = identity(temporary, size, blob)

    temporary.replace(destination)

    return destination, evidence


def local_candidates(name):
    # Targeted known model locations only.
    # No recursive filesystem inventory or weight-wide hashing.

    roots = (
        HOME / "Land of Misfit Models",
        Path("/srv/ai"),
    )

    seen = set()

    for root in roots:
        for folder in (
            root,
            root / "LyricsAlignment-MTL",
            root / "LyricsAlignment",
            root / "lyricsalignment-mtl",
            root / "jhuang448" / "LyricsAlignment-MTL",
        ):
            for candidate in (
                folder / name,
                folder / "checkpoints" / name,
            ):
                if candidate.is_file():
                    resolved = candidate.resolve()

                    if resolved not in seen:
                        seen.add(resolved)
                        yield resolved

    # Consult the previously documented inventory if its exact
    # dated file is available in an expected location.

    for directory in (
        HOME / "Downloads",
        HOME / "AgentShared/research",
    ):
        for inventory in directory.glob("*20261129T200935Z*"):
            if not inventory.is_file():
                continue

            if inventory.stat().st_size > 20 * 1024 * 1024:
                continue

            content = inventory.read_text(errors="replace")

            for match in re.finditer(
                r'"((?:[^"\\]|\\.)*)"', content
            ):
                try:
                    value = json.loads('"' + match.group(1) + '"')
                except ValueError:
                    continue

                if not value.startswith("/"):
                    continue

                candidate = Path(value)

                if candidate.name != name or not candidate.is_file():
                    continue

                resolved = candidate.resolve()

                if resolved not in seen:
                    seen.add(resolved)
                    yield resolved


def inspect_serialization(path):
    result = {
        "arbitrary_deserialization_performed": False,
        "safe_loader_qualified": False,
    }

    if not zipfile.is_zipfile(path):
        with path.open("rb") as f:
            header = f.read(32)

        result.update({
            "format": "non_zip_or_legacy",
            "header_hex": header.hex(),
            "static_pickle_metadata_complete": False,
            "disposition": (
                "Requires separately qualified legacy-format inspection"
            ),
        })

        return result

    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [member.filename for member in members]

        require(
            len(names) == len(set(names)),
            "Duplicate archive member",
        )

        for name in names:
            p = PurePosixPath(name)

            require(
                not p.is_absolute() and ".." not in p.parts,
                "Unsafe archive member path",
            )

        metadata = [
            member for member in members
            if PurePosixPath(member.filename).name == "data.pkl"
        ]

        result.update({
            "format": "zip",
            "archive_members": len(members),
            "archive_uncompressed_bytes": sum(
                member.file_size for member in members
            ),
            "encrypted_members": sum(
                bool(member.flag_bits & 1)
                for member in members
            ),
            "storage_members": sum(
                bool(re.search(r"/data/\d+$", name))
                for name in names
            ),
        })

        if len(metadata) != 1:
            result.update({
                "static_pickle_metadata_complete": False,
                "disposition": "Unrecognized metadata layout",
            })

            return result

        require(
            metadata[0].file_size <= 16 * 1024 * 1024,
            "Pickle metadata exceeded static inspection bound",
        )

        raw = archive.read(metadata[0])

        operations = Counter()
        globals_found = set()

        for opcode, argument, offset in pickletools.genops(raw):
            operations[opcode.name] += 1

            if opcode.name == "GLOBAL":
                globals_found.add(str(argument))

        result.update({
            "pickle_metadata_bytes": len(raw),
            "pickle_metadata_sha256": hashlib.sha256(raw).hexdigest(),
            "pickle_opcodes": dict(sorted(operations.items())),
            "explicit_globals": sorted(globals_found),
            "stack_global_count": operations["STACK_GLOBAL"],
            "reduce_count": operations["REDUCE"],
            "persistent_id_count": (
                operations["PERSID"] + operations["BINPERSID"]
            ),
            "static_pickle_metadata_complete": True,
            "disposition": (
                "Static metadata inspected; "
                "constrained extraction not yet qualified"
            ),
        })

    return result


def report():
    lines = [
        "# GNB-SING-19F-3A: Joint-pitch checkpoint static qualification",
        "",
        "Private research acquisition and static inspection.",
        "",
        f"Completed: {RESULT['complete']}",
        "",
        "| Checkpoint | Bytes | Serialization | Acquisition |",
        "|---|---:|---|---|",
    ]

    for row in RESULT["checkpoints"]:
        lines.append(
            f"| {row['checkpoint']} | {row['bytes']} | "
            f"{row['serialization']['format']} | "
            f"{row['acquisition']} |"
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "- Static inspection does not establish safe model loading.",
        "- No runtime qualification or acoustic inference was performed.",
        "- Native clocks and checkpoint architecture remain unverified at runtime.",
        "- No recognition, alignment or production readiness claim.",
        "- No authorization for unrestricted checkpoint redistribution.",
        "",
        "## References",
        "",
    ])

    for ref in REFERENCES:
        lines.append(
            f"- {ref['citation']} ({ref['url']}). "
            f"{ref['application']}"
        )

    lines.extend(["", "AI assistance: ChatGPT.", ""])

    (OUT / "report.md").write_text("\n".join(lines))


def main():
    started = time.monotonic()

    save("protocol.json", PROTOCOL)
    save("results.json", RESULT)
    save("status.json", {"scientific_status": "incomplete"})
    report()

    private_assets = {}

    try:
        print("=== PINNED SOURCE ACQUISITION ===")

        for name, (size, blob) in SOURCES.items():
            path, evidence = acquire(
                name,
                OUT / "private-upstream-source" / name,
                size,
                blob,
            )

            RESULT["source_files"].append({
                "name": name,
                **evidence,
            })

        license_text = (
            OUT / "private-upstream-source/LICENSE"
        ).read_text()

        readme = (
            OUT / "private-upstream-source/README.md"
        ).read_text()

        require("MIT License" in license_text, "License mismatch")

        require(
            "checkpoint_Baseline" in readme
            and "checkpoint_MTL" in readme
            and "checkpoint_BDR" in readme,
            "Author checkpoint instructions mismatch",
        )

        save("results.json", RESULT)

        print("=== CHECKPOINT STATIC INSPECTION ===")

        for name, (size, blob) in CHECKPOINTS.items():
            selected = None
            evidence = None
            disposition = None

            for candidate in local_candidates(name):
                if candidate.stat().st_size != size:
                    continue

                try:
                    evidence = identity(candidate, size, blob)
                except RuntimeError:
                    continue

                selected = candidate
                disposition = "existing_verified"
                break

            if selected is None:
                print("Acquiring pinned checkpoint:", name, flush=True)

                selected, evidence = acquire(
                    "checkpoints/" + name,
                    OUT / "private-checkpoints" / name,
                    size,
                    blob,
                )

                disposition = "downloaded_verified"
            else:
                print("Reusing existing checkpoint:", name, flush=True)

            private_assets[name] = {
                "path": str(selected),
                **evidence,
            }

            save("private-asset-index.json", private_assets)

            inspection = inspect_serialization(selected)

            row = {
                "checkpoint": name,
                **evidence,
                "acquisition": disposition,
                "serialization": inspection,
            }

            RESULT["checkpoints"].append(row)

            save("results.json", RESULT)
            report()

            print(json.dumps(row, indent=2), flush=True)

        RESULT.update({
            "complete": True,
            "source_identity_verified": True,
            "all_checkpoint_identities_verified": True,
            "checkpoint_count": len(RESULT["checkpoints"]),
            "checkpoint_bytes": sum(
                row["bytes"] for row in RESULT["checkpoints"]
            ),
            "downloaded_checkpoint_bytes": sum(
                row["bytes"] for row in RESULT["checkpoints"]
                if row["acquisition"] == "downloaded_verified"
            ),
            "private_asset_index_sha256": hashlib.sha256(
                (OUT / "private-asset-index.json").read_bytes()
            ).hexdigest(),
            "elapsed_seconds": time.monotonic() - started,
            "constrained_loader_qualified": False,
            "runtime_qualified": False,
            "next_gate": "Constrained checkpoint tensor extraction",
        })

        save("results.json", RESULT)
        save("status.json", {"scientific_status": "executed"})
        report()

        print("=== STATIC QUALIFICATION COMPLETE ===")
        print(json.dumps(RESULT, indent=2))

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)
        save("status.json", {"scientific_status": "failed"})

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        report()
        raise


if __name__ == "__main__":
    main()
