import hashlib
import json
import os
import shutil
import stat
import time
import traceback
import urllib.request
import zipfile

from pathlib import Path, PurePosixPath

OUT = Path.cwd()
HOME = Path.home()
ROOT = HOME / "AgentShared/research"
ASSETS = ROOT / "nus-autolyrixalign-assets"

EXPECTED_SIZE = 3926853316
EXPECTED_MD5 = "653d797b5dc7855bd3bd008a6d577b97"
FILE_ID = "1zJdhPr9SzTVRXIaiZ7eF_QKN0PT2sbIW"

REFERENCES = [
    {
        "citation": (
            "Gupta, C., Yılmaz, E., and Li, H. (2020). "
            "Automatic Lyrics Alignment and Transcription in "
            "Polyphonic Music: Does Background Music Help?"
        ),
        "url": "https://doi.org/10.1109/ICASSP40776.2020.9054567",
    },
    {
        "citation": "Original author distribution",
        "url": (
            "https://github.com/chitralekha18/AutoLyrixAlign/tree/"
            "5fe4b9c5df9c73bfb8d41c50466b83e62cc5889d"
        ),
    },
    {
        "citation": "gazugafan (2021), historical archive metadata",
        "url": (
            "https://github.com/gazugafan/AutoLyrixAlignService/blob/"
            "45c8ebe41c9b80131aaeaae7dc9b2ca265569f80/dependencies.js"
        ),
    },
]

PROTOCOL = {
    "experiment": "GNB-NUS-01",
    "revision": 1,
    "scope": "Owner-authorized acquisition and static ZIP inspection",
    "author_file_id": FILE_ID,
    "historical_archive_bytes": EXPECTED_SIZE,
    "historical_md5": EXPECTED_MD5,
    "full_extraction": False,
    "container_execution": False,
    "installation": False,
    "new_inference": False,
    "production_changes": False,
    "references": REFERENCES,
    "ai_assistance": "ChatGPT",
}

RESULT = {
    "experiment": "GNB-NUS-01",
    "revision": 1,
    "complete": False,
    "downloaded_bytes": 0,
    "new_inference": False,
    "container_executed": False,
    "archive_extracted": False,
    "production_changes": False,
    "runtime_qualified": False,
    "references": REFERENCES,
    "ai_assistance": "ChatGPT",
}


def save(name, value):
    path = OUT / name
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def existing_archive():
    supplied = os.environ.get("NUS_ARCHIVE")

    if supplied:
        path = Path(supplied).expanduser()
        require(path.is_file(), "Specified archive unavailable")
        return path

    roots = [
        ASSETS,
        HOME / "Downloads",
        HOME / "Land of Misfit Models",
        Path("/srv/ai"),
        ROOT,
    ]

    # Target known filenames and directories only.
    for root in roots:
        for path in (
            root / "NUSAutoLyrixAlign.zip",
            root / "AutoLyrixAlign/NUSAutoLyrixAlign.zip",
            root / "AutoLyrixAlignService/NUSAutoLyrixAlign.zip",
        ):
            if path.is_file():
                return path

        if (root / "NUSAutoLyrixAlign").is_dir():
            raise RuntimeError(
                "Existing extracted package located; "
                "inspect that package instead of downloading again"
            )

    # Consult previously recorded inventories, not a new scan.
    for directory in (HOME / "Downloads", ROOT):
        for inventory in directory.glob("*20261129T200935Z*"):
            if not inventory.is_file():
                continue

            if inventory.stat().st_size > 20 * 1024 * 1024:
                continue

            text = inventory.read_text(errors="replace")

            if "nusautolyrixalign" in text.casefold():
                raise RuntimeError(
                    "Existing inventory mentions AutoLyrixAlign; "
                    "resolve recorded location before acquisition"
                )

    return None


def hash_existing(path):
    require(
        path.stat().st_size == EXPECTED_SIZE,
        "Existing archive differs from historical size",
    )

    md5 = hashlib.md5()
    sha = hashlib.sha256()

    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            md5.update(chunk)
            sha.update(chunk)

    return md5.hexdigest(), sha.hexdigest()


def acquire():
    ASSETS.mkdir(parents=True, exist_ok=True)

    destination = ASSETS / "NUSAutoLyrixAlign.zip"
    partial = ASSETS / "NUSAutoLyrixAlign.zip.part"

    require(
        not partial.exists(),
        "Previous partial download exists; recover before retrying",
    )

    require(
        shutil.disk_usage(ASSETS).free > EXPECTED_SIZE + 1024**3,
        "Insufficient storage for bounded acquisition",
    )

    url = (
        "https://drive.usercontent.google.com/download"
        f"?id={FILE_ID}&export=download&confirm=t"
    )

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    md5 = hashlib.md5()
    sha = hashlib.sha256()
    total = 0
    last_progress = 0

    print("Acquiring original author archive once.", flush=True)

    with urllib.request.urlopen(request, timeout=90) as response:
        length = response.headers.get("Content-Length")

        if length:
            require(
                int(length) == EXPECTED_SIZE,
                "Remote content length differs from historical size",
            )

        first = response.read(4 * 1024 * 1024)

        require(
            first.startswith(b"PK\x03\x04"),
            "Google Drive did not return a ZIP archive",
        )

        with partial.open("xb") as output:
            chunk = first

            while chunk:
                require(
                    total + len(chunk) <= EXPECTED_SIZE,
                    "Acquisition exceeded authorized byte limit",
                )

                output.write(chunk)
                md5.update(chunk)
                sha.update(chunk)

                total += len(chunk)
                RESULT["downloaded_bytes"] = total

                if total - last_progress >= 256 * 1024**2:
                    print(
                        f"Acquired {total / 1024**3:.2f} GiB",
                        flush=True,
                    )
                    last_progress = total

                chunk = response.read(4 * 1024 * 1024)

    require(total == EXPECTED_SIZE, "Incomplete archive")

    require(
        md5.hexdigest() == EXPECTED_MD5,
        "Historical archive MD5 mismatch; partial preserved",
    )

    require(not destination.exists(), "Destination already exists")

    partial.rename(destination)

    return destination, md5.hexdigest(), sha.hexdigest()


def inspect(path):
    require(zipfile.is_zipfile(path), "Invalid ZIP directory")

    inventory = []
    selected_text = []
    containers = []
    names = set()

    unsafe_paths = 0
    duplicate_names = 0
    symlinks = 0
    encrypted = 0
    total_uncompressed = 0

    text_names = {
        "readme",
        "readme.txt",
        "readme.md",
        "license",
        "license.txt",
        "copying",
        "runalignment.sh",
        "run_align.sh",
        "preprocessing.py",
        "convertctmtofiles.py",
        "cmd.sh",
        "path.sh",
    }

    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()

        for member in members:
            name = member.filename
            normalized = PurePosixPath(name)
            base = normalized.name.casefold()
            mode = member.external_attr >> 16

            unsafe_paths += int(
                normalized.is_absolute()
                or ".." in normalized.parts
                or "\\" in name
            )

            duplicate_names += int(name in names)
            names.add(name)

            symlinks += int(stat.S_ISLNK(mode))
            encrypted += int(bool(member.flag_bits & 1))
            total_uncompressed += member.file_size

            inventory.append({
                "name": name,
                "bytes": member.file_size,
                "compressed_bytes": member.compress_size,
                "crc32": f"{member.CRC:08x}",
                "mode": mode,
            })

            if base.endswith((".simg", ".sif", ".img")):
                with archive.open(member) as f:
                    header = f.read(4096)

                containers.append({
                    "name": name,
                    "bytes": member.file_size,
                    "header_hex": header[:64].hex(),
                    "squashfs_magic_offset": header.find(b"hsqs"),
                    "sif_magic_offset": header.find(b"SIF_MAGIC"),
                })

            if (
                base in text_names
                and not stat.S_ISLNK(mode)
                and member.file_size <= 128 * 1024
                and len(selected_text) < 20
            ):
                raw = archive.read(member)

                selected_text.append({
                    "name": name,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "text": raw.decode("utf-8", errors="replace"),
                })

    save("private-zip-inventory.json", inventory)
    save("private-source-inspection.json", selected_text)

    return {
        "archive_members": len(inventory),
        "uncompressed_bytes": total_uncompressed,
        "unsafe_paths": unsafe_paths,
        "duplicate_names": duplicate_names,
        "symlink_members": symlinks,
        "encrypted_members": encrypted,
        "containers": containers,
        "inspected_text_files": [
            {
                "name": row["name"],
                "sha256": row["sha256"],
            }
            for row in selected_text
        ],
        "full_archive_crc_validation": False,
        "extraction_safety_qualified": False,
        "runtime_qualified": False,
    }


def report():
    lines = [
        "# GNB-NUS-01: AutoLyrixAlign static qualification",
        "",
        f"Complete: {RESULT['complete']}",
        "",
        f"Archive bytes: {RESULT.get('archive_bytes')}",
        f"Downloaded bytes: {RESULT['downloaded_bytes']}",
        f"Archive SHA256: {RESULT.get('archive_sha256')}",
        "",
        "No extraction, container execution or inference.",
        "Historical MD5 is not independent authentication.",
        "Runtime compatibility and deployment remain unqualified.",
        "",
        "## References",
    ]

    for reference in REFERENCES:
        lines.append(
            f"- {reference['citation']} ({reference['url']})"
        )

    lines.append("\nAI assistance: ChatGPT.\n")

    (OUT / "report.md").write_text("\n".join(lines))


def main():
    started = time.monotonic()

    save("protocol.json", PROTOCOL)
    save("status.json", {"scientific_status": "incomplete"})
    save("results.json", RESULT)
    report()

    try:
        archive = existing_archive()

        if archive is not None:
            print("Reusing existing archive.", flush=True)
            md5, sha = hash_existing(archive)
            disposition = "existing"
        else:
            archive, md5, sha = acquire()
            disposition = "downloaded"

        require(
            md5 == EXPECTED_MD5,
            "Historical archive identity mismatch",
        )

        RESULT.update({
            "archive_bytes": archive.stat().st_size,
            "archive_md5": md5,
            "archive_sha256": sha,
            "historical_identity_matches": True,
            "acquisition": disposition,
        })

        save("private-asset-index.json", {
            "archive": str(archive),
            "sha256": sha,
        })

        save("results.json", RESULT)

        print("=== STATIC ARCHIVE INSPECTION ===", flush=True)

        RESULT.update(inspect(archive))

        RESULT["complete"] = True
        RESULT["elapsed_seconds"] = time.monotonic() - started

        save("results.json", RESULT)
        save("status.json", {"scientific_status": "executed"})
        report()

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
