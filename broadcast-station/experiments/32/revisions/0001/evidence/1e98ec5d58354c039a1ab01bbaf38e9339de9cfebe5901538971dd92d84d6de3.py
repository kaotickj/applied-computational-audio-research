#!/usr/bin/env python3

import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import time
import urllib.request
import wave

from collections import defaultdict
from pathlib import Path

ROOT = Path.home() / "instrumental-validation-exp32"

ORIGINALS = ROOT / "originals"
PREPARED = ROOT / "prepared"
PRIVATE = ROOT / "provenance"
BLIND = ROOT / "blind"

BASE = "https://data.labs.loc.gov/jukebox/"

SEED = 320026
INSTRUMENTALS = 60
VOCALS = 20

for directory in (
    ROOT, ORIGINALS, PREPARED, PRIVATE, BLIND
):
    directory.mkdir(parents=True, exist_ok=True)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False)
    )
    temporary.replace(path)


def download(url, destination, limit=100_000_000):
    if destination.exists():
        return

    temporary = destination.with_suffix(".partial")

    for attempt in range(3):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent":
                        "PBS-Instrumental-Research/1.0"
                }
            )

            total = 0
            deadline = time.monotonic() + 180

            with urllib.request.urlopen(
                request, timeout=30
            ) as response, temporary.open("wb") as out:

                while True:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Download deadline")

                    chunk = response.read(1024 * 256)

                    if not chunk:
                        break

                    total += len(chunk)

                    if total > limit:
                        raise ValueError("Download too large")

                    out.write(chunk)

            if total == 0:
                raise ValueError("Empty download")

            temporary.replace(destination)
            time.sleep(1)
            return

        except Exception as exc:
            temporary.unlink(missing_ok=True)

            print(
                f"Download attempt {attempt + 1}: {exc}"
            )

            if attempt == 2:
                raise

            time.sleep(5 * (attempt + 1))


def values(value):
    if isinstance(value, list):
        return [str(v) for v in value]

    return [str(value)] if value else []


def normalized_title(title):
    return re.sub(
        r"[^a-z0-9]+", " ", title.casefold()
    ).strip()


def select_diverse(pool, count, rng):
    buckets = defaultdict(list)

    for item in pool:
        buckets[item["genre"]].append(item)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    output = []
    seen_titles = set()
    seen_matrices = set()

    while len(output) < count:
        progress = False

        genres = sorted(buckets)
        rng.shuffle(genres)

        for genre in genres:
            while buckets[genre]:
                item = buckets[genre].pop()

                title = normalized_title(item["title"])
                matrix = item["matrix"]

                if title in seen_titles:
                    continue

                if matrix and matrix in seen_matrices:
                    continue

                seen_titles.add(title)

                if matrix:
                    seen_matrices.add(matrix)

                output.append(item)
                progress = True
                break

            if len(output) == count:
                break

        if not progress:
            raise RuntimeError(
                "Insufficient unique recordings"
            )

    return output


def build_plan():
    plan_path = PRIVATE / "selection-plan.json"

    if plan_path.exists():
        return json.loads(plan_path.read_text())

    metadata_path = PRIVATE / "loc-metadata.json"
    manifest_path = PRIVATE / "loc-manifest.json"

    print("Downloading Library of Congress metadata")

    download(BASE + "metadata.json", metadata_path)
    download(BASE + "manifest.json", manifest_path)

    metadata = json.loads(metadata_path.read_text())
    manifest = json.loads(manifest_path.read_text())

    files = [
        dict(zip(manifest["cols"], row))
        for row in manifest["rows"]
    ]

    file_lookup = {
        str(row["item_id"]): row
        for row in files
    }

    pools = {
        "instrumental": [],
        "vocal": []
    }

    for row in metadata:
        item_id = str(row.get("Id", ""))

        if item_id not in file_lookup:
            continue

        subjects = {
            s.strip().casefold()
            for s in values(row.get("Subjects"))
        }

        if (
            "instrumental" in subjects
            and "vocal" not in subjects
        ):
            label = "instrumental"

        elif (
            "vocal" in subjects
            and "instrumental" not in subjects
        ):
            label = "vocal"

        else:
            continue

        # Use the documented pre-1923 dataset.
        date = str(row.get("Date", ""))

        years = re.findall(
            r"\b(?:18|19)\d{2}\b", date
        )

        if not years or max(map(int, years)) > 1922:
            continue

        file_record = file_lookup[item_id]
        key = file_record.get("object_key")

        if not key:
            continue

        url = str(key)

        if not url.startswith("https://"):
            url = "https://" + url

        genres = values(row.get("Genre"))
        title = str(row.get("Title", item_id))

        pools[label].append({
            "item_id": item_id,
            "title": title,
            "date": date,
            "genre": genres[0] if genres else "Unknown",
            "genres": genres,
            "matrix": str(
                row.get("Recording_matrix_number") or ""
            ),
            "catalog_label": label,
            "download_url": url,
            "source_url": row.get("Url"),
            "rights": row.get("Rights"),
            "rights_basis":
                "LOC National Jukebox 1900-1922 dataset",
            "dataset_url": BASE,
            "catalog_metadata": row,
            "archive_file_manifest": file_record
        })

    rng = random.Random(SEED)

    selected = select_diverse(
        pools["instrumental"], INSTRUMENTALS, rng
    )

    selected += select_diverse(
        pools["vocal"], VOCALS, rng
    )

    rng.shuffle(selected)

    for i, row in enumerate(selected, 1):
        row["id"] = f"R{i:03d}"

    save_json(plan_path, selected)

    return selected


def prepare_audio(source, destination, rate, channels):
    subprocess.run([
        "timeout", "-k", "5s", "120s",
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", str(source),
        "-map", "0:a:0",
        "-map_metadata", "-1",
        "-map_chapters", "-1",
        "-vn", "-sn", "-dn",
        "-ar", str(rate),
        "-ac", str(channels),
        "-c:a", "pcm_s16le",
        "-fflags", "+bitexact",
        "-flags:a", "+bitexact",
        "-y", str(destination)
    ], check=True)


def wav_details(path):
    with wave.open(str(path), "rb") as f:
        return {
            "duration": f.getnframes() / f.getframerate(),
            "sample_rate": f.getframerate(),
            "channels": f.getnchannels(),
            "sample_width": f.getsampwidth(),
            "pcm_sha256": hashlib.sha256(
                f.readframes(f.getnframes())
            ).hexdigest()
        }


def acquire():
    plan = build_plan()

    results = []
    pcm_hashes = set()

    for n, row in enumerate(plan, 1):
        rid = row["id"]

        print(
            f"\n[{n}/{len(plan)}] "
            f"{rid}: {row['title']}"
        )

        source = ORIGINALS / f"{rid}.mp3"
        mono = PREPARED / f"{rid}.wav"
        stereo = PREPARED / f"{rid}-stereo.wav"

        record = dict(row)

        try:
            download(row["download_url"], source)

            # Full song, ASR-compatible audio.
            prepare_audio(source, mono, 16000, 1)

            # Separation-compatible input.
            prepare_audio(source, stereo, 44100, 2)

            info = wav_details(mono)

            if info["duration"] < 30:
                raise ValueError("Recording too short")

            if info["pcm_sha256"] in pcm_hashes:
                raise ValueError("Duplicate decoded PCM")

            pcm_hashes.add(info["pcm_sha256"])

            record.update({
                "status": "prepared",
                "original_path": str(source),
                "original_sha256": sha256(source),
                "mono_path": str(mono),
                "mono_sha256": sha256(mono),
                "stereo_path": str(stereo),
                "stereo_sha256": sha256(stereo),
                **info
            })

            print(
                f"Prepared: {info['duration']:.1f}s"
            )

        except Exception as exc:
            record["status"] = "failed"
            record["error"] = str(exc)

            print("FAILED:", exc)

        results.append(record)

        save_json(
            PRIVATE / "acquisition-report.json",
            results
        )

    review = PRIVATE / "review.csv"

    if not review.exists():
        with review.open("w", newline="") as f:
            writer = csv.writer(f)

            writer.writerow([
                "id", "title", "genre",
                "catalog_label", "duration",
                "actual_label", "include", "notes"
            ])

            for row in results:
                if row["status"] != "prepared":
                    continue

                writer.writerow([
                    row["id"],
                    row["title"],
                    row["genre"],
                    row["catalog_label"],
                    round(row["duration"], 2),
                    "", "", ""
                ])

    prepared = sum(
        r["status"] == "prepared"
        for r in results
    )

    print("\n=== ACQUISITION COMPLETE ===")
    print("Prepared:", prepared)
    print("Failed:", len(results) - prepared)
    print("Directory:", ROOT)
    print("Review manifest:", review)
    print("No classifier has been run.")


def freeze():
    report = json.loads(
        (PRIVATE / "acquisition-report.json").read_text()
    )

    records = {r["id"]: r for r in report}

    with (PRIVATE / "review.csv").open() as f:
        reviews = list(csv.DictReader(f))

    labels = []
    hashes = set()
    ids = set()

    for row in reviews:
        if row["include"].strip().lower() != "yes":
            continue

        rid = row["id"]
        label = row["actual_label"].strip().lower()

        if label not in ("instrumental", "vocal"):
            raise ValueError(f"Unverified label: {rid}")

        record = records[rid]

        if record["status"] != "prepared":
            raise ValueError(f"Invalid recording: {rid}")

        source = Path(record["mono_path"])

        if sha256(source) != record["mono_sha256"]:
            raise ValueError(f"Audio changed: {rid}")

        digest = record["pcm_sha256"]

        if digest in hashes or rid in ids:
            raise ValueError(f"Duplicate recording: {rid}")

        hashes.add(digest)
        ids.add(rid)

        labels.append({
            "id": rid,
            "label": label,
            "sha256": record["mono_sha256"],
            "notes": row["notes"]
        })

    instrumental_count = sum(
        r["label"] == "instrumental" for r in labels
    )

    vocal_count = sum(
        r["label"] == "vocal" for r in labels
    )

    if instrumental_count != 50 or vocal_count != 20:
        raise ValueError(
            f"Expected 50 instrumentals and 20 vocals; "
            f"found {instrumental_count} and {vocal_count}"
        )

    for row in labels:
        rid = row["id"]
        record = records[rid]

        destination = BLIND / f"{rid}.wav"

        if not destination.exists():
            import shutil
            shutil.copy2(record["mono_path"], destination)

        if sha256(destination) != row["sha256"]:
            raise ValueError(f"Blind input changed: {rid}")

    expected = {f"{r['id']}.wav" for r in labels}
    actual = {p.name for p in BLIND.glob("*.wav")}

    if actual != expected:
        raise ValueError("Unexpected files in blind corpus")

    save_json(PRIVATE / "frozen-labels.json", labels)

    save_json(BLIND / "inputs.json", [
        {
            "id": row["id"],
            "audio": f"{row['id']}.wav",
            "sha256": row["sha256"]
        }
        for row in labels
    ])

    print("Frozen benchmark: 70 recordings")
    print("Instrumentals:", instrumental_count)
    print("Vocal controls:", vocal_count)
    print("Blind inputs:", BLIND)
    print("Ground truth:", PRIVATE / "frozen-labels.json")


if len(sys.argv) == 2 and sys.argv[1] == "--freeze":
    freeze()
else:
    acquire()

