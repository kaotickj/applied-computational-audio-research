import json
import hashlib
import random
import re
import unicodedata
import subprocess
import base64
import wave

from pathlib import Path
from collections import Counter

HOME = Path.home()
OLD = HOME / "instrumental-validation-exp32"
EXTERNAL = HOME / "instrumental-validation-exp32e"
ROOT = HOME / "instrumental-validation-exp32g4"

PROTOCOL = OLD / "experiment-32g/protocol-32g4.json"

assert hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() == (
    "5bf6d9fc297ba33aadc2259f4f0abacb5"
    "f9ddb735e5472c12a392254587dc18b"
), "Frozen classifier protocol mismatch"

for name in ("originals", "prepared", "provenance", "blind"):
    (ROOT / name).mkdir(parents=True, exist_ok=True)

SEED = 320028

def read(path):
    return json.loads(Path(path).read_text())

def save(path, data):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)

def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

def normalize(value):
    value = unicodedata.normalize("NFKD", str(value))
    return re.sub(r"[^a-z0-9]", "", value.lower())

def item_key(value):
    return str(value).replace(
        "https://", "http://"
    ).rstrip("/")

def records(data):
    if isinstance(data, list):
        return data

    if "rows" in data:
        columns = data.get("cols", data.get("columns"))

        if columns and data["rows"]:
            if isinstance(data["rows"][0], list):
                return [
                    dict(zip(columns, row))
                    for row in data["rows"]
                ]

        return data["rows"]

    for key in ("items", "records", "metadata", "data"):
        if key in data:
            return records(data[key])

    raise ValueError("Unrecognized metadata format")

prior = read(
    OLD / "provenance/acquisition-report.json"
)

assert len(prior) == 80

external_prior = read(
    EXTERNAL / "provenance/acquisition-report.json"
)

assert len(external_prior) == 100

prior.extend(external_prior)
assert len(prior) == 180

metadata = records(read(
    OLD / "provenance/loc-metadata.json"
))

manifest = records(read(
    OLD / "provenance/loc-manifest.json"
))

assert len(metadata) >= 5000
assert len(manifest) >= 5000

archive = {
    item_key(r["item_id"]): r
    for r in manifest
}

excluded_ids = {
    item_key(r["item_id"]) for r in prior
}

excluded_titles = {
    normalize(r["title"]) for r in prior
}

excluded_matrices = {
    normalize(r["matrix"]) for r in prior
}

excluded_originals = {
    r["original_sha256"] for r in prior
}

excluded_pcm = {
    r["pcm_sha256"] for r in prior
}

pools = {
    "instrumental": [],
    "vocal": []
}

ambiguous = (
    "whistl", "recitation", "spoken",
    "monologue", "dialogue", "animal imitation",
    "sound effect", "medicine song"
)

for m in metadata:
    key = item_key(m.get("Id", ""))

    title = m.get("Title", "")
    matrix = m.get("Recording_matrix_number", "")
    audio_type = str(m.get("Audio_type", "")).lower()

    if not title or not matrix:
        continue

    if key not in archive or key in excluded_ids:
        continue

    if normalize(title) in excluded_titles:
        continue

    if normalize(matrix) in excluded_matrices:
        continue

    descriptions = m.get("Description", [])
    contributors = m.get("Contributors", [])

    roles = " ".join(
        str(x.get("Role", ""))
        for x in contributors
        if isinstance(x, dict)
    ).lower()

    searchable = json.dumps({
        "title": title,
        "description": descriptions,
        "genre": m.get("Genre", []),
        "roles": roles
    }).lower()

    if any(term in searchable for term in ambiguous):
        continue

    if audio_type == "instrumental":
        if "vocal" in roles or "singer" in roles:
            continue
        label = "instrumental"

    elif audio_type == "vocal":
        label = "vocal"

    else:
        continue

    pools[label].append({
        "item_id": key,
        "title": title,
        "matrix": matrix,
        "label": label,
        "genre": m.get("Genre", []),
        "language": m.get("Language", []),
        "contributors": contributors,
        "description": descriptions,
        "date": m.get("Date", ""),
        "source_url": m.get("Url", key),
        "archive": archive[key]
    })

print("Eligible candidate pools:")

for label, rows in pools.items():
    print(label, len(rows))

assert all(len(rows) >= 100 for rows in pools.values())

plan_path = ROOT / "provenance/selection-plan.json"

if plan_path.exists():
    selected = read(plan_path)
else:
    rng = random.Random(SEED)
    selected = []

    seen_titles = set(excluded_titles)
    seen_matrices = set(excluded_matrices)

    for label, rows in pools.items():
        rows = sorted(rows, key=lambda r: r["item_id"])
        rng.shuffle(rows)

        count = 0

        for row in rows:
            title = normalize(row["title"])
            matrix = normalize(row["matrix"])

            if title in seen_titles:
                continue

            if matrix in seen_matrices:
                continue

            selected.append(row)
            seen_titles.add(title)
            seen_matrices.add(matrix)
            count += 1

            if count == 100:
                break

        assert count == 100

    rng.shuffle(selected)

    for index, row in enumerate(selected, 1):
        row["id"] = f"G{index:03d}"

    save(plan_path, selected)

assert Counter(r["label"] for r in selected) == {
    "instrumental": 100,
    "vocal": 100
}

assert all(
    r["item_id"] not in excluded_ids
    for r in selected
)

assert all(
    normalize(r["title"]) not in excluded_titles
    for r in selected
)

assert all(
    normalize(r["matrix"]) not in excluded_matrices
    for r in selected
)

assert len(selected) == 200
assert len({r["id"] for r in selected}) == 200
assert len({item_key(r["item_id"]) for r in selected}) == 200
assert len({normalize(r["title"]) for r in selected}) == 200
assert len({normalize(r["matrix"]) for r in selected}) == 200

selection_lock = ROOT / "provenance/selection-lock.json"

lock = {
    "experiment": "32G4A",
    "seed": SEED,
    "selection_plan_sha256": digest(plan_path),
    "protocol_sha256": digest(PROTOCOL),
    "original_acquisition_sha256": digest(
        OLD / "provenance/acquisition-report.json"
    ),
    "external_acquisition_sha256": digest(
        EXTERNAL / "provenance/acquisition-report.json"
    ),
    "metadata_sha256": digest(
        OLD / "provenance/loc-metadata.json"
    ),
    "manifest_sha256": digest(
        OLD / "provenance/loc-manifest.json"
    )
}

if selection_lock.exists():
    assert read(selection_lock) == lock, (
        "Frozen selection or source evidence changed"
    )
else:
    save(selection_lock, lock)

print("Selection frozen:", selection_lock)
print("Selection SHA256:", lock["selection_plan_sha256"])

def archive_md5(value):
    value = str(value).strip()

    if re.fullmatch(r"[a-fA-F0-9]{32}", value):
        return value.lower()

    decoded = base64.b64decode(value, validate=True)
    assert len(decoded) == 16
    return decoded.hex()

def command(args, seconds):
    subprocess.run([
        "timeout", "-k", "10s", str(seconds),
        *map(str, args)
    ], check=True)

results = []
blind = []

seen_originals = set(excluded_originals)
seen_pcm = set(excluded_pcm)

for index, row in enumerate(selected, 1):
    rid = row["id"]
    source = row["archive"]

    print(f"[{index}/200] {rid}", flush=True)

    original = ROOT / "originals" / f"{rid}.mp3"
    mono = ROOT / "prepared" / f"{rid}.wav"
    stereo = ROOT / "prepared" / f"{rid}-stereo.wav"

    key = source["object_key"]

    if key.startswith("https://"):
        url = key
    elif key.startswith("data.labs.loc.gov/"):
        url = "https://" + key
    else:
        url = (
            "https://data.labs.loc.gov/jukebox/audio/"
            + Path(key).name
        )

    expected_md5 = archive_md5(source["md5"])
    expected_size = int(source["size"])

    if not original.exists():
        partial = original.with_suffix(".part")

        command([
            "curl", "-fL", "--retry", "3",
            "--connect-timeout", "20",
            "--max-time", "240",
            "-o", partial, url
        ], 300)

        assert partial.stat().st_size == expected_size
        assert digest(partial, "md5") == expected_md5

        partial.replace(original)

    assert original.stat().st_size == expected_size
    assert digest(original, "md5") == expected_md5

    original_hash = digest(original)

    assert original_hash not in seen_originals, (
        f"Duplicate original audio: {rid}"
    )

    for output, channels, rate in (
        (mono, 1, 16000),
        (stereo, 2, 44100)
    ):
        command([
            "ffmpeg", "-nostdin",
            "-hide_banner", "-loglevel", "error",
            "-y", "-i", original,
            "-vn", "-map_metadata", "-1",
            "-map_chapters", "-1",
            "-ac", channels, "-ar", rate,
            "-c:a", "pcm_s16le", output
        ], 120)

    with wave.open(str(mono), "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2

        duration = w.getnframes() / 16000

        pcm_hash = hashlib.sha256(
            w.readframes(w.getnframes())
        ).hexdigest()

    assert duration >= 30, (
        f"Recording too short: {rid}"
    )

    assert pcm_hash not in seen_pcm, (
        f"Duplicate decoded audio: {rid}"
    )

    seen_originals.add(original_hash)
    seen_pcm.add(pcm_hash)

    record = {
        **row,
        "download_url": url,
        "archive_md5_verified": True,
        "archive_size_verified": True,
        "original_sha256": original_hash,
        "mono_sha256": digest(mono),
        "stereo_sha256": digest(stereo),
        "pcm_sha256": pcm_hash,
        "duration": duration,
        "independently_audio_verified": False
    }

    results.append(record)

    blind.append({
        "id": rid,
        "mono_audio": str(mono),
        "stereo_audio": str(stereo),
        "mono_sha256": record["mono_sha256"],
        "stereo_sha256": record["stereo_sha256"]
    })

    save(
        ROOT / "provenance/acquisition-report.json",
        results
    )

    save(ROOT / "blind/inputs.json", blind)

assert len(results) == 200

summary = {
    "experiment": "32G4A",
    "selection_seed": SEED,
    "recordings": len(results),
    "labels": dict(Counter(
        r["label"] for r in results
    )),
    "audio_hours": sum(
        r["duration"] for r in results
    ) / 3600,
    "excluded_previous_recordings": len(prior),
    "archive_integrity_verified": True,
    "exact_audio_duplicates": 0,
    "independently_audio_verified": False,
    "inputs_sha256": digest(ROOT / "blind/inputs.json"),
    "classifier_protocol_sha256": digest(PROTOCOL),
    "selection_plan_sha256": digest(plan_path),
    "selection_lock_sha256": digest(selection_lock),
    "catalog_source": "LOC National Jukebox",
    "independent_validation_completed": False,
    "production_certified": False,
    "inference_performed": False
}

save(ROOT / "provenance/readiness-report.json", summary)

print("\n=== EXPERIMENT 32G4A READINESS ===")
print(json.dumps(summary, indent=2))
