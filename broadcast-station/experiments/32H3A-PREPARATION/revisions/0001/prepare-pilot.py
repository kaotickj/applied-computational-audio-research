import datetime
import hashlib
import json
import random
import re
import shutil
import subprocess
import wave
from collections import Counter
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
MUSIC = Path("/media/kaotickj/New Volume/Music")
COUNT = 48
SEED = 320803

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2) + "\n"
    )
    temporary.replace(path)

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

rep_path = BASE / "stage-32h2/local-representatives.json"
pair_path = BASE / "stage-32h2b/local-pair-results.json"

assert sha(rep_path) == (
    "1e06e201c513f3a4cd903191e52bbc90e"
    "1a07fa660559add7856f394b070ca29"
)

assert sha(pair_path) == (
    "c8e9f422bd2a62daa9e9ac172c808fba9"
    "d7403445f2dccab36fc5c27e2dd71d4"
)

rows = load(rep_path)
pairs = load(pair_path)["candidate_pairs"]

assert len(rows) == 600

by_id = {r["id"]: r for r in rows}

# Conservatively keep connected groups of suspected
# alternate encodings together.
parent = {rid: rid for rid in by_id}

def find(rid):
    while parent[rid] != rid:
        parent[rid] = parent[parent[rid]]
        rid = parent[rid]
    return rid

def union(a, b):
    a, b = find(a), find(b)
    parent[b] = a

for pair in pairs:
    if pair and pair["similarity"] >= 0.95:
        assert pair["coverage"] >= 0.95
        union(pair["a"], pair["b"])

print("=== SUSPECTED RECORDING GROUPS ===")

print("Distinct sampling groups:",
      len({find(rid) for rid in parent}))

rng = random.Random(SEED)
rng.shuffle(rows)

selected = []
used = set()
artist_counts = Counter()

def take(name, limit, predicate, artist_cap=None):
    taken = 0

    for row in rows:
        if taken >= limit:
            break

        group = find(row["id"])

        if group in used or not predicate(row):
            continue

        collection = row["collection"]

        if (
            artist_cap is not None
            and artist_counts[collection] >= artist_cap
        ):
            continue

        selected.append({
            **row,
            "stratum": name,
            "sampling_group": group
        })

        used.add(group)
        artist_counts[collection] += 1
        taken += 1

    return taken

take(
    "bracket_only", 10,
    lambda r: r["metadata_category"] == "bracket_only"
)

take(
    "mixed_lyrics", 10,
    lambda r: r["metadata_category"] ==
        "mixed_lyrics_and_directions"
)

take(
    "speech_candidate", 8,
    lambda r: r["collection"] in {
        "George Carlin", "Mister The Plague"
    } or "/Dj_bits/" in r["relative_path"]
)

take(
    "electronic", 8,
    lambda r: r["collection"] in {
        "Techno", "Trance"
    }
)

take(
    "commercial_other",
    COUNT - len(selected),
    lambda r: r["collection"] not in {
        "Goodneigbor Blues",
        "Mister The Plague",
        "George Carlin",
        "Techno",
        "Trance"
    },
    artist_cap=3
)

take(
    "remaining",
    COUNT - len(selected),
    lambda r: True
)

assert len(selected) == COUNT

rng.shuffle(selected)

for n, row in enumerate(selected, 1):
    row["pilot_id"] = f"G{n:03d}"

summary = dict(Counter(
    r["stratum"] for r in selected
))

print("\n=== FROZEN PILOT SELECTION ===")

for name, count in summary.items():
    print(name, count)

assert len({
    r["sampling_group"] for r in selected
}) == COUNT

save(ROOT / "selection.json", selected)

# Estimate storage for prepared recordings and
# separation evidence, with a conservative reserve.
duration = sum(
    r.get("duration_seconds", 600)
    for r in selected
)

required_bytes = int(duration * 500_000) + 5*1024**3

free = shutil.disk_usage(ROOT).free

print("Free storage GiB:", round(free/1024**3, 2))
print("Required reserve GiB:",
      round(required_bytes/1024**3, 2))

assert free >= required_bytes, "Insufficient free storage"

prepared = ROOT / "prepared"
prepared.mkdir(exist_ok=True)

inputs = []

print("\n=== PREPARE ANONYMOUS AUDIO ===")

for index, row in enumerate(selected, 1):
    rid = row["pilot_id"]
    source = MUSIC / row["relative_path"]

    assert source.resolve().is_relative_to(
        MUSIC.resolve()
    )

    assert sha(source) == row["file_sha256"]

    mono = prepared / f"{rid}.wav"
    stereo = prepared / f"{rid}-stereo.wav"

    for target, rate, channels in (
        (mono, 16000, 1),
        (stereo, 44100, 2)
    ):
        subprocess.run([
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-threads", "1",
            "-filter_threads", "1",
            "-n",
            "-i", str(source),
            "-map", "0:a:0",
            "-vn", "-sn", "-dn",
            "-map_metadata", "-1",
            "-map_chapters", "-1",
            "-ar", str(rate),
            "-ac", str(channels),
            "-c:a", "pcm_s16le",
            str(target)
        ], check=True, timeout=180)

        with wave.open(str(target), "rb") as w:
            assert w.getframerate() == rate
            assert w.getnchannels() == channels
            assert w.getsampwidth() == 2
            assert w.getnframes() > 0

            if channels == 1:
                digest = hashlib.sha256()

                while True:
                    block = w.readframes(65536)

                    if not block:
                        break

                    digest.update(block)

                assert digest.hexdigest() == (
                    row["decoded_sha256"]
                ), "Decoded signal changed"

    assert sha(source) == row["file_sha256"]

    inputs.append({
        "id": rid,
        "mono_audio": str(mono),
        "stereo_audio": str(stereo),
        "mono_sha256": sha(mono),
        "stereo_sha256": sha(stereo)
    })

    print(
        f"[{index}/{COUNT}] {rid}: prepared",
        flush=True
    )

input_path = ROOT / "blind/inputs.json"

save(input_path, inputs)

# Adapt the previously qualified holdout wrapper.
# Preserve the numerical classifier and thermal
# protection implementation.
original = HOME / "run-exp32g4.py"

assert sha(original) == (
    "fc73dca9da69239e5884129a06178b7de"
    "8544284b65de7d0d9c339fe6f9489ee"
)

source = original.read_text()

source = source.replace(
    '"instrumental-validation-exp32g4"',
    '"instrumental-validation-exp32h/stage-32h3"'
)

source = source.replace(
    "experiment-32g4b", "experiment-32h3a"
)

source = source.replace("32G4B", "32H3A")

source = re.sub(
    r"\b200\b", str(COUNT), source
)

source = source.replace(
    "range(1, 201)",
    f"range(1, {COUNT+1})"
)

source, changes = re.subn(
    r"EXPECTED_INPUTS\s*=\s*\([^)]*\)",
    f'EXPECTED_INPUTS = "{sha(input_path)}"',
    source,
    count=1
)

assert changes == 1

runner = ROOT / "run-pilot.py"

compile(source, str(runner), "exec")
runner.write_text(source)

# Verify that the scientific classifier has not changed.
import ast

def classifier(path):
    tree = ast.parse(path.read_text())

    return ast.dump(next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "classify"
    ))

assert classifier(original) == classifier(runner)

print("\nClassifier source unchanged: PASS")

report = {
    "experiment": "32H3A",
    "recorded_at": now(),
    "stage": "frozen_pilot_preparation",
    "selection_seed": SEED,
    "input_recordings": COUNT,
    "sampling_strata": summary,
    "one_per_suspected_duplicate_group": True,
    "selection_sha256": sha(ROOT / "selection.json"),
    "inputs_sha256": sha(input_path),
    "original_runner_sha256": sha(original),
    "adapted_runner_sha256": sha(runner),
    "classifier_source_unchanged": True,
    "thresholds_changed": False,
    "thermal_pause_c": 95,
    "thermal_resume_c": 85,
    "thermal_cutoff_c": 105,
    "reference_labels_established": False,
    "new_inference_performed": False,
    "production_certified": False
}

save(ROOT / "preparation-report.json", report)

print("\n=== PILOT PREPARED ===")
print(json.dumps(report, indent=2))
