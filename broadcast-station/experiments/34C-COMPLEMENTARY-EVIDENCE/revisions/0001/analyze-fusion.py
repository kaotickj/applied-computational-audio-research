import datetime
import hashlib
import json
import math
import shutil
import statistics
from collections import Counter
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
BENCH = RESEARCH / "34B-benchmark"

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def verify(path, expected):
    assert sha(path) == expected, str(path)
    return read(path)

def save(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")

def now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

def finite(value):
    return (
        isinstance(value, (int, float))
        and math.isfinite(value)
    )

assert shutil.disk_usage(ROOT).free >= 305 * 2**30

index_hash = (
    "28fd1592cbb2bc3237c0c5c1c2f54f342"
    "f888fe68e7e4043e577a899cfffac60"
)

indices = [
    p for p in BENCH.glob("local-index-*.json")
    if sha(p) == index_hash
]

assert indices

index = read(indices[0])
assert len(index) == 992

config = verify(
    BENCH / "configuration.json",
    "0ccec6ae11c219e3250819ea2a95ee9bf34b3d6dd470b185ed7136a31890b407"
)

features = {}

print("=== VERIFY SAVED MODEL OUTPUTS ===")

for entry in index:
    key = (
        entry["cohort"], entry["id"],
        entry["model"], entry["route"]
    )

    assert key not in features

    path = (
        BENCH / "local-results"
        / entry["model"] / entry["cohort"]
        / entry["id"] / entry["route"]
        / "result.json"
    )

    r = verify(path, entry["result_sha256"])

    for field in (
        "id", "cohort", "model", "route",
        "audio_sha256", "model_sha256",
        "configuration_sha256"
    ):
        assert r[field] == entry[field]

    assert r["configuration_sha256"] == (
        "0ccec6ae11c219e3250819ea2a95ee9bf"
        "34b3d6dd470b185ed7136a31890b407"
    )

    windows = r["window_scores"]

    assert len(windows) == r["windows"]
    assert windows
    assert all(
        len(w) == 2
        and all(
            finite(x) and 0 <= x <= 1 for x in w
        )
        for w in windows
    )

    instrument = [w[0] for w in windows]
    voice = [w[1] for w in windows]

    longest = current = 0

    for value in voice:
        current = current + 1 if value >= 0.5 else 0
        longest = max(longest, current)

    mean_i = statistics.fmean(instrument)
    mean_v = statistics.fmean(voice)

    features[key] = {
        "mean_instrumental": mean_i,
        "mean_voice": mean_v,
        "margin": mean_i - mean_v,
        "maximum_voice": max(voice),
        "voice_coverage": sum(
            v >= 0.5 for v in voice
        ) / len(voice),
        "longest_positive_run_windows": longest,
        "audio_sha256": r["audio_sha256"]
    }

assert len(features) == 992
print("All 992 result checksums verified.")

historical = verify(
    HOME / "instrumental-validation-exp32g4"
    / "experiment-32g4c-doc"
    / "frozen-documentary-references.json",
    "9c1353d47f59b754f0af52236df1a30a392a069dc50c330cea18d4a1e3155b96"
)["references"]

modern = verify(
    HOME / "instrumental-validation-exp33"
    / "stage-33b/frozen-reference-ledger.json",
    "d2fe88442453b3edc4de38bdc42f93bc29cb62f479fee75e63fd0817fa22dbb4"
)["references"]

old = {}

for cohort, path, digest in (
    (
        "historical",
        HOME / "instrumental-validation-exp32g4"
        / "experiment-32g4b/blind-results.json",
        "8d52f2c957f00a58fe4ae62d929147ae904cd3fadff56bb08facf0dbc2999a9f"
    ),
    (
        "modern",
        HOME / "instrumental-validation-exp32h"
        / "stage-32h3/experiment-32h3a/blind-results.json",
        "54f97a6b92e5003e16cac877bd559718114fb0264584e56648dbfd1fd965a2bd"
    )
):
    for r in verify(path, digest)["results"]:
        old[(cohort, r["id"])] = r

assert len(old) == 248

records = []

for cohort, refs in (
    ("historical", historical),
    ("modern", modern)
):
    for ref in refs:
        if ref["reference_label"] not in (
            "instrumental", "vocal"
        ):
            continue

        rid = ref["id"]
        p = old[(cohort, rid)]

        r = {
            "cohort": cohort,
            "id": rid,
            "label": ref["reference_label"],
            "tier": ref.get("reference_tier", "catalog"),
            "previous": p
        }

        for model in ("musicnn", "vggish"):
            for route in ("original", "vocal_stem"):
                f = features[(cohort, rid, model, route)]

                assert f["audio_sha256"] == (
                    ref["mono_sha256"]
                    if route == "original"
                    else p["stem_sha256"]
                )

                r[f"{model}:{route}"] = f

        records.append(r)

hist = [
    r for r in records if r["cohort"] == "historical"
]

modern_extended = [
    r for r in records if r["cohort"] == "modern"
]

modern_primary = [
    r for r in modern_extended
    if r["tier"] == "single_corroborated_documentary"
]

assert len(hist) == 200
assert len(modern_extended) == 12
assert len(modern_primary) == 9

assert Counter(r["label"] for r in hist) == {
    "instrumental": 100, "vocal": 100
}

assert Counter(
    r["label"] for r in modern_extended
) == {"instrumental": 1, "vocal": 11}

def musicnn(r):
    return r["musicnn:original"]["margin"] > 0

def vggish(r):
    return r["vggish:vocal_stem"]["margin"] > 0

def repaired_acoustic(r):
    p = r["previous"]

    e = p["energy_db"]
    a = p["activity_fraction"]
    pitch = p["pitch_change_median_semitones"]
    coverage = p["yamnet_positive_fraction"]

    # Pitch is required only for the pitch branch.
    baseline = (
        (finite(e) and e < -6)
        or (
            finite(a) and 0 <= a < 0.75
            and not p["yamnet_vocal"]
        )
    )

    additional = (
        finite(pitch) and pitch < 0.10
        and finite(coverage) and coverage < 0.02
        and finite(e) and e < -2
    )

    return baseline or additional

def score(rows, rule):
    c = Counter({
        "instrumentals_detected": 0,
        "instrumentals_retained": 0,
        "vocals_preserved": 0,
        "vocals_suppressed": 0
    })

    for r in rows:
        pred = bool(rule(r))

        if r["label"] == "instrumental":
            key = (
                "instrumentals_detected" if pred
                else "instrumentals_retained"
            )
        else:
            key = (
                "vocals_suppressed" if pred
                else "vocals_preserved"
            )

        c[key] += 1

    tp = c["instrumentals_detected"]
    fn = c["instrumentals_retained"]
    fp = c["vocals_suppressed"]
    tn = c["vocals_preserved"]

    return {
        **dict(c),
        "accuracy": (tp+tn)/len(rows),
        "instrumental_recall": tp/(tp+fn),
        "vocal_suppression_rate": fp/(fp+tn)
    }

def compare(rule):
    return {
        "historical": score(hist, rule),
        "modern_primary": score(
            modern_primary, rule
        ),
        "modern_extended": score(
            modern_extended, rule
        )
    }

rules = {
    "32g3": lambda r:
        r["previous"]["prediction32g3"],

    "musicnn_original": musicnn,

    "vggish_stem": vggish,

    "detector_union": lambda r:
        musicnn(r) or vggish(r),

    "detector_intersection": lambda r:
        musicnn(r) and vggish(r),

    "branch_local_pitch_validity":
        repaired_acoustic,

    "branch_local_with_yamnet_veto": lambda r:
        repaired_acoustic(r)
        and not r["previous"]["yamnet_vocal"],

    "musicnn_or_repaired_acoustic": lambda r:
        musicnn(r) or repaired_acoustic(r),

    "musicnn_or_vggish_low_voice_coverage": lambda r:
        musicnn(r) or (
            vggish(r)
            and r["musicnn:original"]["voice_coverage"] < 0.05
        ),

    "musicnn_or_vggish_low_voice_maximum": lambda r:
        musicnn(r) or (
            vggish(r)
            and r["musicnn:original"]["maximum_voice"] < 0.5
        ),

    "musicnn_or_vggish_short_voice_run": lambda r:
        musicnn(r) or (
            vggish(r)
            and r["musicnn:original"][
                "longest_positive_run_windows"
            ] < 3
        )
}

fixed = {
    name: compare(rule)
    for name, rule in rules.items()
}

# Ensure the previously committed initial scores reproduce.

assert fixed["musicnn_original"]["historical"][
    "instrumentals_detected"
] == 92

assert fixed["vggish_stem"]["historical"][
    "instrumentals_detected"
] == 94

assert fixed["musicnn_original"]["modern_extended"][
    "vocals_suppressed"
] == 0

assert fixed["vggish_stem"]["modern_extended"][
    "vocals_suppressed"
] == 2

overlap = Counter()

for r in hist:
    if r["label"] != "instrumental":
        continue

    m = musicnn(r)
    v = vggish(r)

    if m and v:
        overlap["both_detected"] += 1
    elif m:
        overlap["musicnn_only"] += 1
    elif v:
        overlap["vggish_only"] += 1
    else:
        overlap["neither_detected"] += 1

for key in (
    "both_detected", "musicnn_only",
    "vggish_only", "neither_detected"
):
    overlap.setdefault(key, 0)

print("\n=== HISTORICAL COMPLEMENTARITY ===")
print(dict(overlap))

print("\n=== FIXED FUSION RESULTS ===")

for name, result in fixed.items():
    h = result["historical"]
    m = result["modern_extended"]

    print(
        f"{name}: "
        f"historical I={h['instrumentals_detected']}/100 "
        f"false vocals={h['vocals_suppressed']} | "
        f"modern I={m['instrumentals_detected']}/1 "
        f"false vocals={m['vocals_suppressed']}"
    )

# Exploratory margin sweep.
# These cohorts are already exposed development data.

sweep = []

for mi in range(-20, 21):
    mt = mi / 100

    for vi in range(-20, 21):
        vt = vi / 100

        for veto in (0.01, 0.05, 0.10, 0.20, 0.50):
            def rule(r):
                m = r["musicnn:original"]
                v = r["vggish:vocal_stem"]

                return (
                    m["margin"] > mt
                    or (
                        v["margin"] > vt
                        and m["voice_coverage"] < veto
                    )
                )

            result = compare(rule)

            sweep.append({
                "musicnn_margin_threshold": mt,
                "vggish_margin_threshold": vt,
                "musicnn_voice_coverage_veto": veto,
                **result
            })

safe = [
    r for r in sweep
    if r["historical"]["vocals_suppressed"] == 0
    and r["modern_extended"]["vocals_suppressed"] == 0
]

safe.sort(key=lambda r: (
    -r["historical"]["instrumentals_detected"],
    -r["modern_extended"]["instrumentals_detected"],
    abs(r["musicnn_margin_threshold"])
    + abs(r["vggish_margin_threshold"]),
    r["musicnn_voice_coverage_veto"]
))

meeting_target = [
    r for r in safe
    if r["historical"]["instrumentals_detected"] >= 98
    and r["modern_extended"]["instrumentals_detected"] == 1
]

tag = datetime.datetime.now(
    datetime.timezone.utc
).strftime("%Y%m%dT%H%M%S%f")

local = ROOT / f"local-sweep-{tag}.json"
save(local, sweep)

revision = 1

while (
    RESEARCH / f"34C-fusion-{revision:03d}"
).exists():
    revision += 1

package = RESEARCH / f"34C-fusion-{revision:03d}"
package.mkdir()

report = package / "report.json"

save(report, {
    "experiment": "34C-COMPLEMENTARY-EVIDENCE",
    "revision": revision,
    "recorded_at": now(),
    "benchmark_index_sha256": index_hash,
    "verified_cached_results": 992,
    "historical_instrumental_overlap": dict(overlap),
    "fixed_rule_results": fixed,
    "exploratory_configurations": len(sweep),
    "zero_observed_suppression_configurations":
        len(safe),
    "development_target_configurations":
        len(meeting_target),
    "top_safe_exploratory_candidates": safe[:10],
    "full_local_sweep_sha256": sha(local),
    "threshold_selection_finalized": False,
    "development_data_only": True,
    "fresh_holdout_required": True,
    "modern_instrumental_reference_count": 1,
    "window_run_measured_in_windows_not_seconds": True,
    "new_inference_performed": False,
    "individual_predictions_exported": False,
    "models_deleted": 0,
    "external_drives_modified": False,
    "production_certified": False
})

script = package / "analyze-fusion.py"
script.write_bytes(Path(__file__).read_bytes())

save(package / "manifest.json", {
    "schema_version": 1,
    "project": "broadcast-station",
    "experiment_id": "34C-COMPLEMENTARY-EVIDENCE",
    "revision": revision,
    "scientific_status": "executed",
    "evidence_class": "exploratory",
    "source": {
        "repository_id": 1471026644,
        "commit":
            "0bec6fd22994d4a6727a4714e7308a97d87006e1",
        "commit_context":
            "Historical application baseline only."
    },
    "privacy": "private-research",
    "original_date": now()[:10],
    "sync_status": "pending",
    "application_update": {
        "status": "pending",
        "reason":
            "Exploratory fusion; independent validation required."
    },
    "files": [{
        "path": p.name,
        "sha256": sha(p),
        "source_path": str(p),
        "source_mtime_ns": p.stat().st_mtime_ns
    } for p in (report, script)]
})

(RESEARCH / "latest-34c-package.txt").write_text(
    str(package) + "\n"
)

print("\n=== EXPLORATORY SWEEP ===")
print("Configurations:", len(sweep))
print("Zero suppression:", len(safe))
print("Development target met:", len(meeting_target))

if safe:
    print("\nBest safe exploratory result:")
    print(json.dumps(safe[0], indent=2))
else:
    print("No zero-suppression configuration found.")
