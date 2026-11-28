import os, json, hashlib, subprocess, shutil, sys
import tomllib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

os.umask(0o077)

home = Path.home()
work = Path(sys.argv[1])
root = home / "AgentShared/research/music-studio"
audit = root / "MS-02-signal-path-prvta_2z"
historical = home / "Documents/Codex/2026-11-22"

comfy = home / ".local/share/music-benchmark/ComfyUI-v0.46.0"
installed = home / ".local/share/plagues-music-studio-app/0.3.8"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load(path):
    return json.loads(path.read_text())

def save(path, data):
    path.write_text(json.dumps(data, indent=2)+"\n")

def run(*args):
    return subprocess.check_output(list(args), text=True).strip()

inventory = load(audit / "summary.json")

assert sha(audit / "source-audit.json") == \
    "ce09f278239c7c4bd2e39823b291e67fae6cbb606423f2465fe3cf18297d6b46"

assert inventory["source_files_inspected"] == 19
assert inventory["comfy_revision"] == \
    "a277b5bf213e8a44fa34817b7770b54f86ef4cea"

sources = []

for row in inventory["source_files"]:
    path = Path(row["path"])
    assert sha(path) == row["sha256"], str(path)

    if path.is_relative_to(comfy):
        name = "ComfyUI/" + str(path.relative_to(comfy))
    elif path.is_relative_to(installed):
        name = "MusicStudio/" + str(path.relative_to(installed))
    else:
        raise RuntimeError("Unexpected source location")

    sources.append({
        "file": name,
        "sha256": row["sha256"],
        "size": row["size"],
        "source_mtime_ns": row["source_mtime_ns"]
    })

upstream = {
    "comfy/ldm/minimax_music/dav.py":
        "d442559f4d48ecd39b9f3bd081114bd0d966c728",
    "comfy_extras/nodes_audio.py":
        "5cce09c65e5c388c5b6b177e3d67d4a5ec8f4826",
    "comfy/ldm/minimax_music/ar.py":
        "2a702c5272b48891b4e331e405a98705922252d0"
}

for name, expected in upstream.items():
    actual = run("git", "hash-object", str(comfy / name))
    assert actual == expected, f"Upstream mismatch: {name}"

print("Three relevant upstream source blobs verified")

specs = [
    (
        "memphis-minimax",
        "minimax-ace-ab/minimax/memphis-bus-ticket.wav",
        "32e657176f21723ed6cb852c83172b7bff5cb15fc1f27046242f4dd35d73f5d9"
    ),
    (
        "radio-minimax",
        "sax-minimax-ace-ab/minimax/leave-the-radio-on.wav",
        "387a37040df7f3c94ab31fb118bb7835b4f36726eb8efe1863221696b7a1ff2d"
    ),
    (
        "radio-minimax-retry",
        "sax-minimax-retry/minimax/leave-the-radio-on.wav",
        "44ef3f06753284b0e6f1e42bd83b4bc6519f1ed60817402a470dc975ad494743"
    )
]

results = []

for name, relative, expected in specs:
    path = historical / relative
    assert sha(path) == expected

    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", str(path), "-map", "0:a:0",
        "-c:a", "pcm_f32le", "-f", "f32le", "-"
    ], timeout=120)

    x = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    assert np.isfinite(x).all()

    # Approximate torch.std default correction=1
    # using float64 NumPy arithmetic.
    std = float(np.std(x, ddof=1))
    divisor = max(1.0, 5.0 * std)
    gain = 1.0 / divisor

    row = {
        "recording": name,
        "source_sha256": expected,
        "pooled_sample_std": std,
        "standard_node_gain": gain,
        "standard_node_gain_db": float(20*np.log10(gain)),
        "sample_peak_before": float(np.max(np.abs(x))),
        "sample_peak_after": float(np.max(np.abs(x))*gain),
        "near_full_scale_samples":
            int(np.count_nonzero(np.abs(x) >= 0.999)),
        "original_audio_unchanged": sha(path) == expected
    }

    assert row["original_audio_unchanged"]

    results.append(row)

    print(name, "gain:", gain, flush=True)

    del raw, x

report = {
    "assignment": "MS-02",
    "recorded_at": datetime.now(timezone.utc).isoformat(),
    "scientific_status": "executed",
    "evidence_class": "mixed",
    "comfy_revision": inventory["comfy_revision"],
    "upstream_source_blobs_verified": upstream,
    "installed_source_inventory": sources,
    "model_headers": inventory["model_headers"],
    "source_audit_sha256": inventory["source_audit_sha256"],
    "gain_verification": results,
    "standard_node_gain_unity_for_all": all(
        r["standard_node_gain"] == 1.0 for r in results
    ),
    "findings": [
        "DAV stored tensor precision is entirely FP32.",
        "AR and DiT stored weights include extensive INT8 data.",
        "The Music 3 DAV decoder ends with a tanh activation.",
        "The standard audio node uses pooled standard deviation "
        "attenuation after decoding.",
        "The installed workers directly decode tiled latents "
        "and write floating-point WAV files."
    ],
    "limitations": [
        "Runtime arithmetic precision is not established.",
        "Weight headers do not prove complete weight integrity.",
        "Tanh is part of the trained architecture, not a proven defect.",
        "The gain calculation is a NumPy reconstruction, not "
        "execution of the PyTorch audio node.",
        "No identical-latent decoding comparison has been performed.",
        "Quantization-related quality degradation remains a hypothesis.",
        "Current installed source is not necessarily identical "
        "to the original experimental revision."
    ],
    "gpu_requested": False,
    "new_inference": False,
    "production_source_changes": False,
    "publication": "withheld_pending_authorization"
}

package = work / "package"
package.mkdir()

evidence = package / "signal-path-report.json"
save(evidence, report)

script = package / "verify_gain.py"
shutil.copy2(Path(__file__), script)

files = []

for path in (evidence, script):
    files.append({
        "path": path.name,
        "sha256": sha(path),
        "source_path": "MS-02/" + path.name,
        "source_mtime_ns": path.stat().st_mtime_ns
    })

manifest = {
    "schema_version": 1,
    "project": "music-studio",
    "experiment_id": "MS-02",
    "revision": 1,
    "scientific_status": "executed",
    "evidence_class": "mixed",
    "source": {
        "repository_id": 1427842480,
        "commit": "9eb86fe780853c1822fcdad60589876a38949a3b",
        "commit_context": (
            "Verified public comparison baseline. Installed "
            "source hashes are recorded separately."
        )
    },
    "original_date": "2026-11-28",
    "privacy": "private-research",
    "application_update": {
        "status": "pending",
        "reason": "Signal-path investigation only; no quality fix established."
    },
    "sync_status": "pending",
    "files": files
}

save(package / "manifest.json", manifest)

print("\n=== MS-02 GAIN VERIFICATION ===")
print(json.dumps({
    "results": results,
    "all_unity_gain": report["standard_node_gain_unity_for_all"],
    "report_sha256": sha(evidence)
}, indent=2))

submission = run("research-sync", "submit", str(package))
(work / "submission.json").write_text(submission+"\n")
print(submission)

result = subprocess.run(
    ["research-sync", "run"],
    capture_output=True, text=True
)

(work / "run.json").write_text(result.stdout)
(work / "run-errors.log").write_text(result.stderr)

cfg = tomllib.loads((
    home / ".config/plague-research-sync/config.toml"
).read_text())

receipt_path = (
    Path(cfg["state_dir"]) / "receipts/music-studio--MS-02--1.json"
)

if not receipt_path.is_file():
    print(result.stdout)
    print(result.stderr)
    raise SystemExit("MS-02 academic integration pending")

receipt = load(receipt_path)

assert receipt["repository_id"] == 1472274998
assert receipt["key"] == "music-studio--MS-02--1"

save(work / "verified-receipt.json", receipt)

print("\n=== MS-02 ACADEMIC RECEIPT ===")
print(json.dumps(receipt, indent=2))
