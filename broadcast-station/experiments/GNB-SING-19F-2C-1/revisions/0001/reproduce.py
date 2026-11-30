import ast
import hashlib
import json
import os
import pickletools
import subprocess
import tempfile
import time
import traceback
import urllib.request
import zipfile

from collections import Counter
from pathlib import Path

OUT = Path.cwd()

EXP = "GNB-SING-19F-2C-1"

CODE_REPO = "MLSpeech/FALCON"
CODE_REVISION = "3d6e3d876ebaf2472757720d92222d55dd7410f8"

WEIGHT_REPO = "MLSpeech/FALCON-weights"
WEIGHT_REVISION = "b94a36298af110fd78a6083ca4108f2a288125f7"

WEIGHT_NAME = "falcon_timit_english.pt"

WEIGHT_SHA = (
    "a8f223c6ebdc56506a358ce74748b588"
    "c983ae68a53da45d9bd1ce7c1f3af016"
)

SOURCE_FILES = {
    "next_frame_classifier.py":
        "4e7cdef05a92b8b71ad4b7d5e35135b4b45456b9",
    "utils.py":
        "e8179cf55bc10c1c622a11d58deffd93d00f29ff",
    "predict.py":
        "027af39b6f4551107b0dce4a46a5511820d54eb3",
    "README.md":
        "2d7c09bd77709646116f2c4142170aef786ec310",
    "LICENSE":
        "51cf94e49199749d3a900e50829c075c582b4195",
    "conf/config.yaml":
        "fc0bb954087a73ef77f4e36f81e1ac9e6f48a47d",
    "requirements.txt":
        "21afd20bc8bc3f7daf8bd398998763a0433cdec0"
}

MODEL_ROOT = (
    Path.home() / "Land of Misfit Models"
    / "FALCON-weights" / WEIGHT_REVISION
)

REFERENCES = [
    {
        "citation": (
            "Rousso, R., Cohen, E., and Keshet, J. "
            "(2026). FALCON: Fully Differentiable "
            "Neural Forced Alignment."
        ),
        "url": "https://arxiv.org/abs/2606.25460",
        "application": "Independent speech acoustic reviewer candidate.",
        "limitation": "Speech performance is not singing validation."
    },
    {
        "citation": "FALCON author source repository.",
        "url": (
            "https://github.com/" + CODE_REPO
            + "/tree/" + CODE_REVISION
        ),
        "application": "Pinned architecture and serialization review."
    },
    {
        "citation": "FALCON author-published TIMIT checkpoint.",
        "url": (
            "https://huggingface.co/" + WEIGHT_REPO
            + "/blob/" + WEIGHT_REVISION + "/" + WEIGHT_NAME
        ),
        "application": "Checkpoint identity and MIT license metadata.",
        "limitation": (
            "Underlying corpus agreement and operational rights "
            "have not been independently established."
        )
    },
    {
        "citation": (
            "Garofolo et al. (1993). TIMIT Acoustic-Phonetic "
            "Continuous Speech Corpus, LDC93S1."
        ),
        "url": "https://doi.org/10.35111/17gk-bn40",
        "application": "Original training-corpus provenance.",
        "limitation": "Corpus not acquired in this experiment."
    }
]

RESULT = {
    "experiment": EXP,
    "revision": 1,
    "complete": False,
    "weight_identity_verified": False,
    "source_identity_verified": False,
    "runtime_qualified": False,
    "model_loaded": False,
    "checkpoint_deserialized": False,
    "new_inference": False,
    "cpu_inference": False,
    "gpu_inference": False,
    "packages_installed": False,
    "training_data_acquired": False,
    "production_changes": False,
    "commercial_use_qualified": False,
    "research_scope": "Private noncommercial research",
    "references": REFERENCES,
    "ai_assistance": "ChatGPT"
}

def save(name, value):
    path = OUT / name
    temp = path.with_suffix(path.suffix + ".tmp")

    temp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )

    temp.replace(path)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def git_blob(data):
    return hashlib.sha1(
        f"blob {len(data)}\0".encode() + data
    ).hexdigest()

def fetch_source():
    folder = OUT / "private-upstream-source"
    folder.mkdir()

    inventory = []

    for name, expected in SOURCE_FILES.items():
        data = subprocess.check_output([
            "gh", "api",
            "-H", "Accept: application/vnd.github.raw+json",
            f"repos/{CODE_REPO}/contents/{name}"
            f"?ref={CODE_REVISION}"
        ])

        require(
            git_blob(data) == expected,
            "Pinned source blob mismatch: " + name
        )

        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

        if path.suffix == ".py":
            ast.parse(data.decode())

        inventory.append({
            "filename": name,
            "git_blob": expected,
            "sha256": sha(path),
            "bytes": len(data)
        })

        print("Verified source:", name, flush=True)

    license_text = (folder / "LICENSE").read_text()

    require(
        "MIT License" in license_text,
        "Unexpected upstream source license"
    )

    RESULT["source_identity_verified"] = True

    save("source-inventory.json", inventory)

    return folder

def fetch_metadata():
    url = (
        "https://huggingface.co/api/models/"
        + WEIGHT_REPO + "/revision/" + WEIGHT_REVISION
        + "?blobs=true"
    )

    with urllib.request.urlopen(url, timeout=60) as response:
        data = json.load(response)

    require(
        data["sha"] == WEIGHT_REVISION,
        "Model revision changed"
    )

    require(
        data.get("cardData", {}).get("license") == "mit",
        "Weight license metadata changed"
    )

    matches = [
        x for x in data["siblings"]
        if x["rfilename"] == WEIGHT_NAME
    ]

    require(
        len(matches) == 1,
        "Pinned checkpoint metadata unavailable"
    )

    asset = matches[0]

    require(
        asset.get("lfs", {}).get("sha256") == WEIGHT_SHA,
        "Advertised checkpoint checksum changed"
    )

    expected_size = asset.get(
        "size", asset.get("lfs", {}).get("size")
    )

    require(
        isinstance(expected_size, int) and expected_size > 0,
        "Missing checkpoint size"
    )

    save("private-model-metadata.json", data)

    save("model-provenance.json", {
        "repository": WEIGHT_REPO,
        "revision": WEIGHT_REVISION,
        "filename": WEIGHT_NAME,
        "license_metadata": "mit",
        "advertised_sha256": WEIGHT_SHA,
        "advertised_bytes": expected_size,
        "underlying_corpus": "TIMIT LDC93S1",
        "commercial_use_qualified": False
    })

    return expected_size

def acquire(expected_size):
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)

    target = MODEL_ROOT / WEIGHT_NAME

    if target.exists():
        require(
            target.is_file() and not target.is_symlink(),
            "Existing checkpoint is not a regular file"
        )

        require(
            target.stat().st_size == expected_size
            and sha(target) == WEIGHT_SHA,
            "Existing checkpoint does not match pinned identity"
        )

        disposition = "reused_verified"

    else:
        fd, name = tempfile.mkstemp(
            prefix=".falcon-acquisition-",
            suffix=".partial",
            dir=MODEL_ROOT
        )

        os.close(fd)
        partial = Path(name)

        url = (
            "https://huggingface.co/" + WEIGHT_REPO
            + "/resolve/" + WEIGHT_REVISION + "/" + WEIGHT_NAME
        )

        subprocess.run([
            "curl", "--fail", "--location",
            "--retry", "2",
            "--connect-timeout", "30",
            "--output", str(partial),
            url
        ], check=True)

        require(
            partial.stat().st_size == expected_size,
            "Downloaded checkpoint size mismatch"
        )

        require(
            sha(partial) == WEIGHT_SHA,
            "Downloaded checkpoint SHA256 mismatch"
        )

        # Atomic installation without replacing another file.
        os.link(partial, target)
        partial.unlink()

        disposition = "downloaded_verified"

    RESULT.update({
        "weight_identity_verified": True,
        "weight_sha256": WEIGHT_SHA,
        "weight_bytes": target.stat().st_size,
        "acquisition_disposition": disposition
    })

    save("private-storage.json", {
        "checkpoint": str(target),
        "sha256": WEIGHT_SHA,
        "disposition": disposition
    })

    save("results.json", RESULT)

    print("=== CHECKPOINT IDENTITY VERIFIED ===", flush=True)

    return target

def inspect_serialization(path):
    # Static inspection only.
    # Never invoke pickle.load, torch.load, or dill.loads.

    require(
        zipfile.is_zipfile(path),
        "Checkpoint is not a modern ZIP serialization archive"
    )

    with zipfile.ZipFile(path) as z:
        members = z.infolist()

        require(
            len({x.filename for x in members}) == len(members),
            "Duplicate archive members"
        )

        matches = [
            x for x in members
            if x.filename.endswith("/data.pkl")
            or x.filename == "data.pkl"
        ]

        require(
            len(matches) == 1,
            "Unexpected serialized checkpoint structure"
        )

        entry = matches[0]

        require(
            entry.file_size <= 32 * 1024 * 1024,
            "Serialization metadata exceeds inspection limit"
        )

        data = z.read(entry)

    opcodes = Counter()
    globals_seen = set()

    for opcode, argument, offset in pickletools.genops(data):
        opcodes[opcode.name] += 1

        if opcode.name == "GLOBAL":
            globals_seen.add(str(argument))

    result = {
        "archive_format": "PyTorch ZIP candidate",
        "archive_members": len(members),
        "pickle_metadata_bytes": len(data),
        "pickle_metadata_sha256": (
            hashlib.sha256(data).hexdigest()
        ),
        "explicit_global_references": sorted(globals_seen),
        "opcode_counts": dict(sorted(opcodes.items())),
        "stack_global_count": opcodes.get("STACK_GLOBAL", 0),
        "reduce_count": opcodes.get("REDUCE", 0),
        "build_count": opcodes.get("BUILD", 0),
        "deserialization_performed": False,
        "safe_loading_qualified": False,
        "limitation": (
            "Static opcode inspection does not prove "
            "safe deserialization or tensor compatibility."
        )
    }

    save("serialization-inspection.json", result)

    return result

def architecture(folder):
    path = folder / "next_frame_classifier.py"
    source = path.read_text()

    tree = ast.parse(source)
    convolutions = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if not (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "Conv1d"
        ):
            continue

        kw = {x.arg: x.value for x in node.keywords}

        convolutions.append({
            "kernel": ast.literal_eval(kw["kernel_size"]),
            "stride": ast.literal_eval(kw["stride"]),
            "padding": ast.literal_eval(kw["padding"])
        })

    expected = [
        (10, 5, 0), (8, 4, 0), (4, 2, 0),
        (4, 2, 0), (4, 2, 0)
    ]

    require(
        [
            (x["kernel"], x["stride"], x["padding"])
            for x in convolutions
        ] == expected,
        "Pinned encoder geometry changed"
    )

    stride = 1
    receptive = 1

    for layer in convolutions:
        receptive += (layer["kernel"]-1)*stride
        stride *= layer["stride"]

    require(
        stride == 160 and receptive == 465,
        "Unexpected native convolution geometry"
    )

    for fragment in (
        "self.enc(spect.unsqueeze(1))",
        "F.normalize(z, dim=-1)",
        "self.bi_lstm(z)",
        "self.fc(z_bilstm)"
    ):
        require(
            fragment in source,
            "Head extraction anchor changed"
        )

    loader = (folder / "predict.py").read_text()
    decoder = (folder / "utils.py").read_text()

    geometry = {
        "sample_rate": 16000,
        "convolutions": convolutions,
        "stride_samples": stride,
        "receptive_field_samples": receptive,
        "first_center_samples": (receptive-1)/2,
        "first_center_ms": (
            (receptive-1)/2/16000*1000
        ),
        "nominal_frame_ms": stride/16000*1000,
        "upstream_clock_samples_per_frame": (
            161.34011627906978
        ),
        "upstream_clock_slope_difference_ms_per_second": (
            (161.34011627906978/160-1)*1000
        ),
        "upstream_loader_uses_dill": (
            "dill.loads" in loader
        ),
        "upstream_dense_decoder_present": (
            "(n, T, T)" in decoder
        ),
        "native_head_extraction_anchors_verified": True,
        "clock_runtime_validated": False,
        "gpu_runtime_validated": False
    }

    save("architecture-qualification.json", geometry)

    return geometry

def report():
    lines = [
        "# GNB-SING-19F-2C-1: FALCON acquisition qualification",
        "",
        "## Scope",
        "",
        "Acquire the pinned author-published English TIMIT "
        "checkpoint for private noncommercial research. "
        "Verify source and checkpoint identity, inspect "
        "serialization statically, and establish the "
        "source-derived native clock geometry [1–4].",
        "",
        "The author publishes MIT weight metadata. "
        "This does not independently establish underlying "
        "training-corpus rights or commercial deployment rights.",
        "",
        "No checkpoint deserialization, model loading, "
        "training-data acquisition, dependency installation, "
        "neural inference or production changes.",
        "",
        "## Results",
        ""
    ]

    for key in (
        "complete",
        "source_identity_verified",
        "weight_identity_verified",
        "weight_sha256",
        "weight_bytes",
        "acquisition_disposition",
        "runtime_qualified",
        "checkpoint_deserialized"
    ):
        lines.append(f"- {key}: {RESULT.get(key)}")

    lines.extend([
        "",
        "## Limitations and next step",
        "",
        "Static inspection is not safe-loading qualification. "
        "Use a separately qualified isolated loading path. "
        "No arbitrary allowlisting or unrestricted pickle execution. "
        "All subsequent neural inference must use the qualified "
        "ROCm GPU runtime and established shared GPU protocol.",
        "",
        "The proposed head-only adapter must avoid the upstream "
        "dense alignment decoder, preserve raw class logits and "
        "native similarity evidence, and qualify native clocks "
        "without reference-fitted offsets.",
        "",
        "No blind recognition acceptance or singing performance "
        "has been established.",
        "",
        "Prospective blind recognition remains governed by at least "
        "98% normalized accuracy and zero unsupported hallucinations "
        "or insertions.",
        "",
        "AI assistance: ChatGPT.",
        "",
        "## References",
        ""
    ])

    for i, ref in enumerate(REFERENCES, 1):
        lines.extend([
            f"[{i}] {ref['citation']}",
            "",
            ref["url"],
            "",
            ref["application"],
            ref.get("limitation", ""),
            ""
        ])

    (OUT / "report.md").write_text(
        "\n".join(lines) + "\n"
    )

def main():
    started = time.monotonic()

    folder = fetch_source()
    geometry = architecture(folder)

    size = fetch_metadata()
    path = acquire(size)
    serialization = inspect_serialization(path)

    RESULT.update({
        "complete": True,
        "architecture": geometry,
        "serialization": serialization,
        "elapsed_seconds": time.monotonic()-started,
        "next_step": (
            "Safe state extraction and qualified ROCm "
            "head-only inference runtime"
        )
    })

    save("results.json", RESULT)
    report()

    save("status.json", {
        "scientific_status": "executed"
    })

    print("=== STATIC ACQUISITION QUALIFICATION COMPLETE ===")

if __name__ == "__main__":
    for name in (
        "source-inventory.json",
        "model-provenance.json",
        "serialization-inspection.json",
        "architecture-qualification.json"
    ):
        save(name, {"complete": False})

    save("results.json", RESULT)
    report()

    try:
        main()

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)
        report()

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        raise
