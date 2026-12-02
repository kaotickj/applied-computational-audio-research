import ast
import hashlib
import json
import os
import runpy
import subprocess
import sys
import time
import tomllib
import traceback

from pathlib import Path

ROOT = Path.home() / "AgentShared/research"
OUT = Path.cwd()
EXP = "GNB-SING-19F-2C-4"

RECORDINGS = [
    "JLEE_05",
    "JTAN_07",
    "KENN_04",
    "MCUR_10",
]

FALCON_COMMIT = "3d6e3d876ebaf2472757720d92222d55dd7410f8"

PARENT_RUNNER_SHA = (
    "8e8b8a7c899fedd830e346ce378c46d925"
    "d6df6e4b3d55b4116fa8fe253955c1"
)

AUDIO_RUNNER_SHA = (
    "fc91523b54ab44b1ffbde3cf199b65196"
    "fb26d3546d0cdb7f9e42d1eda85bd6c"
)

CONTROLLER_SHA = (
    "0904f0da6baf6ffce6c0241c5d9f0436"
    "4d723133e823317a0fc6887d6195ac2f"
)

REFERENCES = [
    {
        "citation": (
            "Rousso, R., Cohen, E., and Keshet, J. (2026). "
            "Fully Differentiable Neural Forced Alignment "
            "via Soft Dynamic Programming."
        ),
        "url": "https://doi.org/10.48550/arXiv.2606.25460",
        "application": (
            "Complementary acoustic representation and "
            "phoneme classification."
        ),
        "limitation": (
            "Speech findings do not establish singing accuracy."
        ),
    },
    {
        "citation": (
            "Duan, Z., Fang, H., Li, B., Sim, K. C., "
            "and Wang, Y. (2013). The NUS Sung and Spoken "
            "Lyrics Corpus: A Quantitative Comparison "
            "of Singing and Speech."
        ),
        "url": "https://doi.org/10.1109/APSIPA.2013.6694316",
        "application": "Natural-development corpus provenance.",
    },
    {
        "citation": "FALCON pinned author implementation",
        "url": (
            "https://github.com/MLSpeech/FALCON/tree/"
            + FALCON_COMMIT
        ),
        "application": (
            "Acoustic encoder, recurrent context, "
            "classifier and latent cosine."
        ),
    },
    {
        "citation": "GNB-SING-19F-2C-3, revision 1",
        "url": (
            "https://github.com/kaotickj/"
            "applied-computational-audio-research/tree/"
            "39b29cd19b321a97ea631eb2b3a40f0d7697cd63/"
            "broadcast-station/experiments/"
            "GNB-SING-19F-2C-3/revisions/0001"
        ),
        "application": "Qualified ROCm loader and acoustic head.",
    },
    {
        "citation": "GNB-SING-18A, revision 1",
        "url": (
            "https://github.com/kaotickj/"
            "applied-computational-audio-research/tree/"
            "4c4ce61af448788736846f24c5866f8ac336274d/"
            "broadcast-station/experiments/"
            "GNB-SING-18A/revisions/0001"
        ),
        "application": (
            "Frozen waveform identity and resampling provenance."
        ),
    },
]

PROTOCOL = {
    "experiment": EXP,
    "revision": 1,
    "recordings": RECORDINGS,
    "benchmark_class": "Previously exposed natural development corpus",
    "research_only_corpus": True,
    "source_sample_rate": 44100,
    "target_sample_rate": 16000,
    "resample_up": 160,
    "resample_down": 441,
    "resample_window": ["kaiser", 5.0],
    "resample_padtype": "constant",
    "gain_normalization": False,
    "silence_trimming": False,
    "full_recording_context": True,
    "independent_chunking": False,
    "gpu_required": True,
    "cpu_neural_inference": False,
    "precision": "float32",
    "receptive_field_samples": 465,
    "frame_stride_samples": 160,
    "first_center_samples": 232,
    "first_pair_midpoint_samples": 312,
    "upstream_legacy_step_samples": 161.34011627906978,
    "reference_timestamps_opened": False,
    "lexical_conditioning": False,
    "dense_decoder": False,
    "scoring": False,
    "fitted_offsets": False,
    "fitted_fusion_weights": False,
    "cosine_is_calibrated_boundary_probability": False,
    "production_changes": False,
    "references": REFERENCES,
    "ai_assistance": "ChatGPT",
}

RESULT = {
    "experiment": EXP,
    "revision": 1,
    "complete": False,
    "capture_complete": False,
    "gpu_used": False,
    "cpu_inference": False,
    "research_only_corpus": True,
    "new_downloads": False,
    "packages_installed": False,
    "reference_timestamps_opened": False,
    "lexical_conditioning": False,
    "dense_decoder_executed": False,
    "natural_alignment_accuracy_established": False,
    "recognition_accuracy_established": False,
    "production_changes": False,
    "weights_publication": False,
    "raw_corpus_publication": False,
    "references": REFERENCES,
    "ai_assistance": "ChatGPT",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()


def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def job(exp):
    return f"broadcast-station--{exp}--1"


def journal(exp):
    return ROOT / "experiment-journals" / job(exp)


def private(exp):
    return Path(
        read(journal(exp) / "registration.json")["evidence_root"]
    )


def state_dir():
    config = Path(
        os.environ.get(
            "XDG_CONFIG_HOME",
            str(Path.home() / ".config"),
        )
    ) / "plague-research-sync/config.toml"

    with config.open("rb") as f:
        return Path(
            tomllib.load(f)["state_dir"]
        ).expanduser()


def receipt(exp, expected_commit=None, executed=True):
    j = journal(exp)

    original = read(
        state_dir() / "receipts" / (job(exp) + ".json")
    )

    attached = read(j / "academic-receipt.json")
    finalization = read(j / "finalization.json")

    require(
        original == attached,
        "Original receipt mismatch: " + exp,
    )

    require(
        original["key"] == job(exp)
        and original["repository_id"] == 1472274998
        and original["repository"] ==
            "kaotickj/applied-computational-audio-research"
        and original["branch"] == "main"
        and original["verified_at"],
        "Receipt identity mismatch: " + exp,
    )

    require(
        finalization["academic"] == "verified"
        and finalization["commit"] == original["commit"],
        "Finalization mismatch: " + exp,
    )

    if executed:
        require(
            finalization["outcome"] == "executed"
            and finalization["exit_code"] == 0,
            "Required parent execution unsuccessful: " + exp,
        )

    if expected_commit:
        require(
            original["commit"] == expected_commit,
            "Immutable commit mismatch: " + exp,
        )

    package = j / "package"
    manifest = read(package / "manifest.json")

    manifest_hash = hashlib.sha256(
        canonical(manifest)
    ).hexdigest()

    require(
        manifest_hash == original["manifest_sha256"],
        "Manifest checksum mismatch: " + exp,
    )

    require(
        original["source"] == manifest["source"]
        and original["application_update"]
            == manifest["application_update"],
        "Manifest provenance mismatch: " + exp,
    )

    prefix = (
        f"{manifest['project']}/experiments/"
        f"{manifest['experiment_id']}/revisions/"
        f"{manifest['revision']:04d}/"
    )

    for item in manifest["files"]:
        actual = sha(package / item["path"])

        require(
            actual == item["sha256"]
            == original["files"][prefix + item["path"]],
            "Evidence checksum mismatch: "
            + exp + "/" + item["path"],
        )

    require(
        original["files"][prefix + "manifest.json"]
        == manifest_hash,
        "Receipt manifest mismatch: " + exp,
    )

    return package, original


def verified(path, expected):
    require(
        sha(path) == expected,
        "Pinned evidence mismatch: " + path.name,
    )
    return path


def parent_sources():
    falcon, _ = receipt(
        "GNB-SING-19F-2C-3",
        "39b29cd19b321a97ea631eb2b3a40f0d7697cd63",
    )

    _, report = receipt(
        "GNB-SING-19F-2C-3-REPORT",
        "a8c18404f331c23d4d520c41cf5b5e00d33e8c6e",
    )

    require(
        report["application_update"]["status"] == "verified"
        and report["application_update"]["commit"]
        == "43d9ef3c3cbdcc119227439e8304770afb5e52b4",
        "Previous application reporting incomplete",
    )

    result = read(
        verified(
            falcon / "results.json",
            "fb878f5139178458f2159068dd8cb4fe9e536deccffaea949fb522a123571862",
        )
    )

    require(
        result["complete"]
        and result["runtime_qualified"]
        and result["gpu_used"]
        and result["strict_state_load"]
        and result["state_tensors"] == 71
        and result["fixtures_passed"] == 7,
        "Parent runtime not qualified",
    )

    qualified = verified(
        falcon / "reproduce.py",
        PARENT_RUNNER_SHA,
    )

    natural, _ = receipt(
        "GNB-SING-17D",
        "4541d745b28feeeaee537f7fc373af45e8272631",
    )

    acoustics, _ = receipt(
        "GNB-SING-18A",
        "4c4ce61af448788736846f24c5866f8ac336274d",
    )

    rights, _ = receipt("GNB-SING-17C-R3")

    reviewed_rights = read(
        verified(
            rights / "rights-review.json",
            "537353d06955cc194e8dd130d243782b560b7602330d0d38a76b01b38ad66f0c",
        )
    )

    require(
        reviewed_rights["research_only_data"]
        and reviewed_rights["owner_authorized_research_test"]
        and not reviewed_rights["raw_redistribution"]
        and not reviewed_rights["production_training"],
        "Corpus rights qualification missing",
    )

    acquired = read(
        verified(
            rights / "results.json",
            "71a36038b454ab75bdb733260345182f42baea40ee63fcae5cabed17f0bbd9d2",
        )
    )

    require(
        acquired["official_rights_verified"]
        and acquired["wav_downloads"] == 4
        and acquired["selected_recordings"] == RECORDINGS,
        "Acquired corpus identity mismatch",
    )

    audio_runner = verified(
        acoustics / "reproduce.py",
        AUDIO_RUNNER_SHA,
    )

    pilot = read(
        verified(
            natural / "natural-pilot-freeze.json",
            "053eff99f0584f893c6234eb110e979d6fcbe472e5ceb0e7f10b0c2624df6eec",
        )
    )

    require(
        pilot["pilot_frozen"]
        and pilot["recordings"] == RECORDINGS
        and pilot["eligible_lexical_occurrences"] == 1846,
        "Natural pilot identity mismatch",
    )

    raw_inputs = read(
        verified(
            private("GNB-SING-17D")
            / "private-inference-inputs.json",
            pilot["private_inference_manifest_sha256"],
        )
    )

    # Exclude target sequences and annotation data.
    inputs = [
        {
            key: item[key]
            for key in (
                "recording",
                "audio_path",
                "audio_sha256",
                "audio_properties",
            )
        }
        for item in raw_inputs
    ]

    del raw_inputs

    require(
        [item["recording"] for item in inputs] == RECORDINGS,
        "Input recording inventory changed",
    )

    alternate_rows = read(
        verified(
            acoustics / "alternate-emission-inventory.json",
            "a0e189ca1f06e3e1aa96328969c49488f914f7ec66e7a1cc5290bf34d98ea1dc",
        )
    )

    alternate = {
        item["recording"]: item
        for item in alternate_rows
    }

    require(
        set(alternate) == set(RECORDINGS),
        "Alternate capture inventory mismatch",
    )

    for item in inputs:
        require(
            item["audio_sha256"]
            == alternate[item["recording"]]["audio_sha256"],
            "Frozen waveform identity mismatch",
        )

    return qualified, audio_runner, inputs, alternate, result


def derive_loader(path):
    tree = ast.parse(path.read_text())

    workers = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "gpu_worker"
    ]

    require(len(workers) == 1, "Parent worker ambiguity")

    worker = workers[0]

    anchors = [
        i for i, node in enumerate(worker.body)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "rng"
            for target in node.targets
        )
    ]

    require(
        len(anchors) == 1,
        "Model loader cutoff ambiguity",
    )

    worker.name = "load_qualified_falcon"
    worker.body = worker.body[:anchors[0]]

    worker.body.append(
        ast.Return(
            value=ast.Tuple(
                elts=[
                    ast.Name(id="model", ctx=ast.Load()),
                    ast.Name(id="phones", ctx=ast.Load()),
                    ast.Name(id="device", ctx=ast.Load()),
                ],
                ctx=ast.Load(),
            )
        )
    )

    module = ast.fix_missing_locations(
        ast.Module(body=[worker], type_ignores=[])
    )

    return compile(
        module,
        "<qualified-parent-loader>",
        "exec",
    )


def verify_controller():
    controller = Path.home() / "AgentShared/gpu/controller.py"

    qualification = read(
        controller.parent / "qualification/receipt.json"
    )

    require(
        sha(controller)
        == CONTROLLER_SHA
        == qualification["files"]["controller.py"],
        "GPU controller qualification mismatch",
    )

    require(
        Path("/run/lock/gnb-ai-gpu.lock").exists(),
        "Shared GPU coordination lock missing",
    )

    return controller


def preflight():
    qualified, audio_runner, inputs, alternate, parent = (
        parent_sources()
    )

    derive_loader(qualified)
    verify_controller()

    namespace = runpy.run_path(
        str(qualified),
        run_name="qualified_falcon_parent",
    )

    namespace["verified_sources"]()

    for item in inputs:
        verified(
            Path(item["audio_path"]),
            item["audio_sha256"],
        )

    print("VERIFIED: Original parent receipts")
    print("VERIFIED: Corpus rights and recording identity")
    print("VERIFIED: Qualified FALCON loader and weights")
    print("VERIFIED: Existing GPU controller")
    print("VERIFIED: No model or corpus acquisition required")


def gpu_worker():
    import numpy as np
    import scipy
    import torch
    import torch.nn.functional as F

    from scipy.signal import resample_poly

    qualified, audio_runner, inputs, alternate, parent = (
        parent_sources()
    )

    require(
        bool(torch.version.hip)
        and torch.cuda.is_available(),
        "ROCm runtime unavailable",
    )

    require(
        str(torch.__version__) == parent["torch_version"]
        and str(torch.version.hip) == parent["hip_version"]
        and torch.cuda.get_device_name(0) == parent["device_name"],
        "Runtime differs from qualified checkpoint",
    )

    torch.manual_seed(20261201)

    namespace = runpy.run_path(
        str(qualified),
        run_name="qualified_falcon_parent",
    )

    loader_globals = namespace["gpu_worker"].__globals__

    exec(
        derive_loader(qualified),
        loader_globals,
    )

    model, phones, device = (
        loader_globals["load_qualified_falcon"]()
    )

    audio_namespace = runpy.run_path(
        str(audio_runner),
        run_name="qualified_audio_parent",
    )

    audio_pcm = audio_namespace["audio_pcm"]

    output = OUT / "private-falcon-emissions"
    output.mkdir(exist_ok=False)

    inventory = []
    save("capture-inventory.json", inventory)

    runtime = {
        "torch_version": str(torch.__version__),
        "hip_version": str(torch.version.hip),
        "device_name": torch.cuda.get_device_name(device),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "state_tensors": len(model.state_dict()),
        "strict_state_load": True,
        "class_order": phones,
        "parent_runner_sha256": sha(qualified),
        "audio_runner_sha256": sha(audio_runner),
        "gpu_required": True,
        "cpu_neural_fallback": False,
    }

    save("runtime.json", runtime)

    for item in inputs:
        name = item["recording"]

        print(
            "=== FALCON FULL RECORDING:", name, "===",
            flush=True,
        )

        audio = audio_pcm(item)

        require(
            np.isfinite(audio).all(),
            "Nonfinite source waveform",
        )

        resampled = resample_poly(
            audio,
            160,
            441,
            window=("kaiser", 5.0),
            padtype="constant",
        ).astype("<f4")

        n = len(resampled)

        require(
            n == (len(audio) * 160 + 440) // 441,
            "Resampling geometry mismatch",
        )

        digest = hashlib.sha256(
            resampled.tobytes(order="C")
        ).hexdigest()

        require(
            digest == alternate[name]["resampled_pcm_sha256"],
            "Frozen 18A resampled PCM mismatch",
        )

        require(
            n >= 465 and np.isfinite(resampled).all(),
            "Invalid FALCON waveform",
        )

        frames = 1 + (n - 465) // 160

        require(frames >= 2, "Insufficient acoustic frames")

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        started = time.monotonic()

        with torch.inference_mode():
            waveform = (
                torch.from_numpy(resampled)
                .unsqueeze(0)
                .to(device)
            )

            latent = F.normalize(
                model.enc(waveform.unsqueeze(1)),
                dim=-1,
            )

            contextual, _ = model.bi_lstm(latent)
            logits = model.fc(contextual)

            cosine = model.score(
                latent[:, :-1],
                latent[:, 1:],
            )

            require(
                tuple(latent.shape) == (1, frames, 64),
                "Latent geometry mismatch",
            )

            require(
                tuple(contextual.shape) == (1, frames, 1024),
                "Recurrent geometry mismatch",
            )

            require(
                tuple(logits.shape) == (1, frames, 39),
                "Classifier geometry mismatch",
            )

            require(
                tuple(cosine.shape) == (1, frames - 1),
                "Cosine geometry mismatch",
            )

            for tensor in (
                latent,
                contextual,
                logits,
                cosine,
            ):
                require(
                    tensor.is_cuda
                    and bool(torch.isfinite(tensor).all()),
                    "Invalid GPU acoustic output",
                )

            require(
                bool((cosine.abs() <= 1.00001).all()),
                "Cosine outside numerical range",
            )

            torch.testing.assert_close(
                logits,
                contextual @ model.fc.weight.T + model.fc.bias,
                atol=1e-5,
                rtol=1e-4,
            )

            probabilities = torch.softmax(logits, dim=-1)

            torch.testing.assert_close(
                probabilities.sum(dim=-1),
                torch.ones_like(probabilities[..., 0]),
                atol=1e-5,
                rtol=1e-4,
            )

            torch.cuda.synchronize(device)

            inference_seconds = time.monotonic() - started

            peak_allocated = int(
                torch.cuda.max_memory_allocated(device)
            )

            peak_reserved = int(
                torch.cuda.max_memory_reserved(device)
            )

            raw_logits = logits[0].float().cpu().numpy().copy()
            raw_cosine = cosine[0].float().cpu().numpy().copy()

            raw_latents = (
                latent[0].float().cpu().numpy().copy()
            )

        centers = (
            232 + 160 * np.arange(frames, dtype=np.int64)
        )

        pair_midpoints = (
            312 + 160 * np.arange(frames - 1, dtype=np.int64)
        )

        valid_starts = (
            160 * np.arange(frames, dtype=np.int64)
        )

        valid_ends = valid_starts + 465

        require(
            int(valid_ends[-1]) <= n,
            "Convolution exceeds waveform extent",
        )

        require(
            n - int(valid_ends[-1]) < 160,
            "Final valid frame omitted",
        )

        path = output / f"{name}.npz"

        np.savez_compressed(
            path,
            logits=raw_logits,
            normalized_latents=raw_latents,
            adjacent_cosine_similarity=raw_cosine,
            adjacent_cosine_dissimilarity=1.0 - raw_cosine,
            frame_centers_samples=centers,
            frame_centers_seconds=centers / 16000,
            adjacent_pair_midpoints_samples=pair_midpoints,
            adjacent_pair_midpoints_seconds=pair_midpoints / 16000,
            receptive_start_samples=valid_starts,
            receptive_end_exclusive_samples=valid_ends,
            upstream_legacy_clock_seconds=(
                np.arange(frames, dtype=np.float64)
                * 161.34011627906978 / 16000
            ),
        )

        with np.load(path, allow_pickle=False) as saved:
            require(
                saved["logits"].shape == (frames, 39)
                and saved["normalized_latents"].shape
                    == (frames, 64)
                and saved["adjacent_cosine_similarity"].shape
                    == (frames - 1,)
                and np.array_equal(saved["logits"], raw_logits)
                and np.array_equal(
                    saved["adjacent_cosine_similarity"],
                    raw_cosine,
                ),
                "Saved acoustic evidence mismatch",
            )

        inventory.append({
            "recording": name,
            "source_audio_sha256": item["audio_sha256"],
            "resampled_pcm_sha256": digest,
            "resampled_pcm_matches_18a": True,
            "source_samples": len(audio),
            "resampled_samples": n,
            "duration_seconds": len(audio) / 44100,
            "frames": frames,
            "adjacent_pairs": frames - 1,
            "first_center_samples": int(centers[0]),
            "last_center_samples": int(centers[-1]),
            "trailing_uncovered_samples": (
                n - int(valid_ends[-1])
            ),
            "artifact_sha256": sha(path),
            "finite_outputs": True,
            "arithmetic_check_passed": True,
            "full_recording_context": True,
            "inference_seconds": inference_seconds,
            "peak_gpu_allocated_bytes": peak_allocated,
            "peak_gpu_reserved_bytes": peak_reserved,
        })

        save("capture-inventory.json", inventory)

        print(
            f"PASS {name}: {frames} frames, "
            f"{frames - 1} pairs, "
            f"{inference_seconds:.3f}s, "
            f"{peak_allocated / 1048576:.1f} MiB allocated",
            flush=True,
        )

        del waveform, latent, contextual
        del logits, cosine, probabilities
        del raw_logits, raw_latents, raw_cosine
        del audio, resampled

        torch.cuda.synchronize(device)

    require(
        len(inventory) == 4,
        "Natural acoustic capture incomplete",
    )

    freeze = {
        "complete": True,
        "recordings": len(inventory),
        "frames": sum(row["frames"] for row in inventory),
        "adjacent_pairs": sum(
            row["adjacent_pairs"] for row in inventory
        ),
        "audio_seconds": sum(
            row["duration_seconds"] for row in inventory
        ),
        "inventory_sha256": sha(OUT / "capture-inventory.json"),
        "protocol_sha256": sha(OUT / "protocol.json"),
        "runtime_sha256": sha(OUT / "runtime.json"),
        "references_opened": False,
        "lexical_conditioning": False,
        "gpu_execution": True,
        "full_recording_context": True,
        "outputs_frozen": True,
        "alignment_scored": False,
    }

    save("capture-freeze.json", freeze)

    print("=== ALL FALCON ACOUSTIC EVIDENCE FROZEN ===")


def main():
    started = time.monotonic()

    save("results.json", RESULT)
    save("protocol.json", PROTOCOL)
    save("status.json", {"scientific_status": "incomplete"})

    try:
        parent_sources()
        controller = verify_controller()

        process = subprocess.run([
            "/usr/bin/python3",
            str(controller),
            "--evidence-root",
            str(OUT / "private-controller"),
            "--",
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--gpu-worker",
        ])

        RESULT["gpu_controller_exit_code"] = process.returncode

        require(
            process.returncode == 0,
            "Guarded natural capture failed; no CPU fallback",
        )

        freeze_path = OUT / "capture-freeze.json"
        freeze = read(freeze_path)

        require(
            freeze["complete"]
            and freeze["outputs_frozen"]
            and freeze["gpu_execution"]
            and freeze["recordings"] == 4
            and not freeze["references_opened"],
            "Acoustic evidence freeze incomplete",
        )

        inventory = read(
            verified(
                OUT / "capture-inventory.json",
                freeze["inventory_sha256"],
            )
        )

        verified(
            OUT / "runtime.json",
            freeze["runtime_sha256"],
        )

        verified(
            OUT / "protocol.json",
            freeze["protocol_sha256"],
        )

        for row in inventory:
            verified(
                OUT / "private-falcon-emissions"
                / (row["recording"] + ".npz"),
                row["artifact_sha256"],
            )

        RESULT.update({
            "complete": True,
            "capture_complete": True,
            "gpu_used": True,
            "recordings": freeze["recordings"],
            "frames": freeze["frames"],
            "adjacent_pairs": freeze["adjacent_pairs"],
            "audio_seconds": freeze["audio_seconds"],
            "capture_freeze_sha256": sha(freeze_path),
            "all_resampled_inputs_match_18a": all(
                row["resampled_pcm_matches_18a"]
                for row in inventory
            ),
            "full_recording_context": True,
            "recording_results": inventory,
            "runtime": read(OUT / "runtime.json"),
            "peak_gpu_allocated_bytes": max(
                row["peak_gpu_allocated_bytes"]
                for row in inventory
            ),
            "elapsed_seconds": time.monotonic() - started,
            "limitations": [
                "Previously exposed natural development recordings.",
                "Acoustic capture only; no alignment accuracy scored.",
                "Native geometry is not physical boundary truth.",
                "Cosine dissimilarity is not calibrated probability.",
                "Class mapping remains a separate comparison task.",
                "No independent holdout or recognition validation.",
                "No production promotion.",
            ],
        })

        save("results.json", RESULT)
        save("status.json", {"scientific_status": "executed"})

        print(json.dumps(RESULT, indent=2), flush=True)

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["capture_complete"] = False
        RESULT["error_type"] = type(exc).__name__

        progress = OUT / "capture-inventory.json"

        if progress.exists():
            RESULT["completed_recording_count"] = len(
                read(progress)
            )

            RESULT["gpu_used"] = (
                RESULT["completed_recording_count"] > 0
            )

        save("results.json", RESULT)
        save("status.json", {"scientific_status": "failed"})

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        raise


def final_checkpoint():
    science_package, science = receipt(
        EXP,
        executed=False,
    )

    _, reporting = receipt(EXP + "-REPORT")

    application = reporting["application_update"]

    require(
        application["status"] == "verified",
        "Application reporting remains pending",
    )

    master = Path.home() / "AgentShared/AGENTS.md"

    for exp in (EXP, EXP + "-REPORT"):
        key = job(exp)

        require(
            f"<!-- research-continuity:{key} -->"
            in master.read_text(),
            "Central continuity marker missing",
        )

        original = state_dir() / "receipts" / (key + ".json")

        print("=== ORIGINAL RESEARCH SYNC RECEIPT ===")
        print(original.read_text())

        (
            OUT / ("private-" + key + "-receipt.json")
        ).write_bytes(original.read_bytes())

        print("RECEIPT AND PACKAGE EVIDENCE VERIFIED")

    results = read(science_package / "results.json")

    summary = {
        "experiment": EXP,
        "results": results,
        "scientific_commit": science["commit"],
        "reporting_commit": reporting["commit"],
        "application_update": application,
        "evidence_directory": str(OUT),
        "central_sha256": sha(master),
        "original_receipts_verified": True,
        "central_continuity_verified": True,
    }

    save("private-final-checkpoint.json", summary)

    print("=== FINAL EXPERIMENT CHECKPOINT ===")
    print(json.dumps(summary, indent=2))

    if results.get("complete") and results.get("capture_complete"):
        print("=== GNB-SING-19F-2C-4 CHECKPOINT COMPLETE ===")
    else:
        print("=== EXPERIMENT FAILURE PRESERVED AND REPORTED ===")
        raise SystemExit(1)


if __name__ == "__main__":
    if "--preflight" in sys.argv:
        preflight()
    elif "--gpu-worker" in sys.argv:
        gpu_worker()
    elif "--final-checkpoint" in sys.argv:
        final_checkpoint()
    else:
        main()
