#!/usr/bin/env python3
"""
GNB-SING-11B revision 1.

Natural singing acoustic emission capture.

Reuse qualified GNB-SING-10B model initialization.
No lyric references are opened during acoustic capture.

AI assistance: ChatGPT.
"""

import argparse
import ast
import hashlib
import inspect
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
import traceback
import wave

from pathlib import Path

OUT = Path.cwd()

PARENT_COMMIT = (
    "0b7e14a582315abea3695b13d6fa140db65d51a3"
)

PARENT_SHA = (
    "98cc19f1507465631cdfc52f588acf24155057efda565b8c85efc27eab4c016b"
)

LOADER_SHA = (
    "2b3ad49c1333242e2102d2b3d1bb5bfac8a8eed27f3bbd12baa27f5c2edd6e7f"
)

TASK_SHA = (
    "70be01ec99aa99cc080efd4aa3c134be0ccff85b743705e531db03006f433644"
)

VOCAB_SHA = (
    "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
)

UPSTREAM_COMMIT = (
    "9549c6a86d16019c817eefe4bb8183405da524cc"
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def verified(path, expected):
    require(
        re.fullmatch(r"[0-9a-f]{64}", expected),
        "Malformed expected digest"
    )

    require(
        path.is_file(),
        f"Resource unavailable: {path}"
    )

    actual = sha(path)

    require(
        actual == expected,
        f"Checksum mismatch: {path.name}; "
        f"expected={expected}; actual={actual}"
    )

    return path


def read(path):
    return json.loads(path.read_text())


def save(name, data):
    path = OUT / name
    temp = path.with_suffix(".tmp")

    with temp.open("w") as f:
        json.dump(
            data, f,
            indent=2,
            allow_nan=False,
            sort_keys=True
        )
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())

    temp.replace(path)


def parent(root, experiment, revision, commit):
    directory = (
        root / "experiment-journals"
        / f"broadcast-station--{experiment}--{revision}"
    )

    receipt = read(
        directory / "finalization.json"
    )

    require(
        receipt["commit"] == commit
        and receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        f"Parent receipt mismatch: {experiment}"
    )

    return (
        directory,
        Path(read(
            directory / "registration.json"
        )["evidence_root"])
    )


def initialize_model(loader, root, model_dir):
    """
    Execute only the previously qualified model
    initialization block.

    Exclude the old synthetic-fixture protocol,
    decoder and reference evaluation.
    """

    source_text = loader.read_text()

    tree = ast.parse(source_text)

    blocks = [
        node for node in tree.body
        if isinstance(node, ast.Try)
    ]

    require(
        len(blocks) == 1,
        "Unexpected frozen model loader structure"
    )

    setup = []

    for node in blocks[0].body:
        if isinstance(node, ast.Import):
            if any(
                name.name == "wave"
                for name in node.names
            ):
                break

        setup.append(node)

    require(
        len(setup) > 20,
        "Model initialization extraction incomplete"
    )

    # Execute the source's import statements only.
    imports = [
        node for node in tree.body
        if isinstance(
            node, (ast.Import, ast.ImportFrom)
        )
    ]

    namespace = {
        "__name__": "qualified_sofa_loader",
        "root": root,
        "model_dir": model_dir,
        "out": OUT,
        "report": {},
        "sha": sha,
        "require": require
    }

    exec(
        compile(
            ast.Module(
                body=imports,
                type_ignores=[]
            ),
            str(loader),
            "exec"
        ),
        namespace
    )

    exec(
        compile(
            ast.Module(
                body=setup,
                type_ignores=[]
            ),
            str(loader),
            "exec"
        ),
        namespace
    )

    require(
        all(
            key in namespace
            for key in (
                "model",
                "frontend",
                "mel_config",
                "vocab",
                "torch",
                "np",
                "repeat"
            )
        ),
        "Qualified model initialization incomplete"
    )

    return namespace


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--research-root",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--model",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    started = time.perf_counter()

    phase = "initialization"

    report = {
        "experiment": "GNB-SING-11B",
        "revision": 1,
        "stage": "acoustic-capture",
        "complete": False,
        "planned_recordings": 6,
        "planned_captures": 12,
        "completed_captures": 0,
        "new_inference": False,
        "new_separation": False,
        "gpu_used": False,
        "absolute_timing_validation": False,
        "production_changes": False,
        "protected_holdouts_accessed": False,
        "lyric_references_opened": False,
        "ai_assistance": "ChatGPT",
        "captures": []
    }

    save("results.json", report)

    private_inventory = []

    try:
        phase = "parent evidence validation"

        j09, e09 = parent(
            args.research_root,
            "GNB-SING-11B-PREP-09",
            2,
            PARENT_COMMIT
        )

        j10, _ = parent(
            args.research_root,
            "GNB-SING-10B",
            1,
            "ba240bab4b4ef7e62add2102fac473b29159afaa"
        )

        prep = read(verified(
            j09 / "package/results.json",
            PARENT_SHA
        ))

        require(
            prep["waveform_adapter_qualification_passed"]
            and prep["converted_waveforms"] == 12
            and prep["paired_clock_matches"] == 6,
            "Natural waveform qualification unavailable"
        )

        cache_path = (
            e09 / "private-waveform-cache.json"
        )

        cache = read(cache_path)

        require(
            len(cache) == 6,
            "Incomplete natural waveform cache"
        )

        qualified_rows = {
            row["graph_recording_id"]: row
            for row in prep["recordings"]
        }

        require(
            {
                row["graph_recording_id"]
                for row in cache
            } == set(qualified_rows),
            "Natural waveform identity mismatch"
        )

        loader = verified(
            OUT / "model-loader.py",
            LOADER_SHA
        )

        verified(
            args.model / "vocab.yaml",
            VOCAB_SHA
        )

        j01, e01 = parent(
            args.research_root,
            "GNB-SING-01",
            2,
            "722c98e0b84e7555b7e93a8d1bff64daafce2d9c"
        )

        upstream = e01 / "upstream-sofa"

        verified(
            upstream / "modules/task/forced_alignment.py",
            TASK_SHA
        )

        require(
            subprocess.check_output(
                [
                    "git", "-C", str(upstream),
                    "rev-parse", "HEAD"
                ],
                text=True
            ).strip() == UPSTREAM_COMMIT,
            "Unexpected SOFA upstream revision"
        )

        phase = "waveform identity validation"

        planned = []

        for row in cache:
            rid = row["graph_recording_id"]

            for kind in ("mix", "stem"):
                item = row["waveforms"][kind]

                audio = verified(
                    Path(item["output_path"]),
                    item["output_sha256"]
                )

                expected_samples = (
                    qualified_rows[rid]
                    ["waveforms"][kind]
                    ["output_samples"]
                )

                with wave.open(str(audio), "rb") as w:
                    require(
                        w.getframerate() == 44100
                        and w.getnchannels() == 1
                        and w.getsampwidth() == 2
                        and w.getnframes()
                            == expected_samples,
                        "Qualified waveform clock mismatch"
                    )

                planned.append({
                    "recording_id": rid,
                    "kind": kind,
                    "path": str(audio),
                    "sha256": item["output_sha256"],
                    "samples": expected_samples
                })

        require(
            len(planned) == 12,
            "Incomplete capture assignment"
        )

        save("private-capture-assignment.json", planned)

        phase = "qualified model initialization"

        ns = initialize_model(
            loader,
            args.research_root,
            args.model
        )

        torch = ns["torch"]
        np = ns["np"]
        repeat = ns["repeat"]
        model = ns["model"]
        frontend = ns["frontend"]
        mel_config = ns["mel_config"]
        vocab = ns["vocab"]

        require(
            ns["report"]["strict_state_load"]
            and ns["report"]["parameters"]
                == 101504298,
            "Model qualification mismatch"
        )

        require(
            mel_config["sample_rate"] == 44100
            and vocab["<vocab_size>"] == 40,
            "Unexpected model input configuration"
        )

        dt = mel_config["hop_length"] / (
            mel_config["sample_rate"]
            * mel_config["scale_factor"]
        )

        require(
            math.isclose(
                dt,
                0.0029024943310657597,
                rel_tol=1e-12
            ),
            "Native acoustic frame period mismatch"
        )

        report.update({
            "runtime": ns["report"]["runtime"],
            "parameters": ns["report"]["parameters"],
            "strict_state_load": True,
            "frame_period_seconds": dt,
            "model_loaded": True,
            "new_inference": True,
            "forward_signature":
                str(inspect.signature(model.forward)),
            "mel_configuration": mel_config
        })

        save("results.json", report)

        phase = "forward interface validation"

        # Inspect the original _infer_once method
        # to recover its exact forward call.
        #
        # Do not execute its legacy decoder.
        task_tree = ast.parse(
            (upstream /
             "modules/task/forced_alignment.py")
            .read_text()
        )

        original_class = next(
            node for node in task_tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "LitForcedAlignmentTask"
        )

        infer_method = next(
            node for node in original_class.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_infer_once"
        )

        forward_calls = [
            node for node in ast.walk(infer_method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
            and node.func.attr == "forward"
        ]

        require(
            len(forward_calls) == 1,
            "Unexpected upstream forward call structure"
        )

        call = forward_calls[0]

        report["upstream_forward_expression"] = (
            ast.unparse(call)
        )

        # Execute the forward expression with the
        # original mel parameter, and no text input.
        mel_argument = infer_method.args.args[1].arg

        names = {
            node.id
            for node in ast.walk(call)
            if isinstance(node, ast.Name)
        }

        require(
            names <= {
                "self",
                mel_argument,
                "torch",
                "np"
            },
            "Forward call depends on additional local variables"
        )

        forward_expression = compile(
            ast.Expression(body=call),
            "<verified-upstream-forward>",
            "eval"
        )

        def forward_only(mel):
            return eval(
                forward_expression,
                {
                    "self": model,
                    mel_argument: mel,
                    "torch": torch,
                    "np": np
                }
            )

        phase = "natural acoustic capture"

        destination = OUT / "private-emissions"
        destination.mkdir()

        for ordinal, item in enumerate(planned, 1):
            rid = item["recording_id"]
            kind = item["kind"]

            print(
                f"[{ordinal}/12] {rid} {kind}: "
                "native acoustic inference",
                flush=True
            )

            begin = time.perf_counter()

            with wave.open(item["path"], "rb") as w:
                audio = np.frombuffer(
                    w.readframes(w.getnframes()),
                    dtype="<i2"
                ).astype(np.float32) / 32768

            require(
                len(audio) == item["samples"],
                "Input sample count changed"
            )

            seconds = len(audio) / 44100

            with torch.inference_mode():
                mel = frontend(
                    torch.from_numpy(audio)[None]
                )

                deviation = mel.std()

                require(
                    torch.isfinite(mel).all().item()
                    and deviation.item() > 0,
                    "Invalid natural mel features"
                )

                mel = (
                    mel - mel.mean()
                ) / deviation

                mel = repeat(
                    mel,
                    "B C T -> B C (T N)",
                    N=mel_config["scale_factor"]
                )

                output = forward_only(mel)

                require(
                    isinstance(output, (list, tuple))
                    and len(output) == 3,
                    "Unexpected SOFA forward output"
                )

                frame, edge, ctc = [
                    value.detach().float().cpu().numpy()
                    for value in output
                ]

            T = int(
                (
                    seconds
                    * mel_config["scale_factor"]
                    * mel_config["sample_rate"]
                    + 0.5
                ) / mel_config["hop_length"]
            )

            frame = frame[0, :T]
            edge = edge[0, :T]
            ctc = ctc[0, :T]

            require(
                frame.shape == (T, 40)
                and ctc.shape == (T, 40)
                and len(edge) == T,
                "Unexpected native acoustic dimensions"
            )

            require(
                all(
                    np.isfinite(value).all()
                    for value in (frame, edge, ctc)
                ),
                "Nonfinite acoustic emissions"
            )

            residual_ms = (
                seconds - T * dt
            ) * 1000

            require(
                abs(residual_ms) <= dt * 1000,
                "Native acoustic clock mismatch"
            )

            path = (
                destination / f"{rid}-{kind}.npz"
            )

            temporary = path.with_suffix(".tmp")

            with temporary.open("wb") as f:
                np.savez_compressed(
                    f,
                    frame_logits=frame,
                    edge_logits=edge,
                    ctc_logits=ctc
                )
                f.flush()
                os.fsync(f.fileno())

            temporary.replace(path)

            digest = sha(path)

            capture = {
                "recording_id": rid,
                "kind": kind,
                "frames": T,
                "frame_shape": list(frame.shape),
                "edge_shape": list(edge.shape),
                "ctc_shape": list(ctc.shape),
                "frame_period_seconds": dt,
                "clock_residual_ms": residual_ms,
                "elapsed_seconds":
                    time.perf_counter() - begin,
                "package_bytes":
                    path.stat().st_size,
                "peak_rss_kib":
                    resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss
            }

            private_inventory.append({
                **capture,
                "audio_path": item["path"],
                "audio_sha256": item["sha256"],
                "emission_path": str(path),
                "emission_sha256": digest
            })

            report["captures"].append(capture)

            report["completed_captures"] = len(
                private_inventory
            )

            save(
                "private-emission-inventory.json",
                private_inventory
            )

            save("results.json", report)

            print(
                f"CAPTURE VERIFIED: {rid} {kind}; "
                f"{T} frames; "
                f"{capture['elapsed_seconds']:.3f}s; "
                f"SHA256={digest}",
                flush=True
            )

            del audio, mel, output
            del frame, edge, ctc

        phase = "paired capture validation"

        for rid in sorted(qualified_rows):
            paired = [
                row
                for row in private_inventory
                if row["recording_id"] == rid
            ]

            require(
                len(paired) == 2
                and paired[0]["frames"]
                    == paired[1]["frames"],
                "Paired emission clocks disagree"
            )

        require(
            len(private_inventory) == 12,
            "Incomplete natural capture cohort"
        )

        report.update({
            "complete": True,
            "acoustic_capture_passed": True,
            "paired_emission_clock_matches": 6,
            "total_native_frames": sum(
                row["frames"]
                for row in report["captures"]
            ),
            "total_emission_package_bytes": sum(
                row["package_bytes"]
                for row in report["captures"]
            ),
            "maximum_peak_rss_kib": max(
                row["peak_rss_kib"]
                for row in report["captures"]
            ),
            "elapsed_seconds":
                time.perf_counter() - started,
            "alignment_executed": False,
            "limitations": [
                "Exposed ordinary-English singing cohort.",
                "Known-text alignment evaluation pending.",
                "No absolute natural timing accuracy established.",
                "No lexical recognition accuracy claim.",
                "Whole-waveform CPU inference.",
                "Activity assistance not evaluated in this stage."
            ]
        })

        save("results.json", report)

        save("status.json", {
            "scientific_status": "executed"
        })

        print(
            json.dumps(report, indent=2),
            flush=True
        )

    except Exception as exc:
        report.update({
            "complete": False,
            "failure_phase": phase,
            "error_type": type(exc).__name__,
            "elapsed_seconds":
                time.perf_counter() - started
        })

        (OUT / "private-errors.log").write_text(
            traceback.format_exc()
        )

        save("results.json", report)

        save("status.json", {
            "scientific_status": "failed"
        })

        raise


if __name__ == "__main__":
    main()
