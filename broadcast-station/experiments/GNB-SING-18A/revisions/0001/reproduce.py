import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import wave

from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

SR = 44100
TARGET_SR = 16000

STRIDE = 320
CENTER = 199.5
RECEPTIVE = 400

CORE = 1000
CONTEXT = 250

VOWELS = {
    "aa","ae","ah","ao","aw","ay",
    "eh","er","ey","ih","iy","ow",
    "oy","uh","uw"
}

MODEL_ROOT = Path.home()/"Land of Misfit Models"

ALTERNATE = (
    MODEL_ROOT/"wav2vec2-lv-60-espeak-cv-ft"
    /"ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
)

WEIGHT_SHA = (
    "3173bde9e9ce490fa0f989e413c42f25bc"
    "1820c020adc1e6b9b87025b3cfcc5e"
)

LOADER_SHA = (
    "2b3ad49c1333242e2102d2b3d1bb5bfac"
    "8a8eed27f3bbd12baa27f5c2edd6e7f"
)

RESULT = {
    "experiment": "GNB-SING-18A",
    "revision": 1,
    "complete": False,
    "gpu_required": True,
    "gpu_used": False,
    "cpu_inference_fallback": False,
    "new_downloads": False,
    "new_inference": True,
    "production_changes": False,
    "research_only_corpus": True,
    "commercial_license_required": False,
    "noncommercial_operational_compatibility_required": True,
    "benchmark_class":
        "Previously exposed natural development corpus",
    "reference_timestamps_opened_before_freeze": False,
    "fitted_offsets": False,
    "fitted_fusion_weights": False,
    "ai_assistance": "ChatGPT"
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(name, value):
    path = OUT/name
    tmp = path.with_suffix(path.suffix+".tmp")

    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        )+"\n"
    )

    tmp.replace(path)

def journal(exp, revision=1):
    return (
        ROOT/"experiment-journals"
        /f"broadcast-station--{exp}--{revision}"
    )

def package(exp, revision=1):
    j = journal(exp, revision)
    receipt = read(j/"finalization.json")

    require(
        receipt["academic"] == "verified"
        and receipt["outcome"] == "executed",
        "Parent not verified: "+exp
    )

    p = j/"package"

    for item in read(p/"manifest.json")["files"]:
        require(
            sha(p/item["path"]) == item["sha256"],
            "Parent checksum mismatch"
        )

    return p

def private(exp):
    return Path(
        read(journal(exp)/"registration.json")[
            "evidence_root"
        ]
    )

def verified(path, digest):
    require(
        sha(path) == digest,
        "Frozen checksum mismatch: "+path.name
    )

    return path

def audio_pcm(item):
    path = verified(
        Path(item["audio_path"]),
        item["audio_sha256"]
    )

    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        samples = w.getnframes()
        raw = w.readframes(samples)

    require(
        sr == SR
        and len(raw) == samples*channels*width,
        "Invalid source waveform"
    )

    if width == 2:
        values = np.frombuffer(
            raw, dtype="<i2"
        ).astype(np.float64)/32768

    elif width == 3:
        b = np.frombuffer(
            raw, dtype=np.uint8
        ).reshape(-1,3).astype(np.int32)

        n = (
            b[:,0] | (b[:,1]<<8) | (b[:,2]<<16)
        )

        n = (n^0x800000)-0x800000

        values = n.astype(np.float64)/8388608

    else:
        raise RuntimeError(
            "Unexpected frozen PCM width"
        )

    mono = values.reshape(
        -1,channels
    ).mean(
        axis=1,dtype=np.float64
    ).astype("<f4")

    require(
        hashlib.sha256(mono.tobytes()).hexdigest()
        == item["audio_properties"][
            "mono_float32_pcm_sha256"
        ],
        "Frozen mono PCM mismatch"
    )

    require(
        len(mono) == item["audio_properties"]["samples"],
        "Frozen audio length changed"
    )

    return mono

def sources():
    p = package("GNB-SING-17D")
    local = private("GNB-SING-17D")

    pilot = read(p/"natural-pilot-freeze.json")
    previous = read(p/"results.json")

    require(
        pilot["pilot_frozen"]
        and pilot["eligible_lexical_occurrences"] == 1846
        and pilot["lexical_occurrences"] == 1852,
        "Natural pilot not frozen"
    )

    inputs = read(verified(
        local/"private-inference-inputs.json",
        pilot["private_inference_manifest_sha256"]
    ))

    mapping = read(verified(
        p/"natural-phone-mapping.json",
        pilot["phonetic_mapping_sha256"]
    ))

    require(
        len(inputs) == 4
        and len(mapping["lexical_mapping"]) == 38,
        "Unexpected natural pilot inventory"
    )

    require(
        sum(
            len(i["lexical_sequence"]) for i in inputs
        ) == 1852,
        "Target occurrence count mismatch"
    )

    RESULT["citation"] = previous["citation"]

    return inputs, mapping, pilot, local

def gpu():
    import torch

    require(
        torch.version.hip
        and torch.cuda.is_available(),
        "ROCm unavailable; CPU fallback prohibited"
    )

    return torch

def load_sofa(torch):
    source_path = verified(
        package("GNB-SING-10B")/"reproduce.py",
        LOADER_SHA
    )

    original = source_path.read_text()

    marker = "\n    import wave\n"

    require(
        original.count(marker) == 1,
        "Unexpected historical loader structure"
    )

    source = original.split(marker,1)[0]

    require(
        source.count("not torch.cuda.is_available()") == 1,
        "Unexpected CPU-only loader guard"
    )

    source = source.replace(
        "not torch.cuda.is_available()",
        "torch.cuda.is_available()",
        1
    )

    source = source.replace(
        "GPU visibility not disabled",
        "ROCm GPU unavailable",
        1
    )

    source = source.replace(
        '"device": "cpu"',
        '"device": "cuda"',
        1
    )

    # Preserve CPU checkpoint loading for strict
    # state verification, then transfer the model.
    source += "\nexcept BaseException:\n    raise\n"

    derived = OUT/"private-sofa-gpu-loader.py"
    derived.write_text(source)

    loader_out = OUT/"private-sofa-loader"
    loader_out.mkdir()

    previous_argv = sys.argv[:]

    ns = {
        "__name__": "qualified_sofa_gpu_loader",
        "__file__": str(derived)
    }

    try:
        sys.argv = [
            str(derived),
            str(ROOT),
            str(MODEL_ROOT/"SOFA-combined"),
            str(loader_out)
        ]

        exec(
            compile(source, str(derived), "exec"),
            ns
        )

    finally:
        sys.argv = previous_argv

    model = ns["model"].to("cuda").eval()
    frontend = ns["frontend"].to("cuda").eval()

    require(
        next(model.parameters()).is_cuda,
        "SOFA failed GPU transfer"
    )

    return (
        model,
        frontend,
        ns["mel_config"],
        ns["repeat"],
        sha(derived)
    )

def capture_sofa(inputs):
    torch = gpu()

    model, frontend, config, repeat, loader_sha = (
        load_sofa(torch)
    )

    dt = config["hop_length"]/(
        config["sample_rate"]*config["scale_factor"]
    )

    output = OUT/"private-sofa-emissions"
    output.mkdir()

    inventory = []

    for item in inputs:
        name = item["recording"]
        audio = audio_pcm(item)

        print(
            "SOFA GPU:", name,
            flush=True
        )

        started = time.monotonic()

        with torch.inference_mode():
            waveform = torch.from_numpy(
                audio
            )[None].to("cuda")

            mel = frontend(waveform)

            require(
                mel.is_cuda
                and bool(torch.isfinite(mel).all()),
                "SOFA GPU frontend failure"
            )

            mel = (mel-mel.mean())/mel.std()

            mel = repeat(
                mel,
                "B C T -> B C (T N)",
                N=config["scale_factor"]
            )

            outputs = model.forward(
                mel.transpose(1,2)
            )

            require(
                all(x.is_cuda for x in outputs),
                "SOFA emitted non-GPU tensors"
            )

        torch.cuda.synchronize()

        T = int(
            (
                len(audio)/SR
                *config["scale_factor"]
                *config["sample_rate"]+.5
            )/config["hop_length"]
        )

        frame,edge,ctc = [
            x[0,:T].detach().float().cpu().numpy().copy()
            for x in outputs
        ]

        require(
            frame.shape == ctc.shape == (T,40)
            and edge.shape == (T,),
            "SOFA emission shape mismatch"
        )

        require(
            all(
                np.isfinite(x).all()
                for x in (frame,edge,ctc)
            ),
            "Nonfinite SOFA emissions"
        )

        path = output/(name+".npz")

        np.savez_compressed(
            path,
            frame_logits=frame,
            edge_logits=edge,
            ctc_logits=ctc
        )

        inventory.append({
            "recording": name,
            "audio_sha256": item["audio_sha256"],
            "emission_sha256": sha(path),
            "frames": T,
            "frame_period_seconds": dt,
            "first_frame_center_seconds": dt/2,
            "device": "cuda",
            "derived_loader_sha256": loader_sha,
            "elapsed_seconds": time.monotonic()-started
        })

        save("sofa-emission-inventory.json", inventory)

        print(
            name,
            f"{T} frames",
            f"{inventory[-1]['elapsed_seconds']:.2f}s",
            flush=True
        )

        del waveform,mel,outputs
        del frame,edge,ctc,audio

    del model,frontend

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    require(
        len(inventory) == 4,
        "Incomplete SOFA emissions"
    )

    return inventory

def capture_alternate(inputs):
    torch = gpu()

    from scipy.signal import resample_poly

    from transformers import (
        Wav2Vec2ForCTC,
        Wav2Vec2FeatureExtractor
    )

    acquisition = read(
        package("GNB-SING-16B-1")/"results.json"
    )

    require(
        acquisition["weight_identity_verified"],
        "Alternate checkpoint unqualified"
    )

    for asset in acquisition["files"]:
        verified(
            ALTERNATE/asset["filename"],
            asset["sha256"]
        )

    verified(
        ALTERNATE/"pytorch_model.bin",
        WEIGHT_SHA
    )

    torch.manual_seed(20261130)

    model,loading = Wav2Vec2ForCTC.from_pretrained(
        str(ALTERNATE),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=False,
        weights_only=True,
        output_loading_info=True
    )

    for key in (
        "missing_keys",
        "unexpected_keys",
        "mismatched_keys",
        "error_msgs"
    ):
        require(
            not loading.get(key),
            "Alternate load discrepancy: "+key
        )

    model = model.to("cuda").eval()

    require(
        next(model.parameters()).is_cuda,
        "Alternate GPU transfer failed"
    )

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        str(ALTERNATE),
        local_files_only=True
    )

    output = OUT/"private-alternate-emissions"
    output.mkdir()

    inventory = []

    for item in inputs:
        name = item["recording"]
        audio = audio_pcm(item)

        resampled = resample_poly(
            audio,
            160,441,
            window=("kaiser",5.0),
            padtype="constant"
        ).astype("<f4")

        require(
            len(resampled) ==
            (len(audio)*160+440)//441,
            "Resampling clock mismatch"
        )

        normalized = processor(
            resampled,
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            padding=False
        )["input_values"][0].to("cuda")

        require(
            normalized.is_cuda
            and len(normalized) == len(resampled),
            "Alternate GPU input mismatch"
        )

        total = (
            len(resampled)-RECEPTIVE
        )//STRIDE+1

        logits = np.empty(
            (total,392),
            dtype=np.float32
        )

        assigned = np.zeros(
            total,dtype=np.int32
        )

        windows = []

        started = time.monotonic()

        print(
            "Wav2Vec2 GPU:", name,
            flush=True
        )

        for first in range(0,total,CORE):
            last = min(total,first+CORE)

            left = max(0,first-CONTEXT)
            right = min(total,last+CONTEXT)

            start_sample = left*STRIDE

            end_sample = (
                (right-1)*STRIDE+RECEPTIVE
            )

            window = normalized[
                start_sample:end_sample
            ][None]

            with torch.inference_mode():
                emission = model(
                    input_values=window
                ).logits

                require(
                    emission.is_cuda,
                    "Alternate CPU fallback detected"
                )

                raw = (
                    emission[0].detach()
                    .float().cpu().numpy().copy()
                )

            require(
                raw.shape == (right-left,392),
                "Alternate native clock mismatch"
            )

            logits[first:last] = raw[
                first-left:last-left
            ]

            assigned[first:last] += 1

            windows.append({
                "core_start":first,
                "core_end_exclusive":last,
                "window_start_sample":start_sample,
                "window_end_sample":end_sample
            })

            print(
                name,
                f"{last}/{total} frames",
                flush=True
            )

            del emission,raw,window

        torch.cuda.synchronize()

        require(
            np.all(assigned == 1)
            and np.isfinite(logits).all(),
            "Incomplete alternate emissions"
        )

        path = output/(name+".npz")

        np.savez_compressed(path,logits=logits)

        inventory.append({
            "recording":name,
            "audio_sha256":item["audio_sha256"],
            "emission_sha256":sha(path),
            "resampled_pcm_sha256":
                hashlib.sha256(
                    resampled.tobytes()
                ).hexdigest(),
            "frames":total,
            "frame_period_seconds":STRIDE/TARGET_SR,
            "first_frame_center_seconds":CENTER/TARGET_SR,
            "window_count":len(windows),
            "device":"cuda",
            "elapsed_seconds":
                time.monotonic()-started
        })

        save(
            "private-window-"+name+".json",
            windows
        )

        save(
            "alternate-emission-inventory.json",
            inventory
        )

        del normalized,logits,assigned
        del audio,resampled

    del model

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    require(
        len(inventory) == 4,
        "Incomplete alternate emissions"
    )

    return inventory

def inference_worker():
    torch = gpu()

    inputs,mapping,pilot,local = sources()

    torch.manual_seed(20261130)

    save("gpu-runtime.json", {
        "torch":torch.__version__,
        "hip":torch.version.hip,
        "device":torch.cuda.get_device_name(0),
        "gpu_required":True,
        "cpu_fallback":False,
        "precision":"float32"
    })

    sofa = capture_sofa(inputs)
    alternate = capture_alternate(inputs)

    save("emission-freeze.json", {
        "recordings":4,
        "sofa_inventory_sha256":
            sha(OUT/"sofa-emission-inventory.json"),
        "alternate_inventory_sha256":
            sha(OUT/"alternate-emission-inventory.json"),
        "protocol_sha256":
            sha(OUT/"acoustic-protocol.json"),
        "references_opened_before_freeze":False,
        "sofa_frames":sum(r["frames"] for r in sofa),
        "alternate_frames":sum(r["frames"] for r in alternate),
        "gpu_execution":True
    })

    print(
        "=== GPU EMISSIONS FROZEN ===",
        flush=True
    )

def summarize(rows):
    frames = sum(r["frames"] for r in rows)

    if not frames:
        return None

    result = {
        "frames":frames,
        "occurrence_contributions":len(rows)
    }

    for key in (
        "sofa_restricted_correct",
        "alternate_restricted_correct",
        "sofa_full_correct",
        "alternate_full_correct",
        "alternate_blank_top1"
    ):
        total = sum(r[key] for r in rows)
        result[key] = total
        result[key+"_percent"] = 100*total/frames

    return result

def score():
    inputs,mapping,pilot,local = sources()

    freeze = read(OUT/"emission-freeze.json")

    sofa_index = {
        r["recording"]:r
        for r in read(verified(
            OUT/"sofa-emission-inventory.json",
            freeze["sofa_inventory_sha256"]
        ))
    }

    alt_index = {
        r["recording"]:r
        for r in read(verified(
            OUT/"alternate-emission-inventory.json",
            freeze["alternate_inventory_sha256"]
        ))
    }

    # First scoring timestamp access.
    references = read(verified(
        local/"private-scoring-references.json",
        pilot["private_reference_manifest_sha256"]
    ))

    phones = mapping["lexical_mapping"]
    blank = mapping["alternate_ctc_blank_id"]

    single = {
        p:sorted({
            x["ids"][0]
            for x in v["alternate_candidates"]
            if len(x["ids"]) == 1
        })
        for p,v in phones.items()
    }

    require(
        all(blank not in x for x in single.values()),
        "Blank leaked into lexical candidates"
    )

    rows = []
    exclusions = Counter()
    structural = []

    input_index = {
        r["recording"]:r for r in inputs
    }

    for ref in references:
        name = ref["recording"]
        srec = sofa_index[name]
        arec = alt_index[name]

        require(
            srec["audio_sha256"]
            == arec["audio_sha256"]
            == input_index[name]["audio_sha256"],
            "Acoustic source identity mismatch"
        )

        with np.load(verified(
            OUT/"private-sofa-emissions"/(name+".npz"),
            srec["emission_sha256"]
        ),allow_pickle=False) as data:
            sofa = data["frame_logits"].copy()

        with np.load(verified(
            OUT/"private-alternate-emissions"/(name+".npz"),
            arec["emission_sha256"]
        ),allow_pickle=False) as data:
            alternate = data["logits"].copy()

        centers = (
            CENTER+np.arange(len(alternate))*STRIDE
        )/TARGET_SR

        dt = srec["frame_period_seconds"]

        native = np.floor(
            centers/dt
        ).astype(np.int64)

        valid = (
            (native>=0)&(native<len(sofa))
        )

        require(
            np.all(
                np.abs(
                    (native[valid]+.5)*dt
                    -centers[valid]
                ) <= dt/2+1e-10
            ),
            "Native clock association mismatch"
        )

        aligned_sofa = sofa[
            np.clip(native,0,len(sofa)-1)
        ]

        used = sorted({
            x["phone"]
            for x in input_index[name]["lexical_sequence"]
            if single[x["phone"]]
        })

        require(len(used)>=2,"Insufficient lexical candidates")

        s = np.column_stack([
            aligned_sofa[:,phones[p]["sofa_id"]]
            for p in used
        ])

        a = np.column_stack([
            alternate[:,single[p]].max(axis=1)
            for p in used
        ])

        full_s = aligned_sofa.argmax(axis=1)
        full_a = alternate.argmax(axis=1)

        require(
            [
                x["phone"]
                for x in input_index[name]["lexical_sequence"]
            ] == [
                x["label"]
                for x in ref["lexical_references"]
            ],
            "Lexical sequence changed"
        )

        for occurrence in ref["lexical_references"]:
            if not occurrence["scoring_eligible"]:
                exclusions["annotation_mask"] += 1
                continue

            phone = occurrence["label"]

            if phone not in used:
                exclusions["no_single_token_candidate"] += 1
                continue

            start = float(occurrence["start_seconds"])
            end = float(occurrence["end_seconds"])

            mask = (
                valid
                &(centers>=start)
                &(centers<end)
            )

            if not mask.any():
                exclusions["no_matched_frame"] += 1
                continue

            duration = end-start

            groups = {"complete_phone":mask}

            if phone in VOWELS:
                groups["vowel_interior"] = (
                    mask
                    &(centers>=start+.020)
                    &(centers<end-.020)
                )

                if duration>=1:
                    groups["sustained_vowel"] = mask

            k = used.index(phone)

            others = [
                i for i in range(len(used)) if i!=k
            ]

            for region,m in groups.items():
                idx = np.flatnonzero(m)

                if not len(idx):
                    continue

                rows.append({
                    "recording":name,
                    "phone":phone,
                    "occurrence":occurrence["occurrence"],
                    "region":region,
                    "duration_group":(
                        "under_100ms" if duration<.1 else
                        "100_to_300ms" if duration<.3 else
                        "300_to_1000ms" if duration<1 else
                        "at_least_1000ms"
                    ),
                    "frames":len(idx),
                    "sofa_restricted_correct":int((
                        s[idx,k]>s[idx][:,others].max(axis=1)
                    ).sum()),
                    "alternate_restricted_correct":int((
                        a[idx,k]>a[idx][:,others].max(axis=1)
                    ).sum()),
                    "sofa_full_correct":int((
                        full_s[idx]==phones[phone]["sofa_id"]
                    ).sum()),
                    "alternate_full_correct":int(
                        np.isin(
                            full_a[idx],single[phone]
                        ).sum()
                    ),
                    "alternate_blank_top1":int((
                        full_a[idx]==blank
                    ).sum())
                })

        silence = np.zeros(len(alternate),dtype=bool)

        for interval in ref["silence_references"]:
            silence |= (
                valid
                &(centers>=float(interval["start_seconds"]))
                &(centers<float(interval["end_seconds"]))
            )

        structural.append({
            "recording":name,
            "annotated_silence_frames":int(silence.sum()),
            "sofa_sp_top1":int(
                (full_s[silence]==0).sum()
            ),
            "alternate_blank_top1":int(
                (full_a[silence]==blank).sum()
            ),
            "blank_equivalent_to_silence":False
        })

        print("Scored",name,flush=True)

    complete = [
        r for r in rows
        if r["region"]=="complete_phone"
    ]

    require(
        len(complete)
        +exclusions["annotation_mask"]
        +exclusions["no_single_token_candidate"]
        +exclusions["no_matched_frame"]
        ==1852,
        "Occurrence coverage accounting mismatch"
    )

    require(
        exclusions["annotation_mask"]==6,
        "Frozen scoring mask changed"
    )

    metrics = {
        "overall":summarize(complete),
        "exclusions":dict(exclusions),
        "single_token_unresolved_phones":sorted(
            p for p,v in single.items() if not v
        )
    }

    for key in (
        "recording",
        "phone",
        "duration_group"
    ):
        metrics["by_"+key] = {
            value:summarize([
                r for r in complete if r[key]==value
            ])
            for value in sorted({
                r[key] for r in complete
            })
        }

    metrics["by_region"] = {
        region:summarize([
            r for r in rows if r["region"]==region
        ])
        for region in sorted({
            r["region"] for r in rows
        })
    }

    save("private-frame-metrics.json",rows)
    save("structural-diagnostics.json",structural)
    save("natural-acoustic-metrics.json",metrics)

    return metrics

def main():
    started = time.monotonic()

    inputs,mapping,pilot,local = sources()

    save("results.json",RESULT)

    controller = (
        Path.home()/"AgentShared/gpu/controller.py"
    )

    receipt = read(
        controller.parent/"qualification/receipt.json"
    )

    require(
        sha(controller)==receipt["files"]["controller.py"],
        "Controller identity changed"
    )

    save("acoustic-protocol.json", {
        "device":"ROCm GPU",
        "cpu_inference_fallback":False,
        "gpu_controller_sha256":sha(controller),
        "shared_lock":"/run/lock/gnb-ai-gpu.lock",
        "source_sample_rate":SR,
        "alternate_sample_rate":TARGET_SR,
        "alternate_core_seconds":20,
        "alternate_context_seconds_each_side":5,
        "alternate_frame_stride_samples":STRIDE,
        "alternate_first_center_samples":CENTER,
        "alternate_full_song_equivalence_established":False,
        "global_waveform_normalization":True,
        "sofa_full_recording_inference":True,
        "source_mapping_sha256":
            pilot["phonetic_mapping_sha256"],
        "source_input_manifest_sha256":
            pilot["private_inference_manifest_sha256"],
        "fitted_offsets":False,
        "fitted_fusion_weights":False,
        "citation":RESULT["citation"]
    })

    # The existing controller owns the shared lease.
    # No outer flock or competing thermal monitor.
    #
    # GPU worker has its own process group.
    # Both models run sequentially in that worker.

    guard_evidence = OUT/"private-gpu-controller"

    command = [
        "/usr/bin/python3",
        str(controller),
        "--evidence-root",
        str(guard_evidence),
        "--",
        sys.executable,
        str(Path(__file__).resolve()),
        "--gpu-worker"
    ]

    print(
        "=== STARTING GUARDED ROCM EXECUTION ===",
        flush=True
    )

    run = subprocess.run(command)

    RESULT["gpu_controller_exit_code"] = run.returncode

    require(
        run.returncode == 0,
        "GPU controller stopped or rejected execution; no retry or CPU fallback"
    )

    require(
        (OUT/"emission-freeze.json").is_file(),
        "GPU worker did not freeze emissions"
    )

    freeze_sha = sha(OUT/"emission-freeze.json")

    freeze = read(OUT/"emission-freeze.json")

    require(
        freeze["gpu_execution"]
        and freeze["recordings"] == 4,
        "Incomplete guarded GPU execution"
    )

    RESULT["gpu_used"] = True

    metrics = score()

    require(
        sha(OUT/"emission-freeze.json")==freeze_sha,
        "Emission freeze changed during scoring"
    )

    RESULT.update({
        "complete":True,
        "recordings":4,
        "eligible_lexical_occurrences":1846,
        "matched_lexical_occurrences":
            metrics["overall"]["occurrence_contributions"],
        "overall":metrics["overall"],
        "exclusions":metrics["exclusions"],
        "sustained_vowels":
            metrics["by_region"].get("sustained_vowel"),
        "sofa_frames":freeze["sofa_frames"],
        "alternate_frames":freeze["alternate_frames"],
        "elapsed_seconds":time.monotonic()-started,
        "limitations":[
            "Benchmark-exposed natural development corpus.",
            "GPU execution differs numerically from previous CPU baseline.",
            "Windowed alternate contextual inference differs from full-song inference.",
            "Restricted frame agreement is not transcription or alignment accuracy.",
            "CTC blank is not physical silence."
        ]
    })

    save("results.json",RESULT)

    save("status.json",{
        "scientific_status":"executed"
    })

    print(json.dumps(RESULT,indent=2))

if __name__=="__main__":
    if "--gpu-worker" in sys.argv:
        inference_worker()

    else:
        try:
            main()

        except BaseException as exc:
            RESULT["complete"] = False
            RESULT["error_type"] = type(exc).__name__

            save("results.json",RESULT)

            save("status.json",{
                "scientific_status":"failed"
            })

            (OUT/"private-error.log").write_text(
                traceback.format_exc()
            )

            raise
