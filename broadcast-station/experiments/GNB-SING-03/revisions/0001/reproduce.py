import dataclasses
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import wave
from pathlib import Path

root, repo, out = map(Path, sys.argv[1:])

import numpy as np
import torch
from scipy.signal import resample_poly

REV = "49869e4f3777a72e1d8962f576ade70ed1561433"

report = {
    "experiment": "GNB-SING-03",
    "revision": 1,
    "gpu_used": False,
    "natural_singing": False,
    "reference_type": "construction-defined sample intervals",
    "engines": {}
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def save(name,data):
    (out/name).write_text(
        json.dumps(data,indent=2,allow_nan=False)+"\n"
    )

def journal(name, commit):
    j = root/"experiment-journals"/f"broadcast-station--{name}--1"
    receipt = load(j/"finalization.json")
    require(
        receipt["commit"]==commit
        and receipt["outcome"]=="executed"
        and receipt["academic"]=="verified",
        "Unexpected source receipt"
    )
    return j

try:
    require(
        not torch.cuda.is_available(),
        "GPU visibility not disabled"
    )

    require(
        subprocess.check_output(
            ["git","-C",str(repo),"rev-parse","HEAD"],
            text=True
        ).strip()==REV,
        "Source revision mismatch"
    )

    require(
        not subprocess.check_output(
            ["git","-C",str(repo),"status",
             "--porcelain","--untracked-files=no"],
            text=True
        ).strip(),
        "Tracked source modified"
    )

    j2 = journal(
        "GNB-SING-02",
        "8991d4ebf0e1a76d43bc7d159322054bcc38da56"
    )

    j4 = journal(
        "GNB-SING-04",
        "84a86d9c11b9f127be56e0fb429e237a746b42d7"
    )

    fixture_manifest = j2/"package/results.json"
    sofa_report = j4/"package/results.json"

    require(
        sha(fixture_manifest)==
        "058d7e19c5ae6a4f6b3f9218421fb369ff7184c3c6845554a3e35ce89df89513"
        and sha(sofa_report)==
        "784a1610bbabfcd6092096a1f3582b721414b55eb9487a6a900b63929c85ed9f",
        "Frozen report mismatch"
    )

    fixtures = load(fixture_manifest)["fixtures"]
    sofa = load(sofa_report)

    source = Path(load(
        j2/"registration.json"
    )["evidence_root"])/"fixtures"

    require(len(fixtures)==20,"Incomplete cohort")

    audio = {}
    inventory = []

    for record in fixtures:
        name = record["fixture"]

        wav = source/(name+".wav")
        ref = source/(name+".json")

        require(
            sha(wav)==record["audio_sha256"]
            and sha(ref)==record["reference_sha256"],
            "Fixture hash mismatch"
        )

        with wave.open(str(wav),"rb") as w:
            require(
                w.getframerate()==44100
                and w.getnchannels()==1
                and w.getsampwidth()==2
                and w.getnframes()==record["duration_samples"],
                "Unexpected fixture format"
            )

            samples = np.frombuffer(
                w.readframes(w.getnframes()),
                dtype="<i2"
            ).astype(np.float32)/32768

        converted = resample_poly(
            samples,160,441
        ).astype(np.float32)

        require(
            len(converted)*44100==len(samples)*16000,
            "Resampled clock mismatch"
        )

        audio[name]=converted

        inventory.append({
            "fixture":name,
            "source_sha256":record["audio_sha256"],
            "resampled_pcm_sha256":hashlib.sha256(
                converted.tobytes()
            ).hexdigest(),
            "samples":len(converted)
        })

    save("input-inventory.json",inventory)

    sys.path.insert(
        0,str(repo/"src/gnb_player")
    )

    sys.path.insert(
        0,str(repo/"src/gnb_player/extraction_backend")
    )

    import lyrics_pipeline as ctc

    import qwen_review_backend as qwen

    from qwen_review_contract import (
        aligned_window, token_mapping, json_evidence
    )

    ctc_checkpoint = Path(
        "/srv/ai/models/alignment/"
        "wav2vec2_fairseq_base_ls960_asr_ls960.pth"
    )

    require(
        sha(ctc_checkpoint)==
        "488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d",
        "CTC model mismatch"
    )

    os.environ["GNB_LYRICS_ALIGNMENT_MODEL"] = str(
        ctc_checkpoint
    )

    os.environ.pop("GNB_GPU_HELPER_ACTIVE",None)

    predictions = {}

    print("=== CTC BASELINE ===",flush=True)

    original_loader = ctc.load_alignment_model
    cached_model = None

    def cached_loader(bundle,checkpoint,device):
        global cached_model

        require(
            device=="cpu"
            and Path(checkpoint)==ctc_checkpoint,
            "Unexpected CTC loader request"
        )

        if cached_model is None:
            cached_model = original_loader(
                bundle,checkpoint,device
            )

        return cached_model

    ctc.load_alignment_model = cached_loader

    rows = []

    for name, samples in audio.items():
        started = time.monotonic()

        row = {
            "fixture":name,
            "words":[]
        }

        try:
            words = ctc.align_reference(
                samples,16000,["ah ee"],
                lambda *args:None
            )

            row["words"] = [
                {
                    "token_index":i,
                    "text":w["text"],
                    "start":float(w["start"]),
                    "end":float(w["end"]),
                    "score":float(w["score"])
                }
                for i,w in enumerate(words)
            ]

            row["status"]="predicted"

        except Exception as exc:
            row.update(
                status="failed",
                exception_type=type(exc).__name__
            )
            traceback.print_exc()

        row["elapsed_seconds"] = (
            time.monotonic()-started
        )

        rows.append(row)
        print(name,row["status"],flush=True)

    predictions["CTC"]=rows
    save("predictions.json",predictions)

    ctc.load_alignment_model = original_loader
    cached_model = None
    gc.collect()

    print("=== QWEN BASELINE ===",flush=True)

    request = {
        "config":{
            "qwen_aligner_model":
                "/srv/ai/models/transcription/"
                "qwen3-forced-aligner-0.6b",
            "review_device":"cpu",
            "review_precision":"float32"
        }
    }

    qwen._offline()

    _, model_path, options, metadata = qwen._runtime(
        request,"qwen_aligner_model"
    )

    from qwen_asr import Qwen3ForcedAligner

    model = Qwen3ForcedAligner.from_pretrained(
        str(model_path),**options
    )

    model.model.eval()

    report["qwen_model_sha256"] = metadata[
        "model_sha256"
    ]

    rows = []

    for index,(name,samples) in enumerate(audio.items()):
        started = time.monotonic()

        row = {
            "fixture":name,
            "words":[]
        }

        directory = out/"native"/name
        directory.mkdir(parents=True)

        try:
            text = "ah ee"

            _, expected = token_mapping(text)

            actual,_ = model.aligner_processor.encode_timestamp(
                text,"English"
            )

            require(
                actual==expected,
                "Qwen token mapping mismatch"
            )

            captures,original = (
                qwen.capture_timestamp_parser(
                    model.aligner_processor,
                    directory,
                    model.timestamp_segment_time
                )
            )

            try:
                with torch.inference_mode():
                    answers = model.align(
                        audio=(samples,16000),
                        text=text,
                        language="English"
                    )
            finally:
                model.aligner_processor.parse_timestamp = (
                    original
                )

            require(
                len(answers)==1 and len(captures)==1,
                "Unexpected Qwen result count"
            )

            native = [
                dataclasses.asdict(item)
                for item in answers[0].items
            ]

            mapped = aligned_window(
                text,native,captures[0],
                region=index,
                start=0,
                end=len(samples)/16000,
                source_offset=0
            )

            row["words"] = mapped["words"]
            row["unplaced"] = mapped["unplaced"]
            row["native"] = native
            row["timestamp_capture"] = captures[0]

            row["status"]="predicted"

        except Exception as exc:
            row.update(
                status="failed",
                exception_type=type(exc).__name__
            )
            traceback.print_exc()

        row["elapsed_seconds"] = (
            time.monotonic()-started
        )

        rows.append(json_evidence(row))
        print(name,row["status"],flush=True)

    predictions["Qwen"]=rows

    save("predictions.json",predictions)

    report["predictions_sha256"] = sha(
        out/"predictions.json"
    )

    del model
    gc.collect()

    def summarize(rows):
        result={"segments":len(rows)}

        for key in (
            "onset_error_ms",
            "offset_error_ms",
            "duration_error_ms"
        ):
            if not rows:
                result[key]=None
                continue

            signed=np.array([r[key] for r in rows])
            absolute=np.abs(signed)

            result[key]={
                "signed_bias_ms":float(signed.mean()),
                "mae_ms":float(absolute.mean()),
                "median_absolute_ms":
                    float(np.median(absolute)),
                "p95_absolute_ms":
                    float(np.percentile(absolute,95)),
                "max_absolute_ms":float(absolute.max()),
                "within_200ms":int((absolute<=200).sum()),
                "within_300ms":int((absolute<=300).sum())
            }

        return result

    def describe(metrics):
        return {
            "coverage":len(metrics)/40,
            "valid_segments":len(metrics),
            "expected_segments":40,
            "sustained":summarize([
                r for r in metrics if r["occurrence"]==1
            ]),
            "following":summarize([
                r for r in metrics if r["occurrence"]==2
            ]),
            "by_duration":{
                str(d):summarize([
                    r for r in metrics
                    if r["occurrence"]==1
                    and r["sustain_seconds"]==d
                ])
                for d in [.5,1,2,4,8]
            },
            "by_gap":{
                str(g):summarize([
                    r for r in metrics
                    if r["occurrence"]==1
                    and r["gap_seconds"]==g
                ])
                for g in [0,.25]
            },
            "by_pitch":{
                p:summarize([
                    r for r in metrics
                    if r["occurrence"]==1
                    and r["pitch"]==p
                ])
                for p in ["constant","stepped"]
            }
        }

    metrics_by_engine = {
        "SOFA":sofa["segment_metrics"]
    }

    for engine,rows in predictions.items():
        metrics=[]
        unresolved=[]

        for record,row in zip(fixtures,rows):
            require(
                row["fixture"]==record["fixture"],
                "Fixture order mismatch"
            )

            ref=load(
                source/(record["fixture"]+".json")
            )

            words=row["words"]

            for i,segment in enumerate(ref["segments"]):
                matches=[
                    w for w in words
                    if w["token_index"]==i
                    and w["text"]==segment["text"]
                ]

                if len(matches)!=1:
                    unresolved.append([
                        record["fixture"],i+1
                    ])
                    continue

                w=matches[0]
                a,b=w["start"],w["end"]

                if not (
                    np.isfinite(a) and np.isfinite(b)
                    and 0<=a<b<=len(
                        audio[record["fixture"]]
                    )/16000
                ):
                    unresolved.append([
                        record["fixture"],i+1
                    ])
                    continue

                onset=1000*(
                    a-segment["start_sample"]/44100
                )

                offset=1000*(
                    b-segment["end_sample"]/44100
                )

                metrics.append({
                    "fixture":record["fixture"],
                    "occurrence":i+1,
                    "sustain_seconds":record["sustain_seconds"],
                    "gap_seconds":record["gap_seconds"],
                    "pitch":record["pitch_condition"],
                    "onset_error_ms":float(onset),
                    "offset_error_ms":float(offset),
                    "duration_error_ms":float(offset-onset)
                })

        metrics_by_engine[engine]=metrics

        report["engines"][engine]={
            **describe(metrics),
            "unresolved_occurrences":unresolved
        }

    report["engines"]["SOFA"] = describe(
        metrics_by_engine["SOFA"]
    )

    common=set.intersection(*[
        {
            (r["fixture"],r["occurrence"])
            for r in rows
        }
        for rows in metrics_by_engine.values()
    ])

    report["common_coverage"] = len(common)/40

    report["common_subset"] = {
        name:describe([
            r for r in rows
            if (r["fixture"],r["occurrence"]) in common
        ])
        for name,rows in metrics_by_engine.items()
    }

    save("segment-metrics.json",metrics_by_engine)

    report["result"]="comparison_completed"

except Exception as exc:
    report["result"]="incomplete"
    report["exception_type"]=type(exc).__name__

    (out/"private-traceback.txt").write_text(
        traceback.format_exc()
    )

    traceback.print_exc()

report["limitations"]=[
    "Artificial vowel-like signals, not natural sung words.",
    "CTC and Qwen use orthographic text; SOFA uses supplied phonemes.",
    "Different frontend sample rates and architectures.",
    "Missing occurrences are not counted as successful timings.",
    "Common-subset scores must be interpreted alongside coverage.",
    "No production qualification."
]

save("results.json",report)

save("status.json",{
    "scientific_status":
        "executed"
        if report["result"]=="comparison_completed"
        else "incomplete"
})

print(json.dumps(report,indent=2),flush=True)
