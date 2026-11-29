import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REV = "49869e4f3777a72e1d8962f576ade70ed1561433"
RATE = 16000
SHIFT = 2
THRESHOLD = .250

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(p, obj):
    Path(p).write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )

def load(p):
    return json.loads(Path(p).read_text())

def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def align_worker(repo, request):
    import torch
    import numpy as np
    import soundfile as sf

    sys.path.insert(
        0, str(repo / "src/gnb_player/extraction_backend")
    )

    from lyrics_pipeline import align_reference

    require(
        torch.version.hip
        and torch.cuda.is_available()
        and os.environ.get("GNB_GPU_HELPER_ACTIVE") == "1",
        "GPU unavailable; no silent CPU fallback"
    )

    print("Acoustic inference device:",
          torch.cuda.get_device_name(0), flush=True)

    torch.manual_seed(202)

    r = load(request)
    audio, sr = sf.read(r["audio"], dtype="float32")

    require(
        sr == RATE
        and audio.ndim == 1
        and len(audio) == r["frames"]
        and np.isfinite(audio).all(),
        "Invalid audio clock"
    )

    if r["shift"]:
        audio = np.pad(audio, (RATE*r["shift"], 0))

    rows = align_reference(
        audio, sr, [r["text"]],
        lambda *args: print(args, flush=True)
    )

    save(r["output"], rows)

def metrics(values):
    a = sorted(abs(v) for v in values)

    if not a:
        return {"count": 0}

    k = .95 * (len(a)-1)
    lo, hi = math.floor(k), math.ceil(k)

    return {
        "count": len(a),
        "median_absolute_ms": statistics.median(a),
        "mean_absolute_ms": statistics.mean(a),
        "p95_absolute_ms": a[lo]+(a[hi]-a[lo])*(k-lo),
        "max_absolute_ms": max(a),
        "over_250ms": sum(v > 250 for v in a)
    }

def validate(rows, words, duration):
    require(
        [w["text"] for w in rows] == words,
        "Incomplete or changed word coverage"
    )

    last = 0
    for w in rows:
        a, b = w["start"], w["end"]

        require(
            math.isfinite(a)
            and math.isfinite(b)
            and last <= a < b <= duration + .001,
            "Invalid timing"
        )

        last = b

def repair(mix, stem, words, duration):
    result = [dict(w) for w in mix]
    changed = []
    flagged = 0

    for i, w in enumerate(mix):
        target = stem[i]["end"]

        if abs(target-w["end"]) <= THRESHOLD:
            continue

        flagged += 1

        limit = (
            mix[i+1]["start"]
            if i+1 < len(mix) else duration
        )

        if w["start"] < target <= limit:
            result[i]["end"] = target
            changed.append(i)

    validate(result, words, duration)

    require(
        [w["start"] for w in result] ==
        [w["start"] for w in mix],
        "Changed word starts"
    )

    return result, changed, flagged

def shortening(mix,stem,words,duration):
    output,selected,flagged = repair(
        mix,stem,words,duration
    )

    kept = []

    for i in selected:
        if output[i]["end"] < mix[i]["end"]:
            kept.append(i)
        else:
            output[i]["end"] = mix[i]["end"]

    validate(output,words,duration)
    return output,kept

def confirmed(mix,stem,pmix,pstem,words,duration):
    output,selected = shortening(
        mix,stem,words,duration
    )

    probe,ps = shortening(
        pmix,pstem,words,duration+1
    )

    ps = set(ps)
    kept = []

    for i in selected:
        agreement = (
            i in ps
            and abs(
                pmix[i]["start"]-mix[i]["start"]-1
            ) <= .080
            and abs(
                pstem[i]["start"]-stem[i]["start"]-1
            ) <= .080
            and abs(
                pmix[i]["end"]-mix[i]["end"]-1
            ) <= .080
            and abs(
                probe[i]["end"]-output[i]["end"]-1
            ) <= .080
        )

        if agreement:
            kept.append(i)
        else:
            output[i]["end"] = mix[i]["end"]

    validate(output,words,duration)
    return output,kept


def errors(a, b, edge="end", shift=0):
    return [
        (y[edge]-x[edge]-shift)*1000
        for x, y in zip(a,b)
    ]

def main():
    repo, album, runtime, out = map(Path, sys.argv[1:])

    cohort = [
        (
            "Don't Bet Against Louise",
            "162fea0dc420719512e15d4da3efa5bb2177a9c71d9ea328c3b3e7a31b00b62b"
        ),
        (
            "Greenville by Noon",
            "b2a95cc2130861f28ef12dbaa66498d3757690c01c5a102c3c5037db01eb47f3"
        ),
        (
            "Let the Record Finish",
            "9b5b899512817f78fa917c9815bb19570271c6eb9fba65feea53cda3c09bfb6d"
        )
    ]

    report = {
        "experiment": "GNB-TIMING-07",
        "source_commit": REV,
        "backend": "AMD ROCm",
        "absolute_ground_truth": False,
        "threshold_ms": 250,
        "new_asr": False,
        "qwen_inference": False,
        "production_changes": False,
        "planned_recordings": len(cohort),
        "recordings": []
    }

    phase = "preflight"

    try:
        require(
            subprocess.check_output(
                ["git","-C",str(repo),"rev-parse","HEAD"],
                text=True
            ).strip() == REV,
            "Unexpected source revision"
        )

        require(
            not subprocess.check_output(
                ["git","-C",str(repo),"status",
                 "--porcelain","--untracked-files=no"],
                text=True
            ).strip(),
            "Modified tracked source"
        )

        require(runtime.is_file(), "Runtime missing")

        model = Path("/srv/ai/models/transcription/htdemucs")

        ctc = Path(
            "/srv/ai/models/alignment/"
            "wav2vec2_fairseq_base_ls960_asr_ls960.pth"
        )

        require(ctc.is_file(), "CTC checkpoint missing")

        report["model_hashes"] = {
            "ctc_sha256": sha(ctc),
            "separator_weights_sha256": sha(
                model/"model.safetensors"
            ),
            "separator_spec_sha256": sha(model/"spec.json")
        }

        require(
            report["model_hashes"] == {
                "ctc_sha256":
                    "488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d",
                "separator_weights_sha256":
                    "35c75b75f04e59d382e338566948f4336fa07962cdeeb7e9314f016910478038",
                "separator_spec_sha256":
                    "e95fad31332354a35f2f5aa5f60516739d5c94a1d4c66f0475b1a001dedae44a"
            },
            "Model identity changed"
        )

        env = dict(os.environ)

        env.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            GNB_LYRICS_ALIGNMENT_MODEL=str(ctc),
            PYTHONPATH=str(
                repo/"src/gnb_player/vocal_vendor"
            )
        )

        env["GNB_GPU_HELPER_ACTIVE"] = "1"

        check = subprocess.run(
            [
                str(runtime), "-c",
                "import torch,torchaudio,numpy,soundfile;"
                "import safetensors;"
                "from demucs.htdemucs import HTDemucs;"
                "assert callable(torchaudio.functional.forced_align);"
                "assert torch.version.hip and torch.cuda.is_available();"
                "assert torch.ones(1024,device='cuda').sum().item()==1024;"
                "print(torch.__version__,torchaudio.__version__,"
                "torch.version.hip,torch.cuda.get_device_name(0))"
            ],
            env=env, capture_output=True,
            text=True, timeout=60
        )

        (out/"runtime.log").write_text(
            check.stdout+check.stderr
        )

        require(
            check.returncode == 0,
            "ROCm alignment/separation runtime incompatible"
        )

        report["runtime_versions"] = check.stdout.strip()

        # Freeze all source identities before inference.
        files = []

        for index, (title, expected) in enumerate(cohort, 1):
            source = album/(title+".mp3")

            require(
                source.is_file() and sha(source) == expected,
                "Frozen development recording unavailable or changed"
            )

            files.append((index, source, expected))

        save(out/"protocol.json", {
            **report,
            "cohort": [
                {
                    "recording_id": index,
                    "source_sha256": expected
                }
                for index, _, expected in files
            ],
            "conditions": [
                "full-mix",
                "isolated-vocals",
                "full-mix-delayed-2s",
                "isolated-vocals-delayed-2s",
                "full-mix-probe-1s",
                "isolated-vocals-probe-1s",
                "full-mix-probe-3s",
                "isolated-vocals-probe-3s"
            ],
            "reference_policy":
                "Fixed authoritative embedded lyrics for timing only",
            "independent_delayed_stem_alignment": True,
            "independent_delayed_separation": False,
            "probe_offset_seconds": 1,
            "probe_agreement_ms": 80,
            "shortening_only": True,
            "evaluation_offset_seconds": 2,
            "evaluation_counterpart_used_for_selection": False
        })

        phase = "execution"

        for index, source, source_hash in files:
            stage = out/f"recording-{index:02d}"
            stage.mkdir()

            row = {
                "recording_id": index,
                "source_sha256": source_hash
            }

            report["recordings"].append(row)

            try:
                print("Recording", index, flush=True)

                tags = json.loads(subprocess.check_output(
                    [
                        "ffprobe", "-v", "error",
                        "-show_entries", "format_tags",
                        "-of", "json", str(source)
                    ],
                    text=True
                )).get("format",{}).get("tags",{})

                texts = {
                    v.strip()
                    for k,v in tags.items()
                    if k.lower().startswith(
                        ("lyrics","unsyncedlyrics","uslt")
                    )
                    and isinstance(v,str)
                    and v.strip()
                }

                require(
                    len(texts)==1,
                    "Missing or ambiguous embedded lyrics"
                )

                text = next(iter(texts))

                # Exclude bracketed stylistic directions.
                clean = re.sub(r"\[[^\]]*\]", " ", text)
                clean = clean.lower().replace("’","'").replace("‘","'")

                words = [
                    x for x in re.findall(r"[a-z0-9']+",clean)
                    if any(c.isalnum() for c in x)
                ]

                require(bool(words), "No supplied sung words")

                normalized = " ".join(words)
                row["reference_words"] = len(words)
                row["reference_sha256"] = hashlib.sha256(
                    normalized.encode()
                ).hexdigest()

                mix = stage/"mix.wav"

                subprocess.run(
                    [
                        "ffmpeg","-v","error","-nostdin",
                        "-n","-i",str(source),
                        "-ar","16000","-ac","1",
                        "-c:a","pcm_s16le",str(mix)
                    ],
                    check=True, timeout=120
                )

                import wave

                def frames(p):
                    with wave.open(str(p),"rb") as f:
                        require(
                            f.getframerate()==RATE
                            and f.getnchannels()==1
                            and f.getsampwidth()==2,
                            "Unexpected WAV format"
                        )
                        return f.getnframes()

                nframes = frames(mix)
                duration = nframes/RATE

                row["duration_seconds"] = duration
                row["mix_sha256"] = sha(mix)

                sepdir = stage/"separation"
                sepdir.mkdir()

                request = sepdir/"request.json"

                save(request,{
                    "source": str(source),
                    "source_sha256": source_hash,
                    "decoded_duration": duration,
                    "vocal_cache_dir": str(stage/"vocal-cache"),
                    "config": {
                        "review_device":"rocm",
                        "vocal_model":str(model)
                    }
                })

                print("Separating vocals", index, flush=True)
                started = time.monotonic()

                with (sepdir/"worker.log").open("wb") as log:
                    subprocess.run(
                        [
                            str(runtime),
                            str(repo/"src/gnb_player/review_vocals.py"),
                            "--request", str(request)
                        ],
                        env=env, stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True, timeout=1200
                    )

                row["separation_seconds"] = (
                    time.monotonic()-started
                )

                meta = load(sepdir/"vocal-preparation.json")
                stem = Path(meta["wav"])

                require(
                    meta["device"]=="cuda:0"
                    and meta["original_offset_seconds"]==0
                    and sha(stem)==meta["wav_sha256"]
                    and frames(stem)==nframes,
                    "Stem identity or frame count mismatch"
                )

                row["stem_sha256"] = sha(stem)

                aligned = {}
                row["alignment_seconds"] = {}

                for name,audio,shift in (
                    ("mix",mix,0),
                    ("stem",stem,0),
                    ("mix-delayed",mix,SHIFT),
                    ("stem-delayed",stem,SHIFT),
                    ("mix-probe-1",mix,1),
                    ("stem-probe-1",stem,1),
                    ("mix-probe-3",mix,3),
                    ("stem-probe-3",stem,3)
                ):
                    print(index,name,flush=True)

                    folder = stage/name
                    folder.mkdir()

                    req = folder/"request.json"
                    result = folder/"words.json"

                    save(req,{
                        "audio":str(audio),
                        "frames":nframes,
                        "shift":shift,
                        "text":normalized,
                        "output":str(result)
                    })

                    started = time.monotonic()

                    with (folder/"worker.log").open("wb") as log:
                        subprocess.run(
                            [
                                str(runtime),
                                str(Path(__file__).resolve()),
                                "--align",str(repo),str(req)
                            ],
                            env=env,stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,timeout=900
                        )

                    row["alignment_seconds"][name] = (
                        time.monotonic()-started
                    )

                    aligned[name] = load(result)

                    validate(
                        aligned[name],words,duration+shift
                    )

                a = aligned["mix"]
                b = aligned["stem"]
                c = aligned["mix-delayed"]
                d = aligned["stem-delayed"]

                short,si = shortening(a,b,words,duration)
                short_delay,sdi = shortening(
                    c,d,words,duration+2
                )

                conf,ci = confirmed(
                    a,b,
                    aligned["mix-probe-1"],
                    aligned["stem-probe-1"],
                    words,duration
                )

                conf_delay,cdi = confirmed(
                    c,d,
                    aligned["mix-probe-3"],
                    aligned["stem-probe-3"],
                    words,duration+2
                )

                baseline = errors(a,c,shift=2)

                row["prediction_sha256"] = {
                    name:sha(stage/name/"words.json")
                    for name in aligned
                }

                row["strategies"] = {}

                for name,full,delayed,sel,dsel in (
                    ("original",a,c,[],[]),
                    ("shortening",short,short_delay,si,sdi),
                    ("confirmed",conf,conf_delay,ci,cdi)
                ):
                    validate(full,words,duration)
                    validate(delayed,words,duration+2)

                    require(
                        [w["start"] for w in full] ==
                        [w["start"] for w in a]
                        and
                        [w["start"] for w in delayed] ==
                        [w["start"] for w in c],
                        "Changed word starts"
                    )

                    offset = errors(full,delayed,shift=2)

                    changes = [
                        abs(y)-abs(x)
                        for x,y in zip(baseline,offset)
                    ]

                    row["strategies"][name] = {
                        "coverage":len(full),
                        "repairs":len(sel),
                        "delayed_repairs":len(dsel),
                        "mix_stem_end":metrics(errors(full,b)),
                        "shift_end":metrics(offset),
                        "improved_occurrences":
                            sum(x<-.001 for x in changes),
                        "worsened_occurrences":
                            sum(x>.001 for x in changes),
                        "worsened_over_80ms":
                            sum(x>80 for x in changes),
                        "new_over_250ms_outliers":sum(
                            abs(x)<=250<abs(y)
                            for x,y in zip(baseline,offset)
                        ),
                        "maximum_regression_ms":
                            max(0,max(changes)),
                        "structural_regressions":0,
                        "changed_word_starts":0
                    }

                    save(stage/(name+"-mix.json"),full)
                    save(stage/(name+"-delayed.json"),delayed)

                row.update(
                    status="completed",
                    original_coverage=len(a),
                    repaired_coverage=len(conf),
                    confirmation_abstentions=len(si)-len(ci),
                    delayed_confirmation_abstentions=len(sdi)-len(cdi)
                )

            except Exception as exc:
                row.update(
                    status="incomplete",
                    exception_type=type(exc).__name__
                )
                print(type(exc).__name__,str(exc),flush=True)

            save(out/"results.json",report)

        completed = [
            r for r in report["recordings"]
            if r["status"]=="completed"
        ]

        report["completed_recordings"] = len(completed)

        report["aggregate"] = {}

        for name in ("original","shortening","confirmed"):
            entries = [
                r["strategies"][name]
                for r in completed
            ]

            report["aggregate"][name] = {
                k:sum(r[k] for r in entries)
                for k in (
                    "coverage",
                    "repairs",
                    "delayed_repairs",
                    "improved_occurrences",
                    "worsened_occurrences",
                    "worsened_over_80ms",
                    "new_over_250ms_outliers"
                )
            }

            report["aggregate"][name]["maximum_regression_ms"] = (
                max(
                    r["maximum_regression_ms"]
                    for r in entries
                ) if entries else None
            )

        report["result"] = (
            "completed" if len(completed)==len(cohort)
            else "incomplete"
        )

    except Exception as exc:
        report.update(
            result="blocked" if phase=="preflight" else "incomplete",
            failure_phase=phase,
            exception_type=type(exc).__name__
        )
        print(type(exc).__name__,str(exc),flush=True)

    report["limitations"] = [
        "Previously exposed development recordings.",
        "No absolute timing ground truth.",
        "Stem agreement is conditioned by repair selection.",
        "Delayed stems are separately aligned but not separately separated.",
        "No production acceptance established."
    ]

    save(out/"results.json",report)

    save(out/"status.json",{
        "scientific_status":
            "executed" if report["result"]=="completed"
            else report["result"]
    })

    print(json.dumps(report,indent=2),flush=True)

if __name__ == "__main__":
    if sys.argv[1]=="--align":
        align_worker(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        main()
