import hashlib
import json
import math
import platform
import time
import traceback
import wave

from collections import Counter
from pathlib import Path

HOME = Path.home()
ROOT = HOME/"AgentShared/research"
OUT = Path.cwd()

MODEL = (
    HOME/"Land of Misfit Models"
    /"wav2vec2-lv-60-espeak-cv-ft"
    /"ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
)

SR = 44100
TARGET_SR = 16000
STRIDE = 320
CENTER = 199.5

VOWELS = {
    "aa", "ae", "ah", "ao", "aw", "ay",
    "eh", "er", "ey", "ih", "iy", "ow",
    "oy", "uh", "uw"
}

STOPS = {"b", "d", "t", "k"}

RESULT = {
    "experiment": "GNB-SING-16B-3",
    "revision": 1,
    "complete": False,
    "new_alternate_inference": True,
    "new_sofa_inference": False,
    "decoder_tuning": False,
    "new_waveforms_generated": False,
    "natural_audio_accessed": False,
    "production_changes": False,
    "downloads": False,
    "gpu_used": False,
    "references_opened_before_freeze": False,
    "ai_assistance": "ChatGPT"
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(
            handle, "sha256"
        ).hexdigest()

def save(name, value):
    path = OUT/name
    temp = path.with_suffix(path.suffix+".tmp")

    temp.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False
        )+"\n"
    )

    temp.replace(path)

def verified(path, expected):
    require(
        Path(path).is_file(),
        "Missing required evidence"
    )

    require(
        sha(path) == expected,
        "Evidence checksum mismatch: "+Path(path).name
    )

    return Path(path)

def journal(experiment):
    return (
        ROOT/"experiment-journals"
        /f"broadcast-station--{experiment}--1"
    )

def package(experiment):
    path = journal(experiment)/"package"

    manifest = read(path/"manifest.json")

    for entry in manifest["files"]:
        verified(
            path/entry["path"],
            entry["sha256"]
        )

    return path

def private(experiment):
    return Path(
        read(
            journal(experiment)/"registration.json"
        )["evidence_root"]
    )

def qualify_sources():
    p15 = package("GNB-SING-15B")
    p16 = package("GNB-SING-16B-2")
    p16a = package("GNB-SING-16B-1")

    old = private("GNB-SING-15B")

    cohort = read(verified(
        p15/"cohort-freeze.json",
        "bc334cdb7982095dc37364128b39e11b5f22245ddd54d90b3f5d419ca627382a"
    ))

    freeze = read(verified(
        p15/"prediction-freeze.json",
        "f016cc2b0a84302ddf333d53406a113287cba517f99fbea5f0de9b7162509145"
    ))

    inputs = read(verified(
        p15/"inputs.json",
        cohort["inputs_sha256"]
    ))

    emissions = read(verified(
        p15/"emission-inventory.json",
        freeze["emission_inventory_sha256"]
    ))

    require(
        len(inputs) == len(emissions) == 24,
        "Frozen cohort incomplete"
    )

    require(
        len({r["audio_sha256"] for r in inputs}) == 24,
        "Duplicate frozen audio identity"
    )

    require(
        sum(len(r["phones"]) for r in inputs) == 124,
        "Frozen occurrence count mismatch"
    )

    qualified = read(p16/"results.json")

    require(
        qualified["runtime_qualified"]
        and qualified["frame_clock_qualified"]
        and qualified["inventory_supported_phones"] == 39,
        "Alternate frontend qualification incomplete"
    )

    require(
        qualified["clock"]["stride_samples"] == STRIDE
        and qualified["clock"]["first_frame_center_samples"]
            == CENTER,
        "Qualified alternate clock mismatch"
    )

    acquisition = read(p16a/"results.json")

    require(
        acquisition["weight_identity_verified"],
        "Model acquisition not verified"
    )

    for asset in acquisition["files"]:
        verified(
            MODEL/asset["filename"],
            asset["sha256"]
        )

    mapping = read(p16/"phonetic-mapping.json")

    # Freeze mapping alternatives before reference scoring.
    save("mapping-freeze.json", {
        "mapping_sha256":
            sha(p16/"phonetic-mapping.json"),
        "policy":
            "Maximum single-token candidate log probability",
        "multi_token_candidates":
            "Preserved but not scored as individual frames",
        "no_reference_derived_candidate_selection": True,
        "candidate_mappings":
            mapping["candidate_mappings"],
        "ctc_blank_id": mapping["ctc_blank_id"]
    })

    RESULT["model_assets_verified"] = len(
        acquisition["files"]
    )

    RESULT["source_fixture_count"] = len(inputs)

    return (
        p15,
        old,
        inputs,
        emissions,
        cohort,
        mapping
    )

def acquire_emissions(inputs, old):
    import numpy as np
    import scipy
    import torch
    import transformers

    from scipy.signal import resample_poly

    from transformers import (
        Wav2Vec2ForCTC,
        Wav2Vec2FeatureExtractor
    )

    RESULT["runtime"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu"
    }

    torch.manual_seed(20261130)
    torch.use_deterministic_algorithms(True)

    model, loading = Wav2Vec2ForCTC.from_pretrained(
        str(MODEL),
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
            "Model loading discrepancy: "+key
        )

    model = model.to("cpu").eval()

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        str(MODEL),
        local_files_only=True
    )

    output = OUT/"private-alternate-emissions"
    output.mkdir()

    inventory = []

    for item in inputs:
        name = item["fixture"]

        path = verified(
            old/"fixtures"/(name+".wav"),
            item["audio_sha256"]
        )

        with wave.open(str(path), "rb") as w:
            require(
                w.getframerate() == SR
                and w.getnchannels() == 1
                and w.getsampwidth() == 2,
                "Frozen waveform format changed"
            )

            audio = np.frombuffer(
                w.readframes(w.getnframes()),
                dtype="<i2"
            ).astype(np.float32)/32768

        require(
            len(audio) == item["duration_samples"],
            "Source waveform length mismatch"
        )

        # 44100 -> 16000 via exact rational ratio.
        resampled = resample_poly(
            audio,
            160,
            441,
            window=("kaiser", 5.0),
            padtype="constant"
        ).astype(np.float32)

        expected_samples = (
            len(audio)*160+440
        )//441

        require(
            len(resampled) == expected_samples,
            "Resampled source clock mismatch"
        )

        require(
            np.isfinite(resampled).all(),
            "Nonfinite resampled signal"
        )

        x = processor(
            resampled,
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            padding=False
        )

        started = time.monotonic()

        with torch.inference_mode():
            logits = (
                model(**x).logits[0]
                .detach().cpu()
                .float().numpy().copy()
            )

        expected_frames = (
            len(resampled)-400
        )//STRIDE+1

        require(
            logits.shape == (expected_frames, 392),
            "Alternate frame clock mismatch"
        )

        require(
            np.isfinite(logits).all(),
            "Nonfinite alternate logits"
        )

        destination = output/(name+".npz")

        np.savez_compressed(
            destination,
            logits=logits
        )

        inventory.append({
            "fixture": name,
            "source_sha256": item["audio_sha256"],
            "resampled_pcm_sha256":
                hashlib.sha256(
                    resampled.astype("<f4").tobytes()
                ).hexdigest(),
            "emission_sha256": sha(destination),
            "source_samples": len(audio),
            "resampled_samples": len(resampled),
            "frames": len(logits),
            "inference_seconds":
                time.monotonic()-started
        })

        save(
            "alternate-emission-inventory.json",
            inventory
        )

        print(
            f"{len(inventory)}/24 alternate emissions frozen",
            flush=True
        )

    require(len(inventory) == 24, "Incomplete emissions")

    save("alternate-emission-freeze.json", {
        "inventory_sha256":
            sha(OUT/"alternate-emission-inventory.json"),
        "mapping_sha256":
            sha(OUT/"mapping-freeze.json"),
        "recordings": len(inventory),
        "references_opened": False,
        "source_sample_rate": SR,
        "alternate_sample_rate": TARGET_SR,
        "resampling": {
            "method": "scipy.signal.resample_poly",
            "up": 160,
            "down": 441,
            "window": ["kaiser", 5.0],
            "padtype": "constant"
        },
        "first_frame_center_samples": CENTER,
        "frame_stride_samples": STRIDE
    })

    return inventory

def log_softmax(matrix, np):
    x = matrix.astype(np.float64, copy=True)

    x -= x.max(axis=1, keepdims=True)

    x -= np.log(
        np.exp(x).sum(axis=1, keepdims=True)
    )

    return x

def summarize(rows):
    if not rows:
        return None

    count = sum(r["frames"] for r in rows)

    if not count:
        return None

    return {
        "frames": count,
        "sofa_restricted_top1_percent":
            100*sum(
                r["sofa_correct"] for r in rows
            )/count,
        "alternate_restricted_top1_percent":
            100*sum(
                r["alternate_correct"] for r in rows
            )/count,
        "sofa_mean_true_margin":
            sum(r["sofa_margin_sum"] for r in rows)/count,
        "alternate_mean_true_margin":
            sum(
                r["alternate_margin_sum"] for r in rows
            )/count,
        "alternate_full_vocabulary_candidate_agreement":
            100*sum(
                r["alternate_full_correct"] for r in rows
            )/count,
        "alternate_blank_top1_percent":
            100*sum(
                r["alternate_blank_top1"] for r in rows
            )/count
    }

def score(
    p15, old, inputs, emissions,
    cohort, mapping, alternate
):
    import numpy as np
    import yaml

    vocab_path = verified(
        HOME/"Land of Misfit Models"
        /"SOFA-combined/vocab.yaml",
        "f2f255a1d945c51b4c798041f145f75b4554b30507b29fd0cb68954789ee3164"
    )

    vocab = yaml.safe_load(
        vocab_path.read_text()
    )

    require(
        vocab["SP"] == 0
        and vocab["<vocab_size>"] == 40,
        "Unexpected SOFA vocabulary"
    )

    reference_index = {
        row["fixture"]: row
        for row in read(verified(
            p15/"reference-index.json",
            cohort["references_sha256"]
        ))
    }

    old_index = {
        row["fixture"]: row
        for row in emissions
    }

    new_index = {
        row["fixture"]: row
        for row in alternate
    }

    frozen_mapping = read(
        OUT/"mapping-freeze.json"
    )

    candidates = frozen_mapping[
        "candidate_mappings"
    ]

    # Candidate sets remain fixed for every recording.
    single = {
        phone: sorted({
            option["ids"][0]
            for option in options
            if len(option["ids"]) == 1
        })
        for phone, options in candidates.items()
    }

    blank = frozen_mapping["ctc_blank_id"]

    require(
        all(blank not in ids for ids in single.values()),
        "Blank leaked into lexical mapping"
    )

    unsupported = sorted(
        phone for phone, ids in single.items()
        if not ids
    )

    RESULT["single_token_unresolved_phones"] = unsupported

    RESULT["multi_token_alternatives_preserved"] = True

    rows = []
    excluded = []
    silence = []

    for item in inputs:
        name = item["fixture"]

        ref = read(verified(
            old/"references"/(name+".json"),
            reference_index[name]["reference_sha256"]
        ))

        require(
            ref["audio_sha256"]
            == item["audio_sha256"]
            == old_index[name]["audio_sha256"]
            == new_index[name]["source_sha256"],
            "Audio identity mismatch"
        )

        require(
            [r["phone"] for r in ref["segments"]]
            == item["phones"],
            "Structural sequence mismatch"
        )

        previous = old_index[name]
        current = new_index[name]

        with np.load(
            verified(
                old/"private-emissions"/(name+".npz"),
                previous["emission_sha256"]
            ),
            allow_pickle=False
        ) as data:
            sofa = log_softmax(
                data["frame_logits"], np
            )

        with np.load(
            verified(
                OUT/"private-alternate-emissions"
                /(name+".npz"),
                current["emission_sha256"]
            ),
            allow_pickle=False
        ) as data:
            alt = log_softmax(
                data["logits"], np
            )

        require(
            sofa.shape == (previous["frames"], 40)
            and alt.shape == (current["frames"], 392),
            "Emission shape mismatch"
        )

        # Compare on the alternate model's native
        # frame centers using the nearest SOFA center.
        dt = previous["frame_period_seconds"]

        centers = (
            CENTER+np.arange(len(alt))*STRIDE
        )/TARGET_SR

        native = np.floor(
            centers/dt
        ).astype(np.int64)

        valid = (
            (native >= 0)
            & (native < len(sofa))
        )

        sofa_centers = (native+.5)*dt

        errors = np.abs(
            sofa_centers-centers
        )

        require(
            np.all(errors[valid] <= dt/2+1e-10),
            "Nearest-center clock mismatch"
        )

        safe_native = np.clip(
            native, 0, len(sofa)-1
        )

        sofa_at_centers = sofa[safe_native]

        source_centers = centers*SR

        used = sorted({
            phone
            for phone in item["phones"]
            if single[phone]
        })

        require(len(used) >= 2, "Insufficient comparable phones")

        # Restrict both models to the identical lexical
        # phone set. No SP/blank conflation.
        sofa_scores = np.column_stack([
            sofa_at_centers[:, vocab[p]]
            for p in used
        ])

        alt_scores = np.column_stack([
            alt[:, single[p]].max(axis=1)
            for p in used
        ])

        full_alt_top = alt.argmax(axis=1)

        lexical_mask = np.zeros(
            len(alt), dtype=bool
        )

        for segment in ref["segments"]:
            phone = segment["phone"]
            occurrence = segment["occurrence"]

            a = segment["start_sample"]
            b = segment["end_sample"]

            mask = (
                valid
                & (source_centers >= a)
                & (source_centers < b)
            )

            lexical_mask |= mask

            if phone not in used:
                excluded.append({
                    "fixture": name,
                    "phone": phone,
                    "occurrence": occurrence,
                    "reason":
                        "No single-token candidate"
                })
                continue

            groups = {
                "complete_phone": mask
            }

            if phone in VOWELS:
                groups["vowel_interior"] = (
                    mask
                    & (source_centers >= a+.020*SR)
                    & (source_centers < b-.020*SR)
                )

            if phone in STOPS:
                release = max(
                    1, int((b-a)*.30)
                )

                groups["stop_closure"] = (
                    mask
                    & (source_centers < b-release)
                )

                groups["stop_release"] = (
                    mask
                    & (source_centers >= b-release)
                )

            index = used.index(phone)

            other = [
                i for i in range(len(used))
                if i != index
            ]

            for region, mask in groups.items():
                indices = np.flatnonzero(mask)

                if not len(indices):
                    continue

                s = sofa_scores[indices]
                q = alt_scores[indices]

                s_margin = (
                    s[:, index]
                    - s[:, other].max(axis=1)
                )

                q_margin = (
                    q[:, index]
                    - q[:, other].max(axis=1)
                )

                s_top = s.argmax(axis=1)
                q_top = q.argmax(axis=1)

                # Ambiguous cross-phone score ties
                # are not counted as correct.
                s_correct = s_margin > 0
                q_correct = q_margin > 0

                rows.append({
                    "fixture": name,
                    "condition": ref["condition"],
                    "configuration":
                        ref["base_configuration"],
                    "occurrence": occurrence,
                    "phone": phone,
                    "region": region,
                    "frames": len(indices),
                    "sofa_correct":
                        int(s_correct.sum()),
                    "alternate_correct":
                        int(q_correct.sum()),
                    "sofa_margin_sum":
                        float(s_margin.sum()),
                    "alternate_margin_sum":
                        float(q_margin.sum()),
                    "sofa_ties":
                        int((s_margin == 0).sum()),
                    "alternate_ties":
                        int((q_margin == 0).sum()),
                    "alternate_full_correct":
                        int(np.isin(
                            full_alt_top[indices],
                            single[phone]
                        ).sum()),
                    "alternate_blank_top1":
                        int((
                            full_alt_top[indices] == blank
                        ).sum()),
                    "sofa_confusion": dict(Counter(
                        used[int(i)] for i in s_top
                    )),
                    "alternate_confusion": dict(Counter(
                        used[int(i)] for i in q_top
                    ))
                })

        nonlexical = valid & ~lexical_mask

        silence.append({
            "fixture": name,
            "frames": int(nonlexical.sum()),
            "sofa_sp_top1": int((
                sofa_at_centers.argmax(axis=1)[nonlexical]
                == vocab["SP"]
            ).sum()),
            "alternate_blank_top1": int((
                full_alt_top[nonlexical] == blank
            ).sum()),
            "equivalent_acoustic_silence_labels": False
        })

        print(
            f"Scored {name}",
            flush=True
        )

    complete = [
        row for row in rows
        if row["region"] == "complete_phone"
    ]

    require(bool(complete), "No comparable lexical frames")

    save("matched-frame-metrics.json", rows)
    save("excluded-occurrences.json", excluded)
    save("structural-gap-diagnostics.json", silence)

    RESULT.update({
        "matched_lexical_occurrences": len(complete),
        "single_token_excluded_occurrences": len(excluded),
        "overall": summarize(complete),
        "by_phone": {
            phone: summarize([
                r for r in complete
                if r["phone"] == phone
            ])
            for phone in sorted({
                r["phone"] for r in complete
            })
        },
        "by_condition": {
            condition: summarize([
                r for r in complete
                if r["condition"] == condition
            ])
            for condition in sorted({
                r["condition"] for r in complete
            })
        },
        "by_region": {
            region: summarize([
                r for r in rows
                if r["region"] == region
            ])
            for region in sorted({
                r["region"] for r in rows
            })
        }
    })

def main():
    started = time.monotonic()

    save("results.json", RESULT)

    (
        p15, old, inputs, emissions,
        cohort, mapping
    ) = qualify_sources()

    alternate = acquire_emissions(
        inputs, old
    )

    RESULT["alternate_emission_count"] = len(alternate)

    RESULT["alternate_total_frames"] = sum(
        row["frames"] for row in alternate
    )

    freeze = read(
        OUT/"alternate-emission-freeze.json"
    )

    require(
        freeze["inventory_sha256"]
        == sha(
            OUT/"alternate-emission-inventory.json"
        ),
        "Alternate emission freeze mismatch"
    )

    score(
        p15, old, inputs,
        emissions, cohort,
        mapping, alternate
    )

    require(
        freeze["inventory_sha256"]
        == sha(
            OUT/"alternate-emission-inventory.json"
        )
        and freeze["mapping_sha256"]
        == sha(OUT/"mapping-freeze.json"),
        "Frozen evidence changed during scoring"
    )

    RESULT.update({
        "complete": True,
        "elapsed_seconds": time.monotonic()-started,
        "limitations": [
            "Previously exposed synthetic cohort.",
            "CTC logits and SOFA frame logits have different semantics.",
            "Restricted lexical comparisons are diagnostic only.",
            "Single-token candidate maxima favor larger candidate sets.",
            "Multi-token phonemes require sequence-level evaluation.",
            "CTC blank is not acoustic silence.",
            "Structural dry-source intervals are not natural annotations.",
            "No absolute alignment or recognition accuracy established."
        ],
        "next_step":
            "Qualified occurrence-level CTC posterior comparison"
    })

    save("results.json", RESULT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== MATCHED ACOUSTIC COMPARISON ===")

    print(json.dumps(
        RESULT,
        indent=2,
        ensure_ascii=False
    ))

if __name__ == "__main__":
    try:
        main()

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT/"private-error.log").write_text(
            traceback.format_exc()
        )

        raise
