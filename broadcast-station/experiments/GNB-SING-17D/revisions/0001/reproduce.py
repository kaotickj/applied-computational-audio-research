import hashlib
import json
import math
import time
import traceback
import wave

from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
import yaml

ROOT = Path.home()/"AgentShared/research"
OUT = Path.cwd()

EXPECTED = (
    "JLEE_05",
    "JTAN_07",
    "KENN_04",
    "MCUR_10"
)

TOLERANCE = Decimal("0.002")

SOFA_VOCAB = (
    Path.home()
    /"Land of Misfit Models"
    /"SOFA-combined"
    /"vocab.yaml"
)

SOFA_VOCAB_SHA = (
    "f2f255a1d945c51b4c798041f145f75b4554b30507"
    "b29fd0cb68954789ee3164"
)

CITATION = (
    "Duan, Z., Fang, H., Li, B., Sim, K. C., "
    "and Wang, Y. (2013). The NUS Sung and Spoken "
    "Lyrics Corpus: A Quantitative Comparison of "
    "Singing and Speech. APSIPA ASC 2013."
)

RESULT = {
    "experiment": "GNB-SING-17D",
    "revision": 1,
    "complete": False,
    "pilot_frozen": False,
    "original_resources_modified": False,
    "timestamps_modified": False,
    "manual_annotation": False,
    "new_downloads": False,
    "new_inference": False,
    "production_changes": False,
    "models_deleted": 0,
    "research_only_corpus": True,
    "commercial_license_required": False,
    "noncommercial_operational_compatibility_required": True,
    "benchmark_class":
        "Previously exposed natural development corpus",
    "citation": CITATION,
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
    tmp = path.with_suffix(path.suffix+".tmp")

    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )+"\n"
    )

    tmp.replace(path)

def journal(experiment):
    return (
        ROOT/"experiment-journals"
        /f"broadcast-station--{experiment}--1"
    )

def package(experiment):
    path = journal(experiment)/"package"

    manifest = read(path/"manifest.json")

    for item in manifest["files"]:
        require(
            sha(path/item["path"]) == item["sha256"],
            "Immutable parent evidence mismatch"
        )

    return path

def private(experiment):
    return Path(
        read(
            journal(experiment)/"registration.json"
        )["evidence_root"]
    )

def load_rows(path):
    rows = []

    for number, line in enumerate(
        path.read_text(
            encoding="utf-8-sig"
        ).splitlines(), 1
    ):
        if not line.strip():
            continue

        fields = line.split()

        require(
            len(fields) == 3,
            f"Invalid annotation fields at line {number}"
        )

        start = Decimal(fields[0])
        end = Decimal(fields[1])
        label = fields[2]

        require(
            start.is_finite()
            and end.is_finite()
            and Decimal(0) <= start <= end,
            f"Invalid annotation interval at line {number}"
        )

        if start == end:
            require(
                label == "sp",
                "Unexpected zero-duration lexical or silence interval"
            )

            kind = "structural_marker"

        elif label == "sil":
            kind = "silence"

        elif label == "sp":
            kind = "positive_pause"

        else:
            require(
                label.isascii()
                and label.isalpha()
                and label.islower(),
                "Unexpected lexical phonetic label"
            )

            kind = "lexical"

        rows.append({
            "line": number,
            "label": label,
            "start": start,
            "end": end,
            "start_original": fields[0],
            "end_original": fields[1],
            "kind": kind
        })

    require(bool(rows), "Empty annotation")

    return rows

def pcm_properties(path):
    with wave.open(str(path), "rb") as audio:
        sr = audio.getframerate()
        channels = audio.getnchannels()
        width = audio.getsampwidth()
        samples = audio.getnframes()

        require(
            sr == 44100
            and channels in (1, 2)
            and samples > 0
            and width in (1, 2, 3, 4)
            and audio.getcomptype() == "NONE",
            "Unexpected original WAV properties"
        )

        raw = audio.readframes(samples)

        require(
            len(raw) == samples*channels*width,
            "Truncated original PCM"
        )

    if width == 1:
        values = (
            np.frombuffer(
                raw, dtype=np.uint8
            ).astype(np.float64)-128
        )/128

    elif width == 2:
        values = np.frombuffer(
            raw, dtype="<i2"
        ).astype(np.float64)/32768

    elif width == 3:
        bytes3 = np.frombuffer(
            raw, dtype=np.uint8
        ).reshape(-1, 3).astype(np.int32)

        integers = (
            bytes3[:, 0]
            |(bytes3[:, 1] << 8)
            |(bytes3[:, 2] << 16)
        )

        integers = (
            integers ^ 0x800000
        )-0x800000

        values = integers.astype(
            np.float64
        )/8388608

    else:
        values = np.frombuffer(
            raw, dtype="<i4"
        ).astype(np.float64)/2147483648

    values = values.reshape(-1, channels)

    # Preserve the exact sample count and clock.
    # No gain normalization or silence trimming.
    mono = values.mean(
        axis=1, dtype=np.float64
    ).astype("<f4")

    require(
        len(mono) == samples
        and np.isfinite(mono).all(),
        "Invalid downmixed PCM"
    )

    rms = np.sqrt(
        np.mean(
            values**2,
            axis=0
        )
    )

    mono_rms = float(
        np.sqrt(
            np.mean(
                mono.astype(np.float64)**2
            )
        )
    )

    require(
        mono_rms > 0,
        "Silent or completely cancelled mono signal"
    )

    stereo = None

    if channels == 2:
        centered = values-values.mean(
            axis=0
        )

        denominator = float(
            np.sqrt(
                np.sum(centered[:, 0]**2)
                *np.sum(centered[:, 1]**2)
            )
        )

        correlation = (
            float(
                np.sum(
                    centered[:, 0]*centered[:, 1]
                )/denominator
            )
            if denominator > 0
            else None
        )

        stereo = {
            "channel_rms": [
                float(value) for value in rms
            ],
            "channel_correlation": correlation,
            "mono_rms": mono_rms,
            "mono_to_loudest_channel_rms":
                mono_rms/float(max(rms))
        }

    return {
        "sample_rate": sr,
        "channels": channels,
        "sample_width_bytes": width,
        "samples": samples,
        "duration_seconds": samples/sr,
        "mono_float32_pcm_sha256":
            hashlib.sha256(
                mono.tobytes()
            ).hexdigest(),
        "downmix":
            "Arithmetic channel mean in float64, then little-endian float32",
        "gain_normalization": False,
        "silence_trimming": False,
        "stereo_diagnostics": stereo
    }

def scoring_mask(rows, duration):
    anomalies = []
    affected = {}

    lexical_indices = [
        i for i, row in enumerate(rows)
        if row["kind"] == "lexical"
    ]

    def register(kind, index, delta):
        anomaly = {
            "kind": kind,
            "left_line": rows[index-1]["line"],
            "right_line": rows[index]["line"],
            "delta_seconds": float(delta)
        }

        anomalies.append(anomaly)

        # Conservative local mask: nearest lexical
        # occurrence on either side of a discontinuity.
        # Preserve every other occurrence and timestamp.
        left = [
            i for i in lexical_indices
            if i < index
        ]

        right = [
            i for i in lexical_indices
            if i >= index
        ]

        neighbors = []

        if left:
            neighbors.append(left[-1])

        if right:
            neighbors.append(right[0])

        for i in neighbors:
            affected.setdefault(
                rows[i]["line"], set()
            ).add(kind)

    for index in range(1, len(rows)):
        previous = rows[index-1]
        current = rows[index]

        delta = (
            current["start"]-previous["end"]
        )

        if delta > TOLERANCE:
            register("unannotated_gap", index, delta)

        elif delta < -TOLERANCE:
            register("annotation_overlap", index, delta)

    endpoint = max(
        row["end"] for row in rows
    )

    require(
        abs(
            endpoint-Decimal(str(duration))
        ) <= TOLERANCE,
        "Gross annotation endpoint clock discrepancy"
    )

    require(
        rows[0]["start"] == 0,
        "Unexpected initial annotation offset"
    )

    require(
        all(
            row["end"] <=
            Decimal(str(duration))+TOLERANCE
            for row in rows
        ),
        "Annotation extends beyond original audio"
    )

    return anomalies, {
        line: sorted(reasons)
        for line, reasons in affected.items()
    }

def main():
    started = time.monotonic()

    save("results.json", RESULT)

    parent_package = package("GNB-SING-17C-R3")
    parent = private("GNB-SING-17C-R3")

    acquired = read(
        parent_package/"results.json"
    )

    require(
        acquired["complete"]
        and acquired["official_rights_verified"]
        and acquired["wav_downloads"] == 4
        and acquired["annotation_downloads"] == 4,
        "Parent acquisition not complete"
    )

    require(
        tuple(acquired["selected_recordings"])
        == EXPECTED,
        "Frozen recording selection changed"
    )

    selection_path = (
        parent/"private-selection-freeze.json"
    )

    selection_sha = sha(selection_path)

    selection = read(selection_path)

    require(
        tuple(
            item["recording"]
            for item in selection["recordings"]
        ) == EXPECTED,
        "Private selection differs from immutable result"
    )

    receipts = read(
        parent/"private-download-receipts.json"
    )

    require(
        len(receipts) == 8,
        "Expected eight original acquisition receipts"
    )

    require(
        sha(SOFA_VOCAB) == SOFA_VOCAB_SHA,
        "SOFA vocabulary checksum mismatch"
    )

    sofa_vocab = yaml.safe_load(
        SOFA_VOCAB.read_text()
    )

    require(
        isinstance(sofa_vocab, dict)
        and sofa_vocab.get("SP") == 0,
        "Unexpected qualified SOFA vocabulary"
    )

    alternate_package = package("GNB-SING-16B-3")

    mapping_path = (
        alternate_package/"mapping-freeze.json"
    )

    alternate_mapping = read(mapping_path)

    candidate_mappings = (
        alternate_mapping["candidate_mappings"]
    )

    public_inventory = []
    private_inputs = []
    private_references = []

    total_counts = Counter()
    total_labels = Counter()
    global_anomalies = Counter()

    frozen_resource_hashes = []

    for item in selection["recordings"]:
        recording = item["recording"]

        wav = (
            parent/"private-pilot-audio"
            /(recording+".wav")
        )

        txt = (
            parent/"private-pilot-references"
            /(recording+".txt")
        )

        hashes = {}

        for kind, path, identifier in (
            ("wav", wav, item["wav_id"]),
            ("annotation", txt, item["annotation_id"])
        ):
            found = [
                row for row in receipts
                if row["recording"] == recording
                and row["kind"] == kind
            ]

            require(
                len(found) == 1,
                "Original acquisition receipt missing"
            )

            receipt = found[0]

            digest = sha(path)

            require(
                digest == receipt["sha256"]
                and path.stat().st_size == receipt["bytes"]
                and identifier == receipt["official_file_id"],
                "Original resource provenance mismatch"
            )

            hashes[kind] = digest

            frozen_resource_hashes.append(
                (path, digest)
            )

        properties = pcm_properties(wav)

        rows = load_rows(txt)

        anomalies, affected = scoring_mask(
            rows,
            properties["duration_seconds"]
        )

        counts = Counter(
            row["kind"] for row in rows
        )

        labels = Counter(
            row["label"] for row in rows
            if row["kind"] == "lexical"
        )

        total_counts.update(counts)
        total_labels.update(labels)

        global_anomalies.update(
            anomaly["kind"]
            for anomaly in anomalies
        )

        lexical_sequence = []
        references = []
        markers = []
        silence = []

        occurrence = 0

        for row in rows:
            original = {
                "line": row["line"],
                "label": row["label"],
                "start_seconds":
                    row["start_original"],
                "end_seconds":
                    row["end_original"]
            }

            if row["kind"] == "structural_marker":
                markers.append(original)
                continue

            if row["kind"] in (
                "silence",
                "positive_pause"
            ):
                silence.append({
                    **original,
                    "kind": row["kind"]
                })
                continue

            occurrence += 1

            label = row["label"]

            lexical_sequence.append({
                "occurrence": occurrence,
                "phone": label
            })

            reasons = affected.get(
                row["line"], []
            )

            references.append({
                **original,
                "occurrence": occurrence,
                "scoring_eligible": not reasons,
                "exclusion_reasons": reasons
            })

        eligible = sum(
            row["scoring_eligible"]
            for row in references
        )

        excluded = len(references)-eligible

        private_inputs.append({
            "recording": recording,
            "audio_path": str(wav),
            "audio_sha256": hashes["wav"],
            "audio_properties": properties,
            "lexical_sequence": lexical_sequence,
            "target_source":
                "Known-reference phoneme sequence, no reference times",
            "alignment_mode": "Known-text forced alignment",
            "acoustic_only_recognition": False
        })

        private_references.append({
            "recording": recording,
            "annotation_sha256":
                hashes["annotation"],
            "lexical_references": references,
            "structural_markers": markers,
            "silence_references": silence,
            "annotation_anomalies": anomalies,
            "original_timestamps_preserved": True
        })

        endpoint = max(
            row["end"] for row in rows
        )

        item_summary = {
            "recording": recording,
            "audio_sha256": hashes["wav"],
            "annotation_sha256":
                hashes["annotation"],
            **properties,
            "annotation_rows": len(rows),
            "lexical_occurrences":
                counts["lexical"],
            "structural_markers":
                counts["structural_marker"],
            "silence_intervals":
                counts["silence"],
            "positive_pause_intervals":
                counts["positive_pause"],
            "eligible_lexical_occurrences": eligible,
            "masked_lexical_occurrences": excluded,
            "annotation_anomaly_count":
                len(anomalies),
            "annotation_endpoint_error_seconds":
                float(
                    endpoint
                    -Decimal(
                        str(properties["duration_seconds"])
                    )
                )
        }

        public_inventory.append(item_summary)

        print(
            recording,
            f"lexical={len(references)}",
            f"markers={len(markers)}",
            f"eligible={eligible}",
            f"masked={excluded}",
            flush=True
        )

    require(
        sum(total_counts.values()) == 2456,
        "Original annotation row count changed"
    )

    require(
        total_counts["structural_marker"] == 465,
        "Original structural marker count changed"
    )

    require(
        total_counts["silence"] == 139,
        "Original silence count changed"
    )

    require(
        total_counts["lexical"] == 1852,
        "Original lexical count changed"
    )

    require(
        global_anomalies == Counter({
            "unannotated_gap": 3,
            "annotation_overlap": 1
        }),
        "Unexpected discontinuity inventory"
    )

    mapping = {}
    unmapped = []

    for phone in sorted(total_labels):
        sofa_id = sofa_vocab.get(phone)

        candidates = candidate_mappings.get(
            phone
        )

        if (
            not isinstance(sofa_id, int)
            or not candidates
        ):
            unmapped.append(phone)
            continue

        mapping[phone] = {
            "sofa_id": sofa_id,
            "alternate_candidates": candidates,
            "candidate_selection":
                "Frozen 16B-3 mapping; no natural-reference tuning"
        }

    save("natural-phone-mapping.json", {
        "lexical_mapping": mapping,
        "unmapped_lexical_labels": unmapped,
        "source_sofa_vocabulary_sha256":
            SOFA_VOCAB_SHA,
        "source_alternate_mapping_sha256":
            sha(mapping_path),
        "sofa_structural_silence_id": 0,
        "alternate_ctc_blank_id":
            alternate_mapping["ctc_blank_id"],
        "structural_marker_policy":
            "Zero-duration sp omitted from required-duration acoustic targets",
        "physical_silence_is_ctc_blank": False,
        "reference_derived_pronunciation_selection": False,
        "mapping_acoustically_validated": False
    })

    save("annotation-policy.json", {
        "timestamp_unit": "seconds",
        "timestamp_precision":
            "Original decimal strings preserved",
        "zero_duration_sp":
            "Structural point marker; no required frame occupancy",
        "positive_sil":
            "Separate reference silence intervals",
        "positive_sp":
            "Separate pause intervals if present",
        "unannotated_gap":
            "Unknown acoustic occupancy; not filled",
        "local_discontinuity_tolerance_seconds":
            float(TOLERANCE),
        "scoring_mask":
            "Exclude nearest lexical occurrence on each side of each discontinuity",
        "masked_occurrences_remain_in_target_sequence": True,
        "original_reference_repairs": False,
        "known_text_forced_alignment": True,
        "blind_transcription_evaluation": False,
        "no_reference_times_in_inference_manifest": True,
        "stereo_downmix":
            "Arithmetic mean in float64 then little-endian float32",
        "no_gain_normalization": True,
        "no_trim": True
    })

    save("natural-inventory.json", public_inventory)

    save(
        "private-inference-inputs.json",
        private_inputs
    )

    save(
        "private-scoring-references.json",
        private_references
    )

    # Ensure preparation did not alter any original.
    for path, digest in frozen_resource_hashes:
        require(
            sha(path) == digest,
            "Original corpus resource changed"
        )

    require(
        sha(selection_path) == selection_sha,
        "Original prospective selection changed"
    )

    eligible = sum(
        row["eligible_lexical_occurrences"]
        for row in public_inventory
    )

    excluded = sum(
        row["masked_lexical_occurrences"]
        for row in public_inventory
    )

    require(
        eligible+excluded == 1852,
        "Scoring mask accounting mismatch"
    )

    ready = not unmapped

    save("natural-pilot-freeze.json", {
        "recording_count": 4,
        "recordings": list(EXPECTED),
        "original_selection_sha256": selection_sha,
        "public_inventory_sha256":
            sha(OUT/"natural-inventory.json"),
        "private_inference_manifest_sha256":
            sha(OUT/"private-inference-inputs.json"),
        "private_reference_manifest_sha256":
            sha(OUT/"private-scoring-references.json"),
        "phonetic_mapping_sha256":
            sha(OUT/"natural-phone-mapping.json"),
        "annotation_policy_sha256":
            sha(OUT/"annotation-policy.json"),
        "lexical_occurrences": 1852,
        "eligible_lexical_occurrences": eligible,
        "masked_lexical_occurrences": excluded,
        "pilot_frozen": ready,
        "benchmark_class":
            RESULT["benchmark_class"],
        "inference_executed": False,
        "fitted_offsets": False,
        "fitted_fusion_weights": False,
        "citation": CITATION
    })

    RESULT.update({
        "complete": True,
        "pilot_frozen": ready,
        "recordings": list(EXPECTED),
        "qualified_original_resources": 8,
        "qualified_recordings": 4,
        "audio_seconds": sum(
            row["duration_seconds"]
            for row in public_inventory
        ),
        "annotation_rows": sum(
            total_counts.values()
        ),
        "lexical_occurrences":
            total_counts["lexical"],
        "zero_duration_sp":
            total_counts["structural_marker"],
        "silence_intervals":
            total_counts["silence"],
        "positive_pause_intervals":
            total_counts["positive_pause"],
        "annotation_anomalies":
            dict(global_anomalies),
        "eligible_lexical_occurrences": eligible,
        "masked_lexical_occurrences": excluded,
        "unique_lexical_labels":
            len(total_labels),
        "mapped_lexical_labels":
            len(mapping),
        "unmapped_lexical_labels": unmapped,
        "stereo_recordings": sum(
            row["channels"] == 2
            for row in public_inventory
        ),
        "original_resources_reverified": True,
        "natural_mapping_acoustically_validated": False,
        "known_text_alignment_protocol": True,
        "elapsed_seconds":
            time.monotonic()-started
    })

    save("results.json", RESULT)

    save("status.json", {
        "scientific_status": "executed"
    })

    print("\n=== NATURAL REFERENCE FREEZE ===")

    print(json.dumps(RESULT, indent=2))

if __name__ == "__main__":
    try:
        main()

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["pilot_frozen"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT/"private-error.log").write_text(
            traceback.format_exc()
        )

        raise
