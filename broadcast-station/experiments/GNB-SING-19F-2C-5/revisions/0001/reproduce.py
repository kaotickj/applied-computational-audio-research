import ast
import hashlib
import json
import os
import runpy
import sys
import time
import traceback

from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path.home() / "AgentShared/research"
OUT = Path.cwd()

EXP = "GNB-SING-19F-2C-5"
PARENT = "GNB-SING-19F-2C-4"

MODELS = ("sofa", "alternate", "falcon")

RECORDINGS = [
    "JLEE_05",
    "JTAN_07",
    "KENN_04",
    "MCUR_10",
]

VOWELS = set(
    "aa ae ah ao aw ay eh er ey ih iy ow oy uh uw".split()
)

PARENT_RUNNER_SHA = (
    "08458c9079fe0b5a5f4e0d0dab187cc06"
    "a1d911dad5a46baa02087510342c792"
)

FALCON_UTILS_BLOB = "e8179cf55bc10c1c622a11d58deffd93d00f29ff"

REFERENCES = [
    {
        "citation": (
            "Rousso, R., Cohen, E., and Keshet, J. (2026). "
            "Fully Differentiable Neural Forced Alignment "
            "via Soft Dynamic Programming."
        ),
        "url": "https://doi.org/10.48550/arXiv.2606.25460",
        "application": (
            "FALCON acoustic representations and "
            "adjacent latent transition evidence."
        ),
        "limitation": (
            "Speech-domain results do not establish "
            "singing-domain timing performance."
        ),
    },
    {
        "citation": "FALCON pinned author implementation",
        "url": (
            "https://github.com/MLSpeech/FALCON/blob/"
            "3d6e3d876ebaf2472757720d92222d55dd7410f8/utils.py"
        ),
        "application": (
            "Explicit TIMIT-to-LeeHon class mapping. "
            "Code-derived mapping, not acoustic equivalence."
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
        "application": "Corpus and annotation provenance.",
    },
    {
        "citation": "SOFA: Singing-Oriented Forced Aligner",
        "url": (
            "https://github.com/qiuqiao/SOFA/blob/"
            "9549c6a86d16019c817eefe4bb8183405da524cc/"
            "modules/task/forced_alignment.py"
        ),
        "application": (
            "Inherited boundary transformation and "
            "native SOFA acoustic evidence."
        ),
    },
    {
        "citation": (
            "Meta/Facebook. wav2vec2-lv-60-espeak-cv-ft. "
            "Published phoneme-recognition model card."
        ),
        "url": (
            "https://huggingface.co/facebook/"
            "wav2vec2-lv-60-espeak-cv-ft"
        ),
        "application": "Frozen alternate CTC acoustic evidence.",
        "limitation": "CTC blank is not physical silence.",
    },
]

PROTOCOL = {
    "experiment": EXP,
    "revision": 1,
    "recordings": RECORDINGS,
    "benchmark_class": "Previously exposed natural development corpus",
    "cpu_cached_array_analysis": True,
    "new_acoustic_inference": False,
    "new_audio_read": False,
    "reference_free_preparation": True,
    "lexical_occurrences": 1852,
    "eligible_occurrences": 1846,
    "excluded_occurrences": 6,
    "expected_vowels": 782,
    "expected_sustained_vowels": 87,
    "expected_sustained_severe": 12,
    "expected_sustained_successful": 59,
    "expected_original_joint_successes": 1640,
    "expected_original_severe_failures": 45,
    "sustained_minimum_seconds": 1.0,
    "original_joint_tolerance_ms": 100,
    "original_severe_threshold_ms": 500,
    "native_class_comparison": (
        "All frozen 38 lexical labels, plus equivalent "
        "37-class collapsed comparison space."
    ),
    "group_score": "Maximum raw score over candidate IDs",
    "ties": "Conservative rank; tied competitors count ahead",
    "matched_grid": "Frozen alternate native frame centers",
    "matched_association": (
        "Nearest native center, lower index on exact tie, "
        "within half native frame period"
    ),
    "matched_cross_interval_policy": "Exclude and count",
    "falcon_primary_clock": "Native convolution centers",
    "falcon_legacy_clock": "Separately reported sensitivity only",
    "boundary_window_ms": 50,
    "interior_control_minimum_duration_ms": 250,
    "interior_control": (
        "Occurrence midpoint with equally sized window; "
        "exclude controls near any annotated interval endpoint"
    ),
    "boundary_peak_definition": (
        "Strict interior plateau maximum; lower midpoint"
    ),
    "cosine_probability_calibration": False,
    "ctc_blank_equals_silence": False,
    "fitted_parameters": False,
    "fitted_offsets": False,
    "score_fusion": False,
    "new_alignment_predictions": False,
    "production_changes": False,
    "references": REFERENCES,
    "ai_assistance": "ChatGPT",
}

RESULT = {
    "experiment": EXP,
    "revision": 1,
    "complete": False,
    "diagnostic_only": True,
    "gpu_used": False,
    "cpu_neural_inference": False,
    "new_acoustic_inference": False,
    "natural_audio_read": False,
    "reference_timestamps_opened": False,
    "predictions_changed": False,
    "parameter_fitting": False,
    "score_fusion": False,
    "production_changes": False,
    "research_only_corpus": True,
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


def verified(path, expected):
    path = Path(path)
    require(
        sha(path) == expected,
        "Checksum mismatch: " + path.name,
    )
    return path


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


def parent_helpers():
    runner = verified(
        journal(PARENT) / "package/reproduce.py",
        PARENT_RUNNER_SHA,
    )

    # The hash-qualified module has guarded main entry points.
    # Reuse receipt verification without running its experiment.

    return runpy.run_path(
        str(runner),
        run_name="qualified_receipt_helpers",
    )


def index(rows):
    result = {row["recording"]: row for row in rows}

    require(
        len(rows) == len(result) == 4
        and set(result) == set(RECORDINGS),
        "Recording inventory mismatch",
    )

    return result


def load_npz(path, expected):
    with np.load(
        verified(path, expected),
        allow_pickle=False,
    ) as archive:
        return {
            key: archive[key].copy()
            for key in archive.files
        }


def pinned_mapping():
    path = (
        private("GNB-SING-19F-2C-1")
        / "private-upstream-source/utils.py"
    )

    raw = path.read_bytes()

    blob = hashlib.sha1(
        f"blob {len(raw)}\0".encode() + raw
    ).hexdigest()

    require(
        blob == FALCON_UTILS_BLOB,
        "Pinned FALCON mapping source mismatch",
    )

    tree = ast.parse(raw.decode("utf-8"))

    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "timit_to_leehon"
    ]

    require(len(functions) == 1, "FALCON mapping ambiguity")

    assignments = [
        node.value
        for node in functions[0].body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "timit_to_leehon_map"
            for target in node.targets
        )
    ]

    require(
        len(assignments) == 1,
        "FALCON mapping literal unavailable",
    )

    return ast.literal_eval(assignments[0])


def sources():
    helpers = parent_helpers()
    receipt = helpers["receipt"]

    falcon, _ = receipt(
        PARENT,
        "a07a3d86dfb8cf959c2b2520b01b45eec7586912",
    )

    _, reporting = receipt(
        PARENT + "-REPORT",
        "266aff5fa4aa72ac0e016bf95a9158995311b2d7",
    )

    require(
        reporting["application_update"]["status"] == "verified"
        and reporting["application_update"]["commit"]
        == "9de2a19ca41a14c07fb976c223c8a93efa33f738",
        "Previous reporting incomplete",
    )

    natural, _ = receipt(
        "GNB-SING-17D",
        "4541d745b28feeeaee537f7fc373af45e8272631",
    )

    acoustic, _ = receipt(
        "GNB-SING-18A",
        "4c4ce61af448788736846f24c5866f8ac336274d",
    )

    old_class, _ = receipt(
        "GNB-SING-19F-1",
        "27528e479792588da3e3a77a633be72cccf0bb75",
    )

    old_boundary, _ = receipt(
        "GNB-SING-19F-2A",
        "cb49954c83efab424b924f44b9f2a3feaa151850",
    )

    rights, _ = receipt("GNB-SING-17C-R3")

    rights_review = read(verified(
        rights / "rights-review.json",
        "537353d06955cc194e8dd130d243782b560b7602330d0d38a76b01b38ad66f0c",
    ))

    require(
        rights_review["research_only_data"]
        and rights_review["owner_authorized_research_test"]
        and not rights_review["raw_redistribution"],
        "Corpus rights mismatch",
    )

    parent = read(verified(
        falcon / "results.json",
        "bb52145b91a8ab8ff6165bac4b5cdda4000265532190c01013e2fb9c6fa59aba",
    ))

    require(
        parent["complete"]
        and parent["capture_complete"]
        and parent["all_resampled_inputs_match_18a"]
        and parent["full_recording_context"]
        and parent["frames"] == 55146
        and parent["adjacent_pairs"] == 55142
        and not parent["reference_timestamps_opened"],
        "FALCON capture is not qualified",
    )

    capture = read(verified(
        falcon / "capture-freeze.json",
        "9651cb29621986ad94bde6f9eca32002301298322cef902ac21b6d6b0e1dc879",
    ))

    fi = index(read(verified(
        falcon / "capture-inventory.json",
        capture["inventory_sha256"],
    )))

    require(
        capture["outputs_frozen"]
        and capture["complete"]
        and not capture["references_opened"],
        "Invalid FALCON freeze",
    )

    pilot = read(verified(
        natural / "natural-pilot-freeze.json",
        "053eff99f0584f893c6234eb110e979d6fcbe472e5ceb0e7f10b0c2624df6eec",
    ))

    require(
        pilot["pilot_frozen"]
        and pilot["recordings"] == RECORDINGS
        and pilot["lexical_occurrences"] == 1852
        and pilot["eligible_lexical_occurrences"] == 1846,
        "Original natural inventory changed",
    )

    mapping = read(verified(
        natural / "natural-phone-mapping.json",
        pilot["phonetic_mapping_sha256"],
    ))

    lexical = mapping["lexical_mapping"]

    require(
        len(lexical) == 38
        and mapping["sofa_structural_silence_id"] == 0
        and mapping["alternate_ctc_blank_id"] == 0,
        "Frozen lexical class map changed",
    )

    original = read(verified(
        acoustic / "emission-freeze.json",
        "c3dd2fd7bcdf346595a53ad5c0c0e4acc600b251d67c4f31aac542980cda2051",
    ))

    require(
        original["sofa_frames"] == 190029
        and original["alternate_frames"] == 27576,
        "Original acoustic freeze changed",
    )

    si = index(read(verified(
        acoustic / "sofa-emission-inventory.json",
        original["sofa_inventory_sha256"],
    )))

    ai = index(read(verified(
        acoustic / "alternate-emission-inventory.json",
        original["alternate_inventory_sha256"],
    )))

    cf = read(verified(
        old_class / "diagnostic-freeze.json",
        "a124ac38fbdafbdc8fe8d6b01fa8a0c7f9deeccbeda794af8b07599f289260c7",
    ))

    bf = read(verified(
        old_boundary / "diagnostic-freeze.json",
        "c7e319101e5d647aeeeaa1a6b551254a6dab40f7eeb0403961015d02b22757f0",
    ))

    require(
        cf["complete"]
        and bf["complete"]
        and cf["path_records_sha256"] == bf["path_records_sha256"]
        and cf["feature_index_sha256"]
            == bf["parent_feature_index_sha256"],
        "Frozen comparison lineage mismatch",
    )

    class_local = private("GNB-SING-19F-1")
    boundary_local = private("GNB-SING-19F-2A")

    ci = index(read(verified(
        class_local / "private-feature-index.json",
        cf["feature_index_sha256"],
    )))

    bi = index(read(verified(
        boundary_local / "private-boundary-index.json",
        bf["feature_index_sha256"],
    )))

    paths = read(verified(
        class_local / "private-frozen-path-records.json",
        cf["path_records_sha256"],
    ))

    verified(
        boundary_local / "private-frozen-path-records.json",
        bf["path_records_sha256"],
    )

    require(
        set(paths) == set(RECORDINGS),
        "Original path inventory changed",
    )

    phones = parent["runtime"]["class_order"]

    require(
        len(phones) == len(set(phones)) == 39,
        "FALCON vocabulary mismatch",
    )

    upstream_map = pinned_mapping()

    labels = sorted(lexical)
    grouped = {}

    for phone in labels:
        target = upstream_map.get(phone)

        require(
            target in phones and target != "sil",
            "Unmapped lexical phone: " + phone,
        )

        grouped.setdefault(target, []).append(phone)

    require(
        len(grouped) == 37
        and sorted(grouped["ao"]) == ["aa", "ao"]
        and grouped["el"] == ["l"]
        and grouped["en"] == ["n"],
        "Unexpected merged phoneme mapping",
    )

    classes = sorted(grouped)

    def alternate_ids(phone):
        return sorted({
            int(candidate["ids"][0])
            for candidate in lexical[phone]["alternate_candidates"]
            if len(candidate["ids"]) == 1
        })

    require(
        all(alternate_ids(phone) for phone in labels),
        "Unresolved single-token lexical mapping",
    )

    class_map = {
        "original_labels": labels,
        "comparison_classes": classes,
        "members": grouped,
        "source_mapping_sha256": pilot["phonetic_mapping_sha256"],
        "falcon_utils_git_blob": FALCON_UTILS_BLOB,
        "acoustic_equivalence_validated": False,
        "native_ids": {
            "sofa": [
                [lexical[p]["sofa_id"]] for p in labels
            ],
            "alternate": [
                alternate_ids(p) for p in labels
            ],
        },
        "comparison_ids": {
            "sofa": [
                sorted({
                    lexical[p]["sofa_id"]
                    for p in grouped[c]
                })
                for c in classes
            ],
            "alternate": [
                sorted({
                    i
                    for p in grouped[c]
                    for i in alternate_ids(p)
                })
                for c in classes
            ],
            "falcon": [[phones.index(c)] for c in classes],
        },
        "structural_ids": {
            "sofa": 0,
            "alternate": 0,
            "falcon": phones.index("sil"),
        },
        "falcon_class_order": phones,
        "reference_phone_to_group": {
            p: upstream_map[p] for p in labels
        },
    }

    for model in MODELS:
        ids = class_map["comparison_ids"][model]

        flattened = [
            i for group in ids for i in group
        ]

        require(
            len(flattened) == len(set(flattened)),
            "Overlapping comparison class IDs: " + model,
        )

    acoustic_local = private("GNB-SING-18A")
    falcon_local = private(PARENT)

    assets = {}

    for name in RECORDINGS:
        s, a, f = si[name], ai[name], fi[name]

        require(
            s["audio_sha256"]
            == a["audio_sha256"]
            == f["source_audio_sha256"]
            and a["resampled_pcm_sha256"]
                == f["resampled_pcm_sha256"],
            "Cross-model waveform identity mismatch",
        )

        require(
            ci[name]["sofa_emission_sha256"]
            == bi[name]["emission_sha256"]
            == s["emission_sha256"]
            and bi[name]["parent_feature_sha256"]
                == ci[name]["sha256"],
            "Parent diagnostic lineage mismatch",
        )

        assets[name] = {
            "sofa": verified(
                acoustic_local / "private-sofa-emissions"
                / f"{name}.npz",
                s["emission_sha256"],
            ),
            "alternate": verified(
                acoustic_local / "private-alternate-emissions"
                / f"{name}.npz",
                a["emission_sha256"],
            ),
            "falcon": verified(
                falcon_local / "private-falcon-emissions"
                / f"{name}.npz",
                f["artifact_sha256"],
            ),
            "class": verified(
                class_local / "private-acoustic-features"
                / ci[name]["filename"],
                ci[name]["sha256"],
            ),
            "boundary": verified(
                boundary_local / "private-boundary-features"
                / bi[name]["filename"],
                bi[name]["sha256"],
            ),
        }

    # Verify reference file identity, without parsing its contents.
    reference_path = verified(
        private("GNB-SING-17D")
        / "private-scoring-references.json",
        pilot["private_reference_manifest_sha256"],
    )

    return {
        "helpers": helpers,
        "mapping": class_map,
        "sofa": si,
        "alternate": ai,
        "falcon": fi,
        "boundary": bi,
        "paths": paths,
        "assets": assets,
        "reference_path": reference_path,
        "reference_sha256": pilot["private_reference_manifest_sha256"],
    }


def class_features(raw, ids, structural_id):
    require(
        raw.ndim == 2
        and np.isfinite(raw).all(),
        "Invalid native acoustic array",
    )

    frames, vocab = raw.shape

    require(
        all(
            group
            and all(
                0 <= i < vocab and i != structural_id
                for i in group
            )
            for group in ids
        ),
        "Invalid lexical class IDs",
    )

    scores = np.column_stack([
        raw[:, group].max(axis=1)
        for group in ids
    ])

    K = len(ids)

    rank = np.empty((frames, K), dtype=np.int16)
    margin = np.empty((frames, K), dtype=np.float32)
    full = np.empty((frames, K), dtype=bool)

    for k, group in enumerate(ids):
        others = np.arange(K) != k

        target = scores[:, k]
        competitors = scores[:, others]

        rank[:, k] = (
            1 + (competitors >= target[:, None]).sum(axis=1)
        )

        margin[:, k] = target - competitors.max(axis=1)

        outside = np.ones(vocab, dtype=bool)
        outside[group] = False

        full[:, k] = target > raw[:, outside].max(axis=1)

    structural = raw.argmax(axis=1) == structural_id

    return rank, margin, full, structural


def nearest_indices(clock, targets):
    right = np.searchsorted(clock, targets, side="left")
    right = np.clip(right, 0, len(clock)-1)
    left = np.maximum(right-1, 0)

    choose_right = (
        np.abs(clock[right]-targets)
        < np.abs(clock[left]-targets)
    )

    return np.where(choose_right, right, left)


def peaks(values):
    starts = np.concatenate((
        [0],
        np.flatnonzero(values[1:] != values[:-1]) + 1,
    ))

    ends = np.concatenate((starts[1:], [len(values)]))

    found = []

    for start, end in zip(starts, ends):
        start, end = int(start), int(end)

        if start == 0 or end == len(values):
            continue

        if (
            values[start] > values[start-1]
            and values[end-1] > values[end]
        ):
            found.append((start+end-1)//2)

    return np.asarray(found, dtype=np.int64)


def prepare(src):
    mapping = src["mapping"]

    save("class-mapping.json", mapping)
    save("protocol.json", PROTOCOL)

    folder = OUT / "private-comparison-features"
    folder.mkdir(exist_ok=False)

    inventory = []

    for name in RECORDINGS:
        print("Preparing frozen features:", name, flush=True)

        s = src["sofa"][name]
        a = src["alternate"][name]
        f = src["falcon"][name]

        assets = src["assets"][name]

        with np.load(
            assets["sofa"], allow_pickle=False
        ) as archive:
            sofa = archive["frame_logits"].copy()

        with np.load(
            assets["alternate"], allow_pickle=False
        ) as archive:
            alternate = archive["logits"].copy()

        with np.load(
            assets["falcon"], allow_pickle=False
        ) as archive:
            falcon = archive["logits"].copy()
            fc = archive["frame_centers_seconds"].copy()
            pc = archive["adjacent_pair_midpoints_seconds"].copy()
            similarity = archive["adjacent_cosine_similarity"].copy()
            dissimilarity = archive[
                "adjacent_cosine_dissimilarity"
            ].copy()
            legacy = archive[
                "upstream_legacy_clock_seconds"
            ].copy()

        require(
            sofa.shape == (s["frames"], 40)
            and alternate.shape == (a["frames"], 392)
            and falcon.shape == (f["frames"], 39),
            "Native emission shape mismatch",
        )

        require(
            len(pc) == len(fc)-1
            and similarity.shape == dissimilarity.shape == pc.shape
            and np.isfinite(similarity).all()
            and np.isfinite(dissimilarity).all()
            and np.allclose(
                dissimilarity, 1-similarity,
                atol=1e-7, rtol=0,
            ),
            "FALCON adjacent evidence mismatch",
        )

        require(
            np.allclose(
                fc,
                (232+160*np.arange(len(fc)))/16000,
                atol=1e-12,
                rtol=0,
            )
            and np.allclose(
                pc,
                (312+160*np.arange(len(pc)))/16000,
                atol=1e-12,
                rtol=0,
            ),
            "FALCON native clock mismatch",
        )

        sc = (
            s["first_frame_center_seconds"]
            + np.arange(len(sofa))*s["frame_period_seconds"]
        )

        ac = (
            a["first_frame_center_seconds"]
            + np.arange(len(alternate))*a["frame_period_seconds"]
        )

        with np.load(
            assets["boundary"], allow_pickle=False
        ) as archive:
            sofa_edge = archive["transition_score"].copy()
            sofa_edge_clock = archive["transition_clock"].copy()
            sofa_edge_peaks = archive["transition_peaks"].copy()

        require(
            sofa_edge.shape == sofa_edge_clock.shape == sc.shape
            and np.isfinite(sofa_edge).all(),
            "Frozen SOFA boundary evidence mismatch",
        )

        require(
            np.array_equal(sofa_edge_peaks, peaks(sofa_edge)),
            "Inherited SOFA peak definition changed",
        )

        sm = nearest_indices(sc, ac)
        fm = nearest_indices(fc, ac)

        valid = (
            (ac >= sc[0])
            & (ac <= sc[-1])
            & (ac >= fc[0])
            & (ac <= fc[-1])
            & (
                np.abs(sc[sm]-ac)
                <= s["frame_period_seconds"]/2+1e-12
            )
            & (np.abs(fc[fm]-ac) <= .005+1e-12)
        )

        data = {
            "sofa_clock": sc,
            "alternate_clock": ac,
            "falcon_clock": fc,
            "falcon_legacy_clock": legacy,
            "matched_sofa": sm,
            "matched_falcon": fm,
            "matched_valid": valid,
            "sofa_edge_clock": sofa_edge_clock,
            "sofa_edge": sofa_edge,
            "sofa_edge_peaks": sofa_edge_peaks,
            "falcon_pair_clock": pc,
            "falcon_similarity": similarity,
            "falcon_dissimilarity": dissimilarity,
            "falcon_edge_peaks": peaks(dissimilarity),
            "falcon_legacy_pair_clock": (
                (legacy[:-1]+legacy[1:])/2
            ),
        }

        for model, raw in (
            ("sofa", sofa),
            ("alternate", alternate),
            ("falcon", falcon),
        ):
            features = class_features(
                raw,
                mapping["comparison_ids"][model],
                mapping["structural_ids"][model],
            )

            for key, value in zip(
                ("rank", "margin", "full", "structural"),
                features,
            ):
                data[model+"_"+key] = value

            if model != "falcon":
                native = class_features(
                    raw,
                    mapping["native_ids"][model],
                    mapping["structural_ids"][model],
                )

                for key, value in zip(
                    ("rank", "margin", "full"),
                    native[:3],
                ):
                    data[model+"_unmerged_"+key] = value

        path = folder / f"{name}.npz"

        np.savez_compressed(path, **data)

        inventory.append({
            "recording": name,
            "artifact_sha256": sha(path),
            "sofa_frames": len(sc),
            "alternate_frames": len(ac),
            "falcon_frames": len(fc),
            "shared_clock_frames": int(valid.sum()),
            "falcon_pairs": len(pc),
            "sofa_peaks": len(sofa_edge_peaks),
            "falcon_peaks": len(data["falcon_edge_peaks"]),
            "sofa_source_sha256": s["emission_sha256"],
            "alternate_source_sha256": a["emission_sha256"],
            "falcon_source_sha256": f["artifact_sha256"],
        })

        save("feature-inventory.json", inventory)

        del data, sofa, alternate, falcon

    require(
        sum(x["falcon_frames"] for x in inventory) == 55146
        and sum(x["sofa_frames"] for x in inventory) == 190029
        and sum(x["alternate_frames"] for x in inventory) == 27576,
        "Frozen feature totals changed",
    )

    freeze = {
        "complete": True,
        "recordings": 4,
        "protocol_sha256": sha(OUT / "protocol.json"),
        "mapping_sha256": sha(OUT / "class-mapping.json"),
        "inventory_sha256": sha(OUT / "feature-inventory.json"),
        "reference_manifest_sha256": src["reference_sha256"],
        "reference_timestamps_parsed": False,
        "new_acoustic_inference": False,
        "predictions_changed": False,
    }

    save("diagnostic-freeze.json", freeze)

    print("=== REFERENCE-FREE COMPARISON FEATURES FROZEN ===")

    return freeze


def interval(clock, start, end):
    return np.arange(
        np.searchsorted(clock, start, side="left"),
        np.searchsorted(clock, end, side="left"),
        dtype=np.int64,
    )


def stats(z, prefix, ids, k):
    n = len(ids)

    if not n:
        return {
            "frames": 0,
            "top1": 0,
            "full": 0,
            "rank_sum": 0.0,
            "margin_sum": 0.0,
            "structural": 0,
        }

    model = prefix.split("_")[0]

    return {
        "frames": n,
        "top1": int((z[prefix+"_rank"][ids, k] == 1).sum()),
        "full": int(z[prefix+"_full"][ids, k].sum()),
        "rank_sum": float(z[prefix+"_rank"][ids, k].sum()),
        "margin_sum": float(
            z[prefix+"_margin"][ids, k].sum(dtype=np.float64)
        ),
        "structural": int(z[model+"_structural"][ids].sum()),
    }


def describe(values):
    values = np.asarray(values, dtype=np.float64)

    if not len(values):
        return {"count": 0}

    require(np.isfinite(values).all(), "Nonfinite diagnostic metric")

    return {
        "count": len(values),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p05": float(np.quantile(values, .05)),
        "p95": float(np.quantile(values, .95)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def aggregate_stats(rows):
    frames = sum(r["frames"] for r in rows)
    correct = sum(r["top1"] for r in rows)
    full = sum(r["full"] for r in rows)
    structural = sum(r["structural"] for r in rows)

    return {
        "occurrences": len(rows),
        "covered_occurrences": sum(r["frames"] > 0 for r in rows),
        "uncovered_occurrences": sum(r["frames"] == 0 for r in rows),
        "frames": frames,
        "top1_frames": correct,
        "top1_percent": 100*correct/frames if frames else None,
        "full_vocabulary_support_frames": full,
        "full_vocabulary_support_percent": (
            100*full/frames if frames else None
        ),
        "structural_argmax_frames": structural,
        "structural_argmax_percent": (
            100*structural/frames if frames else None
        ),
        "mean_rank": (
            sum(r["rank_sum"] for r in rows)/frames
            if frames else None
        ),
        "mean_within_model_margin": (
            sum(r["margin_sum"] for r in rows)/frames
            if frames else None
        ),
        "occurrence_top1_percent": describe([
            100*r["top1"]/r["frames"]
            for r in rows if r["frames"]
        ]),
    }


def window(clock, values, peak_ids, target):
    half = .050

    if (
        target-half < clock[0]
        or target+half > clock[-1]
    ):
        return None

    lo = np.searchsorted(clock, target-half, side="left")
    hi = np.searchsorted(clock, target+half, side="right")

    if hi <= lo:
        return None

    nearest = int(nearest_indices(
        clock, np.array([target])
    )[0])

    in_window = peak_ids[
        (peak_ids >= lo) & (peak_ids < hi)
    ]

    nearest_peak_error = (
        float(
            np.min(
                np.abs(clock[in_window]-target)
            )*1000
        )
        if len(in_window) else None
    )

    return {
        "frames": int(hi-lo),
        "nearest_score": float(values[nearest]),
        "maximum_score": float(values[lo:hi].max()),
        "mean_score": float(values[lo:hi].mean()),
        "peak_count": len(in_window),
        "nearest_peak_error_ms": nearest_peak_error,
    }


def boundary_summary(items):
    covered = [x for x in items if x["boundary"] is not None]

    paired = [
        x for x in covered
        if x["control"] is not None
    ]

    result = {
        "requested_endpoints": len(items),
        "covered_endpoints": len(covered),
        "paired_interior_controls": len(paired),
        "endpoint_peak_count": describe([
            x["boundary"]["peak_count"] for x in covered
        ]),
        "endpoint_nearest_peak_error_ms": describe([
            x["boundary"]["nearest_peak_error_ms"]
            for x in covered
            if x["boundary"]["nearest_peak_error_ms"] is not None
        ]),
    }

    for key in (
        "nearest_score",
        "maximum_score",
        "mean_score",
        "peak_count",
    ):
        boundary = np.array([
            x["boundary"][key] for x in paired
        ])

        control = np.array([
            x["control"][key] for x in paired
        ])

        difference = boundary-control

        result[key] = {
            "boundary": describe(boundary),
            "control": describe(control),
            "paired_difference": describe(difference),
            "boundary_higher": int((difference > 0).sum()),
            "equal": int((difference == 0).sum()),
            "control_higher": int((difference < 0).sum()),
        }

    return result


def score(src, freeze):
    freeze_sha = sha(OUT / "diagnostic-freeze.json")

    verified(OUT / "protocol.json", freeze["protocol_sha256"])
    verified(OUT / "class-mapping.json", freeze["mapping_sha256"])

    inventory = index(read(verified(
        OUT / "feature-inventory.json",
        freeze["inventory_sha256"],
    )))

    folder = OUT / "private-comparison-features"

    for name in RECORDINGS:
        verified(
            folder / f"{name}.npz",
            inventory[name]["artifact_sha256"],
        )

    # First parsing of the reference timestamp contents.
    references = index(read(verified(
        src["reference_path"],
        freeze["reference_manifest_sha256"],
    )))

    RESULT["reference_timestamps_opened"] = True

    mapping = src["mapping"]
    groups = mapping["comparison_classes"]
    original_labels = mapping["original_labels"]

    rows = []
    structural_rows = []
    excluded = 0

    for name in RECORDINGS:
        z = load_npz(
            folder / f"{name}.npz",
            inventory[name]["artifact_sha256"],
        )

        rec = references[name]
        refs = rec["lexical_references"]
        path = src["paths"][name]
        sequence = path["sequence"]
        hard = path["profiles"]["combined_repair"]

        require(
            len(sequence) == len(refs)
            == len(hard["starts"])
            == len(hard["ends"]),
            "Original occurrence identities changed",
        )

        # Include masked intervals in control exclusions.
        endpoints = []

        for item in refs + rec["silence_references"]:
            endpoints.extend([
                float(item["start_seconds"]),
                float(item["end_seconds"]),
            ])

        endpoints = np.asarray(sorted(set(endpoints)))

        clocks = {
            model: z[model+"_clock"]
            for model in MODELS
        }

        curves = {
            "sofa_transition": (
                z["sofa_edge_clock"],
                z["sofa_edge"],
                z["sofa_edge_peaks"],
            ),
            "falcon_dissimilarity": (
                z["falcon_pair_clock"],
                z["falcon_dissimilarity"],
                z["falcon_edge_peaks"],
            ),
            "falcon_legacy_dissimilarity": (
                z["falcon_legacy_pair_clock"],
                z["falcon_dissimilarity"],
                z["falcon_edge_peaks"],
            ),
        }

        for i, ref in enumerate(refs):
            phone = sequence[i]

            require(
                ref["occurrence"] == i+1
                and ref["label"] == phone,
                "Reference occurrence identity mismatch",
            )

            if not ref["scoring_eligible"]:
                excluded += 1
                continue

            start = float(ref["start_seconds"])
            end = float(ref["end_seconds"])
            duration = end-start

            require(duration > 0, "Invalid reference duration")

            group = mapping["reference_phone_to_group"][phone]
            k = groups.index(group)
            native_k = original_labels.index(phone)

            predicted_start = (
                path["origin"] + int(hard["starts"][i])*path["dt"]
            )

            predicted_end = (
                path["origin"] + int(hard["ends"][i])*path["dt"]
            )

            entry_error = 1000*(predicted_start-start)
            exit_error = 1000*(predicted_end-end)

            native = {}
            unmerged = {}

            for model in MODELS:
                ids = interval(clocks[model], start, end)

                native[model] = stats(z, model, ids, k)

                if model != "falcon":
                    unmerged[model] = stats(
                        z,
                        model+"_unmerged",
                        ids,
                        native_k,
                    )

            legacy_ids = interval(
                z["falcon_legacy_clock"], start, end
            )

            legacy_stats = stats(
                z, "falcon", legacy_ids, k
            )

            # Shared temporal anchors: alternate frame centers.
            ai = interval(clocks["alternate"], start, end)

            valid = ai[z["matched_valid"][ai]]

            si = z["matched_sofa"][valid]
            fi = z["matched_falcon"][valid]

            same_interval = (
                (clocks["sofa"][si] >= start)
                & (clocks["sofa"][si] < end)
                & (clocks["falcon"][fi] >= start)
                & (clocks["falcon"][fi] < end)
            )

            cross_interval = int((~same_interval).sum())

            valid = valid[same_interval]
            si = si[same_interval]
            fi = fi[same_interval]

            matched = {
                "sofa": stats(z, "sofa", si, k),
                "alternate": stats(z, "alternate", valid, k),
                "falcon": stats(z, "falcon", fi, k),
            }

            sg = z["sofa_rank"][si, k] == 1
            ag = z["alternate_rank"][valid, k] == 1
            fg = z["falcon_rank"][fi, k] == 1

            pattern = (
                sg.astype(np.int8)*4
                + ag.astype(np.int8)*2
                + fg.astype(np.int8)
            )

            patterns = np.bincount(pattern, minlength=8)

            require(
                int(patterns.sum()) == len(valid),
                "Matched evidence accounting mismatch",
            )

            midpoint = (start+end)/2

            control_eligible = (
                duration >= .250
                and np.min(np.abs(endpoints-midpoint)) > .050
            )

            boundary = {}

            for curve_name, (clock, values, candidates) in curves.items():
                control = (
                    window(clock, values, candidates, midpoint)
                    if control_eligible else None
                )

                boundary[curve_name] = {
                    "entry": {
                        "boundary": window(
                            clock, values, candidates, start
                        ),
                        "control": control,
                    },
                    "exit": {
                        "boundary": window(
                            clock, values, candidates, end
                        ),
                        "control": control,
                    },
                }

            # Preserve raw cosine separately from dissimilarity.
            raw_cosine = {}

            for label, t in (
                ("entry", start),
                ("exit", end),
                ("interior", midpoint),
            ):
                if (
                    z["falcon_pair_clock"][0]
                    <= t
                    <= z["falcon_pair_clock"][-1]
                ):
                    j = int(nearest_indices(
                        z["falcon_pair_clock"],
                        np.array([t]),
                    )[0])

                    raw_cosine[label] = float(
                        z["falcon_similarity"][j]
                    )

            adjacent = [
                sequence[j]
                for j in (i-1, i+1)
                if 0 <= j < len(sequence)
            ]

            sustained = phone in VOWELS and duration >= 1

            interior = None

            if sustained:
                lo = start+.25*duration
                hi = end-.25*duration

                interior = {
                    model: stats(
                        z,
                        model,
                        interval(clocks[model], lo, hi),
                        k,
                    )
                    for model in MODELS
                }

            rows.append({
                "recording": name,
                "occurrence": i+1,
                "phone": phone,
                "comparison_class": group,
                "duration_ms": duration*1000,
                "vowel": phone in VOWELS,
                "sustained": sustained,
                "joint_success": (
                    abs(entry_error) <= 100
                    and abs(exit_error) <= 100
                ),
                "severe": (
                    abs(entry_error) > 500
                    or abs(exit_error) > 500
                ),
                "repeated_adjacent": phone in adjacent,
                "merged_adjacent": any(
                    p != phone
                    and mapping["reference_phone_to_group"][p] == group
                    for p in adjacent
                ),
                "native": native,
                "native_unmerged": unmerged,
                "falcon_legacy_native": legacy_stats,
                "matched": matched,
                "matched_frames": len(valid),
                "anchor_frames": len(ai),
                "out_of_shared_clock": len(ai)-len(same_interval),
                "cross_interval_exclusions": cross_interval,
                "matched_patterns": patterns.tolist(),
                "maximum_sofa_clock_offset_ms": (
                    float(np.max(
                        np.abs(
                            clocks["sofa"][si]
                            - clocks["alternate"][valid]
                        )
                    )*1000)
                    if len(valid) else None
                ),
                "maximum_falcon_clock_offset_ms": (
                    float(np.max(
                        np.abs(
                            clocks["falcon"][fi]
                            - clocks["alternate"][valid]
                        )
                    )*1000)
                    if len(valid) else None
                ),
                "sustained_interior": interior,
                "boundary": boundary,
                "raw_falcon_cosine": raw_cosine,
            })

        # Native structural occupancy; exclude ambiguous overlaps,
        # masked lexical intervals and unannotated frames.
        for model in MODELS:
            clock = clocks[model]

            truth = np.full(len(clock), -1, dtype=np.int8)
            conflict = np.zeros(len(clock), dtype=bool)

            for item in refs:
                ids = interval(
                    clock,
                    float(item["start_seconds"]),
                    float(item["end_seconds"]),
                )

                if not item["scoring_eligible"]:
                    conflict[ids] = True
                    continue

                conflict[ids] |= truth[ids] != -1
                truth[ids] = 1

            for item in rec["silence_references"]:
                ids = interval(
                    clock,
                    float(item["start_seconds"]),
                    float(item["end_seconds"]),
                )

                conflict[ids] |= truth[ids] != -1
                truth[ids] = 0

            lexical = (truth == 1) & ~conflict
            silence = (truth == 0) & ~conflict

            predicted = z[model+"_structural"]

            structural_rows.append({
                "recording": name,
                "model": model,
                "structural_label": (
                    "CTC blank" if model == "alternate"
                    else "sp" if model == "sofa"
                    else "sil"
                ),
                "native_frames": len(clock),
                "annotated_lexical_frames": int(lexical.sum()),
                "annotated_silence_frames": int(silence.sum()),
                "lexical_structural_argmax": int(
                    (lexical & predicted).sum()
                ),
                "silence_structural_argmax": int(
                    (silence & predicted).sum()
                ),
                "unscored_frames": int(
                    (~(lexical | silence)).sum()
                ),
                "physical_silence_equivalence_established": False,
            })

        print("Scored recording:", name, flush=True)

        del z

    require(
        len(rows) == 1846 and excluded == 6,
        "Frozen scoring eligibility changed",
    )

    require(
        sum(r["vowel"] for r in rows) == 782
        and sum(r["sustained"] for r in rows) == 87
        and sum(
            r["sustained"] and r["severe"] for r in rows
        ) == 12
        and sum(
            r["sustained"] and r["joint_success"] for r in rows
        ) == 59
        and sum(r["joint_success"] for r in rows) == 1640
        and sum(r["severe"] for r in rows) == 45,
        "Original diagnostic cohorts changed",
    )

    require(
        sha(OUT / "diagnostic-freeze.json") == freeze_sha,
        "Reference-free freeze changed during analysis",
    )

    save("private-scored-occurrences.json", rows)

    return rows, structural_rows


def cohort(rows):
    totals = np.zeros(8, dtype=np.int64)

    for row in rows:
        totals += np.asarray(row["matched_patterns"])

    names = {
        0: "none_correct",
        1: "falcon_only",
        2: "alternate_only",
        3: "alternate_and_falcon_only",
        4: "sofa_only",
        5: "sofa_and_falcon_only",
        6: "sofa_and_alternate_only",
        7: "all_correct",
    }

    matched_count = sum(r["matched_frames"] for r in rows)

    require(
        int(totals.sum()) == matched_count,
        "Cohort matched frame accounting mismatch",
    )

    result = {
        "occurrences": len(rows),
        "original_joint_successes": sum(
            r["joint_success"] for r in rows
        ),
        "original_severe_failures": sum(
            r["severe"] for r in rows
        ),
        "native": {
            model: aggregate_stats([
                r["native"][model] for r in rows
            ])
            for model in MODELS
        },
        "native_unmerged": {
            model: aggregate_stats([
                r["native_unmerged"][model] for r in rows
            ])
            for model in ("sofa", "alternate")
        },
        "matched": {
            model: aggregate_stats([
                r["matched"][model] for r in rows
            ])
            for model in MODELS
        },
        "falcon_legacy_native": aggregate_stats([
            r["falcon_legacy_native"] for r in rows
        ]),
        "matched_patterns": {
            names[i]: int(totals[i])
            for i in range(8)
        },
        "matched_frames": matched_count,
        "anchor_frames": sum(r["anchor_frames"] for r in rows),
        "out_of_shared_clock": sum(
            r["out_of_shared_clock"] for r in rows
        ),
        "cross_interval_exclusions": sum(
            r["cross_interval_exclusions"] for r in rows
        ),
        "sofa_clock_offset_ms": describe([
            r["maximum_sofa_clock_offset_ms"]
            for r in rows
            if r["maximum_sofa_clock_offset_ms"] is not None
        ]),
        "falcon_clock_offset_ms": describe([
            r["maximum_falcon_clock_offset_ms"]
            for r in rows
            if r["maximum_falcon_clock_offset_ms"] is not None
        ]),
        "boundary_evidence": {},
    }

    require(
        result["anchor_frames"]
        == matched_count
        + result["out_of_shared_clock"]
        + result["cross_interval_exclusions"],
        "Excluded frame accounting mismatch",
    )

    for curve in (
        "sofa_transition",
        "falcon_dissimilarity",
        "falcon_legacy_dissimilarity",
    ):
        result["boundary_evidence"][curve] = {
            endpoint: boundary_summary([
                r["boundary"][curve][endpoint]
                for r in rows
            ])
            for endpoint in ("entry", "exit")
        }

    interior = [
        r["sustained_interior"]
        for r in rows
        if r["sustained_interior"] is not None
    ]

    if interior:
        result["sustained_middle_half"] = {
            model: aggregate_stats([
                r[model] for r in interior
            ])
            for model in MODELS
        }

    result["raw_falcon_cosine"] = {
        label: describe([
            r["raw_falcon_cosine"][label]
            for r in rows
            if label in r["raw_falcon_cosine"]
        ])
        for label in ("entry", "exit", "interior")
    }

    return result


def summarize(rows, structural):
    sustained = [r for r in rows if r["sustained"]]

    neighbors = {
        (r["recording"], r["occurrence"]+delta)
        for r in sustained
        for delta in (-1, 1)
    }

    groups = {
        "all_lexical": rows,
        "all_vowels": [r for r in rows if r["vowel"]],
        "sustained": sustained,
        "sustained_severe": [
            r for r in sustained if r["severe"]
        ],
        "sustained_successful": [
            r for r in sustained if r["joint_success"]
        ],
        "sustained_nonsevere_failure": [
            r for r in sustained
            if not r["severe"] and not r["joint_success"]
        ],
        "ordinary_vowels": [
            r for r in rows if r["vowel"] and not r["sustained"]
        ],
        "all_severe": [r for r in rows if r["severe"]],
        "repeated_adjacent": [
            r for r in rows if r["repeated_adjacent"]
        ],
        "merged_adjacent": [
            r for r in rows if r["merged_adjacent"]
        ],
        "aa_ao_merged": [
            r for r in rows if r["phone"] in {"aa", "ao"}
        ],
        "adjacent_controls": [
            r for r in rows
            if (r["recording"], r["occurrence"]) in neighbors
        ],
    }

    require(
        len(groups["adjacent_controls"]) == 170,
        "Original adjacent control cohort changed",
    )

    return {
        "key_cohorts": {
            name: cohort(items)
            for name, items in groups.items()
        },
        "by_recording": {
            name: cohort([
                r for r in rows if r["recording"] == name
            ])
            for name in RECORDINGS
        },
        "by_phone": {
            phone: {
                "occurrences": len(selected),
                "native": {
                    model: aggregate_stats([
                        r["native"][model] for r in selected
                    ])
                    for model in MODELS
                },
                "matched": {
                    model: aggregate_stats([
                        r["matched"][model] for r in selected
                    ])
                    for model in MODELS
                },
            }
            for phone in sorted({r["phone"] for r in rows})
            for selected in [
                [r for r in rows if r["phone"] == phone]
            ]
        },
        "structural_occupancy": structural,
        "reference_occurrences": len(rows),
        "excluded_occurrences": 6,
    }


def write_report(summary):
    lines = [
        "# GNB-SING-19F-2C-5: Cached comparative acoustic diagnostic",
        "",
        "Previously exposed natural development corpus.",
        "",
        "No neural inference or new alignment predictions.",
        "",
        "## Matched acoustic classification",
        "",
        "| Cohort | Occurrences | Frames | SOFA | Alternate | FALCON | FALCON only |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(value):
        return "N/A" if value is None else f"{value:.3f}%"

    for name, item in summary["key_cohorts"].items():
        models = item["matched"]

        lines.append(
            f"| {name} | {item['occurrences']} | "
            f"{item['matched_frames']} | "
            f"{fmt(models['sofa']['top1_percent'])} | "
            f"{fmt(models['alternate']['top1_percent'])} | "
            f"{fmt(models['falcon']['top1_percent'])} | "
            f"{item['matched_patterns']['falcon_only']} |"
        )

    lines.extend([
        "",
        "## Interpretation constraints",
        "",
        "- The comparison uses a shared 37-class mapping.",
        "- Native unmerged diagnostics are separately preserved.",
        "- Class support is not transcription accuracy.",
        "- Cosine dissimilarity is not boundary probability.",
        "- CTC blank is not physical silence.",
        "- Interior controls may contain musical note changes.",
        "- Frame observations are temporally correlated.",
        "- Four exposed recordings do not establish independent validation.",
        "- No parameter selection, decoder fusion or production promotion.",
        "",
        "## Research attribution",
        "",
    ])

    for ref in REFERENCES:
        lines.extend([
            f"- {ref['citation']} ({ref['url']}). "
            f"{ref['application']}",
        ])

    lines.extend(["", "AI assistance: ChatGPT.", ""])

    (OUT / "report.md").write_text("\n".join(lines))


def main():
    started = time.monotonic()

    save("results.json", RESULT)
    save("protocol.json", PROTOCOL)
    save("status.json", {"scientific_status": "incomplete"})
    save("class-mapping.json", {})
    save("feature-inventory.json", [])
    save("diagnostic-freeze.json", {"complete": False})
    save("comparison-summary.json", {})

    (OUT / "report.md").write_text(
        "# Comparative diagnostic\n\nExecution incomplete.\n"
    )

    try:
        src = sources()

        freeze = prepare(src)

        rows, structural = score(src, freeze)

        summary = summarize(rows, structural)

        save("comparison-summary.json", summary)
        write_report(summary)

        all_rows = summary["key_cohorts"]["all_lexical"]

        RESULT.update({
            "complete": True,
            "recordings": 4,
            "scored_occurrences": len(rows),
            "comparison_classes": 37,
            "original_classes": 38,
            "sustained_vowels": 87,
            "sustained_severe": 12,
            "sustained_successful": 59,
            "matched_frames": all_rows["matched_frames"],
            "matched_top1_percent": {
                model: all_rows["matched"][model]["top1_percent"]
                for model in MODELS
            },
            "falcon_only_matched_frames": (
                all_rows["matched_patterns"]["falcon_only"]
            ),
            "cross_interval_exclusions": (
                all_rows["cross_interval_exclusions"]
            ),
            "diagnostic_freeze_sha256": sha(
                OUT / "diagnostic-freeze.json"
            ),
            "comparison_summary_sha256": sha(
                OUT / "comparison-summary.json"
            ),
            "private_occurrence_sha256": sha(
                OUT / "private-scored-occurrences.json"
            ),
            "key_cohorts": summary["key_cohorts"],
            "elapsed_seconds": time.monotonic()-started,
            "limitations": [
                "Previously exposed natural development recordings.",
                "Four correlated recording-level units.",
                "Class grouping is code-derived, not acoustically validated.",
                "Max-over-candidate score comparisons are not calibrated probabilities.",
                "Matched frames may exclude short occurrences.",
                "Native model score scales are not directly comparable.",
                "Interior controls do not establish absence of note transitions.",
                "No new alignment endpoint predictions or accuracy validation.",
                "No blind lyric recognition or independent holdout claim.",
                "No fusion, parameter fitting or production promotion.",
            ],
        })

        save("results.json", RESULT)
        save("status.json", {"scientific_status": "executed"})

        print("=== MATCHED COMPARATIVE RESULTS ===")

        print(json.dumps({
            "matched_frames": RESULT["matched_frames"],
            "top1_percent": RESULT["matched_top1_percent"],
            "falcon_only_frames": RESULT["falcon_only_matched_frames"],
            "cross_interval_exclusions": RESULT["cross_interval_exclusions"],
            "cohorts": {
                name: {
                    "occurrences": item["occurrences"],
                    "matched_frames": item["matched_frames"],
                    "top1_percent": {
                        model: item["matched"][model]["top1_percent"]
                        for model in MODELS
                    },
                    "falcon_only": (
                        item["matched_patterns"]["falcon_only"]
                    ),
                    "boundary_comparison": {
                        curve: {
                            endpoint: {
                                "paired_controls": (
                                    item["boundary_evidence"]
                                    [curve][endpoint]
                                    ["paired_interior_controls"]
                                ),
                                "boundary_higher": (
                                    item["boundary_evidence"]
                                    [curve][endpoint]
                                    ["maximum_score"]
                                    ["boundary_higher"]
                                ),
                                "control_higher": (
                                    item["boundary_evidence"]
                                    [curve][endpoint]
                                    ["maximum_score"]
                                    ["control_higher"]
                                ),
                            }
                            for endpoint in ("entry", "exit")
                        }
                        for curve in (
                            "sofa_transition",
                            "falcon_dissimilarity",
                        )
                    },
                }
                for name, item in summary["key_cohorts"].items()
                if name in (
                    "all_lexical",
                    "sustained",
                    "sustained_severe",
                    "sustained_successful",
                )
            },
            "elapsed_seconds": RESULT["elapsed_seconds"],
        }, indent=2))

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)
        save("status.json", {"scientific_status": "failed"})

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        with (OUT / "report.md").open("a") as f:
            f.write(
                "\n\nExecution failed. "
                "Preserved private diagnostic evidence. "
                f"Error type: {type(exc).__name__}.\n"
            )

        raise


def final_checkpoint():
    h = parent_helpers()

    science_package, science = h["receipt"](
        EXP, executed=False
    )

    _, reporting = h["receipt"](EXP+"-REPORT")

    application = reporting["application_update"]

    require(
        application["status"] == "verified",
        "Application reporting not verified",
    )

    master = Path.home() / "AgentShared/AGENTS.md"

    for exp in (EXP, EXP+"-REPORT"):
        key = job(exp)

        require(
            f"<!-- research-continuity:{key} -->"
            in master.read_text(),
            "Central continuity marker missing",
        )

        original = h["state_dir"]() / "receipts" / (key+".json")

        print("=== ORIGINAL RESEARCH SYNC RECEIPT ===")
        print(original.read_text())

        (
            OUT / ("private-"+key+"-receipt.json")
        ).write_bytes(original.read_bytes())

    results = read(science_package / "results.json")

    compact = {
        k: v for k, v in results.items()
        if k not in {"key_cohorts", "references"}
    }

    checkpoint = {
        "experiment": EXP,
        "results": compact,
        "scientific_commit": science["commit"],
        "reporting_commit": reporting["commit"],
        "application_update": application,
        "evidence_directory": str(OUT),
        "central_sha256": sha(master),
        "original_receipts_verified": True,
        "central_continuity_verified": True,
    }

    save("private-final-checkpoint.json", checkpoint)

    print("=== FINAL EXPERIMENT CHECKPOINT ===")
    print(json.dumps(checkpoint, indent=2))

    if results.get("complete"):
        print("=== GNB-SING-19F-2C-5 CHECKPOINT COMPLETE ===")
    else:
        print("=== FAILURE PRESERVED AND REPORTED ===")
        raise SystemExit(1)


if __name__ == "__main__":
    if "--preflight" in sys.argv:
        src = sources()

        print("VERIFIED: Parent receipts and immutable packages")
        print("VERIFIED: Frozen corpus rights")
        print("VERIFIED: All three acoustic inventories")
        print("VERIFIED: Original diagnostic path lineage")
        print("VERIFIED: 38 labels mapped to 37 comparison classes")
        print("VERIFIED: Reference checksum without timestamp parsing")
        print("VERIFIED: No inference or audio regeneration required")

    elif "--final-checkpoint" in sys.argv:
        final_checkpoint()

    else:
        main()
