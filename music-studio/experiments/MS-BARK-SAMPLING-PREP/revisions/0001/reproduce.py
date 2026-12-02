import os
import json
import time
import hashlib
import inspect
import traceback
from pathlib import Path

import torch
import transformers

from transformers import GenerationConfig

from transformers.generation.utils import (
    GenerationMixin
)

from transformers.generation.logits_process import (
    LogitsProcessorList,
    SuppressTokensLogitsProcessor,
    BarkEosPrioritizerLogitsProcessor,
    AlternatingCodebooksLogitsProcessor
)

from transformers.models.bark.modeling_bark import (
    BarkSemanticModel
)

from transformers.models.bark.generation_configuration_bark import (
    BarkSemanticGenerationConfig
)

OUT = Path(__file__).resolve().parent

MODEL = Path(os.environ["MODEL"])
PARENT = Path(os.environ["PARENT"])

ROOT = (
    Path.home()
    / "AgentShared/research/music-studio"
)

EXPECTED_CONTROL = (
    "2461fbfabaad5fba4a847d00be8e1ce0d"
    "29e3a3f49fa4bbac56404f37067fd44"
)

EXPECTED_PARENT = (
    "a06c19ffafa97c1d2e0b2c13d0fcc0ca"
    "e95c9e7e2f566f02c97566c73be37c8f"
)

SEMANTIC_VOCAB = 10000
EOS = 10000
CODEBOOK = 1024
TEMPERATURE = 0.7

def digest(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def git_blob(path):

    data = Path(path).read_bytes()

    return hashlib.sha1(
        f"blob {len(data)}\0".encode()
        + data
    ).hexdigest()

def save(name, data):

    path = OUT / name
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    temp.replace(path)

def assert_probability_distribution(p):

    assert p.device.type == "cpu"
    assert p.dtype == torch.float32

    assert bool(torch.isfinite(p).all())
    assert bool((p >= 0).all())

    assert torch.allclose(
        p.sum(dim=-1),
        torch.ones(p.shape[0]),
        rtol=1e-6,
        atol=1e-7
    )

def summarize_distribution(p):

    assert_probability_distribution(p)

    support = p > 0

    positive = p[support]

    return {
        "positive_probability_tokens": int(
            support.sum().item()
        ),
        "maximum_probability": float(
            p.max().item()
        ),
        "entropy_nats": float(
            (
                -positive * positive.log()
            ).sum().item()
        )
    }

def reference_probabilities(
    logits,
    start,
    end
):

    # Source-derived original Bark rule for
    # top_k=None and top_p=None.
    #
    # Original implementation slices eligible
    # logits and applies temperature before softmax.
    #
    # This is a reference calculation, not an
    # execution of the upstream Bark model.

    relevant = logits[:, start:end]

    p = torch.softmax(
        relevant / TEMPERATURE,
        dim=-1
    )

    full = torch.zeros_like(logits)

    full[:, start:end] = p

    assert_probability_distribution(full)

    return full

def compare_probability(
    actual,
    expected
):

    assert actual.shape == expected.shape

    difference = (
        actual - expected
    ).abs()

    return {
        "maximum_absolute_difference": float(
            difference.max().item()
        ),
        "total_variation_distance": float(
            0.5 * difference.sum().item()
        ),
        "allclose": bool(
            torch.allclose(
                actual,
                expected,
                rtol=1e-5,
                atol=1e-7
            )
        )
    }

def make_processors(
    configuration,
    custom,
    top_k
):

    cfg = GenerationConfig.from_dict(
        configuration
    )

    cfg.do_sample = True
    cfg.temperature = TEMPERATURE
    cfg.top_k = top_k
    cfg.top_p = 1.0
    cfg.num_beams = 1

    cfg._eos_token_tensor = (
        torch.tensor([EOS])
        if cfg.eos_token_id == EOS
        else None
    )

    # Call the real installed processor-builder
    # without constructing a neural model.

    owner = GenerationMixin()

    processors = owner._get_logits_processor(
        generation_config=cfg,
        input_ids_seq_length=257,
        logits_processor=LogitsProcessorList(
            custom
        ),
        device="cpu"
    )

    names = [
        type(p).__name__
        for p in processors
    ]

    assert (
        "TemperatureLogitsWarper"
        in names
    )

    assert (
        ("TopKLogitsWarper" in names)
        == (top_k != 0)
    )

    return processors, names

def semantic_distribution(
    logits,
    top_k,
    eos_threshold,
    config
):

    width = logits.shape[-1]

    custom = [
        SuppressTokensLogitsProcessor(
            list(range(EOS + 1, width)),
            device="cpu"
        ),
        BarkEosPrioritizerLogitsProcessor(
            eos_token_id=EOS,
            min_eos_p=eos_threshold,
            device="cpu"
        )
    ]

    processors, names = make_processors(
        config,
        custom,
        top_k
    )

    assert names.index(
        "SuppressTokensLogitsProcessor"
    ) < names.index(
        "BarkEosPrioritizerLogitsProcessor"
    )

    assert names.index(
        "BarkEosPrioritizerLogitsProcessor"
    ) < names.index(
        "TemperatureLogitsWarper"
    )

    ids = torch.ones(
        (1, 257),
        dtype=torch.long
    )

    scores = processors(
        ids,
        logits.clone()
    )

    probabilities = torch.softmax(
        scores,
        dim=-1
    )

    assert_probability_distribution(
        probabilities
    )

    assert not bool(
        (
            probabilities[:, EOS + 1:] > 0
        ).any()
    )

    return probabilities, names

def coarse_distribution(
    logits,
    book,
    top_k,
    config
):

    custom = [
        AlternatingCodebooksLogitsProcessor(
            input_start_len=257,
            semantic_vocab_size=SEMANTIC_VOCAB,
            codebook_size=CODEBOOK
        )
    ]

    processors, names = make_processors(
        config,
        custom,
        top_k
    )

    ids = torch.ones(
        (1, 257 + book),
        dtype=torch.long
    )

    scores = processors(
        ids,
        logits.clone()
    )

    p = torch.softmax(scores, dim=-1)

    assert_probability_distribution(p)

    return p, names

results = {
    "experiment": "MS-BARK-SAMPLING-PREP",
    "revision": 1,
    "status": "started",
    "backend": "CPU",
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "model_weights_loaded": False,
    "new_generations": 0,
    "new_recognitions": 0,
    "conditions": [],
    "checks": {}
}

started = time.monotonic()

try:

    save("results.json", results)

    assert transformers.__version__ == "4.57.3"

    assert torch.__version__ == (
        "2.10.0+rocm7.1"
    )

    assert not torch.cuda.is_available()

    assert digest(
        PARENT / "results.json"
    ) == EXPECTED_PARENT

    parent = json.loads(
        (PARENT / "results.json").read_text()
    )

    assert parent["status"] == "executed"

    upstream = (
        OUT / "private-upstream-generation.py"
    )

    assert git_blob(upstream) == (
        "54f9870913576cb27436d9c7c29613aaed48e275"
    )

    print("=== VERIFY INSTALLED SOURCE IDENTITIES ===")

    source_checks = [
        (
            "modeling_bark",
            BarkSemanticModel,
            "af57f7826734f7ae4bd5cdcac5c9ba3d29bbf969"
        ),
        (
            "generation_utils",
            GenerationMixin,
            "f9d58dfdf4f6ba26af05dd1f5e915f480bd0e3a6"
        ),
        (
            "logits_process",
            BarkEosPrioritizerLogitsProcessor,
            "7d81501a783d1d90b734f1cd7612a65c8cbb76ef"
        ),
        (
            "generation_configuration_bark",
            BarkSemanticGenerationConfig,
            "0fa68184c88526ccc793a336a64bce798f6d7759"
        )
    ]

    results["source_identity"] = {
        "original_bark": {
            "git_blob_sha1": git_blob(upstream),
            "sha256": digest(upstream)
        }
    }

    for name, cls, expected in source_checks:

        path = Path(inspect.getfile(cls))

        actual = git_blob(path)

        results["source_identity"][name] = {
            "expected_git_blob_sha1": expected,
            "actual_git_blob_sha1": actual,
            "sha256": digest(path),
            "exact_match": actual == expected
        }

        save("results.json", results)

        assert actual == expected, (
            f"Installed source mismatch: {name}"
        )

    matches = [
        p.parent
        for p in ROOT.glob(
            "MS-BARK-11-CONTROL-*/results.json"
        )
        if digest(p) == EXPECTED_CONTROL
    ]

    assert len(matches) == 1

    control = json.loads(
        (matches[0] / "results.json").read_text()
    )

    recorded = control["generation_config"]

    semantic = recorded["semantic_config"]
    coarse = recorded["coarse_acoustics_config"]

    for config in (semantic, coarse):

        assert config["do_sample"] is True
        assert config["top_k"] == 50
        assert config["top_p"] == 1
        assert config["temperature"] == 0.7
        assert config["renormalize_logits"] is True

    assert semantic["eos_token_id"] == EOS

    assert semantic.get("min_eos_p") is None

    assert recorded["codebook_size"] == CODEBOOK

    # Read model architecture metadata only.
    # Do not load the checkpoint or instantiate Bark.

    config_path = MODEL / "config.json"

    architecture = json.loads(
        config_path.read_text()
    )

    semantic_width = int(
        architecture["semantic_config"][
            "output_vocab_size"
        ]
    )

    coarse_width = int(
        architecture["coarse_acoustics_config"][
            "output_vocab_size"
        ]
    )

    assert semantic_width >= EOS + 1

    assert coarse_width >= (
        SEMANTIC_VOCAB + 2 * CODEBOOK
    )

    results["architecture"] = {
        "config_sha256": digest(config_path),
        "semantic_output_vocabulary":
            semantic_width,
        "coarse_output_vocabulary":
            coarse_width
    }

    results["frozen_sampling_configuration"] = {
        "semantic_top_k": semantic["top_k"],
        "coarse_top_k": coarse["top_k"],
        "temperature": TEMPERATURE,
        "semantic_min_eos_p":
            semantic.get("min_eos_p")
    }

    print("=== SEMANTIC TOP-K QUALIFICATION ===")

    # Deterministic broad distribution, no ties.

    logits = torch.linspace(
        -5,
        5,
        semantic_width,
        dtype=torch.float32
    )[None]

    original = reference_probabilities(
        logits,
        0,
        EOS + 1
    )

    default, order_default = (
        semantic_distribution(
            logits,
            50,
            None,
            semantic
        )
    )

    unrestricted, order_open = (
        semantic_distribution(
            logits,
            0,
            None,
            semantic
        )
    )

    equivalence = compare_probability(
        unrestricted,
        original
    )

    retained_original_mass = float(
        original[default > 0].sum().item()
    )

    results["conditions"].append({
        "id": "semantic-top-k",
        "original_reference":
            summarize_distribution(original),
        "transformers_top_k_50":
            summarize_distribution(default),
        "transformers_top_k_0":
            summarize_distribution(unrestricted),
        "default_retained_original_mass":
            retained_original_mass,
        "unrestricted_reference_comparison":
            equivalence,
        "default_processor_order":
            order_default,
        "unrestricted_processor_order":
            order_open
    })

    results["checks"][
        "semantic_top_k_50"
    ] = (
        int((default > 0).sum().item()) == 50
    )

    results["checks"][
        "semantic_top_k_disabled"
    ] = (
        int((unrestricted > 0).sum().item())
        == EOS + 1
    )

    results["checks"][
        "semantic_unrestricted_distribution"
    ] = equivalence["allclose"]

    # A tie at the top-k cutoff may retain more
    # than k entries. Verify, rather than assume,
    # this behavior in the installed processor.

    tied = torch.full(
        (1, semantic_width),
        -5.0,
        dtype=torch.float32
    )

    tied[:, :60] = 2.0

    p_tied, _ = semantic_distribution(
        tied,
        50,
        None,
        semantic
    )

    tie_support = int(
        (p_tied > 0).sum().item()
    )

    results["conditions"].append({
        "id": "semantic-top-k-ties",
        "equal_maximum_logits": 60,
        "configured_top_k": 50,
        "observed_support": tie_support
    })

    results["checks"][
        "top_k_cutoff_ties_preserved"
    ] = tie_support == 60

    save("results.json", results)

    print("=== EOS THRESHOLD ORDER QUALIFICATION ===")

    # Each fixture has an explicitly constructed
    # pre-temperature EOS probability.
    #
    # Case 1: EOS is weaker than one other token.
    # Temperature decreases its probability.
    #
    # Case 2: EOS is the largest of eight tokens.
    # Temperature increases its probability.

    fixtures = [
        (
            "pre_threshold_only",
            0.21,
            1
        ),
        (
            "post_threshold_only",
            0.19,
            7
        ),
        (
            "both_thresholds",
            0.6,
            1
        ),
        (
            "neither_threshold",
            0.05,
            1
        )
    ]

    for name, eos_p, other_tokens in fixtures:

        fixture = torch.full(
            (1, semantic_width),
            -float("inf"),
            dtype=torch.float32
        )

        fixture[:, :other_tokens] = (
            torch.log(
                torch.tensor(
                    (1.0 - eos_p) / other_tokens
                )
            )
        )

        fixture[:, EOS] = (
            torch.log(torch.tensor(eos_p))
        )

        eligible = fixture[:, :EOS + 1]

        pre = torch.softmax(
            eligible,
            dim=-1
        )

        original = reference_probabilities(
            fixture,
            0,
            EOS + 1
        )

        pre_p = float(pre[0, EOS].item())

        post_p = float(
            original[0, EOS].item()
        )

        # Original source:
        # sample first, then terminate if sampled
        # EOS OR probability >= threshold.
        #
        # The threshold-forced decision is measured
        # separately from random sampled EOS.

        original_forced = post_p >= 0.2

        hf, order = semantic_distribution(
            fixture,
            0,
            0.2,
            semantic
        )

        hf_forced = (
            int((hf > 0).sum().item()) == 1
            and float(hf[0, EOS].item()) == 1.0
        )

        disabled, _ = semantic_distribution(
            fixture,
            0,
            None,
            semantic
        )

        comparison = compare_probability(
            disabled,
            original
        )

        results["conditions"].append({
            "id": name,
            "pre_temperature_eos_probability":
                pre_p,
            "post_temperature_eos_probability":
                post_p,
            "original_threshold_forced_stop":
                original_forced,
            "transformers_threshold_forced_stop":
                hf_forced,
            "transformers_matches_pre_temperature_rule":
                hf_forced == (pre_p > 0.2),
            "threshold_disabled_comparison":
                comparison,
            "processor_order": order
        })

        results["checks"][
            name + "_transformers_rule"
        ] = (
            hf_forced == (pre_p > 0.2)
        )

        results["checks"][
            name + "_disabled_reference"
        ] = comparison["allclose"]

        if name == "pre_threshold_only":

            results["checks"][
                "pre_temperature_only_divergence"
            ] = (
                hf_forced
                and not original_forced
            )

        if name == "post_threshold_only":

            results["checks"][
                "post_temperature_only_divergence"
            ] = (
                original_forced
                and not hf_forced
            )

        save("results.json", results)

    print("=== COARSE CODEBOOK QUALIFICATION ===")

    coarse_rows = []

    for book in (0, 1):

        start = (
            SEMANTIC_VOCAB
            + book * CODEBOOK
        )

        end = start + CODEBOOK

        # Increasing logits expose any permitted
        # output-vocabulary tail beyond a codebook.

        fixture = torch.linspace(
            -5,
            5,
            coarse_width,
            dtype=torch.float32
        )[None]

        original = reference_probabilities(
            fixture,
            start,
            end
        )

        for k in (50, 0):

            p, names = coarse_distribution(
                fixture,
                book,
                k,
                coarse
            )

            legal_mask = torch.zeros_like(
                p,
                dtype=torch.bool
            )

            legal_mask[:, start:end] = True

            illegal = (
                (p > 0) & ~legal_mask
            )

            outside_count = int(
                illegal.sum().item()
            )

            outside_mass = float(
                p[~legal_mask].sum().item()
            )

            row = {
                "id": (
                    f"coarse-book-{book}-top-k-{k}"
                ),
                "codebook": book,
                "top_k": k,
                "expected_eligible_start": start,
                "expected_eligible_end_exclusive":
                    end,
                "distribution":
                    summarize_distribution(p),
                "outside_expected_codebook_tokens":
                    outside_count,
                "outside_expected_codebook_mass":
                    outside_mass,
                "processor_order": names
            }

            if k == 0:

                row["original_reference_comparison"] = (
                    compare_probability(
                        p,
                        original
                    )
                )

            coarse_rows.append(row)

            results["conditions"].append(row)

            save("results.json", results)

    # Potential coarse-mask discrepancies are
    # scientific findings, not harness failures.
    # Do not silently repair or discard them.

    results["coarse_mask_assessment"] = {
        "all_tested_distributions_within_original_codebooks":
            all(
                row[
                    "outside_expected_codebook_tokens"
                ] == 0
                for row in coarse_rows
            ),
        "distributions_with_outside_support": sum(
            row[
                "outside_expected_codebook_tokens"
            ] > 0
            for row in coarse_rows
        ),
        "actual_output_vocab_size": coarse_width,
        "original_codebook_end_exclusive": (
            SEMANTIC_VOCAB + 2 * CODEBOOK
        )
    }

    results["checks"] = {
        name: bool(value)
        for name, value in results["checks"].items()
    }

    results["summary"] = {
        "synthetic_checks_passed": sum(
            results["checks"].values()
        ),
        "synthetic_checks_total": len(
            results["checks"]
        ),
        "all_qualification_checks_passed": all(
            results["checks"].values()
        ),
        "semantic_unrestricted_matches_reference":
            equivalence["allclose"],
        "top_k_changes_semantic_distribution": (
            retained_original_mass < 1.0
        ),
        "eos_threshold_order_divergence_verified": (
            results["checks"][
                "pre_temperature_only_divergence"
            ]
            and results["checks"][
                "post_temperature_only_divergence"
            ]
        ),
        "coarse_mask_assessment":
            results["coarse_mask_assessment"],
        "model_weights_loaded": False,
        "new_generations": 0
    }

    save("results.json", results)

    assert results["summary"][
        "all_qualification_checks_passed"
    ]

    results["status"] = "executed"

    results["elapsed_seconds"] = (
        time.monotonic() - started
    )

    results["limitations"] = (
        "Synthetic logits only. No model-forward, "
        "weight, tokenizer or RNG parity conclusion. "
        "Threshold decision comparisons do not "
        "implement original Bark generation. "
        "No evidence of musical improvement."
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": "executed"
    })

    print(json.dumps(
        results["summary"],
        indent=2
    ), flush=True)

except BaseException as exc:

    (OUT / "private-failure-traceback.txt").write_text(
        traceback.format_exc()
    )

    save("status.json", {
        "scientific_status": "failed"
    })

    results["status"] = "failed"

    results["failure_type"] = type(exc).__name__

    try:

        save("results.json", results)

    except Exception:

        save("results.json", {
            "experiment": "MS-BARK-SAMPLING-PREP",
            "revision": 1,
            "status": "failed",
            "failure_type": type(exc).__name__,
            "completed_conditions": len(
                results.get("conditions", [])
            ),
            "detailed_result_serialization_failed": True,
            "new_generations": 0
        })

    raise
