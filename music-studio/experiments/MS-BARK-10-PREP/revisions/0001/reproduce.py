import os
import ast
import json
import inspect
import hashlib
import textwrap

from pathlib import Path

import numpy as np
import torch
import transformers

from transformers import BarkModel

from transformers.models.bark.modeling_bark import (
    BarkSemanticModel,
    BarkCoarseModel,
    BarkFineModel
)

from history_routing import route_call

OUT = Path(__file__).resolve().parent

PREP = Path(os.environ["PREP"])
COND = Path(os.environ["COND"])
ACOUSTIC = Path(os.environ["ACOUSTIC"])
MODEL = Path(os.environ["MODEL"])

PRIVATE = OUT / "private-routing"
PRIVATE.mkdir(exist_ok=False)

CONFIGURATIONS = {
    "independent": [],
    "fine_only": ["fine"],
    "coarse_fine": ["coarse", "fine"],
    "full_history": [
        "semantic",
        "coarse",
        "fine"
    ]
}

METHODS = {
    "semantic": BarkSemanticModel.generate,
    "coarse": BarkCoarseModel.generate,
    "fine": BarkFineModel.generate
}

EXPECTED_SOURCE = {
    "bark_generate":
        "d88b5b2b0506dc13ea7a1526c0361a72b517ee55c8e3adbe7f40f5b165e8c9c0",
    "semantic_generate":
        "3c1125566686c476f2f9980ec5d9ae2ab1883a257d74b93a0856148d234f4feb",
    "coarse_generate":
        "dd306660e4fee0e0c4c30a7b2de573c9a549f5d8041e8e7cf359b17eb9d91fc1",
    "fine_generate":
        "bba036775661de115c8e6e455278a09dea6767e8a7631dc1d00e6fe3e6e477f1"
}

def digest(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f,
            "sha256"
        ).hexdigest()

def save(name, value):

    path = OUT / name

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    tmp.replace(path)

def verified_json(path, expected):

    assert digest(path) == expected

    return json.loads(
        path.read_text()
    )

def source_audit():

    methods = {
        "bark_generate": BarkModel.generate,
        **{
            stage + "_generate": method
            for stage, method in METHODS.items()
        }
    }

    records = {}

    sources = {}

    for name, method in methods.items():

        source = inspect.getsource(method)

        checksum = hashlib.sha256(
            source.encode()
        ).hexdigest()

        assert checksum == (
            EXPECTED_SOURCE[name]
        )

        sources[name] = source

        (PRIVATE / (name + ".txt")).write_text(
            source
        )

        records[name] = {
            "sha256": checksum,
            "signature": str(
                inspect.signature(method)
            )
        }

    tree = ast.parse(
        textwrap.dedent(
            sources["bark_generate"]
        )
    )

    expected_targets = {
        "semantic": "semantic",
        "coarse_acoustics": "coarse",
        "fine_acoustics": "fine"
    }

    forwarding = []

    forwarded_nodes = set()

    for node in ast.walk(tree):

        if not isinstance(node, ast.Call):
            continue

        func = node.func

        if not isinstance(func, ast.Attribute):
            continue

        if func.attr != "generate":
            continue

        target = func.value

        if not isinstance(target, ast.Attribute):
            continue

        if target.attr not in expected_targets:
            continue

        stage = expected_targets[target.attr]

        signature = inspect.signature(
            METHODS[stage]
        )

        parameters = [
            p for p in signature.parameters.values()
            if p.name != "self"
        ]

        signature = signature.replace(
            parameters=parameters
        )

        # Bind AST argument nodes to the installed
        # stage signature without executing the call.

        assert not any(
            isinstance(arg, ast.Starred)
            for arg in node.args
        )

        direct_keywords = {
            keyword.arg: keyword.value
            for keyword in node.keywords
            if keyword.arg is not None
        }

        bound = signature.bind_partial(
            *node.args,
            **direct_keywords
        )

        history_node = bound.arguments.get(
            "history_prompt"
        )

        direct_forward = (
            isinstance(history_node, ast.Name)
            and history_node.id == "history_prompt"
        )

        if direct_forward:

            forwarded_nodes.add(
                id(history_node)
            )

        forwarding.append({
            "stage": stage,
            "line": node.lineno,
            "direct_history_forwarding": (
                direct_forward
            )
        })

    extra_history_uses = []

    for node in ast.walk(tree):

        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id == "history_prompt"
            and id(node) not in forwarded_nodes
        ):

            extra_history_uses.append({
                "line": node.lineno
            })

    direct_stages = sorted(
        row["stage"]
        for row in forwarding
        if row["direct_history_forwarding"]
    )

    routing_feasible = (
        direct_stages == [
            "coarse",
            "fine",
            "semantic"
        ]
        and len(forwarding) == 3
        and not extra_history_uses
    )

    # Preserve relevant source expressions for
    # inspection, rather than assume actual
    # effective history lengths.

    history_lines = {}

    terms = (
        "history_prompt",
        "max_coarse_history",
        "max_input_semantic_length",
        "max_fine_history_length",
        "semantic_history",
        "coarse_history",
        "fine_history",
        "n_history"
    )

    for stage in METHODS:

        lines = sources[
            stage + "_generate"
        ].splitlines()

        matches = [
            {
                "line": index,
                "source": line.strip()
            }
            for index, line in enumerate(lines, 1)
            if any(
                term in line
                for term in terms
            )
        ]

        history_lines[stage] = matches

        print(
            f"=== {stage.upper()} HISTORY SOURCE ===",
            flush=True
        )

        for match in matches:

            print(
                f'{match["line"]}: '
                f'{match["source"]}',
                flush=True
            )

    save(
        "private-routing/history-window-source.json",
        history_lines
    )

    return {
        "installed_methods": records,
        "top_level_forwarding": forwarding,
        "additional_top_level_history_uses": (
            extra_history_uses
        ),
        "direct_stage_routing_feasible": (
            routing_feasible
        ),
        "history_window_source_sha256": digest(
            PRIVATE
            / "history-window-source.json"
        )
    }

def load_history(row):

    path = (
        PREP
        / "private-history"
        / (row["id"] + ".npz")
    )

    assert digest(path) == (
        row["history_sha256"]
    )

    with np.load(
        path,
        allow_pickle=False
    ) as archive:

        assert set(archive.files) == {
            "semantic_prompt",
            "coarse_prompt",
            "fine_prompt"
        }

        history = {
            key: torch.from_numpy(
                archive[key].copy()
            )
            for key in archive.files
        }

    for key, value in history.items():

        assert value.device.type == "cpu"

        assert value.dtype == torch.long

    assert torch.equal(
        history["coarse_prompt"],
        history["fine_prompt"][:2]
    )

    return history

def stage_signature(stage):

    signature = inspect.signature(
        METHODS[stage]
    )

    parameters = [
        p for p in signature.parameters.values()
        if p.name != "self"
    ]

    return signature.replace(
        parameters=parameters
    )

def simulated_stage_call(
    stage,
    enabled,
    history,
    style
):

    signature = stage_signature(stage)

    assert "history_prompt" in (
        signature.parameters
    )

    # Opaque sentinels represent non-history
    # arguments. No real model stage runs.

    arguments = signature.bind_partial()

    for parameter in (
        signature.parameters.values()
    ):

        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD
        ):
            continue

        if parameter.name == "history_prompt":

            arguments.arguments[
                parameter.name
            ] = None

        elif (
            parameter.default
            is inspect.Parameter.empty
        ):

            arguments.arguments[
                parameter.name
            ] = object()

    original_arguments = {
        key: value
        for key, value in arguments.arguments.items()
        if key != "history_prompt"
    }

    output_sentinel = object()

    spy_calls = []

    def spy(*args, **kwargs):

        bound = signature.bind(
            *args,
            **kwargs
        )

        supplied = bound.arguments.get(
            "history_prompt"
        )

        received = {
            key: value
            for key, value in bound.arguments.items()
            if key != "history_prompt"
        }

        assert set(received) == (
            set(original_arguments)
        )

        assert all(
            received[key]
            is original_arguments[key]
            for key in received
        )

        if stage in enabled:

            assert supplied is history

            assert all(
                supplied[key] is history[key]
                for key in history
            )

        else:

            assert supplied is None

        spy_calls.append(True)

        return output_sentinel

    spy.__signature__ = signature

    if style == "bound":

        args = arguments.args
        kwargs = arguments.kwargs

    elif style == "keyword":

        args = []
        kwargs = {}

        for name, value in (
            arguments.arguments.items()
        ):

            parameter = (
                signature.parameters[name]
            )

            if (
                parameter.kind
                == inspect.Parameter.POSITIONAL_ONLY
            ):

                args.append(value)

            else:

                kwargs[name] = value

    else:

        raise ValueError(style)

    audit = []

    output = route_call(
        spy,
        stage,
        enabled,
        history,
        audit,
        *args,
        **kwargs
    )

    assert output is output_sentinel

    assert len(spy_calls) == 1

    assert len(audit) == 1

    return {
        **audit[0],
        "call_style": style,
        "return_value_preserved": True,
        "spy_called_once": True
    }

results = {
    "experiment": "MS-BARK-10-PREP",
    "revision": 1,
    "status": "started",
    "new_generations": 0,
    "model_weights_loaded": False,
    "gpu_usage": False,
    "routing_checks": [],
    "negative_checks": []
}

try:

    assert transformers.__version__ == (
        "4.57.3"
    )

    results["versions"] = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__
    }

    results["source_audit"] = source_audit()

    qualification = verified_json(
        PREP / "results.json",
        "f9f82f4d70aff9f551998e3051f82ff9c2b8d4fc0dfc08652dd7ef3f0007bbe8"
    )

    conditioned = verified_json(
        COND / "results.json",
        "27c243dcb4ef207a1193fb1d4fa5431d961a446c4e4f41aa1a36864032be5c50"
    )

    acoustic = verified_json(
        ACOUSTIC / "results.json",
        "2085ecec1ac2acc05064e8a2b2b0b17acc205230bda134a4258b774c6ad9012c"
    )

    assert qualification[
        "qualified_histories"
    ] == 6

    assert conditioned[
        "history_delivery_verified"
    ]

    assert acoustic[
        "qualified_functions_preserved"
    ]

    generation_config_path = (
        MODEL / "generation_config.json"
    )

    config = json.loads(
        generation_config_path.read_text()
    )

    results["generation_config_sha256"] = (
        digest(generation_config_path)
    )

    results["configured_history_limits"] = {
        "semantic_max_input_tokens":
            config["semantic_config"][
                "max_input_semantic_length"
            ],
        "coarse_max_history_tokens":
            config["coarse_acoustics_config"][
                "max_coarse_history"
            ],
        "fine_max_history_frames":
            config["fine_acoustics_config"][
                "max_fine_history_length"
            ]
    }

    histories = sorted(
        [
            row for row in qualification["conditions"]
            if row["phrase"] == "A"
        ],
        key=lambda row: row["seed"]
    )

    assert [
        row["seed"]
        for row in histories
    ] == [41004, 41005, 41006]

    for row in histories:

        history = load_history(row)

        snapshots = {
            key: value.clone()
            for key, value in history.items()
        }

        for name, enabled in (
            CONFIGURATIONS.items()
        ):

            checks = []

            for stage in METHODS:

                for style in (
                    "bound",
                    "keyword"
                ):

                    checks.append(
                        simulated_stage_call(
                            stage,
                            enabled,
                            history,
                            style
                        )
                    )

            assert len(checks) == 6

            assert all(
                torch.equal(
                    history[key],
                    snapshots[key]
                )
                for key in history
            )

            record = {
                "seed": row["seed"],
                "configuration": name,
                "history_sha256":
                    row["history_sha256"],
                "enabled_stages": enabled,
                "checks": checks,
                "history_unchanged": True,
                "status": "qualified_simulated"
            }

            results["routing_checks"].append(
                record
            )

            save("results.json", results)

            print(
                json.dumps(record),
                flush=True
            )

    # Negative controls: reject invalid routing
    # and unexpected incoming history.

    def sentinel(history_prompt=None):

        raise RuntimeError(
            "Rejected call reached stage"
        )

    history = load_history(
        histories[0]
    )

    negative_conditions = [
        (
            "unexpected_incoming_history",
            "semantic",
            [],
            history,
            {"history_prompt": history}
        ),
        (
            "unknown_stage",
            "invalid",
            [],
            history,
            {}
        ),
        (
            "unknown_enabled_stage",
            "fine",
            ["invalid"],
            history,
            {}
        ),
        (
            "malformed_history",
            "fine",
            ["fine"],
            {},
            {}
        )
    ]

    for name, stage, enabled, supplied, kwargs in (
        negative_conditions
    ):

        rejected = False

        try:

            route_call(
                sentinel,
                stage,
                enabled,
                supplied,
                [],
                **kwargs
            )

        except AssertionError:

            rejected = True

        assert rejected

        results["negative_checks"].append({
            "name": name,
            "rejected_before_stage_call": True
        })

    assert len(results["routing_checks"]) == 12

    assert len(results["negative_checks"]) == 4

    results["simulated_stage_calls_passed"] = sum(
        len(row["checks"])
        for row in results["routing_checks"]
    )

    assert results[
        "simulated_stage_calls_passed"
    ] == 72

    results["routing_helper_sha256"] = digest(
        OUT / "history_routing.py"
    )

    results["ready_for_live_equivalence_test"] = (
        results["source_audit"][
            "direct_stage_routing_feasible"
        ]
    )

    results["status"] = "executed"

    results["interpretation"] = (
        "Installed stage interfaces and synthetic "
        "routing behavior qualified. Direct "
        "top-level forwarding was audited without "
        "model inference. Live no-history waveform "
        "equivalence and selective conditioning "
        "remain untested."
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": "executed"
    })

except BaseException as exc:

    results["status"] = "failed"

    results["failure_type"] = (
        type(exc).__name__
    )

    save("results.json", results)

    save("status.json", {
        "scientific_status": "failed"
    })

    raise
