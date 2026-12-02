import hashlib
import json
import math
import pickletools
import re
import resource
import time
import traceback
import zipfile

from dataclasses import dataclass
from pathlib import Path

import numpy as np

OUT = Path.cwd()
ROOT = Path.home() / "AgentShared/research"

EXP = "GNB-SING-19F-2C-2"

WEIGHT_REVISION = "b94a36298af110fd78a6083ca4108f2a288125f7"

WEIGHT_SHA = (
    "a8f223c6ebdc56506a358ce74748b588"
    "c983ae68a53da45d9bd1ce7c1f3af016"
)

PICKLE_SHA = (
    "d1a237654dea547fd9cccc9bcab11a27"
    "ea818f613e4bf5aff401a1242906cf0e"
)

PARENT_RESULT_SHA = (
    "67a304d43691cc882564cde4beda64c2"
    "aa1ffd645f3a44d0cd39f31ff328379b"
)

CHECKPOINT = (
    Path.home() / "Land of Misfit Models"
    / "FALCON-weights" / WEIGHT_REVISION
    / "falcon_timit_english.pt"
)

CODE_REVISION = "3d6e3d876ebaf2472757720d92222d55dd7410f8"

REFERENCES = [
    {
        "citation": (
            "Rousso, R., Cohen, E., and Keshet, J. (2026). "
            "Fully Differentiable Neural Forced Alignment "
            "via Soft Dynamic Programming."
        ),
        "url": "https://doi.org/10.48550/arXiv.2606.25460",
        "application": "Acoustic architecture and reviewer motivation.",
        "limitation": "Speech-domain results do not validate singing."
    },
    {
        "citation": "FALCON pinned author implementation.",
        "url": (
            "https://github.com/MLSpeech/FALCON/tree/"
            + CODE_REVISION
        ),
        "application": "Strict model tensor architecture."
    },
    {
        "citation": "Python pickletools documentation.",
        "url": "https://docs.python.org/3/library/pickletools.html",
        "application": "Non-executing serialization opcode inspection.",
        "limitation": "Opcode inspection alone does not prove safe loading."
    },
    {
        "citation": "GNB-SING-19F-2C-1, revision 1.",
        "url": (
            "https://github.com/kaotickj/"
            "applied-computational-audio-research/tree/"
            "e7218bdcead609f52f694d9921888020624ba1d8/"
            "broadcast-station/experiments/GNB-SING-19F-2C-1/"
            "revisions/0001"
        ),
        "application": "Verified checkpoint identity and acquisition."
    }
]

RESULT = {
    "experiment": EXP,
    "revision": 1,
    "complete": False,
    "checkpoint_identity_verified": False,
    "constrained_extraction_complete": False,
    "strict_state_inventory_verified": False,
    "arbitrary_pickle_execution": False,
    "upstream_deserialization_used": False,
    "dill_execution": False,
    "model_instantiated": False,
    "runtime_qualified": False,
    "new_inference": False,
    "cpu_inference": False,
    "gpu_inference": False,
    "new_downloads": False,
    "packages_installed": False,
    "production_changes": False,
    "weights_publication": False,
    "research_scope": "Private noncommercial research",
    "references": REFERENCES,
    "ai_assistance": "ChatGPT"
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )

    tmp.replace(path)

@dataclass(frozen=True)
class Symbol:
    name: str

@dataclass(eq=False)
class Inert:
    symbol: Symbol
    args: tuple
    state: object = None
    items: object = None

@dataclass(frozen=True)
class Storage:
    kind: str
    key: str
    location: str
    count: int

@dataclass(frozen=True)
class Tensor:
    storage: Storage
    offset: int
    shape: tuple
    stride: tuple

GLOBALS = {
    "__builtin__ dict",
    "_codecs encode",
    "argparse Namespace",
    "collections OrderedDict",
    "collections defaultdict",
    "omegaconf.dictconfig DictConfig",
    "omegaconf.listconfig ListConfig",
    "omegaconf.nodes UntypedNode",
    "torch FloatStorage",
    "torch LongStorage",
    "torch._utils _rebuild_tensor_v2"
}

OPAQUE = {
    "_codecs encode",
    "argparse Namespace",
    "omegaconf.dictconfig DictConfig",
    "omegaconf.listconfig ListConfig",
    "omegaconf.nodes UntypedNode"
}

MARK = object()

def integer(value):
    return type(value) is int

def storage_descriptor(value):
    require(
        type(value) is tuple and len(value) == 5,
        "Unexpected persistent storage descriptor"
    )

    kind, symbol, key, location, count = value

    require(
        kind == "storage"
        and isinstance(symbol, Symbol)
        and symbol.name in {
            "torch FloatStorage", "torch LongStorage"
        }
        and isinstance(key, str)
        and re.fullmatch(r"[0-9]{1,20}", key)
        and isinstance(location, str)
        and re.fullmatch(r"(cpu|cuda:[0-9]+)", location)
        and integer(count)
        and 0 <= count <= 100_000_000,
        "Unsupported persistent storage identity"
    )

    return Storage(
        symbol.name, key, location, count
    )

def tensor_descriptor(args):
    require(
        type(args) is tuple and len(args) in (6, 7),
        "Unexpected tensor reconstruction arguments"
    )

    storage, offset, shape, stride = args[:4]

    require(
        isinstance(storage, Storage)
        and integer(offset)
        and offset >= 0
        and type(shape) is tuple
        and type(stride) is tuple
        and len(shape) == len(stride)
        and len(shape) <= 8
        and all(
            integer(x) and 0 <= x <= 100_000_000
            for x in shape + stride
        ),
        "Invalid tensor descriptor"
    )

    elements = math.prod(shape)

    require(
        elements <= 100_000_000,
        "Tensor element limit exceeded"
    )

    if elements:
        last = offset + sum(
            (d-1)*s for d, s in zip(shape, stride)
        )

        require(
            last < storage.count,
            "Tensor storage bounds exceeded"
        )
    else:
        require(
            offset <= storage.count,
            "Empty tensor offset exceeds storage"
        )

    return Tensor(storage, offset, shape, stride)

def mapping(value):
    if isinstance(value, dict):
        return value

    if isinstance(value, Inert):
        if value.items is None:
            value.items = {}

        require(
            isinstance(value.items, dict),
            "Invalid inert mapping"
        )

        return value.items

    raise RuntimeError("Expected mapping descriptor")

def safe_key(key):
    if type(key) in (str, int, bool, float):
        return True

    if key is None:
        return True

    if isinstance(key, Symbol):
        return True

    return (
        type(key) is tuple
        and all(safe_key(x) for x in key)
    )

def put(target, key, value):
    require(safe_key(key), "Unsupported mapping key")
    mapping(target)[key] = value

def reduce_symbol(symbol, args):
    require(
        isinstance(symbol, Symbol)
        and type(args) is tuple,
        "Non-symbolic REDUCE rejected"
    )

    name = symbol.name

    if name == "torch._utils _rebuild_tensor_v2":
        return tensor_descriptor(args)

    if name in {
        "__builtin__ dict",
        "collections OrderedDict"
    }:
        result = {}

        require(len(args) <= 1, "Invalid mapping constructor")

        if args:
            items = args[0]

            if isinstance(items, dict):
                items = list(items.items())

            require(
                isinstance(items, (list, tuple)),
                "Unsupported mapping constructor"
            )

            for pair in items:
                require(
                    isinstance(pair, (list, tuple))
                    and len(pair) == 2,
                    "Invalid mapping pair"
                )

                put(result, pair[0], pair[1])

        return result

    if name == "collections defaultdict":
        require(
            len(args) <= 1,
            "Unexpected defaultdict constructor"
        )

        return Inert(symbol, args, items={})

    if name in OPAQUE:
        # No import, instantiation, codec execution,
        # or invocation of any serialized callable.
        return Inert(symbol, args)

    raise RuntimeError("Unsupported symbolic reduction")

def parse(data):
    """
    Declarative interpreter for the observed checkpoint subset.

    Never invokes Python's unpickler, imports serialized
    GLOBAL references, or executes serialized functions.
    """
    require(
        len(data) <= 32 * 1024 * 1024,
        "Serialization metadata limit exceeded"
    )

    stack = []
    memo = {}
    count = 0

    def pop_mark():
        items = []

        while stack:
            value = stack.pop()

            if value is MARK:
                return items[::-1]

            items.append(value)

        raise RuntimeError("Missing serialization MARK")

    for opcode, arg, pos in pickletools.genops(data):
        name = opcode.name
        count += 1

        require(count <= 100_000, "Opcode limit exceeded")
        require(len(stack) <= 20_000, "Stack limit exceeded")

        if name == "PROTO":
            require(arg == 2, "Unexpected pickle protocol")

        elif name == "MARK":
            stack.append(MARK)

        elif name == "GLOBAL":
            require(
                arg in GLOBALS,
                "Unknown GLOBAL rejected"
            )

            stack.append(Symbol(arg))

        elif name in {
            "BININT", "BININT1", "BININT2",
            "BINFLOAT", "BINUNICODE"
        }:
            stack.append(arg)

        elif name == "NONE":
            stack.append(None)

        elif name == "NEWTRUE":
            stack.append(True)

        elif name == "NEWFALSE":
            stack.append(False)

        elif name == "EMPTY_DICT":
            stack.append({})

        elif name == "EMPTY_LIST":
            stack.append([])

        elif name == "EMPTY_TUPLE":
            stack.append(())

        elif name == "TUPLE":
            stack.append(tuple(pop_mark()))

        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(name[-1])

            require(
                len(stack) >= n,
                "Tuple stack underflow"
            )

            values = tuple(stack[-n:])
            del stack[-n:]
            stack.append(values)

        elif name in ("BINPUT", "LONG_BINPUT"):
            require(
                0 <= arg < 100_000,
                "Memo address limit exceeded"
            )

            memo[arg] = stack[-1]

        elif name in ("BINGET", "LONG_BINGET"):
            require(arg in memo, "Invalid memo reference")
            stack.append(memo[arg])

        elif name == "BINPERSID":
            stack.append(storage_descriptor(stack.pop()))

        elif name == "REDUCE":
            args = stack.pop()
            symbol = stack.pop()

            stack.append(reduce_symbol(symbol, args))

        elif name == "NEWOBJ":
            args = stack.pop()
            symbol = stack.pop()

            require(
                isinstance(symbol, Symbol)
                and symbol.name in OPAQUE
                and type(args) is tuple,
                "Unsupported NEWOBJ rejected"
            )

            stack.append(Inert(symbol, args))

        elif name == "BUILD":
            state = stack.pop()
            target = stack[-1]

            if isinstance(target, Inert):
                target.state = state
            elif isinstance(target, dict):
                # OrderedDict attribute metadata is not
                # needed for the model state inventory.
                require(
                    state is None or isinstance(state, dict),
                    "Unexpected mapping attribute metadata"
                )
            else:
                raise RuntimeError("Unsupported BUILD target")

        elif name == "SETITEM":
            value = stack.pop()
            key = stack.pop()

            put(stack[-1], key, value)

        elif name == "SETITEMS":
            values = pop_mark()

            require(
                len(values) % 2 == 0,
                "Malformed mapping values"
            )

            for i in range(0, len(values), 2):
                put(stack[-1], values[i], values[i+1])

        elif name == "APPEND":
            value = stack.pop()

            require(
                type(stack[-1]) is list,
                "Unsupported APPEND target"
            )

            stack[-1].append(value)

        elif name == "APPENDS":
            values = pop_mark()

            require(
                type(stack[-1]) is list,
                "Unsupported APPENDS target"
            )

            stack[-1].extend(values)

        elif name == "STOP":
            require(
                len(stack) == 1 and pos+1 == len(data),
                "Unexpected serialization termination"
            )

            return stack[0], count

        else:
            raise RuntimeError("Unsupported serialization opcode")

    raise RuntimeError("Missing serialization STOP")

def primitive(value, depth=0):
    require(depth < 16, "Configuration nesting limit")

    if type(value) in (str, bool, int, float):
        return value

    if value is None:
        return None

    if isinstance(value, Inert):
        state = value.state

        if isinstance(state, dict):
            for key in ("_val", "_value"):
                if key in state:
                    return primitive(state[key], depth+1)

    raise RuntimeError("Expected primitive configuration value")

def field(container, key):
    if isinstance(container, dict):
        require(key in container, "Missing configuration field")
        return primitive(container[key])

    require(
        isinstance(container, Inert),
        "Unsupported configuration representation"
    )

    candidates = []

    if isinstance(container.state, dict):
        candidates.append(container.state)

        content = container.state.get("_content")

        if isinstance(content, dict):
            candidates.append(content)

    if isinstance(container.items, dict):
        candidates.append(container.items)

    for candidate in candidates:
        if key in candidate:
            return primitive(candidate[key])

    raise RuntimeError("Required configuration field absent")

def config(root):
    require(isinstance(root, dict), "Unexpected checkpoint root")

    hp = root["hparams"]

    keys = (
        "z_dim", "latent_dim", "z_proj",
        "z_proj_linear", "z_proj_dropout",
        "pred_steps", "pred_offset",
        "cosine_coef", "num_classes"
    )

    values = {k: field(hp, k) for k in keys}

    for k in ("z_dim", "z_proj", "pred_steps"):
        require(
            integer(values[k]) and values[k] > 0,
            "Invalid positive architecture dimension"
        )

    for k in ("latent_dim", "pred_offset"):
        require(
            integer(values[k]) and values[k] >= 0,
            "Invalid nonnegative architecture parameter"
        )

    require(
        values["z_dim"] <= 4096
        and values["latent_dim"] <= 4096
        and values["z_proj"] <= 4096
        and values["pred_steps"] <= 64
        and values["pred_offset"] <= 64,
        "Unexpected architecture scale"
    )

    require(
        type(values["z_proj_linear"]) is bool,
        "Projection mode not boolean"
    )

    require(
        type(values["z_proj_dropout"]) in (float, int)
        and 0 <= values["z_proj_dropout"] < 1,
        "Invalid dropout configuration"
    )

    require(
        type(values["cosine_coef"]) in (float, int)
        and math.isfinite(values["cosine_coef"]),
        "Invalid cosine coefficient"
    )

    require(
        values["num_classes"] == 39,
        "Unexpected FALCON phoneme inventory"
    )

    return values

def expected_state(hp):
    """
    Source-derived inventory from the pinned
    NextFrameClassifier architecture.
    """
    result = {}

    z = hp["z_dim"]
    ls = hp["latent_dim"] or z
    proj = hp["z_proj"]

    def add(name, shape, kind="torch FloatStorage"):
        require(name not in result, "Duplicate expected key")
        result[name] = (tuple(shape), kind)

    add("w_phi", (2,))
    add("w_pos_neg", (2,))

    for index, inp, out, kernel in (
        (0, 1, ls, 10),
        (3, ls, ls, 8),
        (6, ls, ls, 4),
        (9, ls, ls, 4),
        (12, ls, z, 4)
    ):
        add(
            f"enc.{index}.weight",
            (out, inp, kernel)
        )

        if index != 12:
            bn = index+1

            for suffix in (
                "weight", "bias",
                "running_mean", "running_var"
            ):
                add(f"enc.{bn}.{suffix}", (out,))

            add(
                f"enc.{bn}.num_batches_tracked",
                (),
                "torch LongStorage"
            )

    if hp["z_proj_linear"]:
        add("enc.z_proj.1.weight", (proj, z))
        add("enc.z_proj.1.bias", (proj,))
    else:
        add("enc.z_proj.0.weight", (z, z))
        add("enc.z_proj.0.bias", (z,))
        add("enc.z_proj.2.weight", (proj, z))
        add("enc.z_proj.2.bias", (proj,))

    for layer in range(5):
        inp = proj if layer == 0 else 1024

        for direction in ("", "_reverse"):
            suffix = f"_l{layer}{direction}"

            add("bi_lstm.weight_ih"+suffix, (2048, inp))
            add("bi_lstm.weight_hh"+suffix, (2048, 512))
            add("bi_lstm.bias_ih"+suffix, (2048,))
            add("bi_lstm.bias_hh"+suffix, (2048,))

    add("fc.weight", (39, 1024))
    add("fc.bias", (39,))

    return result

def array_from_storage(descriptor, raw, byteorder):
    dtype = np.dtype(
        ("<" if byteorder == "little" else ">")
        + (
            "f4" if descriptor.storage.kind == "torch FloatStorage"
            else "i8"
        )
    )

    require(
        len(raw) == descriptor.storage.count*dtype.itemsize,
        "Tensor storage byte count mismatch"
    )

    result = np.ndarray(
        shape=descriptor.shape,
        dtype=dtype,
        buffer=raw,
        offset=descriptor.offset*dtype.itemsize,
        strides=tuple(
            s*dtype.itemsize for s in descriptor.stride
        )
    ).copy(order="C")

    if result.dtype.kind == "f":
        require(
            np.isfinite(result).all(),
            "Nonfinite checkpoint model tensor"
        )

    native = np.dtype(
        np.float32 if result.dtype.kind == "f" else np.int64
    )

    return result.astype(native, copy=False)

def qualify():
    tests = []

    def accept(name, condition):
        require(condition, "Synthetic acceptance failure: " + name)
        tests.append({"test": name, "passed": True})

    def reject(name, fn):
        try:
            fn()
        except (RuntimeError, ValueError, IndexError, KeyError, TypeError):
            tests.append({"test": name, "passed": True})
        else:
            raise RuntimeError("Synthetic rejection failure: " + name)

    decoded, _ = parse(
        b"\x80\x02}X\x01\x00\x00\x00xK\x07s."
    )

    accept("primitive_dictionary", decoded == {"x": 7})

    reject(
        "unknown_global",
        lambda: parse(b"\x80\x02cos\nsystem\n.")
    )

    reject(
        "non_symbolic_reduction",
        lambda: reduce_symbol("not-a-symbol", ())
    )

    reject(
        "unsupported_protocol",
        lambda: parse(b"\x80\x04N.")
    )

    reject(
        "trailing_instructions",
        lambda: parse(b"\x80\x02N.N.")
    )

    storage = Storage(
        "torch FloatStorage", "0", "cpu", 6
    )

    descriptor = tensor_descriptor((
        storage, 1, (2, 2), (2, 1), False, {}
    ))

    raw = np.arange(6, dtype="<f4").tobytes()

    array = array_from_storage(
        descriptor, raw, "little"
    )

    accept(
        "strided_tensor_storage",
        np.array_equal(
            array, np.array([[1, 2], [3, 4]], dtype=np.float32)
        )
    )

    reject(
        "storage_bounds",
        lambda: tensor_descriptor((
            storage, 4, (2, 2), (2, 1), False, {}
        ))
    )

    reject(
        "negative_offset",
        lambda: tensor_descriptor((
            storage, -1, (1,), (1,), False, {}
        ))
    )

    reject(
        "negative_stride",
        lambda: tensor_descriptor((
            storage, 1, (2,), (-1,), False, {}
        ))
    )

    reject(
        "invalid_storage_size",
        lambda: array_from_storage(
            descriptor, raw[:-1], "little"
        )
    )

    reject(
        "nonfinite_tensor",
        lambda: array_from_storage(
            descriptor,
            np.full(6, np.nan, dtype="<f4").tobytes(),
            "little"
        )
    )

    reject(
        "unexpected_storage_type",
        lambda: storage_descriptor((
            "storage",
            Symbol("torch UnknownStorage"),
            "0", "cpu", 10
        ))
    )

    save("synthetic-qualification.json", {
        "complete": True,
        "cases": tests,
        "passed": len(tests),
        "general_pickle_safety_claim": False
    })

    return len(tests)

def verify_parent():
    j = (
        ROOT / "experiment-journals"
        / "broadcast-station--GNB-SING-19F-2C-1--1"
    )

    result = j / "package/results.json"

    require(
        sha(result) == PARENT_RESULT_SHA,
        "Acquisition results checksum changed"
    )

    parent = json.loads(result.read_text())

    require(
        parent["complete"]
        and parent["weight_identity_verified"]
        and parent["source_identity_verified"]
        and parent["weight_sha256"] == WEIGHT_SHA,
        "Unqualified acquisition parent"
    )

    require(
        CHECKPOINT.is_file()
        and not CHECKPOINT.is_symlink()
        and CHECKPOINT.stat().st_size == 347332226
        and sha(CHECKPOINT) == WEIGHT_SHA,
        "Original checkpoint identity mismatch"
    )

    RESULT["checkpoint_identity_verified"] = True

def extract():
    with zipfile.ZipFile(CHECKPOINT) as z:
        members = z.infolist()
        names = {x.filename: x for x in members}

        require(
            len(members) == 210
            and len(names) == len(members),
            "Unexpected archive inventory"
        )

        candidates = [
            n for n in names
            if n.endswith("/data.pkl") or n == "data.pkl"
        ]

        require(
            len(candidates) == 1,
            "Unexpected pickle metadata member"
        )

        member = candidates[0]
        prefix = member[:-len("data.pkl")]

        require(
            names[member].file_size == 29041,
            "Unexpected metadata byte count"
        )

        metadata = z.read(member)

        require(
            sha_bytes(metadata) == PICKLE_SHA,
            "Original pickle metadata changed"
        )

        require(
            prefix+"byteorder" in names,
            "Explicit archive byte order unavailable"
        )

        require(
            names[prefix+"byteorder"].file_size <= 16,
            "Invalid archive byte-order metadata"
        )

        byteorder = z.read(
            prefix+"byteorder"
        ).decode("ascii").strip()

        require(
            byteorder in ("little", "big"),
            "Unsupported archive byte order"
        )

        root, opcodes = parse(metadata)

        require(
            isinstance(root, dict),
            "Checkpoint root is not a mapping"
        )

        hp = config(root)
        expected = expected_state(hp)

        save("primitive-configuration.json", hp)

        raw_state = root.get(
            "state_dict", root.get("model_state_dict")
        )

        require(
            isinstance(raw_state, dict),
            "Model state mapping unavailable"
        )

        state = {}

        for original_name, value in raw_state.items():
            require(
                isinstance(original_name, str)
                and isinstance(value, Tensor),
                "Unsupported model state entry"
            )

            name = original_name.replace("NFC.", "")

            require(
                name not in state,
                "Normalized tensor-name collision"
            )

            state[name] = value

        missing = sorted(set(expected)-set(state))
        unexpected = sorted(set(state)-set(expected))

        save("private-state-key-comparison.json", {
            "missing": missing,
            "unexpected": unexpected
        })

        require(
            not missing and not unexpected,
            "Strict architecture key comparison failed"
        )

        arrays = {}
        inventory = []
        storage_keys = set()

        for name in sorted(expected):
            shape, kind = expected[name]
            descriptor = state[name]

            require(
                descriptor.shape == shape
                and descriptor.storage.kind == kind,
                "Model state shape or dtype mismatch"
            )

            storage = descriptor.storage
            storage_name = prefix+"data/"+storage.key

            require(
                storage_name in names,
                "Model tensor storage member missing"
            )

            itemsize = (
                4 if kind == "torch FloatStorage" else 8
            )

            require(
                names[storage_name].file_size
                == storage.count*itemsize,
                "Stored byte count mismatch"
            )

            raw = z.read(storage_name)

            array = array_from_storage(
                descriptor, raw, byteorder
            )

            arrays[name] = array
            storage_keys.add(storage.key)

            inventory.append({
                "name": name,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "elements": int(array.size),
                "bytes": int(array.nbytes),
                "sha256": sha_bytes(
                    array.tobytes(order="C")
                )
            })

        require(
            arrays["fc.weight"].shape == (39, 1024),
            "Classifier output inventory changed"
        )

        for name, a in arrays.items():
            if name.endswith("running_var"):
                require(
                    (a >= 0).all(),
                    "Negative batch normalization variance"
                )

    destination = OUT / "private-falcon-state.npz"

    np.savez(destination, **arrays)

    with np.load(destination, allow_pickle=False) as reloaded:
        require(
            set(reloaded.files) == set(expected),
            "Extracted artifact inventory mismatch"
        )

        for item in inventory:
            array = reloaded[item["name"]]

            require(
                list(array.shape) == item["shape"]
                and str(array.dtype) == item["dtype"]
                and sha_bytes(array.tobytes(order="C"))
                    == item["sha256"],
                "Extracted artifact round-trip mismatch"
            )

    summary = {
        "complete": True,
        "serialization_opcodes_interpreted": opcodes,
        "archive_byteorder": byteorder,
        "state_tensors": len(inventory),
        "storage_members_used": len(storage_keys),
        "state_elements": sum(
            x["elements"] for x in inventory
        ),
        "state_bytes": sum(x["bytes"] for x in inventory),
        "strict_names_shapes_dtypes": True,
        "finite_float_tensors": True,
        "round_trip_verified": True,
        "extracted_artifact_sha256": sha(destination),
        "extracted_artifact_bytes": destination.stat().st_size,
        "optimizer_excluded": True,
        "opaque_configuration_not_executed": True,
        "dill_parameters_not_executed": True
    }

    save("tensor-inventory.json", inventory)
    save("extraction-summary.json", summary)

    return hp, summary

def report():
    lines = [
        "# GNB-SING-19F-2C-2: Constrained checkpoint extraction",
        "",
        "## Scope and methodology",
        "",
        "Interpret the pinned checkpoint's observed serialization "
        "subset as inert data using pickletools [3,4]. "
        "No checkpoint-supplied callable, Python unpickler or "
        "upstream deserializer is executed.",
        "",
        "Recover required primitive configuration and model tensors, "
        "validate storage bounds, names, dimensions and dtypes "
        "against the pinned FALCON architecture [1,2].",
        "",
        "Keep the extracted tensor archive private. Verify its "
        "round trip without pickle. No neural model instantiation, "
        "training, inference or deployment.",
        "",
        "## Results",
        ""
    ]

    for key in (
        "complete",
        "checkpoint_identity_verified",
        "synthetic_tests_passed",
        "constrained_extraction_complete",
        "strict_state_inventory_verified",
        "state_tensors",
        "state_elements",
        "extracted_artifact_sha256",
        "runtime_qualified"
    ):
        lines.append(f"- {key}: {RESULT.get(key)}")

    lines.extend([
        "",
        "## Limitations",
        "",
        "This is a bounded parser for one pinned checkpoint, "
        "not a general-purpose safe pickle loader. Static tensor "
        "compatibility does not establish numerical model parity.",
        "",
        "Actual head-only inference, output semantics, native "
        "clock verification and performance require a separate "
        "qualified ROCm execution.",
        "",
        "Private noncommercial research scope remains unchanged. "
        "No model weights or restricted data are published.",
        "",
        "No blind recognition or singing alignment acceptance "
        "has been established. The prospective recognition gate "
        "remains at least 98% normalized accuracy and zero "
        "unsupported hallucinations or word insertions.",
        "",
        "AI assistance: ChatGPT.",
        "",
        "## References",
        ""
    ])

    for i, ref in enumerate(REFERENCES, 1):
        lines.extend([
            f"[{i}] {ref['citation']}",
            "",
            ref["url"],
            "",
            ref["application"],
            ref.get("limitation", ""),
            ""
        ])

    (OUT / "report.md").write_text(
        "\n".join(lines) + "\n"
    )

def main():
    started = time.monotonic()

    verify_parent()

    RESULT["synthetic_tests_passed"] = qualify()

    print("=== CONSTRAINED PARSER FIXTURES PASSED ===", flush=True)

    hp, summary = extract()

    RESULT.update({
        "complete": True,
        "constrained_extraction_complete": True,
        "strict_state_inventory_verified": True,
        "configuration": hp,
        **summary,
        "elapsed_seconds": time.monotonic()-started,
        "process_peak_rss_kib": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        )
    })

    save("results.json", RESULT)
    report()

    save("status.json", {
        "scientific_status": "executed"
    })

    print("=== CONSTRAINED EXTRACTION COMPLETE ===")

if __name__ == "__main__":
    for name in (
        "synthetic-qualification.json",
        "primitive-configuration.json",
        "tensor-inventory.json",
        "extraction-summary.json"
    ):
        save(name, {"complete": False})

    save("results.json", RESULT)
    report()

    try:
        main()

    except BaseException as exc:
        RESULT["complete"] = False
        RESULT["error_type"] = type(exc).__name__

        save("results.json", RESULT)
        report()

        save("status.json", {
            "scientific_status": "failed"
        })

        (OUT / "private-error.log").write_text(
            traceback.format_exc()
        )

        raise
