import ctypes as C
import ctypes.util
import hashlib
import json
import os
import sys
import time

from pathlib import Path

import torch

root = Path(os.environ["BUILD"])

print("Torch:", torch.__version__)
print("HIP:", torch.version.hip)

if not torch.version.hip:
    raise RuntimeError("Not a ROCm-enabled Torch runtime")

candidates = []

# Prefer libraries associated with the existing runtime.
for line in Path("/proc/self/maps").read_text().splitlines():
    if "libhiprtc" in line:
        path = line.split()[-1]

        if path.startswith("/"):
            candidates.append(path)

site = Path(torch.__file__).resolve().parent.parent

for path in site.rglob("libhiprtc.so*"):
    if path.is_file():
        candidates.append(str(path))

for base in Path("/opt").glob("rocm*"):
    for folder in ("lib", "lib64"):
        for path in (base / folder).glob("libhiprtc.so*"):
            if path.is_file():
                candidates.append(str(path))

located = ctypes.util.find_library("hiprtc")

if located:
    candidates.append(located)

candidates.extend([
    "libhiprtc.so",
    "libhiprtc.so.7"
])

candidates = list(dict.fromkeys(candidates))

library = None
selected = None

for candidate in candidates:
    try:
        trial = C.CDLL(candidate)

        getattr(trial, "hiprtcCreateProgram")
        getattr(trial, "hiprtcCompileProgram")

        library = trial
        selected = candidate
        break

    except (OSError, AttributeError) as exc:
        print("Unavailable:", candidate, str(exc))

if library is None:
    print("HIPRTC unavailable")
    print("No packages changed.")
    sys.exit(2)

print("HIPRTC library:", selected)

P = C.c_void_p
S = C.c_char_p
I = C.c_int
Z = C.c_size_t
PP = C.POINTER(P)
SP = C.POINTER(S)

def bind(name, args, result=I):
    function = getattr(library, name)
    function.argtypes = args
    function.restype = result
    return function

error_string = bind(
    "hiprtcGetErrorString",
    [I],
    S
)

def check(code):
    if code:
        message = error_string(code)

        raise RuntimeError(
            message.decode()
            if message else str(code)
        )

version = bind(
    "hiprtcVersion",
    [C.POINTER(I), C.POINTER(I)]
)

create = bind(
    "hiprtcCreateProgram",
    [PP, S, S, I, SP, SP]
)

compile_program = bind(
    "hiprtcCompileProgram",
    [P, I, SP]
)

log_size = bind(
    "hiprtcGetProgramLogSize",
    [P, C.POINTER(Z)]
)

get_log = bind(
    "hiprtcGetProgramLog",
    [P, P]
)

code_size = bind(
    "hiprtcGetCodeSize",
    [P, C.POINTER(Z)]
)

get_code = bind(
    "hiprtcGetCode",
    [P, P]
)

destroy = bind(
    "hiprtcDestroyProgram",
    [PP]
)

major, minor = I(), I()

check(version(
    C.byref(major),
    C.byref(minor)
))

print("HIPRTC version:", major.value, minor.value)

source = (root / "exact_decode.hip").read_bytes()

options = [
    b"--gpu-architecture=gfx1102",
    b"-O3",
    b"-fno-fast-math",
    b"-ffp-contract=off"
]

program = P()

check(create(
    C.byref(program),
    source,
    b"exact_decode.hip",
    0,
    None,
    None
))

started = time.perf_counter()

try:
    arguments = (S * len(options))(*options)

    result = compile_program(
        program,
        len(options),
        arguments
    )

    size = Z()

    check(log_size(program, C.byref(size)))

    if size.value:
        log = C.create_string_buffer(size.value)

        check(get_log(program, log))

        message = log.value.decode(errors="replace")

        (root / "compiler.log").write_text(message)

        if message:
            print(message)

    check(result)

    size = Z()

    check(code_size(program, C.byref(size)))

    binary = C.create_string_buffer(size.value)

    check(get_code(program, binary))

    output = root / "exact_decode.hsaco"

    output.write_bytes(binary.raw)

    if not output.read_bytes().startswith(b"\x7fELF"):
        raise RuntimeError("Expected ELF GPU code object")

    report = {
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "hiprtc_version": f"{major.value}.{minor.value}",
        "architecture": "gfx1102",
        "compile_options": [
            x.decode() for x in options
        ],
        "source_sha256":
            hashlib.sha256(source).hexdigest(),
        "code_object_sha256":
            hashlib.sha256(
                output.read_bytes()
            ).hexdigest(),
        "code_object_bytes": output.stat().st_size,
        "elapsed_seconds":
            time.perf_counter() - started,
        "compiled": True,
        "gpu_kernel_executed": False,
        "new_acoustic_inference": False
    }

    (root / "build-report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(json.dumps(report, indent=2))

finally:
    check(destroy(C.byref(program)))
