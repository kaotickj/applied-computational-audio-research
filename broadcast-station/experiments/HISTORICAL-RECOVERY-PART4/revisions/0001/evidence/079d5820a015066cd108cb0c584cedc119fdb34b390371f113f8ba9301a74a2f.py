"""Compare packaged code with reviewed sources without importing application code."""
import argparse
import hashlib
import json
from pathlib import Path
import types

from PyInstaller.archive.readers import CArchiveReader


def differences(left, right, where):
    result = []
    for name in ("co_code", "co_names", "co_varnames", "co_freevars", "co_cellvars",
                 "co_flags", "co_argcount", "co_kwonlyargcount", "co_posonlyargcount",
                 "co_stacksize", "co_exceptiontable"):
        if getattr(left, name) != getattr(right, name):
            result.append({"code": where, "attribute": name})
    if len(left.co_consts) != len(right.co_consts):
        result.append({"code": where, "attribute": "constant_count"})
    for index, (a, b) in enumerate(zip(left.co_consts, right.co_consts)):
        if isinstance(a, types.CodeType) and isinstance(b, types.CodeType):
            result.extend(differences(a, b, where + "." + a.co_name))
        elif a != b:
            result.append({"code": where, "attribute": "constant", "index": index})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    archive = CArchiveReader(str(args.binary)).open_embedded_archive("PYZ.pyz")
    checks = []
    for module, path in (("gnb_player", "src/gnb_player/__init__.py"),
                         ("gnb_player.broadcast_profile", "src/gnb_player/broadcast_profile.py"),
                         ("gnb_player.app", "src/gnb_player/app.py"),
                         ("gnb_player.broadcast", "src/gnb_player/broadcast.py")):
        packaged = archive.extract(module)
        content = (args.source_root / path).read_bytes()
        source = compile(content, packaged.co_filename, "exec", dont_inherit=True, optimize=0)
        delta = differences(packaged, source, module)
        checks.append({"module": module, "source_sha256": hashlib.sha256(content).hexdigest(),
                       "reviewed_source_matches_packaged_bytecode": not delta,
                       "differences": delta})
    report = {"binary": str(args.binary.resolve()),
              "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
              "checks": checks,
              "runtime_code_imported_or_executed": False,
              "comparison": "Bytecode, constants, names, arguments, closure flags, stack and exception tables; filenames/debug line tables normalized.",
              "passed": all(row["reviewed_source_matches_packaged_bytecode"] for row in checks)}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
