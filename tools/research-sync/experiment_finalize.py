#!/usr/bin/env python3
"""Local experiment runner/finalizer for the existing Research Sync coordinator."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import tomllib

import research_sync as rs

OUTCOMES = {"executed", "failed", "incomplete", "blocked", "unknown"}
DEFAULT_CONFIG = Path(os.environ.get("XDG_CONFIG_HOME",
    str(Path.home() / ".config"))) / "plague-research-sync/config.toml"

def save(path, value):
    rs.atomic(path, rs.canonical(value))

def load(path):
    return json.loads(rs.read_regular(path))

def job_key(spec):
    project, experiment, revision = (spec[k] for k in
        ("project", "experiment_id", "revision"))
    if project not in rs.REGISTRY or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", experiment
    ) or type(revision) is not int or revision < 1:
        raise ValueError("invalid experiment identity")
    return f"{project}--{experiment}--{revision}"

def manifest(spec, outcome, files, date):
    return dict(schema_version=1, project=spec["project"],
        experiment_id=spec["experiment_id"], revision=spec["revision"],
        scientific_status=outcome, evidence_class=spec["evidence_class"],
        source=spec["source"], privacy="public-research",
        application_update=spec["application_update"], sync_status="pending",
        original_date=date, files=files)

def entry(rel, data, mtime, index):
    return dict(path=rel, sha256=rs.sha(data),
        source_path=f"evidence:execution-file-{index}", source_mtime_ns=mtime)

def report(spec, record, included, omitted):
    # Explicitly curated context only. Never include raw command, logs,
    # local paths, exception messages or arbitrary discovered files.
    return dict(schema_version=1, execution_id=record["key"],
        started_at=record["started_at"], ended_at=record.get("ended_at"),
        outcome=record["outcome"], exit_code=record.get("exit_code"),
        execution_status=record.get("execution_status"),
        context=spec.get("public_context", {}),
        included_evidence=included, omitted_evidence=omitted,
        scientific_validation="not established by runner exit status")

def validate_spec(spec, root):
    key = job_key(spec)
    if not root.is_dir() or not root.is_absolute() or any(p.is_symlink() for p in [root,*root.parents]):
        raise ValueError("absolute existing evidence directory required")
    # Require explicit rights-cleared paths, never a recursive discovery/upload.
    names = spec.get("public_files", [])
    if not isinstance(names, list) or len(names) != len(set(names)):
        raise ValueError("public_files must list unique relative paths")
    for rel in names:
        if rs.PUBLIC_PATH.search(rel.encode()) or rs.SECRET.search(rel.encode()):
            raise ValueError("ineligible public evidence name")
        p = rs.checked_path(root, rel)
        if p.suffix.lower() not in rs.EXT or rs.BLOCK.search(rel):
            raise ValueError("ineligible public evidence path")
        if rel in {"manifest.json", "execution-report.json"}:
            raise ValueError("reserved public evidence path")
    if "result_status_file" in spec:
        rs.checked_path(root, spec["result_status_file"])
    # Validate all public metadata before launching any work.
    with tempfile.TemporaryDirectory() as temp:
        p = Path(temp)
        sample = dict(key=key, started_at=rs.now(), outcome="executed")
        body = rs.canonical(report(spec, sample, [], []))
        rs.atomic(p / "execution-report.json", body)
        save(p / "manifest.json", manifest(spec, "executed",
            [entry("execution-report.json", body, 0, 0)], sample["started_at"][:10]))
        m, data = rs.validate_package(p)
        rs.public_review(m, data)
    return key

@contextlib.contextmanager
def locked(journal):
    with rs.checked_path(journal, "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock

@contextlib.contextmanager
def register(spec, root, journals, command, cwd):
    key = validate_spec(spec, root)
    if not command:
        raise ValueError("experiment command required")
    journals.mkdir(parents=True, exist_ok=True, mode=0o700)
    if journals.stat().st_mode & 0o077:
        raise ValueError("journal root must be private mode 0700")
    journal = rs.checked_path(journals, key)
    journal.mkdir(mode=0o700)  # existing execution must recover, never rerun
    with locked(journal) as lock:
        save(journal / "registration.json", dict(spec=spec,
            evidence_root=str(root), command=command, cwd=str(cwd),
            key=key, started_at=rs.now()))
        yield journal, lock

def outcome_record(journal, outcome, code, status):
    record = load(journal / "registration.json")
    record.update(outcome=outcome, exit_code=code,
        execution_status=status, ended_at=rs.now())
    save(journal / "outcome.json", record)
    return record

def freeze(journal, record):
    package = journal / "package"
    if package.exists():
        m, data = rs.validate_package(package)
        rs.public_review(m, data)
        expected = manifest(record["spec"], record["outcome"], m["files"], record["started_at"][:10])
        if m != expected:
            raise ValueError("frozen manifest differs from registered execution")
        return package
    spec = record["spec"]
    root = Path(record["evidence_root"])
    included, omitted, files = [], [], []
    # Every explicitly listed file is accounted for; unavailable or unsafe
    # evidence is omitted from public Git, never from the private record.
    with tempfile.TemporaryDirectory(dir=journal, prefix=".package-") as temp:
        stage = Path(temp) / "frozen"
        stage.mkdir()
        total = 0
        for i, rel in enumerate(spec.get("public_files", []), 1):
            try:
                p = rs.checked_path(root, rel)
                b = rs.read_regular(p)
                b.decode("utf-8")
                if b"\0" in b or rs.SECRET.search(b) or rs.PUBLIC_PATH.search(b):
                    raise rs.Reject("public screening")
                if total + len(b) > 95 * 1024 * 1024 or len(files) >= 4999:
                    raise rs.Reject("package capacity")
                item = entry(rel, b, p.stat().st_mtime_ns, i)
                rs.atomic(rs.checked_path(stage, rel), b)
                files.append(item)
                included.append(dict(index=i, path=rel, sha256=item["sha256"]))
                total += len(b)
            except (OSError, UnicodeError, rs.Reject):
                omitted.append(dict(index=i, reason="unavailable or ineligible for public intake"))
        body = rs.canonical(report(spec, record, included, omitted))
        rs.atomic(stage / "execution-report.json", body)
        files.append(entry("execution-report.json", body,
            (journal / "outcome.json").stat().st_mtime_ns, 0))
        save(stage / "manifest.json", manifest(spec, record["outcome"],
            files, record["started_at"][:10]))
        m, data = rs.validate_package(stage)
        rs.public_review(m, data)
        os.replace(stage, package)
    return package

def exact_receipt(package, config, key):
    state = Path(tomllib.loads(rs.read_regular(config).decode())["state_dir"])
    path = rs.checked_path(state / "receipts", key + ".json")
    if not path.exists():
        return None
    receipt = load(path)
    m, data = rs.validate_package(package)
    digest = rs.sha(rs.canonical(m))
    base = f"{m['project']}/experiments/{m['experiment_id']}/revisions/{m['revision']:04d}/"
    expected = {base + rel: rs.sha(b) for rel, b in data.items()}
    expected[base + "manifest.json"] = digest
    if (receipt.get("key") != key or receipt.get("repository_id") != rs.DEST_ID
        or receipt.get("repository") != rs.DEST or receipt.get("branch") != "main"
        or receipt.get("manifest_sha256") != digest
        or receipt.get("source") != m["source"]
        or receipt.get("application_update") != m["application_update"]
        or not re.fullmatch("[0-9a-f]{40}", receipt.get("commit", ""))
        or not receipt.get("verified_at")
        or any(receipt.get("files", {}).get(p) != h for p, h in expected.items())):
        raise ValueError("receipt identity or evidence mismatch")
    return receipt

def synchronize(journal, record, config, launcher="research-sync", timeout=300):
    result = dict(key=record["key"], outcome=record["outcome"],
        exit_code=record.get("exit_code"), academic="pending",
        publication="approved_pending_publication",
        application_update=record["spec"]["application_update"])
    try:
        package = freeze(journal, record)
        receipt = exact_receipt(package, config, record["key"])
        if receipt is None:
            for label, args in (("submit", ["submit", str(package)]),
                                ("run", ["run"])):
                with (journal / (label + ".log")).open("ab") as log:
                    call = subprocess.run([launcher, "--config", str(config), *args],
                        stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
                if label == "submit" and call.returncode:
                    raise RuntimeError("submission rejected or unavailable; see submit.log")
            receipt = exact_receipt(package, config, record["key"])
        if receipt is not None:
            save(journal / "academic-receipt.json", receipt)
            result.update(academic="verified", publication="published_verified",
                commit=receipt["commit"], verified_at=receipt["verified_at"])
        else:
            result["error"] = "No exact verified receipt; retry existing execution"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError,
            rs.Reject, rs.Blocked, subprocess.TimeoutExpired) as exc:
        # Local status only, never sent as raw public text.
        result["error"] = str(exc)
    save(journal / "finalization.json", result)
    return result

class Interrupted(Exception):
    pass

def execute(journal, lock, config, launcher):
    record = load(journal / "registration.json")
    child = None
    previous = {}
    def interrupt(signum, frame):
        raise Interrupted(signum)
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, interrupt)
        with (journal / "execution.log").open("ab") as log:
            child = subprocess.Popen(record["command"], cwd=record["cwd"],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                pass_fds=(lock.fileno(),))
            code = child.wait()
        outcome = "executed" if code == 0 else "failed"
        if code < 0:
            outcome = "incomplete"
        status = "process-exited"
        if code == 0 and "result_status_file" in record["spec"]:
            try:
                result_path = rs.checked_path(Path(record["evidence_root"]),
                    record["spec"]["result_status_file"])
                declared = load(result_path)["scientific_status"]
                if declared not in OUTCOMES:
                    raise ValueError("unsupported declared scientific status")
                outcome = declared
                status = "runner-declared-scientific-status"
            except (OSError, ValueError, KeyError, TypeError, rs.Reject):
                outcome = "unknown"
                status = "declared-status-unavailable-or-invalid"
        record = outcome_record(journal, outcome, code, status)
    except (Interrupted, KeyboardInterrupt):
        # Only the dedicated child process group, never unrelated workloads.
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            except ProcessLookupError:
                child.wait()
        record = outcome_record(journal, "incomplete",
            child.returncode if child else None, "interrupted")
    except OSError as exc:
        save(journal / "launch-error.json", {"error": str(exc)})
        record = outcome_record(journal, "failed", None, "launch-failed")
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return synchronize(journal, record, config, launcher)

def recover(journal, config, launcher="research-sync"):
    with locked(journal):
        if (journal / "outcome.json").exists():
            record = load(journal / "outcome.json")
        else:
            # The inherited lock prevents recovery while the direct child
            # still holds it; detached descendants require separate controls.
            record = outcome_record(journal, "incomplete", None,
                "abandoned-or-interrupted; exit status unknown")
        return synchronize(journal, record, config, launcher)

def recover_all(journals, config, launcher="research-sync"):
    """Recover only explicitly registered, non-active, unverified runs."""
    results = []
    for journal in sorted(journals.iterdir()):
        if journal.is_symlink() or not journal.is_dir():
            continue
        if not (journal / "registration.json").is_file():
            continue
        try:
            final = journal / "finalization.json"
            if final.exists() and load(final).get("academic") == "verified":
                continue
            results.append(recover(journal, config, launcher))
        except BlockingIOError:
            results.append(dict(key=journal.name, academic="active"))
        except (OSError, ValueError, KeyError, TypeError, rs.Reject) as exc:
            results.append(dict(key=journal.name, academic="pending", error=str(exc)))
    return results

def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--launcher", default="research-sync")
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--spec", type=Path, required=True)
    run.add_argument("--evidence", type=Path, required=True)
    run.add_argument("--journals", type=Path, required=True)
    run.add_argument("--cwd", type=Path, default=Path.cwd())
    run.add_argument("command", nargs=argparse.REMAINDER)
    retry = sub.add_parser("recover")
    retry.add_argument("journal", type=Path)
    scan = sub.add_parser("recover-all")
    scan.add_argument("--journals", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "run":
            command = args.command
            if command[:1] == ["--"]:
                command = command[1:]
            with register(load(args.spec), args.evidence.absolute(),
                args.journals.absolute(), command, args.cwd.absolute()) as (journal, lock):
                print("Execution journal:", journal, flush=True)
                result = execute(journal, lock, args.config, args.launcher)
        elif args.action == "recover":
            result = recover(args.journal.absolute(), args.config, args.launcher)
        else:
            results = recover_all(args.journals.absolute(), args.config, args.launcher)
            print(json.dumps(results, indent=2))
            return int(any(r["academic"] == "pending" for r in results))
        print(json.dumps(result, indent=2))
        return 0 if result["academic"] == "verified" and (args.action == "recover" or result["outcome"] == "executed") else 1
    except (OSError, ValueError, KeyError, TypeError, rs.Reject, rs.Blocked) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
