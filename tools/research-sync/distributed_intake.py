"""Distributed, immutable research submission intake.

Never merges submission branches or executes submitted files.
Uses the existing coordinator lock and transactional queue.
"""

import json
import re
import tempfile
from pathlib import Path

import research_sync as rs

PREFIX = "refs/heads/research-submit/"
BRANCH = re.compile(r"[0-9a-f]{32}")
SHA = re.compile(r"[0-9a-f]{40}")

MAX_BRANCHES = 1000
MAX_BATCH = 20
MAX_FILES = 5001
MAX_FILE = 20 * 1024 * 1024
MAX_TOTAL = 101 * 1024 * 1024


def git_bytes(s, *args):
    return rs.command(
        ["git", "-C", str(s.repo), *args]
    )


def initialize(s):
    s.db.execute("""
        CREATE TABLE IF NOT EXISTS remote_submissions (
            ref TEXT PRIMARY KEY,
            tip TEXT NOT NULL,
            job_key TEXT,
            state TEXT NOT NULL,
            error TEXT,
            recorded_at TEXT NOT NULL
        )
    """)
    s.db.execute("""
        CREATE TABLE IF NOT EXISTS remote_branch_anomalies (
            ref TEXT NOT NULL,
            observed_tip TEXT NOT NULL,
            error TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            PRIMARY KEY (ref, observed_tip)
        )
    """)
    s.db.commit()


def record(s, ref, tip, state, key=None, error=None):
    s.db.execute("""
        INSERT INTO remote_submissions
        (ref, tip, job_key, state, error, recorded_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (ref, tip, key, state, error, rs.now()))
    s.db.commit()


def remote_refs(s):
    raw = git_bytes(
        s, "ls-remote", "--heads", "origin",
        PREFIX + "*"
    )

    refs = []

    for line in raw.decode("utf-8").splitlines():
        tip, ref = line.split("\t", 1)

        if not SHA.fullmatch(tip):
            raise rs.Reject("invalid remote object ID")

        if not ref.startswith(PREFIX):
            raise rs.Reject("unexpected remote reference")

        refs.append((ref, tip))

    if len(refs) > MAX_BRANCHES:
        raise rs.Blocked("remote submission limit exceeded")

    return sorted(refs)


def extract_submission(s, ref, tip, directory):
    identifier = ref.removeprefix(PREFIX)

    if not BRANCH.fullmatch(identifier):
        raise rs.Reject("invalid submission branch name")

    prefix = f"submissions/{identifier}/"

    # Fetch objects only. Never checkout or merge.
    s.git(
        "fetch", "--no-tags", "--no-recurse-submodules",
        "origin", ref
    )

    if s.git("rev-parse", "FETCH_HEAD") != tip:
        raise rs.Blocked("submission changed during fetch")

    ancestry = s.git(
        "rev-list", "--parents", "-n", "1", tip
    ).split()

    if len(ancestry) != 2 or ancestry[0] != tip:
        raise rs.Reject("submission must have one parent")

    parent = ancestry[1]

    merge_base = s.git(
        "merge-base", parent, "refs/remotes/origin/main"
    )

    if merge_base != parent:
        raise rs.Reject("submission parent is not on main")

    changes = git_bytes(
        s, "diff-tree", "--no-commit-id",
        "-r", "--no-renames", "--name-status",
        "-z", parent, tip
    ).decode("utf-8").split("\0")

    if changes and changes[-1] == "":
        changes.pop()

    if not changes or len(changes) % 2:
        raise rs.Reject("invalid submission diff")

    if len(changes) // 2 > MAX_FILES:
        raise rs.Reject("submission file limit")

    paths = set()

    for status, path in zip(changes[::2], changes[1::2]):
        if status != "A" or not path.startswith(prefix):
            raise rs.Reject(
                "submission modifies prohibited paths"
            )

        paths.add(path)

    raw_tree = git_bytes(
        s, "ls-tree", "-r", "-l", "-z",
        tip, "--", prefix
    )

    objects = {}
    total = 0

    for entry in raw_tree.split(b"\0"):
        if not entry:
            continue

        info, raw_path = entry.split(b"\t", 1)
        mode, kind, oid, size = info.decode().split()
        path = raw_path.decode("utf-8")

        if mode != "100644" or kind != "blob":
            raise rs.Reject(
                "only regular non-executable blobs allowed"
            )

        if path not in paths:
            raise rs.Reject("unexpected submission file")

        if not SHA.fullmatch(oid):
            raise rs.Reject("invalid blob identifier")

        size = int(size)
        relative = path.removeprefix(prefix)

        limit = (
            1024 * 1024
            if relative == "manifest.json"
            else MAX_FILE
        )

        if size > limit:
            raise rs.Reject("submission blob too large")

        total += size

        if total > MAX_TOTAL:
            raise rs.Reject("submission byte limit")

        rs.checked_path(directory, relative)
        objects[path] = (relative, oid, size)

    if set(objects) != paths:
        raise rs.Reject("submission tree mismatch")

    if prefix + "manifest.json" not in objects:
        raise rs.Reject("missing submission manifest")

    # Extract bounded blobs without executing anything.
    for relative, oid, size in objects.values():
        data = git_bytes(s, "cat-file", "blob", oid)

        if len(data) != size:
            raise rs.Reject("blob size mismatch")

        rs.atomic(
            rs.checked_path(directory, relative),
            data
        )

    return rs.validate_package(directory)


def poll(s):
    """Discover and queue remote packages under Sync's lock."""

    s.identity()
    initialize(s)

    refs = remote_refs(s)

    if not refs:
        return []

    s.git(
        "fetch", "--no-tags", "--no-recurse-submodules",
        "origin",
        "refs/heads/main:refs/remotes/origin/main"
    )

    results = []
    count = 0

    for ref, tip in refs:
        old = s.db.execute("""
            SELECT tip, job_key, state
            FROM remote_submissions WHERE ref=?
        """, (ref,)).fetchone()

        if old:
            if old[0] != tip:
                error = "immutable submission branch changed"

                cursor = s.db.execute("""
                    INSERT OR IGNORE INTO remote_branch_anomalies
                    (ref, observed_tip, error, recorded_at)
                    VALUES (?, ?, ?, ?)
                """, (ref, tip, error, rs.now()))

                s.db.commit()

                if cursor.rowcount:
                    results.append(dict(
                        ref=ref,
                        state="rejected",
                        error=error
                    ))
            continue

        if count >= MAX_BATCH:
            break

        count += 1

        try:
            with tempfile.TemporaryDirectory(
                prefix=".remote-intake-",
                dir=s.root
            ) as temporary:
                directory = Path(temporary)

                extract_submission(
                    s, ref, tip, directory
                )

                result = s.submit(directory)

                record(
                    s, ref, tip, "queued",
                    key=result["key"]
                )

                results.append(dict(
                    ref=ref,
                    tip=tip,
                    intake_state="queued",
                    **result
                ))

        except (rs.Reject, ValueError, KeyError,
                TypeError, AttributeError, IndexError) as exc:

            record(
                s, ref, tip, "rejected",
                error=str(exc)
            )

            results.append(dict(
                ref=ref,
                state="rejected",
                error=str(exc)
            ))

        except (rs.Blocked, OSError) as exc:
            # Transient failures remain retryable.
            results.append(dict(
                ref=ref,
                state="blocked",
                error=str(exc)
            ))

    return results


def status(s):
    """Report submission provenance and joined queue status.

    No Git or network requests.
    """

    initialize(s)

    rows = s.db.execute("""
        SELECT r.ref, r.tip, r.job_key,
               r.state, r.error, r.recorded_at,
               j.state, j.error, j.receipt
        FROM remote_submissions r
        LEFT JOIN jobs j ON r.job_key = j.key
        ORDER BY r.ref
    """).fetchall()

    submissions = []

    for row in rows:
        receipt = json.loads(row[8]) if row[8] else {}

        submissions.append(dict(
            ref=row[0],
            tip=row[1],
            job_key=row[2],
            intake_state=row[3],
            intake_error=row[4],
            recorded_at=row[5],
            queue_state=row[6],
            queue_error=row[7],
            verified_commit=receipt.get("commit"),
            verified_at=receipt.get("verified_at")
        ))

    anomalies = [
        dict(
            ref=row[0],
            observed_tip=row[1],
            error=row[2],
            recorded_at=row[3]
        )
        for row in s.db.execute("""
            SELECT ref, observed_tip, error, recorded_at
            FROM remote_branch_anomalies
            ORDER BY ref, recorded_at
        """)
    ]

    return dict(
        submissions=submissions,
        branch_anomalies=anomalies
    )
