#!/usr/bin/env python3
"""Explicitly approved, text-only publication. Never copy private Git history."""
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

SOURCE = "kaotickj/applied-computational-audio-research"
SOURCE_ID = 1472274998
DEST = "kaotickj/applied-computational-audio"
DEST_ID = 1472956382
OWNER_ID = "58899228"
OWNER = "kaotickj"
MAX_FILE = 262144
MAX_TOTAL = 1048576
MAX_FILES = 100
SYNTHETIC_PATH = "methodology/publication-qualification.md"
SYNTHETIC_TEXT = "# Publication qualification fixture\n\nSynthetic transfer test only. No research findings or licensing grant.\n"
ROOT_NAMES = {"README.md", "LICENSE", "CONTRIBUTING.md", "RESEARCH_AGREEMENT.md",
              "PUBLICATION_POLICY.md", "ROADMAP.md", "CITATION.cff", "NOTICE"}
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")
SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}\Z")
# Defense in depth only. Human disclosure review is mandatory; regex cannot
# determine whether an unpublished finding or private implementation is sensitive.
SENSITIVE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{20,})\b|"
    r"(?i:\b(?:password|api[_ -]?key|access[_ -]?token|client[_ -]?secret)\s*[:=]\s*['\"]?[^\s'\"]{12,})|"
    r"(?:/home/[^/\s]+/|/mnt/data/|[A-Za-z]:\\Users\\)|"
    r"(?i:research-submit/|protected[_ -]blind[_ -]prediction|sealed[_ -]prediction[_ -]value)",
    re.MULTILINE,
)

class Rejected(Exception):
    pass

def require(ok, reason):
    if not ok:
        raise Rejected(reason)

def sha256(data):
    return hashlib.sha256(data).hexdigest()

def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)

def object_bytes(rev, path):
    # Check the exact tree entry; never follow symlinks, submodules or worktree paths.
    entry = git("ls-tree", "-z", rev, "--", path).split(b"\0")
    require(len(entry) == 2 and entry[-1] == b"", "missing or ambiguous source entry")
    meta, name = entry[0].split(b"\t", 1)
    mode, kind, oid = meta.split()
    require(name.decode("utf-8") == path and mode == b"100644" and kind == b"blob",
            "source must be a regular non-executable blob")
    size = int(git("cat-file", "-s", oid.decode()))
    require(size <= MAX_FILE, "source file exceeds size limit")
    return git("cat-file", "blob", oid.decode())

def strict_json(data):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, "duplicate JSON field")
            out[k] = v
        return out
    try:
        return json.loads(data, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(Rejected("invalid JSON constant")))
    except (ValueError, UnicodeError):
        raise Rejected("invalid manifest JSON") from None

def allowed_path(path):
    if not isinstance(path, str) or len(path) > 220:
        return False
    parts = path.split("/")
    if not all(SEGMENT.fullmatch(p) and p not in {".", ".."} for p in parts):
        return False
    if len(parts) == 1:
        return path in ROOT_NAMES
    return (len(parts) <= 5 and parts[0] in {"methodology", "publications"}
            and parts[-1].endswith(".md"))

def validate_text(data):
    require(0 < len(data) <= MAX_FILE, "invalid file size")
    try:
        value = data.decode("utf-8")
    except UnicodeError:
        raise Rejected("not UTF-8 text") from None
    require(not any(ord(c) < 32 and c not in "\n\r\t" for c in value),
            "binary or control characters")
    require(not SENSITIVE.search(value), "possible sensitive content; manual review required")
    return value

def validate_manifest(raw, digest, release_id, read):
    require(HEX64.fullmatch(digest) and sha256(raw) == digest, "manifest digest mismatch")
    require(SLUG.fullmatch(release_id), "invalid release identifier")
    m = strict_json(raw)
    require(isinstance(m, dict) and set(m) == {
        "schema", "release_id", "destination_repository", "destination_id",
        "destination_visibility", "files"
    }, "unexpected manifest fields")
    require(type(m["schema"]) is int and m["schema"] == 1, "unsupported manifest schema")
    require(m["release_id"] == release_id, "release identifier mismatch")
    require(m["destination_repository"] == DEST and type(m["destination_id"]) is int
            and m["destination_id"] == DEST_ID, "destination identity mismatch")
    require(m["destination_visibility"] in ("private", "public"), "invalid destination visibility")
    require(isinstance(m["files"], list) and 0 < len(m["files"]) <= MAX_FILES,
            "invalid file count")
    out, seen, total = {}, set(), 0
    for item in m["files"]:
        require(isinstance(item, dict) and set(item) == {"path", "sha256"}, "invalid file entry")
        p, digest = item["path"], item["sha256"]
        require(allowed_path(p), "destination path not permitted")
        require(p.casefold() not in seen, "duplicate or case-colliding path")
        seen.add(p.casefold())
        require(isinstance(digest, str) and HEX64.fullmatch(digest), "invalid file digest")
        data = read("public-release/" + p)
        require(sha256(data) == digest, "file digest mismatch")
        out[p] = validate_text(data)
        total += len(data)
        require(total <= MAX_TOTAL, "release exceeds total size limit")
    return m, out

# Authorization records live at a later canonical commit so they can name
# the exact earlier source commit without a self-referential Git hash.
AUTH_FIELDS = {
    "schema", "release_id", "source_commit", "manifest_sha256", "destination",
    "purpose", "approval", "license", "file_rights", "evidence_revisions",
    "data_availability", "limitations", "outstanding_restrictions", "audit",
    "visibility_change_authorized"
}
AUDIT_FIELDS = {
    "primary_evidence", "limitations_and_negative_results", "validation_status",
    "literature_and_claims", "rights_consent_ethics", "attribution_permissions",
    "disclosure_review", "journal_and_ai_disclosure", "license_review",
    "destination_history_review"
}
PLACEHOLDER = re.compile(r"(?i)^(?:tbd|todo|pending|unknown|placeholder|example|n/?a|none|not reviewed|not approved|not applicable)[.! ]*$")

def exact_keys(obj, keys, message):
    require(isinstance(obj, dict) and set(obj) == keys, message)

def recorded_text(value, message):
    require(isinstance(value, str) and 3 <= len(value.strip()) <= 8192
            and not PLACEHOLDER.fullmatch(value.strip()), message)
    require(not any(ord(c) < 32 and c not in "\n\r\t" for c in value), message)

def recorded_list(value, message):
    require(isinstance(value, list) and 0 < len(value) <= MAX_FILES, message)
    for item in value:
        recorded_text(item, message)

def validate_authorization(raw, digest, source, manifest_digest, m, expected):
    require(isinstance(digest, str) and HEX64.fullmatch(digest)
            and sha256(raw) == digest, "authorization digest mismatch")
    require(len(raw) <= MAX_FILE, "authorization record too large")
    a = strict_json(raw)
    exact_keys(a, AUTH_FIELDS, "missing or unexpected authorization fields")
    require(type(a["schema"]) is int and a["schema"] == 1, "unsupported authorization schema")
    require(a["release_id"] == m["release_id"] and a["source_commit"] == source
            and a["manifest_sha256"] == manifest_digest, "authorization source/manifest mismatch")
    require(HEX40.fullmatch(source) and HEX64.fullmatch(manifest_digest)
            and HEX40.fullmatch(expected), "invalid authorization binding")
    d = a["destination"]
    exact_keys(d, {"repository", "id", "visibility", "expected_head", "branch"},
               "incomplete destination authorization")
    require(d == {"repository": DEST, "id": DEST_ID, "visibility": m["destination_visibility"],
                  "expected_head": expected, "branch": "main"}
            and type(d["id"]) is int, "authorization destination mismatch")
    purpose = a["purpose"]
    require(purpose in ("synthetic_test", "private_staging", "public_release"),
            "invalid release purpose")
    require((purpose == "public_release") == (d["visibility"] == "public"),
            "release purpose/visibility mismatch")
    require(a["visibility_change_authorized"] is False,
            "publisher cannot change visibility")
    ap = a["approval"]
    exact_keys(ap, {"owner", "owner_id", "date", "decision", "evidence_ref"},
               "incomplete owner approval record")
    require(ap["owner"] == OWNER and ap["owner_id"] == OWNER_ID
            and ap["decision"] == "approved", "owner approval record missing")
    require(isinstance(ap["date"], str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", ap["date"]),
            "invalid approval date")
    try:
        approved_date = datetime.date.fromisoformat(ap["date"])
    except ValueError:
        raise Rejected("invalid approval date") from None
    require(approved_date <= datetime.datetime.now(datetime.timezone.utc).date(),
            "approval date is in the future")
    recorded_text(ap["evidence_ref"], "missing owner approval evidence")
    lic = a["license"]
    exact_keys(lic, {"framework", "version", "scope", "terms_ref"}, "incomplete license record")
    require(lic["framework"] == "SRRL" and lic["version"] == "1.0",
            "unexpected license framework/version")
    require(lic["scope"] == ("expressly_authorized_release" if purpose == "public_release"
                            else "private_transfer_no_public_grant"), "license scope mismatch")
    recorded_text(lic["terms_ref"], "missing license terms reference")
    rights = a["file_rights"]
    require(isinstance(rights, list) and len(rights) == len(m["files"]),
            "file rights coverage mismatch")
    listed = {item["path"]: item["sha256"] for item in m["files"]}
    seen = set()
    for item in rights:
        exact_keys(item, {"path", "sha256", "copyright_holders", "distribution_permission_ref",
                          "third_party_terms", "data_restrictions"}, "incomplete file rights record")
        path = item["path"]
        require(isinstance(path, str) and path in listed and path not in seen
                and item["sha256"] == listed[path], "file rights hash/path mismatch")
        seen.add(path)
        recorded_list(item["copyright_holders"], "missing rights holders")
        for field in ("distribution_permission_ref", "third_party_terms", "data_restrictions"):
            recorded_text(item[field], "incomplete per-file rights or restriction record")
    recorded_list(a["evidence_revisions"], "missing evidence revision record")
    for field in ("data_availability", "limitations", "outstanding_restrictions"):
        recorded_text(a[field], "missing release limitations or data record")
    exact_keys(a["audit"], AUDIT_FIELDS, "incomplete disclosure audit")
    for field, item in a["audit"].items():
        exact_keys(item, {"status", "evidence_ref"}, "incomplete audit item")
        require(item["status"] in ("reviewed", "not_applicable_documented"),
                "audit item not resolved")
        if field in {"rights_consent_ethics", "attribution_permissions",
                     "disclosure_review", "license_review", "destination_history_review"}:
            require(item["status"] == "reviewed", "mandatory audit item not reviewed")
        recorded_text(item["evidence_ref"], "missing audit evidence or rationale")
    return a

def verify_private_source_event():
    # The trusted GitHub event identifies the repository as private at dispatch.
    # This is not a live repository visibility check; owner must recheck settings.
    event = strict_json(Path(os.environ.get("GITHUB_EVENT_PATH", "")).read_bytes())
    require(isinstance(event, dict) and isinstance(event.get("repository"), dict),
            "source event repository unavailable")
    info = event["repository"]
    require(info.get("id") == SOURCE_ID and info.get("full_name") == SOURCE
            and info.get("private") is True, "private canonical event required")

def check_ancestor(older, newer, reason):
    require(subprocess.run(["git", "merge-base", "--is-ancestor", older, newer],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0,
            reason)

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def api(token, method, path, body=None):
    require(path.startswith("/repos/" + DEST + "/") or path == "/repos/" + DEST,
            "unexpected API destination")
    request = urllib.request.Request(
        "https://api.github.com" + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json", "X-GitHub-Api-Version": "2022-11-28",
                 "User-Agent": "controlled-research-publication"},
        method=method,
    )
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise Rejected("destination API returned HTTP " + str(e.code)) from None
    except (urllib.error.URLError, TimeoutError):
        raise Rejected("destination API unavailable; inspect remote before retry") from None

def blob_sha(text):
    data = text.encode("utf-8")
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()

def publish(m, files, expected, token):
    prefix = "/repos/" + DEST
    def call(method, path="", body=None):
        return api(token, method, prefix + path, body)
    def identity():
        info = call("GET")
        require(info["id"] == DEST_ID and info["full_name"] == DEST
                and info["default_branch"] == "main"
                and info["visibility"] == m["destination_visibility"],
                "destination metadata changed")
    def head():
        return call("GET", "/git/ref/heads/main")["object"]["sha"]
    def entries(commit):
        tree = call("GET", "/git/commits/" + commit)["tree"]["sha"]
        result = call("GET", "/git/trees/" + tree + "?recursive=1")
        require(not result.get("truncated", True), "destination tree truncated")
        return tree, {x["path"]: x for x in result["tree"]}
    identity()
    require(head() == expected, "destination HEAD changed")
    tree, existing = entries(expected)
    changes = []
    for path, value in files.items():
        old = existing.get(path)
        if path == SYNTHETIC_PATH:
            require(old is None or (old.get("mode") == "100644" and old.get("sha") == blob_sha(SYNTHETIC_TEXT)),
                    "qualification fixture would replace existing content")
        require(old is None or old["mode"] == "100644", "unsafe destination entry")
        for parent in Path(path).parents:
            if str(parent) != ".":
                old_parent = existing.get(str(parent))
                require(old_parent is None or old_parent["type"] == "tree",
                        "unsafe destination ancestor")
        if old is None or old["sha"] != blob_sha(value):
            changes.append({"path": path, "mode": "100644", "type": "blob", "content": value})
    if changes:
        new_tree = call("POST", "/git/trees", {"base_tree": tree, "tree": changes})["sha"]
        commit = call("POST", "/git/commits", {
            "message": "Publish approved release " + m["release_id"],
            "tree": new_tree, "parents": [expected]
        })["sha"]
        # Check again just before non-force update; concurrent forward changes cause rejection.
        identity()
        require(head() == expected, "destination HEAD changed before update")
        call("PATCH", "/git/refs/heads/main", {"sha": commit, "force": False})
    else:
        commit = expected
    identity()
    require(head() == commit, "destination HEAD verification failed")
    _, after = entries(commit)
    require(all(after.get(p, {}).get("sha") == blob_sha(v) for p, v in files.items()),
            "destination content verification failed")
    return commit, len(changes)

def main():
    raise Rejected("separate publication architecture suspended")
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--authorization-commit", required=True)
    parser.add_argument("--authorization-sha256", required=True)
    parser.add_argument("--expected-destination", required=True)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    require(os.environ.get("GITHUB_REPOSITORY") == SOURCE
            and os.environ.get("GITHUB_REPOSITORY_ID") == str(SOURCE_ID)
            and os.environ.get("GITHUB_REF") == "refs/heads/main"
            and os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            and os.environ.get("GITHUB_ACTOR_ID") == OWNER_ID
            and os.environ.get("GITHUB_ACTOR") == OWNER
            and os.environ.get("GITHUB_TRIGGERING_ACTOR") == OWNER,
            "owner dispatch from private canonical main required")
    verify_private_source_event()
    require(HEX40.fullmatch(args.source) and HEX40.fullmatch(args.authorization_commit)
            and HEX40.fullmatch(args.expected_destination), "exact commit SHAs required")
    require(args.source != args.authorization_commit, "separate authorization commit required")
    require(SLUG.fullmatch(args.release), "invalid release identifier")
    check_ancestor(args.source, args.authorization_commit, "source not in authorization history")
    check_ancestor(args.authorization_commit, "HEAD", "authorization not in checked-out main history")
    m, files = validate_manifest(
        object_bytes(args.source, "publication-manifests/" + args.release + ".json"),
        args.manifest_sha256, args.release, lambda path: object_bytes(args.source, path))
    auth = validate_authorization(
        object_bytes(args.authorization_commit, "publication-authorizations/" + args.release + ".json"),
        args.authorization_sha256, args.source, args.manifest_sha256, m, args.expected_destination)
    receipt = {
        "schema": 2, "release_id": args.release, "source_commit": args.source,
        "authorization_commit": args.authorization_commit,
        "authorization_sha256": args.authorization_sha256, "purpose": auth["purpose"],
        "owner_id": OWNER_ID,
        "manifest_sha256": args.manifest_sha256, "destination_id": DEST_ID,
        "destination_visibility": m["destination_visibility"],
        "expected_destination_commit": args.expected_destination,
        "files": m["files"], "run_id": os.environ.get("GITHUB_RUN_ID"),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"), "status": "validated_dry_run",
        "destination_commit": None, "changed_files": 0,
    }
    if args.publish:
        # Qualification phase: a valid record cannot yet enable real publication.
        require(auth["purpose"] == "synthetic_test" and m["destination_visibility"] == "private",
                "live transfers restricted to private synthetic qualification")
        require(files == {SYNTHETIC_PATH: SYNTHETIC_TEXT},
                "synthetic transfer must contain only the fixed harmless fixture")
        token = os.environ.get("PUBLICATION_TOKEN", "")
        require(bool(token), "publication credential unavailable")
        commit, changed = publish(m, files, args.expected_destination, token)
        receipt.update(status="synthetic_transfer_verified", destination_commit=commit, changed_files=changed)
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("Release status: " + receipt["status"] + "; files validated: " + str(len(files)))

if __name__ == "__main__":
    try:
        main()
    except (Rejected, subprocess.CalledProcessError, KeyError, TypeError, OSError):
        # Do not log source contents, raw exception text, response bodies or credentials.
        exc = sys.exc_info()[1]
        print("Publication blocked: " + (str(exc) if isinstance(exc, Rejected) else "validation or operation failed"),
              file=sys.stderr)
        sys.exit(1)
