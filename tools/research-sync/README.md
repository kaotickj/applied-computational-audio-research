# Plague's Research Sync

Private, one-way research preservation. Python 3.11+ standard library, Git and authenticated `gh`; no AI, GPU, paid service or submitted-script execution. Never run as root. Only the hardcoded private academic repository ID 1472274998/main is accepted. Source IDs are checked independently. The legacy Broadcast Station repository is not a destination.

## Commands

`research-sync status`, `submit PACKAGE`, `validate`, `run --dry-run`, `run`, `verify`, `retry KEY`, `doctor`, `report`, `quarantine`.

The package directory contains `manifest.json` and exactly its listed UTF-8 files. See `test_research_sync.py` for a synthetic schema example. Required fields include schema_version=1, project, experiment_id, immutable positive revision, scientific_status, evidence_class, source.repository_id and commit, original_date (explicit unknown allowed), privacy=private-research, application_update with status/reason, sync_status=pending, and files with relative path, sha256, source_path and source_mtime_ns. Preserve original experimental dates separately from filesystem timestamps. Use a new revision for corrections; do not silently overwrite evidence. Historical imports must say whether the source commit is the original experimental revision or merely a verified import baseline.

Public application repositories may contain only publication-safe workflow instructions and engineering changes. Unpublished findings belong exclusively in this private repository. Application-leg pending status does not prevent safe academic preservation and must never be represented as full synchronization.

## Operation

Config TOML requires absolute `state_dir` and `repository`. Private state directory mode 0700, outside application repositories; umask 0077. Each command obtains an exclusive process lock. SQLite uses full synchronous transactions. Packages and transaction plans are written before database/state advancement. Immutable object hashes, exact Git tree verification, fetched remote ancestry and GitHub API confirmation precede a verified receipt. Receipts are local JSON under `receipts/`; the repository contains immutable manifests and `research-sync-index/` entries. Index status intentionally says committed-pending-remote-verification: it cannot truthfully certify its own future push. `report` is the authoritative local sync status; `verify` rechecks remote evidence.

No pending work causes an immediate exit without Git/network calls. Recoverable failures use 5, 10, 20, 40 and 60 minute bounded retry delays, then require explicit retry. Validation failures produce quarantine records; original queue evidence remains preserved. Correct the source package and submit a new revision rather than bypassing quarantine. Structured logs rotate at 5 MiB with one previous log. Receipts and research records are not automatically deleted.

Only explicit manifest paths are staged. Manual handoff content is preserved around bounded `research-sync` markers. Clean remote advances fast-forward; divergence, unrelated dirty files, scientific conflicts and unavailable verification block. Never force push or auto-resolve conflicts. A partially written transaction resumes only if its exact planned bytes remain intact. A recovered local commit must have the expected parent, subject and tree. A pushed-but-unverified transaction is verified on retry without duplicating its commit.

## Limitations and boundaries

Conservative secret pattern screening is an additional gate, not a guarantee that arbitrary text is safe. Human-curated explicit submissions remain required. Symlinks, traversal, unlisted files, binaries, bulk media/weights/NPZ/caches and nonallowlisted extensions are rejected. Maximum 20 MiB per file, 100 MiB per package, 5000 files. Do not submit blind holdout labels, active inference outputs or material without rights review. Protect locally private artifacts and source consent.

The service does not watch arbitrary application directories or infer scientific completion. Future agents submit compact records deliberately. It never runs reproduction code. No inference or thermal-policy changes are part of deployment. Existing 250 ms monitor, pause >=95 C, resume <=85 C, terminate >=105 C or sensor failure remain required for separate GPU research.

## Validation

Run `timeout -k 5 180 python3 -m unittest discover -s tools/research-sync -p 'test_*.py' -v`. Tests use temporary local bare repositories and synthetic evidence. GitHub identity responses are mocked only inside tests; production has no test destination override. Live integration requires actual private identity, auth, branch and remote verification.

## Publication receipts and three-leg reporting (2026-11-26)

`research-sync accounting` reads every legacy job without changing its manifest or state and shows academic/application legs plus the default withheld publication disposition. A synthetic test never makes a research job published.

`research-sync publication-intake /absolute/path/publication-receipt.json` runs under the existing process lock. It accepts only exact schema-2 private synthetic dry-run/transfer receipts, verifies source ancestry and authorization, owner-dispatched successful canonical workflow provenance, exact GitHub artifact bytes, and destination identity/bytes for transfers. Untrusted local JSON alone is insufficient. Expired or missing artifacts block intake; no unverifiable receipt is certified. Archive receipts promptly.

An additive SQLite publication_receipts table records run identity and content digest; legacy jobs and schema-1 submissions remain unchanged. Exact byte archives live in private publication-receipts/. Run/attempt conflicts fail closed; exact retries deduplicate. An archive written before a database interruption can be reverified on retry; a missing archive backed by an existing verified database record can be restored from the same exact receipt. Altered archives are rejected. No automatic download, release, job rerun or new publication status is inferred. Local owner-run receipts will require separately qualified authenticated provenance; they are not accepted as GitHub artifacts.
