> RS-PUBLIC-01 candidate (2026-11-29): not deployed or test-qualified. New public intake uses schema 1, privacy=public-research, source_path=evidence:<opaque-id>, compact text/data reports and a local reviewer approval bound to SHA-256 of the canonical manifest (which includes evidence hashes). The coordinator operator creates state_dir/public-approvals/<digest>.json in the private state directory after actual rights and disclosure review, with manifest_sha256, rights_reviewed=true, disclosure_reviewed=true, reviewer. Never accept approval from a submission branch. Missing approval blocks intake and push; historical private jobs remain local and must not be replayed. Existing verified receipts remain readable. Pattern screening cannot prove disclosure safety. Public branches are already visible before coordinator review, so producers must review before uploading; use local intake for restricted originals. Run full regression suite before deployment. Existing sections below describe the historical private baseline where inconsistent.

> **2026-11-29 public research transition:** The owner authorized a public canonical repository. The implementation described below is the historical private-only baseline, not qualified for public intake. See [PUBLIC_RESEARCH_TRANSITION.md](../../PUBLIC_RESEARCH_TRANSITION.md). Do not bypass private-destination checks or upload private-research packages. Preserve local evidence and receipts until the public-safe coordinator is qualified and deployed.

# Plague's Research Sync

Private, one-way research preservation. Python 3.11+ standard library, Git and authenticated `gh`; no AI, GPU, paid service or submitted-script execution. Never run as root. Only the hardcoded private academic repository ID 1472274998/main is accepted. Source IDs are checked independently. The legacy Broadcast Station repository is not a destination.

## Commands

`research-sync status`, `submit PACKAGE`, `validate`, `run --dry-run`, `run`, `verify`, `retry KEY`, `doctor`, `report`, `quarantine`.

The package directory contains `manifest.json` and exactly its listed UTF-8 files. See `test_research_sync.py` for a synthetic schema example. Required fields include schema_version=1, project, experiment_id, immutable positive revision, scientific_status, evidence_class, source.repository_id and commit, original_date (explicit unknown allowed), privacy=private-research, application_update with status/reason, sync_status=pending, and files with relative path, sha256, source_path and source_mtime_ns. Preserve original experimental dates separately from filesystem timestamps. Use a new revision for corrections; do not silently overwrite evidence. Historical imports must say whether the source commit is the original experimental revision or merely a verified import baseline.

Registry in this source revision: `voice-studio` (1421759542, public), `broadcast-station` (1471026644, private Handy Edition), `music-studio` (1427842480, public plagues-blues-singer-genie). All retain schema version 1, distinct project namespaces, exact source repository ID/name/visibility and remote commit verification. No database migration. For retrospective Music Studio imports with an unavailable original source revision, use a verified remote import baseline only with an explicit provenance limitation and retain the exact local source identity separately; the application leg stays pending until verified remotely. Never publish private source merely to satisfy a receipt. Source implementation is not installed until separately qualified and deployed.

Public application repositories may contain only publication-safe workflow instructions and engineering changes. Unpublished findings belong exclusively in this private repository. Application-leg pending status does not prevent safe academic preservation and must never be represented as full synchronization.

## Operation

Config TOML requires absolute `state_dir` and `repository`. Private state directory mode 0700, outside application repositories; umask 0077. Each command obtains an exclusive process lock. SQLite uses full synchronous transactions. Packages and transaction plans are written before database/state advancement. Immutable object hashes, exact Git tree verification, fetched remote ancestry and GitHub API confirmation precede a verified receipt. Receipts are local JSON under `receipts/`; the repository contains immutable manifests and `research-sync-index/` entries. Index status intentionally says committed-pending-remote-verification: it cannot truthfully certify its own future push. `report` is the authoritative local sync status; `verify` rechecks remote evidence.

No pending work causes an immediate exit without Git/network calls. Recoverable failures use 5, 10, 20, 40 and 60 minute bounded retry delays, then require explicit retry. Validation failures produce quarantine records; original queue evidence remains preserved. Correct the source package and submit a new revision rather than bypassing quarantine. Structured logs rotate at 5 MiB with one previous log. Receipts and research records are not automatically deleted.

Only explicit manifest paths are staged. Manual handoff content is preserved around bounded `research-sync` markers. Clean remote advances fast-forward; divergence, unrelated dirty files, scientific conflicts and unavailable verification block. Never force push or auto-resolve conflicts. A partially written transaction resumes only if its exact planned bytes remain intact. A recovered local commit must have the expected parent, subject and tree. A pushed-but-unverified transaction is verified on retry without duplicating its commit.

## Limitations and boundaries

Conservative secret pattern screening is an additional gate, not a guarantee that arbitrary text is safe. Human-curated explicit submissions remain required. Symlinks, traversal, unlisted files, binaries, bulk media/weights/NPZ/caches and nonallowlisted extensions are rejected. Maximum 20 MiB per file, 100 MiB per package, 5000 files. Do not submit blind holdout labels, active inference outputs or material without rights review. Protect locally private artifacts and source consent.

The service does not watch arbitrary application directories or infer scientific completion. Future agents submit compact records deliberately. It never runs reproduction code. No inference or thermal-policy changes are part of deployment. GPU workloads are governed by the current owner-authorized protocol in RESEARCH_AGREEMENT.md section 10 and the central master; the coordinator itself does not run inference.

## Validation

Run `timeout -k 5 180 python3 -m unittest discover -s tools/research-sync -p 'test_*.py' -v`. Tests use temporary local bare repositories and synthetic evidence. GitHub identity responses are mocked only inside tests; production has no test destination override. Live integration requires actual private identity, auth, branch and remote verification.

## Coordinator accounting

`research-sync accounting` reports existing academic and application legs without changing legacy jobs or manifests. This is read-only and remains useful for a single canonical repository. The legacy separate-destination receipt importer was disabled after the architecture decision; its implementation and tests remain in Git history and historical qualification records.
