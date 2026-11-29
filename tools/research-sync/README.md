# Plague's Research Sync

One-way research preservation. Python 3.11+ standard library, Git and authenticated `gh`; no AI, GPU, paid service or submitted-script execution. Never run as root. Only the canonical academic repository ID 1472274998/main is accepted, whether public or private. Source IDs are checked independently. The legacy Broadcast Station repository is not a destination.

## Commands

`research-sync status`, `submit PACKAGE`, `validate`, `run --dry-run`, `run`, `verify`, `retry KEY`, `doctor`, `report`, `quarantine`.

The package directory contains `manifest.json` and exactly its listed UTF-8 files. See `test_research_sync.py` for a synthetic schema example. Required fields include schema_version=1, project, experiment_id, immutable positive revision, scientific_status, evidence_class, source.repository_id and commit, original_date (explicit unknown allowed), privacy=public-research or private-research, application_update with status/reason, sync_status=pending, and files with relative path, sha256, source_path and source_mtime_ns. Preserve original experimental dates separately from filesystem timestamps. Use a new revision for corrections; do not silently overwrite evidence. Historical imports must say whether the source commit is the original experimental revision or merely a verified import baseline.

Registry in this source revision: `voice-studio` (1421759542, public), `broadcast-station` (1471026644, private Handy Edition), `music-studio` (1427842480, public plagues-blues-singer-genie). All retain schema version 1, distinct project namespaces, exact source repository ID/name and remote commit verification. No database migration. For retrospective Music Studio imports with an unavailable original source revision, use a verified remote import baseline only with an explicit provenance limitation and retain the exact local source identity separately; the application leg stays pending until verified remotely. Never publish private source merely to satisfy a receipt. Source implementation is not installed until separately qualified and deployed.

Public application repositories may contain only publication-safe workflow instructions and engineering changes. Restricted findings remain in private local storage; publish only rights-cleared evidence. Application-leg pending status does not prevent safe academic preservation and must never be represented as full synchronization.

## Operation

Config TOML requires absolute `state_dir` and `repository`. Private state directory mode 0700, outside application repositories; umask 0077. Each command obtains an exclusive process lock. SQLite uses full synchronous transactions. Packages and transaction plans are written before database/state advancement. Immutable object hashes, exact Git tree verification, fetched remote ancestry and GitHub API confirmation precede a verified receipt. Receipts are local JSON under `receipts/`; the repository contains immutable manifests and `research-sync-index/` entries. Index status intentionally says committed-pending-remote-verification: it cannot truthfully certify its own future push. `report` is the authoritative local sync status; `verify` rechecks remote evidence.

No pending work causes an immediate exit without Git/network calls. Recoverable failures retry indefinitely with bounded exponential backoff; legacy exhausted retries become eligible again. Validation failures produce quarantine records; original queue evidence remains preserved. Correct the source package and submit a new revision rather than bypassing quarantine. Structured logs rotate at 5 MiB with one previous log. Receipts and research records are not automatically deleted.

Only explicit manifest paths are staged. Manual handoff content is preserved around bounded `research-sync` markers. Clean remote advances fast-forward; divergence, unrelated dirty files, scientific conflicts and unavailable verification block. Never force push or auto-resolve conflicts. A partially written transaction resumes only if its exact planned bytes remain intact. A recovered local commit must have the expected parent, subject and tree. A pushed-but-unverified transaction is verified on retry without duplicating its commit.

## Limitations and boundaries

Conservative secret pattern screening is an additional gate, not a guarantee that arbitrary text is safe. Human-curated explicit submissions remain required. Symlinks, traversal, unlisted files, binaries, bulk media/weights/NPZ/caches and nonallowlisted extensions are rejected. Maximum 20 MiB per file, 100 MiB per package, 5000 files. Do not submit blind holdout labels, active inference outputs or material without rights review. Protect locally private artifacts and source consent.

The service does not watch arbitrary application directories or infer scientific completion. Authorized experimental runners use the shared finalizer to submit explicitly curated compact records at runtime; the recovery timer scans registered execution journals only. It never runs reproduction code. No inference or thermal-policy changes are part of deployment. GPU workloads are governed by the current owner-authorized protocol in RESEARCH_AGREEMENT.md section 10 and the central master; the coordinator itself does not run inference.

## Validation

Run `timeout -k 5 180 python3 -m unittest discover -s tools/research-sync -p 'test_*.py' -v`. Tests use temporary local bare repositories and synthetic evidence. GitHub identity responses are mocked only inside tests; production has no test destination override. Live integration requires actual repository identity, auth, branch and remote verification.

## Coordinator accounting

`research-sync accounting` reports existing academic and application legs without changing legacy jobs or manifests. This is read-only and remains useful for a single canonical repository. The legacy separate-destination receipt importer was disabled after the architecture decision; its implementation and tests remain in Git history and historical qualification records.

## Visibility-independent intake
The coordinator accepts both destination visibilities and verifies repository identity, branch and source commit independently. Producers curate publication-safe packages and classify them as public-research, using opaque evidence identifiers and sanitized paths. Routine public packages require no separate local approval file. Python, shell and other original allowlisted reproduction files are accepted as inert evidence, never executed by the coordinator. Public path and secret screening, immutable manifests, hashes, and application provenance remain enforced. Legacy private-research packages are preserved in the local queue; they can synchronize to a private destination, but are not automatically promoted or published to a public destination. A publication-safe revision is required if public disclosure is intended. Existing receipts and historical manifests are unchanged.

Optional TOML configuration (defaults shown):

```toml
[limits]
remote_batch = 20
retry_initial_seconds = 300
retry_max_seconds = 3600
```

The 1,000-branch global stop is removed; known immutable submissions are skipped and new ones are processed in batches. Per-file, package and manifest size bounds remain unchanged in this focused patch. No database migration. Existing approval files, if any, are ignored rather than deleted.

Qualification must include the complete regression suite and a live sanitized receipt before reporting deployment as verified. Source qualification: 63 tests passed at 5267b9618fad3bdec771821fed86cd7b05b2c3a4; PR #26 integrated at f8d2e11564396d67c4b9540e4af2820924ce6b4d. Local installation and live verification passed; academic integration commit `853b16fdf2ba052351777a77d8c14954c972f117`. See ../../supplementary-material/rs-visibility-01-20261129/qualification.md.

Authorized agents open PRs only when the candidate is tested, reviewed and ready to merge, and merge their own ready PRs with an expected-head check and verified integration. Follow AGENTS.md standing orders, including coordinator serialization and required reviews; never merge immutable research-submit branches.

## Experiment finalization

See [EXPERIMENT_FINALIZE.md](EXPERIMENT_FINALIZE.md) for the deployed interface and qualification. Use it for every new authorized experimental execution, including unsuccessful outcomes. Preserve the verified receipt or durable pending status; recovery never repeats inference.
