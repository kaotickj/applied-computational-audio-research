# Research workflow and reporting recovery

Owner-approved internal operating clarification, 2026-11-27. Read with AGENTS.md, GOVERNANCE.md, SYNCHRONIZATION.md and tools/research-sync/DISTRIBUTED.md. Routine public-safe reporting is authorized; this does not authorize deployment, spending or holdout access.

## Before execution
Register assignment in the existing authorized work queue or durable handoff: unique identity, operator, scope, baseline, protocol, expected evidence, reporting destinations and resource permissions. Check outstanding reporting obligations and avoid duplicate work. Initialize a private execution record before starting an experiment. Capture commands, inputs, configuration and provenance during execution; preserve outputs and failure records incrementally, independent of conversation history where practical.

## After each meaningful increment
Verify outcome, preserve evidence, maintain application handoff and relevant durable instructions, local continuity and full dossier, and submit compact academic evidence through the existing Research Sync route. Account for application, academic and publication dispositions. Withholding publication is compliant. Do not advance dependent work with undocumented results. Record exact blockers, responsible party and next corrective action. Remote agents remain responsible for owner-executed scripts. Do not claim local updates without verification.

## Coordinator verification
Remote producers create unique immutable research-submit branches using deployed schema and one additive commit. Authorized local producers may use existing submit route. The installed timer can process packages. For immediate processing and persistent verification:
```sh
research-sync run --remote
research-sync remote-status
```
An empty processing result does not establish missing or successful integration. Match the exact job_key in persistent status, require queue_state verified, null queue_error and verified_commit/verified_at; inspect anomalies. Historical entries are not new submissions. Do not resubmit verified unchanged work. Verify remote integration independently. Coordinator owns academic main integration.

## Undocumented-work recovery
Recover existing primary evidence first, without repeating verified work. Where sufficient evidence exists, reconstruct an explicitly retrospective report, documenting provenance, gaps and limitations, and submit through normal immutable intake. If insufficient, mark original work unverified; repeat only the affected work with reporting enforced from the beginning, under the authorized scope and a distinct execution identifier. A repeat is new evidence, not verification of undocumented original results. Never invent missing evidence, rerun protected holdout or bypass separate authorization. Investigate exceptions case by case.

## Qualified local finalization and remaining infrastructure
Extend Research Sync, not a separate utility: assignment registration, durable execution journals, bounded discovery in explicitly registered locations, comparison to existing receipts, missing-report detection, recovery package preparation and outstanding-obligation reporting. Start with read-only reconciliation; do not auto-upload discovered materials. Preserve existing immutable jobs, receipts, schema compatibility, privacy and coordinator locking. Test duplicates, interruptions, stale assignments, missing evidence, restricted materials and recovery. Routine reconciliation should require no GPU or AI inference. The shared finalization helper and registered recovery scan are qualified and deployed locally. Broader assignment queue and retrospective discovery remain deferred. Keep this assignment separate from current Goodneighbor Blues research. Shared GPU lock reconciliation remains separately deferred.

Recover when possible. Repeat when necessary. Never fabricate.

## Mandatory end-of-run report attachment (owner decision, updated 2026-11-29)

Every authorized experimental execution, including negative, failed, interrupted, blocked and inconclusive runs, must be registered before launch and finalized at runtime through the qualified shared experiment finalizer. Use `research-experiment` where installed, or the installed `experiment_finalize.py run` interface with the shared registered journal directory. Provide a fresh evidence directory, verified source revision, unique job identity, explicit rights-cleared evidence and eligible reproduction scripts; keep restricted primary artifacts local. Finalization invokes Research Sync, saves the normalized immutable record and exact verified receipt, or durable pending status and recovery instructions. Scheduled recovery handles abandoned registered runs without rerunning the experiment. Never select runs for reporting according to outcome. Migrate legacy self-reporting runners before new experimental use to avoid duplicate submissions. Do not retrofit historical evidence, ordinary application use, third-party code or routine non-research unit tests. Remote workers without local intake use approved immutable distributed submission and preserve a normalized runtime record even when integration is pending. See `tools/research-sync/EXPERIMENT_FINALIZE.md`.

Every research runner must include reporting in its execution/finalization path, not as a separate owner assignment. Initialize a durable assignment and execution receipt before running; preserve commands, exact source revision, model/runtime, hashes, outputs and diagnostics even on failure. Curate a public-safe report with reproduction scripts, sanitized provenance and academic naming conventions (retain restricted originals locally), update handoff and dossier, and prepare an immutable schema-1 package in a private staging directory, with privacy=public-research for routine eligible reports. No separate manual approval file is required by the qualified corrective source; verify installed revision before using it. For an authorized local producer, use the qualified shared finalizer as the execution entry point. Its internal coordinator operations are:

```sh
research-sync submit "$PACKAGE"
research-sync run --remote
```

Capture both JSON results and errors beside the execution evidence. Match the exact job key; a verified receipt includes the academic commit and verified_at. If submit returns a duplicate with a verified receipt, reuse that receipt; if run returns an empty array because the timer processed the job, retrieve the exact receipt from the coordinator's private receipts directory (state_dir from its actual config; do not guess). For distributed submissions use research-sync remote-status and match job_key, queue_state=verified, queue_error=null, verified_commit, verified_at. Local submissions need not appear in remote-status. Preserve existing immutable receipts; never resubmit unchanged verified work, run all-job verification unnecessarily, read the database directly to mutate state, or use latest HEAD as a substitute for the target receipt. Validate the receipt identity, key, verified commit, and evidence hashes; remote agents independently verify the exact commit and retrieve the report there. Local intake has no separate submission-branch commit.

At the end of each run, print and save a compact report summary containing execution ID, execution result, evidence location, source/application commit IDs and status, research job key, submission commit if applicable, actual verified academic integration commit and timestamp, publication disposition, and any outstanding reporting obligation. If blocked, print the exact error and recovery action and mark pending rather than inventing a commit. Report failures too. Never rerun saved inference to repair a reporting failure. Keep restricted primary artifacts local, and never publish private evidence. Runtime finalization is qualified locally; verify adoption by the specific runner before execution.

Example terminal summary (placeholders, not actual receipts):

```text
Experiment: <experiment ID>
Execution: <execution ID and actual result>
Evidence: <private local evidence location>
Application commit: <actual commit or explicit pending/not applicable>
Research job: <exact project--experiment--revision key>
Submission commit: <actual SHA or not applicable for local intake>
Academic synchronization: VERIFIED
Academic integration commit: <exact verified SHA>
Verified at: <receipt timestamp>
Publication: <actual disposition, e.g. published_verified>
Outstanding: <none or precise pending obligations>
```

## Central continuity hook

Owner direction, 2026-11-29: maintain the central local AGENTS.md master at every experimental finalization, not just at session boundaries. Onboard authorized local runners with the installed adapter described in [the finalizer guide](tools/research-sync/EXPERIMENT_FINALIZE.md#central-continuity-adapter). Before registration verify master integrity and routing; after the shared finalizer returns, reconcile the exact job outcome and receipt, including unsuccessful runs. Validate the frozen package and coordinator receipt, append idempotently under the coordinator lock, retain transaction backup, update the verifier's expected checksum and reverify routing. A checksum alone does not prove continuity is current.

The local adapter wraps the existing finalizer rather than replacing its intake or evidence schema. Initial reconciliation of ten outstanding revisions and duplicate/idempotence verification passed (owner-executed; [research record](https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7264379290)). Live post-run wrapper qualification and automatic recovery-timer integration are pending. If a run is interrupted, the receipt is pending, or continuity reconciliation fails, preserve the registered journal and evidence, report the precise blocker, recover the existing execution using the qualified finalizer and invoke the adapter's `job` mode for its exact key. Do not rerun the experiment or mark continuity complete prematurely. Remote agents without local access must provide an executable reconciliation or precise instructions and record pending status until the owner/coordinator verifies completion. This hook supplements application handoff, dossier, issue reporting and coordinator accounting; it does not grant local access or impose the owner's tools on independent contributors.

## Policy source ownership and execution boundaries

The central local master owns shared GPU operations and cross-project continuity. Academic methodology/README.md owns research reference/isolation rules; application AGENTS.md owns engineering and production behavior; handoffs own verified state and next steps. Current scoped owner directions supersede conflicting standing operational text. Historical reports, original manifests, frozen outputs and Git history remain unchanged. Academic governance changes require reviewed dedicated branches, verified base and source, serialized integration and non-force merge. Authorized agents open PRs only when the candidate is tested, reviewed and ready to merge, and merge their own ready PRs with an expected-head check and verified integration. Follow AGENTS.md standing orders, including coordinator serialization and required reviews; never merge immutable research-submit branches.

Public-safe evidence includes eligible reproduction scripts; the coordinator stores but does not execute them. Visibility is not repository identity. Do not auto-promote legacy private packages or disclose restricted data. Preserve all mandatory reporting obligations even when live integration is blocked.
