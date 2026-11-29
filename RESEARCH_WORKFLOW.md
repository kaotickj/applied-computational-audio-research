> **Owner decision, 2026-11-29: public canonical research.** The canonical repository is public by explicit owner authorization. The owner directs routine publication of disclosure-reviewed, rights-cleared scientific reports and welcomes independent public contributions via issues and pull requests. This decision supersedes conflicting private-destination and separate-publication architecture instructions below; those passages are historical, not operational authority. Every public branch, PR, issue and commit is a disclosure surface. Keep credentials, restricted recordings, personal paths, private application code, sealed validation evidence and materials without distribution rights outside public Git. Ordinary public contributors need not accept internal participation terms merely to contribute or criticize; scoped internal access and duties still require affirmative acceptance. Public visibility does not itself designate an SRRL Authorized Release, relicense historical materials, authorize external deposits or certify results. Preserve mandatory reporting, immutable evidence, coordinator-controlled integration and verified receipts. Until public-safe intake is qualified and deployed, retain reports locally and explicitly account for pending synchronization; do not bypass existing checks. See PUBLIC_RESEARCH_TRANSITION.md.

# Research workflow and reporting recovery

Owner-approved internal operating clarification, 2026-11-27. Read with AGENTS.md, GOVERNANCE.md, SYNCHRONIZATION.md and tools/research-sync/DISTRIBUTED.md. No new publication, deployment, spending or holdout authorization.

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

## Deferred infrastructure assignment
Extend Research Sync, not a separate utility: assignment registration, durable execution journals, bounded discovery in explicitly registered locations, comparison to existing receipts, missing-report detection, recovery package preparation and outstanding-obligation reporting. Start with read-only reconciliation; do not auto-upload discovered materials. Preserve existing immutable jobs, receipts, schema compatibility, privacy and coordinator locking. Test duplicates, interruptions, stale assignments, missing evidence, restricted materials and recovery. Routine reconciliation should require no GPU or AI inference. Technical enforcement is not yet implemented; manual procedure applies now. Keep this assignment separate from current Goodneighbor Blues research. Shared GPU lock reconciliation remains separately deferred.

Recover when possible. Repeat when necessary. Never fabricate.

## Mandatory end-of-run report attachment (owner decision, 2026-11-27)

Every research runner must include reporting in its execution/finalization path, not as a separate owner assignment. Initialize a durable assignment and execution receipt before running; preserve commands, exact source revision, model/runtime, hashes, outputs and diagnostics even on failure. Curate the compact private report (sufficient evidence for remote analysis, subject to rights/privacy review), update handoff and dossier, and prepare an immutable schema-1 package in a private directory. For an authorized local producer, invoke the existing commands from the runner:

```sh
research-sync submit "$PACKAGE"
research-sync run --remote
```

Capture both JSON results and errors beside the execution evidence. Match the exact job key; a verified receipt includes the academic commit and verified_at. If submit returns a duplicate with a verified receipt, reuse that receipt; if run returns an empty array because the timer processed the job, retrieve the exact receipt from the coordinator's private receipts directory (state_dir from its actual config; do not guess). For distributed submissions use research-sync remote-status and match job_key, queue_state=verified, queue_error=null, verified_commit, verified_at. Local submissions need not appear in remote-status. Preserve existing immutable receipts; never resubmit unchanged verified work, run all-job verification unnecessarily, read the database directly to mutate state, or use latest HEAD as a substitute for the target receipt. Validate the receipt identity, key, verified commit, and evidence hashes; remote agents independently verify the exact commit and retrieve the report there. Local intake has no separate submission-branch commit.

At the end of each run, print and save a compact report summary containing execution ID, execution result, evidence location, source/application commit IDs and status, research job key, submission commit if applicable, actual verified academic integration commit and timestamp, publication disposition, and any outstanding reporting obligation. If blocked, print the exact error and recovery action and mark pending rather than inventing a commit. Report failures too. Never rerun saved inference to repair a reporting failure. Keep restricted primary artifacts local, and never publish private evidence. Technical enforcement remains a future qualification task; this is a mandatory workflow using already deployed interfaces.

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
Publication: withheld_pending_authorization
Outstanding: <none or precise pending obligations>
```

## Policy source ownership and execution boundaries

The central local master owns shared GPU operations and cross-project continuity. Academic methodology/README.md owns research reference/isolation rules; application AGENTS.md owns engineering and production behavior; handoffs own verified state and next steps. Current scoped owner directions supersede conflicting standing operational text. Historical reports, original manifests, frozen outputs and Git history remain unchanged. Academic governance changes require reviewed dedicated branches and coordinator-controlled serialized integration under the existing process lock, a clean verified checkout and a non-force push. Ordinary branch integration orders never authorize merging immutable submissions or bypassing review/release boundaries.
