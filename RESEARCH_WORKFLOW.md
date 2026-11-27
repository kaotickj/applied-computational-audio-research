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
