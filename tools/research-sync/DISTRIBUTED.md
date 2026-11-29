# Distributed Research Sync

## Architecture

Multiple independent research producers.
One authoritative integration coordinator.

The canonical academic repository is public by owner authorization:
kaotickj/applied-computational-audio-research
Repository ID: 1472274998.

## Mandatory submission protocol

Remote agents must not directly modify main.
Each submission uses a new branch:

    research-submit/<32 lowercase hexadecimal characters>

Create exactly one submission commit with a parent
that belongs to the history of main.

The commit may only add regular, non-executable files
beneath:

    submissions/<same identifier>/

This directory contains manifest.json and precisely
the evidence files identified by that manifest.

Use the existing Research Sync schema, including
source repository identity, verified source revision,
provenance, SHA-256 hashes, scientific status,
privacy classification and application-leg status.

Never invent a source revision.

Never upload credentials, restricted material,
protected blind predictions, unapproved labels,
bulk audio, model weights or generated caches.

Do not modify, force-push or reuse submission branches.

The owner's ordinary development branch integration order does not apply to immutable `research-submit/` branches or override repository-specific reviewed/protected integration and release boundaries. The designated Research Sync coordinator validates and integrates their evidence without merging the submission branches. Never force-push, rewrite immutable records, or bypass the coordinator.
Corrections require a new submission and, where
applicable, a new immutable experiment revision.

## Integration

The local coordinator fetches and validates submission
objects without checking out or merging their branches.

Validated packages enter the existing SQLite queue.
The existing transactional engine serializes integration.

Commands:

    research-sync poll
    research-sync run --remote
    research-sync remote-status

The original run command retains its local-only behavior.
Remote polling makes lightweight network requests.

A submission is not complete until its queue job has
a verified academic commit and receipt.

Application synchronization remains a separate mandatory completion criterion. Record the publication disposition under SYNCHRONIZATION.md in narrative evidence or the coordinator ledger until the schema extension is qualified. A withheld disposition is compliant; a public submission branch itself is a disclosure surface; curate evidence before uploading.

## Shared files

The coordinator owns integration-time changes to
handoff.md and the generated research index.

Agents submit milestone summaries inside their
evidence packages rather than editing shared files.

Authorized maintenance of the coordinator itself
requires the process lock, a clean checkout,
repository identity verification and a non-force push.

## Enforcement and limitations

The single-writer rule is currently an operational
policy, not a GitHub server-side permission guarantee.

Owner-level credentials can bypass the policy.
Never bypass it for routine research submissions.

The corrected source supports configurable polling batches (default 20) and has no global 1,000-branch ceiling. Historical deployment status does not establish installation of this revision.

Producers must be trusted collaborators. Validation
after upload cannot prevent disclosure that has already
occurred in a submission branch.

No paid API, AI inference, GPU or new runtime dependency
is required. Submission scripts are never executed.

## Qualification

2026-11-25:
31 original tests and 12 distributed tests passed.
See supplementary-material/distributed-research-sync-20261125.

The qualification above was followed by verified live deployment below; new extensions require their own qualification and deployment receipts.


## Deployment record

2026-11-25: Installed qualified coordinator and
verified live remote integration. Automatic remote
polling configured. The existing user timer remains
enabled and active.

See supplementary-material/distributed-research-sync-20261125/
deployment-receipt.json.

## Reconciliation and future worker extensions

Schema 1 remains supported; consult README.md for current source and deployment status. Record assignment ID, responsible human/operator, approved scope, source/protocol revision and expected evidence in the existing narrative where applicable; do not introduce mandatory schema fields until migration and regression tests pass. Local Chat registry support, automated claims/leases, worker submission helpers, receipt ingestion, server-enforced write isolation and branch retention remain pending. Do not represent them as available. Trusted producers only may create submission branches; read-only workers use owner/coordinator-approved sanitized packages and trusted intake. Never grant publication credentials to workers, upload sealed evidence or execute submission scripts. The coordinator retains integration authority and records all three dispositions; routine public-safe reports are already authorized; formal releases and external deposits require applicable owner authorization. Preserve existing receipts and ensure any schema migration reads legacy manifests without loss or duplication.

Governance changes are separate reviewed maintenance branches, not research-submit branches. Coordinator integration of shared handoff and changelog must use current main, process lock and a clean checkout; record exact verified merge receipts. See GOVERNANCE.md and tools/publication/README.md for publication boundaries.

## Former publication receipt intake

The separate publication-intake command and transfer workflow are suspended; historical qualification remains in Git history. The accounting command continues to report existing legs.

## Current architecture — 2026-11-29

The owner authorized a single public canonical academic repository on 2026-11-29. Separate publication transfer/receipt processes are suspended. Immutable coordinator intake remains the approved route. The corrected public-safe source is integrated; deployment and live verification remain pending.

## Producer reporting gate (2026-11-27)

Producers initiate evidence preservation and reporting after each meaningful increment, including failures and blocked work, without owner reminders. Record assignment identity, source revision, reproduction commands, results, limitations, evidence hashes and application/publication disposition using the deployed schema and narrative. Remote producers use immutable submission branches; authorized local intake uses the existing coordinator submit route. Verify the coordinator receipt before claiming academic integration. If integration or local access is unavailable, preserve evidence, record pending status, exact blocker and next action. The directing agent retains responsibility for owner-executed scripts. Do not advance dependent work with undocumented results. The qualified local finalizer registers and reports executions at runtime. Remote producers without access to local intake must use the existing distributed submission route, preserving a normalized runtime record for every outcome and a durable pending status if publication cannot complete. No new schema or direct main-write authority is introduced.

## Music Studio registry history (2026-11-28)

Owner-authorized governance PR #22 merged at `3a09f137ffb981200a3f956f3b7eed0313f0166a`. The additive source registry supports `music-studio`, repository ID 1427842480, exact public repository `kaotickj/plagues-blues-singer-genie`. Shared manifest validation applies to local and immutable remote intake. Schema, destination privacy, evidence allowlist, immutable revisions and existing receipts are unchanged. Source remote revision and any claimed verified application commit remain mandatory checks. The subsequent PR #23 and deployment verified native registration; see AGENTS.md for the receipt and status. No historical data was submitted by PR #22.

## Current producer and merge policy

Authorized agents open PRs only when the candidate is tested, reviewed and ready to merge, and merge their own ready PRs with an expected-head check and verified integration. Follow AGENTS.md standing orders, including coordinator serialization and required reviews; never merge immutable research-submit branches.
Routine rights-cleared schema-1 public-research packages require no per-report approval file. Use sanitized opaque evidence identifiers, academic path conventions, hashes and eligible reproduction scripts. Never execute submitted scripts. Keep restricted originals and private-research packages outside public Git. Visibility is not an identity gate. Retry and batch behavior are documented in README.md.
