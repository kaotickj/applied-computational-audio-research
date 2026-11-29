> **Owner decision, 2026-11-29: public canonical research.** The canonical repository is public by explicit owner authorization. The owner directs routine publication of disclosure-reviewed, rights-cleared scientific reports and welcomes independent public contributions via issues and pull requests. This decision supersedes conflicting private-destination and separate-publication architecture instructions below; those passages are historical, not operational authority. Every public branch, PR, issue and commit is a disclosure surface. Keep credentials, restricted recordings, personal paths, private application code, sealed validation evidence and materials without distribution rights outside public Git. Ordinary public contributors need not accept internal participation terms merely to contribute or criticize; scoped internal access and duties still require affirmative acceptance. Public visibility does not itself designate an SRRL Authorized Release, relicense historical materials, authorize external deposits or certify results. Preserve mandatory reporting, immutable evidence, coordinator-controlled integration and verified receipts. Until public-safe intake is qualified and deployed, retain reports locally and explicitly account for pending synchronization; do not bypass existing checks. See PUBLIC_RESEARCH_TRANSITION.md.

# Distributed Research Sync

## Architecture

Multiple independent research producers.
One authoritative integration coordinator.

The academic repository remains private:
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

Application synchronization remains a separate mandatory completion criterion. Record the publication disposition under SYNCHRONIZATION.md in narrative evidence or the coordinator ledger until the schema extension is qualified. A withheld disposition is compliant; an immutable submission never triggers disclosure.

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

The coordinator accepts at most 20 new branches per
poll and blocks if more than 1000 matching branches exist.
A future retention policy is required before that limit.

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

The deployed schema and intake limits remain unchanged. Record assignment ID, responsible human/operator, approved scope, source/protocol revision and expected evidence in the existing narrative where applicable; do not introduce mandatory schema fields until migration and regression tests pass. Local Chat registry support, automated claims/leases, worker submission helpers, receipt ingestion, server-enforced write isolation and branch retention remain pending. Do not represent them as available. Trusted producers only may create submission branches; read-only workers use owner/coordinator-approved sanitized packages and trusted intake. Never grant publication credentials to workers, upload sealed evidence or execute submission scripts. The coordinator retains integration authority and records all three dispositions; the owner alone authorizes publication. Preserve existing receipts and ensure any schema migration reads legacy manifests without loss or duplication.

Governance changes are separate reviewed maintenance branches, not research-submit branches. Coordinator integration of shared handoff and changelog must use current main, process lock and a clean checkout; record exact verified merge receipts. See GOVERNANCE.md and tools/publication/README.md for publication boundaries.

## Receipt intake qualification — 2026-11-26

The explicit `publication-intake` command and `accounting` report add schema-2 publication-artifact archival and three-leg reporting without changing legacy submission requirements. This supersedes the earlier pending importer note for GitHub artifact intake only. Synthetic and dry-run receipts remain withheld for public-release accounting. No live receipt has yet been supplied; owner approval/dispatch and credential isolation remain pending. See README.md and the current root handoff for test/deployment receipts.

## Architecture decision — 2026-11-26

The owner directed a single public canonical academic repository after a disclosure audit and policy reconciliation. Separate publication transfer/receipt processes are suspended. Existing private coordinator intake and verified immutable research submissions remain operational. Earlier separate-destination instructions above are historical and must not be used as current release authority.

## Producer reporting gate (2026-11-27)

Producers initiate evidence preservation and reporting after each meaningful increment, including failures and blocked work, without owner reminders. Record assignment identity, source revision, reproduction commands, results, limitations, evidence hashes and application/publication disposition using the deployed schema and narrative. Remote producers use immutable submission branches; authorized local intake uses the existing coordinator submit route. Verify the coordinator receipt before claiming academic integration. If integration or local access is unavailable, preserve evidence, record pending status, exact blocker and next action. The directing agent retains responsibility for owner-executed scripts. Do not advance dependent work with undocumented results. No new schema, enforcement, or direct main-write authority is introduced.

## Music Studio registry candidate (2026-11-28)

Owner-authorized governance PR #22 merged at `3a09f137ffb981200a3f956f3b7eed0313f0166a`. The additive source registry supports `music-studio`, repository ID 1427842480, exact public repository `kaotickj/plagues-blues-singer-genie`. Shared manifest validation applies to local and immutable remote intake. Schema, destination privacy, evidence allowlist, immutable revisions and existing receipts are unchanged. Source remote revision and any claimed verified application commit remain mandatory checks. This candidate requires offline tests and separate coordinator-locked deployment/verification before native intake is available. No historical data submitted by this change.
