# Governance and operational authority

Owner-authorized reconciliation of approved policies (2026-11-26). This document describes authority and operational boundaries; it grants no repository access, publication rights or new license permissions.

## Authority and applicability

- LICENSE (SRRL v1.0): applies to expressly designated Authorized Releases, not the entire repository or independent activities permitted by law.
- RESEARCH_AGREEMENT.md: additional duties for authorized participants after affirmative acceptance. Record identity, scope, version, policy revisions, date and operator accountability. Material new obligations require appropriate notice and acceptance; no retroactive impairment of public rights.
- CONTRIBUTING.md, PUBLICATION_POLICY.md, DATA_AVAILABILITY.md: scientific integrity, disclosure, contributor rights and evidence preservation within their applicable scope.
- AGENTS.md, SYNCHRONIZATION.md, methodology/README.md and tools/research-sync/DISTRIBUTED.md: internal operating and reporting procedures. tools/publication/README.md is historical, suspended infrastructure.
- handoff.md and CHANGELOG.md: coordinator-owned verified status/history. The roadmap (issue #3) tracks unfinished tasks, not permissions or deployment evidence.

Read applicable documents together; no operational document expands licensed rights, overrides third-party restrictions, bypasses applicable owner approval or retroactively changes accepted obligations. Resolve genuine conflicts with the owner and obtain acceptance as necessary; pause the disputed action rather than assume authority. Scientific evidence takes precedence over preferred outcomes.

## Repository roles and worker boundaries

The canonical academic repository is public; application repositories and restricted local evidence are distinct. Visibility is not an identity criterion. The former separate publication destination is suspended. See SYNCHRONIZATION.md for identities. Legacy Broadcast Station is not a Handy development target.

| Role | Authorized scope |
|---|---|
| Owner | Authorizes access, assignments/delegation, releases and visibility changes. |
| Coordinator | Serialized integration, receipts, handoff/changelog and authorized assignment coordination; no independent formal-release authority. |
| Trusted worker | Assigned investigations, scoped access, immutable research submissions; no direct main writes, publication credentials or unrestricted holdout access; authorized engineering/governance PR merges follow AGENTS.md. |
| Restricted/read-only worker | Sanitized task package and controlled return through trusted intake; no canonical write. |
| Independent annotator | Blinded inputs and labeling instructions only; no predictions before labels freeze. |
| Independent public researcher | Valid public SRRL permissions and reporting obligations, not internal participant duties absent separate acceptance. |

Automated workers are accountable through their human or organizational operators. Assign unique task identifiers, defined scope, baseline/protocol, expected evidence, resource permissions and ownership; coordinate claims to avoid duplication. Pending implementation: provider onboarding, claim/lease queue, scoped credential provisioning, trusted intake helper, Local Chat registry, server-side enforcement, branch retention and acceptance tests. Until qualified, use existing authorized manual coordination and immutable submission path. Repository read access is not path-scoped.

## Release boundary

Every meaningful milestone records application, academic and disclosure dispositions. Routine rights-cleared research and reproduction scripts may be synchronized publicly without per-report owner approval. Restricted materials remain outside public Git. External deposits, formal releases and license designations require applicable owner authorization. Distinguish public integration, formal publication, independent validation and production approval.

This reconciliation does not expand experimental scope, resource spending, restricted access or external transfer authority.

## Current architecture

One public canonical academic repository; the separate publication transfer mechanism remains suspended. Research Sync retains immutable intake and serialized integration.

## Worker onboarding and reporting accountability (2026-11-27)

Before execution, the assigning agent and worker must identify scope, baseline, applicable reporting destinations, synchronization route and outstanding reporting obligations. The executing or directing agent owns reporting even when execution is delegated to the owner or another worker. A milestone is not complete until evidence and documentation are preserved and all applicable synchronization legs are verified or explicitly accounted for as pending/not applicable. Never require an owner reminder. Follow the mandatory reporting gate in AGENTS.md; preserve coordinator ownership of academic integration. The qualified shared local finalizer and recovery timer implement this reporting obligation for adopted runners. Every authorized experiment must use runtime reporting regardless of outcome, with the distributed route for remote producers. This is an internal operating procedure, not new public participation terms or universal server-side enforcement.

## Standing orders for authorized agents

- Do not open a pull request (including a draft) until the exact candidate is ready to merge: applicable tests and review complete, evidence preserved, scope verified, and no known unresolved merge blocker. Use a development branch for unfinished work.
- Merge your own ready pull requests when authorized, rather than delegating routine merges to the human. Recheck repository ID, target branch, current base, expected PR head, mergeability and required checks/reviews immediately before merging; use a non-force merge with an expected-head check and independently verify the resulting commit. If the base changes, re-evaluate and requalify as needed. If permissions, required reviews, conflicts or coordinator serialization prevent a safe merge, record the blocker and resolve it through the authorized route; do not bypass branch protection or assume success.
- These orders apply to authorized engineering and governance PRs, not immutable research-submit branches (which the coordinator ingests, never merges), independent external contributors without merge rights, or production/release approvals. Coordinate with the local writer; shared coordinator records remain coordinator-owned. Source integration and local deployment are distinct.

## Research program scope

The program comprises three distinct research workstreams: Plague's Voice Studio (speech synthesis and voice transformation), Plague's Broadcast Station Handy Edition (music recognition, lyric recovery and timing), and Plague's Music Studio (music synthesis and generation, perceptual sound quality, musical coherence, prompt/lyric adherence and local model/runtime integration). Local Chat is supporting infrastructure, not a scientific workstream. Handy remains the current priority. Music Studio's primary acceptance objective is acceptable perceptual sound quality; technical execution, speed and duration are not substitutes. Scope inclusion does not authorize a new experiment, deployment, release, GPU-policy change or access expansion.
See [Music Studio](music-studio/README.md), AGENTS.md and SYNCHRONIZATION.md for verified identities and operational scope.
