# Applied Computational Audio Research

## Research Participation Agreement

### Version 1.0

## 1. Purpose

This Agreement establishes the conditions governing authorized participation in the Applied Computational Audio Research program.

It supplements the Scientific Research Reciprocity License (SRRL) and the project's established scientific, operational, privacy and publication policies.

The purpose of this Agreement is to ensure that research remains reproducible, accountable, independently verifiable and capable of continuation without reliance upon undocumented conversations or private execution history.

## 2. Parties and acceptance

The research program is administered by its principal researcher, Kaotick Jay, and authorized maintainers.

A Research Participant may be an individual, organization, authorized collaborator or human operator responsible for automated research agents.

Scoped internal participation requires affirmative acceptance of this Agreement through an approved mechanism. Ordinary public contributions or independent criticism do not require acceptance of internal participation terms. This clarification does not retroactively amend accepted obligations.

The acceptance record shall identify:

- Participant identity.
- Agreement version.
- Date of acceptance.
- Authorized research scope.
- Applicable policy revisions.
- Any additional confidentiality or access restrictions.

Automated agents operate under the authorization and responsibility of their human or organizational operators.

## 3. Governing project documents

Participants shall comply with the applicable accepted versions of:

- LICENSE
- CONTRIBUTING.md
- PUBLICATION_POLICY.md
- DATA_AVAILABILITY.md
- SYNCHRONIZATION.md
- AGENTS.md
- methodology/README.md
- tools/research-sync/DISTRIBUTED.md

The current handoff.md shall be consulted before beginning or continuing research.

The handoff serves as the authoritative continuation record, including current experimental status, blockers, constraints and outstanding work.

Material changes to participation obligations shall be communicated and accepted where necessary. Operational changes shall not unilaterally alter previously granted public license rights.

## 4. Authorized research scope

Research participation is limited to approved projects, repositories, datasets and resources.

The program comprises three distinct research workstreams: Plague's Voice Studio (speech synthesis and voice transformation), Plague's Broadcast Station Handy Edition (music recognition, lyric recovery and timing), and Plague's Music Studio (music synthesis and generation, perceptual sound quality, musical coherence, prompt/lyric adherence and local model/runtime integration). Local Chat is supporting infrastructure, not a scientific workstream. Handy remains the current priority. Music Studio's primary acceptance objective is acceptable perceptual sound quality; technical execution, speed and duration are not substitutes. Scope inclusion does not authorize a new experiment, deployment, release, GPU-policy change or access expansion.
This describes current program scope; it does not amend an individual participant's accepted assignment or grant new access.

Authorization to participate in one project does not automatically authorize access to or modification of another project.

Application repositories, academic records and restricted research resources shall remain distinct.

Participants shall verify repository identity, authorized branch and current revision before making changes. Visibility is not an identity requirement; observe it for restricted-data handling.

## 5. Mandatory milestone reporting

Every meaningful research milestone shall be recorded and submitted for integration into the academic research record.

This requirement applies to:

- Successful experiments.
- Failed experiments.
- Exploratory investigations.
- Blocked investigations.
- Reproductions.
- Negative findings.
- Methodological changes.
- Material implementation changes.
- Validation and regression testing.
- Corrections to earlier findings.

Participants shall not defer milestone reporting until publication, project completion or the general SRRL reporting deadline.

Every milestone shall preserve applicable protocols, commands, provenance, primary evidence, results, failures, deviations, limitations and continuation instructions.

## 6. Research synchronization

Participants shall follow SYNCHRONIZATION.md and the Distributed Research Sync protocol.

Authorized remote research producers shall submit immutable evidence packages through unique research-submit/ branches.

Such submissions shall include the required manifest, verified source revisions, experiment identifiers, evidence checksums, scientific status, privacy classification and application synchronization status.

Participants shall not:

- Directly modify main in violation of the single-writer policy.
- Overwrite or force-push immutable submission branches.
- Replace shared handoff files outside the authorized workflow.
- Invent source revisions or evidence hashes.
- Represent submission as verified integration without a corresponding receipt.

The designated integration coordinator is responsible for serialized integration and maintenance of shared academic records.

Application synchronization remains a separate completion requirement where applicable.

Incomplete synchronization shall be explicitly recorded as pending, with the reason and necessary continuation steps.

## 7. Independent validation and research blinding

Participants shall protect frozen validation protocols, independent reference labels and sealed predictions.

Protected holdout materials shall not be used for unauthorized development, threshold selection or tuning.

Participants shall not disclose protected predictions to independent annotators before reference labels have been finalized.

Protected validation evidence shall not be uploaded to ordinary research submission branches or other unauthorized destinations.

Suspected contamination shall be reported immediately.

Contaminated findings shall not be represented as independently validated results.

## 8. Acceptance criteria and regression prevention

Participants shall define applicable acceptance criteria before designated validation experiments.

Research improvements shall be evaluated against both intended benefits and possible regressions.

For automatic correction of inferred transcripts when authoritative lyrics are unavailable (not replacement or correction of authoritative lyrics):

**Aggregate accuracy improvements shall not justify newly introduced transcription errors.**

A candidate automatic correction mechanism must demonstrate zero verified newly introduced errors on its designated acceptance corpus before being considered for production integration.

Uncertain lexical corrections shall be withheld or flagged for further verification.

Failure to satisfy an acceptance criterion does not invalidate a properly documented experiment as a research contribution.

Development-corpus success alone shall not establish independent validation or production readiness.

## 9. Evidence preservation

Participants shall preserve evidence in accordance with DATA_AVAILABILITY.md.

Primary results, provenance, protocols, checksums, annotations, reproduction tools, failures and irreplaceable evidence shall be retained.

No evidence required by active experiments shall be deleted without appropriate authorization.

Regenerable bulk materials may be removed only after the necessary research records have been verified, retention requirements satisfied and cleanup approved.

The general minimum retention period in SRRL does not authorize deletion contrary to project-specific preservation requirements.

## 10. Execution and infrastructure safeguards

Participants shall comply with documented hardware, software, resource and execution safeguards.

Owner scope clarification (2026-11-28): Voice Studio remains active research and development within the audio research program, including voice generation, runtime and performance improvements. Only the proposed change to its GPU usage policy and shared controller retrofit is canceled. Preserve its existing GPU usage policy; future changes to that policy require explicit owner direction. This is not a development freeze, a defect-only maintenance rule, or a general restriction on application improvement. Broadcast Station Handy is the current research and development priority because it is not functioning as expected. Local Chat remains monitoring-only supporting infrastructure. This clarification narrows the owner's local GPU protocol scope, not research participation obligations, accepted terms, scientific controls, publication rights or coordinator boundaries.

**Owner-authorized local GPU protocol (2026-11-28):** for authorized local GPU research executions under the applicable project policy and approved Broadcast Station Handy development and qualification (excluding Voice Studio's existing GPU usage policy), retain the shared `/run/lock/gnb-ai-gpu.lock` throughout loading, inference, suspension and cleanup. Independently monitor edge, junction and memory. Adopt the owner-selected, tested junction pause/resume thresholds of 98°C/85°C; preserve model residency, progress and the lease. For dedicated Linux inference process groups, reproduce the tested SIGSTOP/SIGCONT behavior with the independent monitor and GPU lease active during suspension. If cooling does not permit resumption within 30 seconds, terminate the affected test/workload, preserve failure evidence and investigate. Use SIGKILL for critical-temperature termination of the affected workload group. Poll at 250 ms normally, 100 ms within 10°C of a critical limit, 50 ms within 2°C. Use hardware-verified sensor-specific emergency hard kill (owner Radeon: edge/junction 110°C, memory 108°C), including during suspension; no automatic restart. Preserve native protections and the existing fan curve. Do not impose artificial GPU layer/offload, VRAM, thread or performance caps as thermal controls. Report missing/invalid telemetry and do not proceed with unverified guarded GPU execution. Qualify each runtime path, cancellation and cleanup before use; no unrelated process suspension or automatic production rollout. This supersedes the prior telemetry-only local protocol and historical 105°C termination rule. Threshold tuning requires owner authorization. Standalone graphics-card benchmark records remain local, outside audio research submissions. This policy is not evidence of runtime implementation or deployment. The original default below is historical for this owner's local scope; other participation obligations are unchanged.

For the established local AMD research environment, unless an authorized revised protocol applies:

- Independently poll thermal sensors every 250 milliseconds.
- Pause qualifying GPU inference at or above 95°C.
- Resume only at or below 85°C.
- Terminate at or above 105°C or upon sensor failure.
- Respect applicable shared GPU locking requirements.
- Verify hardware and safeguards before inference.

Participants shall prefer appropriate local execution, lightweight repository operations and authorized automated workflows over unnecessary external services.

Paid services, external data transfers and resource-intensive workflows require appropriate authorization.

GitHub Actions shall not expose restricted evidence, protected validation materials or confidential research through logs, caches, artifacts or external integrations.

## 11. Confidentiality and publication

Routine rights-cleared reports and reproduction scripts are authorized for public academic synchronization without separate manual approval. Participation does not authorize disclosure of restricted research.

Participants shall not disclose unpublished project materials, restricted application code, protected validation records or confidential evidence without appropriate authorization.

Publication, licensing, repository visibility changes and external archive deposits shall comply with PUBLICATION_POLICY.md.

These restrictions do not prohibit legitimate independent research conducted solely under publicly granted SRRL permissions.

## 12. Attribution and contribution permissions

Participants retain ownership of their original contributions unless otherwise expressly agreed.

By submitting an original contribution for integration and accepting this Agreement, the Participant grants the research program a non-exclusive, worldwide, royalty-free license to preserve, reproduce, review, validate and incorporate the contribution into its authorized research record.

Public distribution of contributed materials remains subject to the Participant's expressly granted permissions, applicable publication approvals and third-party restrictions.

Where a contribution is expressly designated for public release under SRRL v1.0, the Participant authorizes distribution of that contribution under those terms.

Future relicensing under materially different terms requires additional authorization unless expressly granted.

Academic attribution and authorship shall follow CONTRIBUTING.md and applicable scholarly standards.

## 13. Artificial intelligence assistance

Material AI assistance shall be recorded in the relevant research reports.

Human participants remain responsible for verifying generated code, calculations, references, experimental claims and research interpretations.

Proposed experiments shall not be represented as executed.

Unverified observations shall not be represented as independently established findings.

Material AI-assisted corrections shall be documented in the research record.

## 14. Noncompliance and remediation

Material violations may result in restricted research access, suspension of collaboration privileges or termination of participation.

Where appropriate, participants shall receive notice and a reasonable opportunity to remedy violations.

Immediate protective measures may be taken where necessary to prevent disclosure, evidence contamination, unsafe execution or other substantial harm.

Termination of participation does not automatically revoke independently granted public licensing rights.

Good-faith scientific disagreement and unfavorable findings shall not constitute grounds for punitive action.

## 15. Continuation and policy maintenance

Participants shall preserve sufficient documentation for another authorized researcher to continue the work.

The academic and application handoffs shall remain distinct and synchronized where applicable.

No milestone shall be described as fully synchronized until the required records and receipts have been verified.

This Agreement may be revised with appropriate notice and acceptance.

---

**Acceptance record**

Participant:

Organization, if applicable:

Authorized research scope:

Agreement version:

Applicable policy revisions:

Acceptance date:

Signature or verified electronic acceptance:

Authorizing maintainer:

Additional restrictions or permissions:

## Standing orders for authorized agents

- Do not open a pull request (including a draft) until the exact candidate is ready to merge: applicable tests and review complete, evidence preserved, scope verified, and no known unresolved merge blocker. Use a development branch for unfinished work.
- Merge your own ready pull requests when authorized, rather than delegating routine merges to the human. Recheck repository ID, target branch, current base, expected PR head, mergeability and required checks/reviews immediately before merging; use a non-force merge with an expected-head check and independently verify the resulting commit. If the base changes, re-evaluate and requalify as needed. If permissions, required reviews, conflicts or coordinator serialization prevent a safe merge, record the blocker and resolve it through the authorized route; do not bypass branch protection or assume success.
- These orders apply to authorized engineering and governance PRs, not immutable research-submit branches (which the coordinator ingests, never merges), independent external contributors without merge rights, or production/release approvals. Coordinate with the local writer; shared coordinator records remain coordinator-owned. Source integration and local deployment are distinct.
