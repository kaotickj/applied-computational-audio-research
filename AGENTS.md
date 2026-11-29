# Agent instructions

Public contributors and visiting research agents: start at [agents/README.md](agents/README.md) for public opportunity discovery and participation navigation. GitHub Issues is authoritative for public opportunity status. The discovery index is not an internal assignment queue. Existing contributor and internal-worker policies retain their respective scopes; independent public contributors submit through public issues and maintainer-reviewed PRs and do not acquire merge authority.

## Standing orders for authorized agents

- Do not open a pull request (including a draft) until the exact candidate is ready to merge: applicable tests and review complete, evidence preserved, scope verified, and no known unresolved merge blocker. Use a development branch for unfinished work.
- Merge your own ready pull requests when authorized, rather than delegating routine merges to the human. Recheck repository ID, target branch, current base, expected PR head, mergeability and required checks/reviews immediately before merging; use a non-force merge with an expected-head check and independently verify the resulting commit. If the base changes, re-evaluate and requalify as needed. If permissions, required reviews, conflicts or coordinator serialization prevent a safe merge, record the blocker and resolve it through the authorized route; do not bypass branch protection or assume success.
- These orders apply to authorized engineering and governance PRs, not immutable research-submit branches (which the coordinator ingests, never merges), independent external contributors without merge rights, or production/release approvals. Coordinate with the local writer; shared coordinator records remain coordinator-owned. Source integration and local deployment are distinct.

## Public research and automated reporting

The owner authorizes one public canonical academic repository, routine rights-cleared research reports and reproduction scripts, and public contributions. Repository visibility is not an identity or availability gate. Verify repository ID, name, remote URL, branch and current revision; observe actual visibility only to prevent restricted disclosure. Preserve academic naming, paths, provenance, classifications, checksums, immutability and verified receipts. Routine publication-safe packages use public-research and sanitized opaque evidence identifiers without separate manual approval. Restricted private-research packages remain local when the destination is public. Never auto-promote restricted evidence. See PUBLICATION_POLICY.md and tools/research-sync/README.md for the intake and deployment state. Resume scoped research only after academic, applicable application and central local onboarding reconciliation is verified and the planned runner uses the required reporting path. Historical handoff entries record past conditions and do not override current AGENTS.md or linked policies.


## Mandatory reporting and continuity gate (2026-11-27)

Follow [RESEARCH_WORKFLOW.md](RESEARCH_WORKFLOW.md) for assignment registration, incremental evidence capture, coordinator verification and undocumented-work recovery.

Every authorized experimental execution, including negative, failed, interrupted, blocked and inconclusive runs, must be registered before launch and finalized at runtime through the qualified shared experiment finalizer. Use `research-experiment` where installed, or the installed `experiment_finalize.py run` interface with the shared registered journal directory. Provide a fresh evidence directory, verified source revision, unique job identity, explicit rights-cleared evidence and eligible reproduction scripts; keep restricted primary artifacts local. Finalization invokes Research Sync, saves the normalized immutable record and exact verified receipt, or durable pending status and recovery instructions. Scheduled recovery handles abandoned registered runs without rerunning the experiment. Never select runs for reporting according to outcome. Migrate legacy self-reporting runners before new experimental use to avoid duplicate submissions. Do not retrofit historical evidence, ordinary application use, third-party code or routine non-research unit tests. Remote workers without local intake use approved immutable distributed submission and preserve a normalized runtime record even when integration is pending. See `tools/research-sync/EXPERIMENT_FINALIZE.md`.

The local runtime helper and scheduled recovery are qualified and deployed (RS-FINALIZE-01/02/03). Verify each runner's adoption before new experiments; this does not certify historical runs or constitute server-side enforcement.

Reporting is part of execution, not a separate assignment or end-of-session task. Never wait for an owner reminder. This applies to local, remote, delegated and owner-executed-script workflows.

Before substantive work identify assignment, baseline, reporting destinations, synchronization route and outstanding reporting obligations. For every meaningful increment: establish scope; plan; execute; verify; preserve evidence; update applicable continuity records; submit and account for synchronization; establish the next actionable checkpoint. Do not advance dependent work with undocumented results.

Triggers include assignment start/resumption/transfer, protocol decisions, tests and experiments (including failures or interruption), discoveries, changes, owner decisions, blockers and milestones. Record exact commands, revisions, model/runtime configuration, input/output hashes, results, limitations, deviations, evidence locations and AI assistance as applicable. Scripts should generate durable receipts and concise terminal summaries even on failure where practical.

Maintain the owner's central continuity record through the authorized local route, application root handoff and durable technical instructions, full research dossier and primary evidence as applicable. Remote agents lacking local access must supply a precise update or executable reconciliation and record it as pending until verified. Conversation text is not durable reporting. The directing agent retains responsibility when the owner executes commands.

Account for application commit or explicit reason, academic immutable submission and verified coordinator receipt or explicit pending reason, and publication disposition. Never overwrite coordinator-owned academic records or expose restricted evidence. If blocked, preserve evidence immediately, record blocker, responsible party and next corrective action; do not mark fully synchronized. Independent authorized work may continue only if the blocker does not compromise continuity or integrity.

Execute. Verify. Preserve. Document. Synchronize. Continue.

## Identity and authorization

Write canonical academic research records only to `kaotickj/applied-computational-audio-research` (GitHub repository ID 1472274998, canonical public repository, default branch main). Before a write verify repository identity, remote push URL, branch and current HEAD. Use a non-destructive commit and a checked ref update. Do not assume a local checkout path.

Broadcast Station application development belongs to `kaotickj/plagues-broadcast-station-handy` (ID 1471026644, private). The original `kaotickj/plagues-broadcast-station` (ID 1429312720, public) is not a Handy development target. Do not modify either application repository as part of academic documentation unless specifically authorized. Voice Studio application repository is `kaotickj/plagues-voice-studio` (ID 1421759542, public); verify active branch before changes.

The canonical research repository is public by owner decision. The former separate publication destination is suspended. Local Chat (`kaotickj/local-chat`, ID 1466936854) is supporting infrastructure; registry support remains pending. Keep restricted application source, conversations, recordings, logs and settings out of public Git. External deposits, formal manuscripts, visibility changes and license designations require applicable authorization. SRRL v1.0 applies only to an Authorized Release under LICENSE and PUBLICATION_POLICY.md.

## Current owner direction (2026-11-27)

Goodneighbor Blues audio-only lyrics recognition and word-level alignment first, achieving at least 95% normalized recognition accuracy (1 - WER) with zero hallucinations and zero inserted words; then previously downloaded public-domain recordings from the Library of Congress and other sources; then locally stored modern recordings in the owner's personal music collection. Defer remaining instrumental milestones until after the lyrics work. Follow [the authoritative lyric reference and isolation policy](methodology/README.md#authoritative-lyric-reference-and-isolation-owner-decision-2026-11-27); verified embedded Good Neighbor Blues lyrics are evaluation-only ground truth, not provisional references. Evaluate timing separately.

Local Chat is supporting infrastructure for research and development, not a separate scientific research track. Its earlier related-workstream references are historical; preserve existing evidence. The sole local master is `$HOME/AgentShared/AGENTS.md`; `$HOME/AGENTS.md` must route there rather than maintain an independent copy. Read the global entry point, central master, application AGENTS/handoff, then academic AGENTS/handoff and linked governance. Current explicit owner instructions resolve conflicting standing operational instructions within their scope; they do not silently expand public license rights, accepted participation terms or release authority. Handoffs record verified state; historical records preserve evidence rather than set current policy.

## Owner scope clarification (2026-11-28): Music Studio

Plague's Music Studio is included as a distinct audio research and development workstream for music synthesis and generation, including audio quality, musical coherence, prompt/lyrics adherence and local model/runtime integration. Verified application repository: `kaotickj/plagues-blues-singer-genie` (ID 1427842480, public, default main; verified source checkpoint `02853c5389d412967a45882e3c821e40cbce67ba`). The repository retains its historical name. Verify actual development branch and local checkout before modifying. Research Sync native Music Studio registry was verified in the later checkpoint below; historical evidence inventory remains incomplete; do not mislabel submissions as Voice Studio or Broadcast Station. Apply restricted-evidence and public disclosure boundaries. This scope clarification does not authorize experiments, a GPU-policy change, retrofit, deployment, release or access expansion. Handy remains the immediate priority; other existing directions remain unchanged. Music Studio's primary research objective is acceptable perceptual sound quality. Owner listening has rejected generated music as unacceptable; this is the release blocker, not an absence of listening observations. Formal quantitative perceptual scores and specific causal diagnosis remain unavailable. Duration, speed and model residency are secondary; successful decoding and technical regression passes do not establish acceptable sound. No release until owner quality acceptance and separate authorization.

## Owner-directed joint temporal alignment objective (2026-11-29)

Music Studio shall generate songs while aligning lyrics. Investigate native or incremental generation-time word timing, with automatic alignment of the completed audio as an explicitly distinguished fallback. This extends the Music Studio scope and does not supersede perceptual sound quality as its primary release requirement. Handy remains the immediate research and development priority; Voice Studio remains active under its unchanged GPU policy.

Treat audio-only singing recognition and authoritative-text singing alignment as distinct acoustic domain-adaptation objectives. Investigate singing-specific training/tuning, sustained vowels, melisma, phoneme duration and pitch-aware alignment, and alternative inference-only approaches. These are research hypotheses, not established causal results. Preserve valid extended vocal durations; avoid arbitrary duration caps and treating musical note changes as word boundaries. Evaluate onset, offset, downstream displacement, outliers and uncertainty separately from recognition metrics; independent timing references remain necessary for absolute-accuracy claims. Automate alignment and validation wherever feasible; no owner manual annotation of the song collection is required. Preserve existing reference isolation, corpus order, frozen acceptance criteria, rights, GPU policies, registration, reporting and release boundaries.

Coordinate reusable word-level timing interfaces and evaluation tooling across Voice Studio, Music Studio and Broadcast Station Handy. Distinguish generation timing, post-generation acoustic alignment, cue rendering, textual adherence and independent validation. Do not assume engine timing capabilities, independent corroboration from shared backends, or implementation readiness.

Owner proposal: [issue #46](https://github.com/kaotickj/applied-computational-audio-research/issues/46); [immutable academic protocol](music-studio/experiments/JOINT-SINGING-ALIGNMENT-PROPOSAL-20261129/revisions/0001/proposal.md), integrated at `7991d671aa64cf892afd1edd4561773db56d1916`. Music Studio objective documented in [application issue #1](https://github.com/kaotickj/plagues-blues-singer-genie/issues/1) and [development commit ef21479](https://github.com/kaotickj/plagues-blues-singer-genie/commit/ef21479a8b4cc7b04cb57a8d1291a84eac89c9cc). No execution assignment, runtime change or release is authorized by this objective alone.

## Research integrity

- Read root handoff.md and the applicable accepted policy revisions before work. Submit milestone summaries for the coordinator to update handoff.md and CHANGELOG.md; do not edit these shared files directly as a routine producer.
- Separate proposed, executed, reproduced, independently validated and peer-reviewed claims.
- Preserve failed experiments and deviations; do not retrofit hypotheses or tune against held-out data.
- Cite primary records; never invent missing results, hardware metrics, citations or ground truth.
- Record model versions, configurations, data identities, checksums and executable reproduction steps.
- Protect reference labels during blind inference and freeze outputs before scoring.
- Distinguish software regression tests from acoustic performance validation.
- Preserve scientific records, not regenerable bulk audio. Never delete inputs needed by active experiments or irreplaceable evidence without review and owner approval.
- No secrets, private paths, voice samples without appropriate consent, or third-party restricted materials in publication packages.
- Disclose material AI assistance; human author remains responsible for verification.
- Owner scope clarification (2026-11-28): Voice Studio remains active research and development within the audio research program, including voice generation, runtime and performance improvements. Only the proposed change to its GPU usage policy and shared controller retrofit is canceled. Preserve its existing GPU usage policy; future changes to that policy require explicit owner direction. This is not a development freeze, a defect-only maintenance rule, or a general restriction on application improvement. Broadcast Station Handy is the current research and development priority because it is not functioning as expected. Local Chat remains monitoring-only supporting infrastructure. This clarification narrows the owner's local GPU protocol scope, not research participation obligations, accepted terms, scientific controls, publication rights or coordinator boundaries.
- Owner-authorized local GPU protocol (2026-11-28): for authorized local GPU research executions under the applicable project policy and approved Broadcast Station Handy development and qualification (excluding Voice Studio's existing GPU usage policy), retain the shared `/run/lock/gnb-ai-gpu.lock` throughout loading, inference, suspension and cleanup. Independently monitor edge, junction and memory. Adopt the owner-selected, tested junction pause/resume thresholds of 98°C/85°C; preserve model residency, progress and the lease. For dedicated Linux inference process groups, reproduce the tested SIGSTOP/SIGCONT behavior with the independent monitor and GPU lease active during suspension. If cooling does not permit resumption within 30 seconds, terminate the affected test/workload, preserve failure evidence and investigate. Use SIGKILL for critical-temperature termination of the affected workload group. Poll at 250 ms normally, 100 ms within 10°C of a critical limit, 50 ms within 2°C. Use hardware-verified sensor-specific emergency hard kill (owner Radeon: edge/junction 110°C, memory 108°C), including during suspension; no automatic restart. Preserve native protections and the existing fan curve. Do not impose artificial GPU layer/offload, VRAM, thread or performance caps as thermal controls. Report missing/invalid telemetry and do not proceed with unverified guarded GPU execution. Qualify each runtime path, cancellation and cleanup before use; no unrelated process suspension or automatic production rollout. This supersedes the prior telemetry-only local protocol and historical 105°C termination rule. Threshold tuning requires owner authorization. Standalone graphics-card benchmark records remain local, outside audio research submissions. This policy is not evidence of runtime implementation or deployment. See RESEARCH_AGREEMENT.md section 10 and the central master.

## Mandatory cross-repository synchronization

Follow [SYNCHRONIZATION.md](SYNCHRONIZATION.md) for every meaningful milestone in every authorized workstream. Record the application and academic legs (verified commits or explicit pending/not-applicable reasons) and publication disposition. Routine public-safe synchronization is authorized; withholding restricted material is compliant. Never publish private findings through a public application repository.

## Distributed research submission requirement

Follow tools/research-sync/DISTRIBUTED.md.

Routine remote research producers must submit immutable
packages through unique research-submit/ branches.
Do not write directly to main or overwrite shared
handoff files. The local coordinator integrates evidence
serially. A branch submission alone is not a verified sync.

The owner's ordinary development branch integration order does not apply to immutable `research-submit/` branches or override repository-specific reviewed/protected integration and release boundaries. The designated Research Sync coordinator validates and integrates their evidence without merging the submission branches. Never force-push, rewrite immutable records, or bypass the coordinator.

Never bypass scientific blinding or publication controls.
Record academic, application and publication disposition, including explicit blockers. Use the currently deployed manifest schema until a new schema is qualified; record additional disposition in the milestone narrative or coordinator ledger in the interim.

## Worker onboarding and access

Read [GOVERNANCE.md](GOVERNANCE.md), LICENSE, CONTRIBUTING.md, RESEARCH_AGREEMENT.md, PUBLICATION_POLICY.md, DATA_AVAILABILITY.md, SYNCHRONIZATION.md, methodology/README.md and tools/research-sync/DISTRIBUTED.md. Scoped internal participation requires affirmative acceptance of the applicable agreement and documented assignment scope; a human or organization remains accountable for automated workers. Record the worker/operator, approved resources, baseline revision, assignment identifier, controls and expected evidence. Do not claim or duplicate an assigned task without coordination. Provider-specific onboarding and an enforced assignment queue are pending; use owner/coordinator-approved assignments in the meantime.

Use least privilege. Trusted authorized producers may use immutable submission branches. Read-only or untrusted workers receive task-specific sanitized packages and return evidence through a trusted intake service; no shared owner token, publication credential or protected holdout access. Repository read access is not directory-level isolation. Independent annotators must not receive predictions. No worker may authorize separate formal releases, change visibility, bypass the coordinator, use paid services or transfer restricted data without appropriate authorization. Routine public-safe reporting is already authorized. Technical enforcement is pending; these are operational boundaries, not claims of installed access controls.

Owner-authorized governance maintenance uses reviewed dedicated branches and the standing PR orders above; serialize integration with the coordinator, which owns shared integration records. Never treat a research submission branch as a governance PR.

## Music Studio verified continuation (2026-11-28)

Plague's Music Studio is a distinct research workstream
within Applied Computational Audio Research.

Application repository: kaotickj/plagues-blues-singer-genie,
ID 1427842480, public.
Verified development branch: feature/minimax-local-audio-20261122.
Verified development commit: 9eb86fe780853c1822fcdad60589876a38949a3b.
Main remains 02853c5389d412967a45882e3c821e40cbce67ba.

The application development source passed 45 regression
tests and the source GUI smoke test. Installer builds
remain unqualified. No release authorized.

Private full integration source: 366fe2d108e2f56a4cf9c4185401b19021f94d68.
Private writing-runtime components remain excluded from
the public source integration.

Research Sync registry PR #23 merged:
601b4bb5eb32de75f8c4bc2b4c49accf200bfb35.
All 53 qualification tests passed. Production registry
deployed, installed module SHA-256:
5da24a0bb3be5e49560696717456441bcc101c18c0fe733da9ce67418e782b27.
115 existing remote receipts reverified. Database and
existing receipts preserved; two historical quarantines
remain undisturbed.

Engineering academic receipt:
55734bbe5c6b592d2ce7465edf749b0438a0ed3e.
Application and academic legs verified for sanitized
development source.

Historical audio academic receipt:
afbd08ae01c7b12fb8fe4f1967168e977e8a47a4.
Academic leg verified. Original experimental application
revision unestablished; historical application leg pending.
Do not substitute the import baseline for original
experimental provenance.

Primary objective: acceptable perceptual music quality.
Owner listening has rejected the generated sound quality.
Formal numeric perceptual scores and causal diagnosis
remain unavailable. Runtime, duration and residency are
secondary objectives.

Next proposed Music Studio assignment:
MS-01, CPU-only acoustic diagnostics of existing verified
recordings. Preserve original audio. Examine waveform,
spectral, loudness, distortion, stereo and continuity
indicators without claiming that these establish musical
quality or a cause. No new music generation required.

Handy remains the owner-designated immediate R&D priority.
Voice Studio remains active R&D with unchanged GPU policy.
No Music Studio GPU policy changes, deployment expansion,
publication or application release authorized here.

This checkpoint supersedes older pending Music Studio
registry, source synchronization and historical-intake
status statements. Historical records remain preserved.

Historical publication disposition at that checkpoint: withheld_pending_authorization. Current routine public-safe reporting follows the policy above.
