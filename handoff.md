# Research program handoff

## Current orientation and public discovery checkpoint (2026-11-29)

- **Identity:** Kaotick Jay, principal researcher. The canonical academic repository is [applied-computational-audio-research](https://github.com/kaotickj/applied-computational-audio-research), ID 1472274998, public, main. The former separate publication destination and transfer mechanism are suspended. Follow [AGENTS.md](AGENTS.md), [GOVERNANCE.md](GOVERNANCE.md), [PUBLIC_RESEARCH_TRANSITION.md](PUBLIC_RESEARCH_TRANSITION.md), [SYNCHRONIZATION.md](SYNCHRONIZATION.md) and [PUBLICATION_POLICY.md](PUBLICATION_POLICY.md). Routine rights-cleared reports and reproduction scripts may be synchronized publicly; separate formal releases, external deposits and license designations retain their applicable gates. Public visibility is not a blanket license grant.
- **Scope:** Voice Studio (speech synthesis and voice transformation), Broadcast Station Handy Edition (lyric recognition, hallucination mitigation, instrumental discrimination and timing), Music Studio (music generation and perceptual quality). Local Chat is supporting infrastructure. Proposed outputs are a monograph and three focused papers, one per workstream, subject to evidence audit, independent validation, literature review and author approval. See [README.md](README.md) and the repository registry in SYNCHRONIZATION.md; verify application identity and active revision before work. Handy remains the immediate research priority.
- **Research controls:** Follow current [methodology](methodology/README.md), owner directions in AGENTS.md and the central local master, plus applicable application instructions. Historical GPU wording below that includes Voice Studio in the new shared guard is superseded by the current AGENTS.md clarification: Voice Studio retains its existing GPU policy. No resource policy, scientific acceptance threshold, frozen protocol or production gate is changed by this checkpoint.
- **Public participation:** [Agent discovery](agents/README.md), [opportunity index](agents/assignments.json), and [recruitment hub](https://github.com/kaotickj/applied-computational-audio-research/issues/36) are live. GitHub Issues is authoritative for public opportunity status. Independent contributors use their own rights-cleared resources and ordinary public issues/maintainer-reviewed PRs; no internal agreement or local reporting installation required. Authorized internal workers retain existing assignment, runtime finalization, Research Sync and continuity obligations. Public opportunities grant no internal access or merge authority.
- **Verified documentation integration:** [PR #44](https://github.com/kaotickj/applied-computational-audio-research/pull/44) merged at `5a636958ae0711de03d5f3ce37701a4eae09e9a0`; exact candidate tree `c4b37fec24a676e6d4b2dca5b26ceaec6aaf5f35` verified. Twelve discovery paths changed, including citation metadata and participation templates; twelve public research opportunities linked in issue #36. Concurrent scientific records preserved. Application leg not applicable (documentation only); public documentation integration verified; local coordinator checkout/receipt reconciliation must be verified separately. See [roadmap integration record](https://github.com/kaotickj/applied-computational-audio-research/issues/3#issuecomment-7256494856).
- **Scientific continuity:** The generated Research Sync block below is the coordinator's current immutable-submission pointer. At the verified documentation baseline the latest listed submission was `broadcast-station--GNB-TIMING-02--2`, with [index entry](research-sync-index/broadcast-station--GNB-TIMING-02--2.json) and [execution status](broadcast-station/experiments/GNB-TIMING-02/revisions/0002/status.json) present. Its scientific status is executed; its manifest records application handoff review pending. Local receipt verification and next experiment selection require the current coordinator and application records. This orientation does not assert scientific acceptance, a verified receipt, production readiness or a new experiment authorization.

## Prospective recognition policy reconciliation (2026-11-30)

Owner-directed correction: the current acceptance criteria for blind lyric recognition are at least 98% normalized accuracy (1 - WER), zero unsupported hallucinations and zero unsupported word insertions; the existing zero-insertion gate remains in force. Evaluate known-text temporal alignment separately under its registered methodology. Historical 95% criteria and results remain frozen and do not satisfy the new target merely by having passed their original criteria. See [AGENTS.md](AGENTS.md), [methodology](methodology/README.md), [original reconciliation request](https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7273712109) and [receipt supplement](https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7273777287). The coordinator-maintained Research Sync block and all historical checkpoints remain unchanged. No experimental methodology, corpus priority, reference isolation, licensing, resource policy or release gate is changed. AI assistance: ChatGPT.

## Historical checkpoints retained below

The original opening and all dated checkpoints below are preserved as historical evidence. References to private canonical visibility, separate publication credentials/transfers, two focused manuscripts, old GPU scope, earlier next steps and previous synchronization state describe their respective checkpoints, not current authority. The bounded Research Sync block remains coordinator-maintained and is not historical merely because it appears among these records. Use current policies, owner directions and verified records above and in the applicable application handoffs.

Updated 2026-11-27 (owner-directed lyrics sequence, GPU resource coordination and branch integration clarification; prior checkpoints retained below). This file is the authoritative research-program continuation record, not a substitute for the separate application handoffs.

## Identity and ownership

Principal researcher: Kaotick Jay. Research repository: https://github.com/kaotickj/applied-computational-audio-research (ID 1472274998, private, main). Keep private until explicit owner authorization. Read GOVERNANCE.md, AGENTS.md, SYNCHRONIZATION.md and PUBLICATION_POLICY.md before any changes; follow the accepted agreement and applicable policies. Separate publication destination: https://github.com/kaotickj/applied-computational-audio (ID 1472956382, main, private; no public launch authorization).

Broadcast Station source: https://github.com/kaotickj/plagues-broadcast-station-handy (ID 1471026644). Original public repository https://github.com/kaotickj/plagues-broadcast-station is prohibited for Handy development. A separate recovery integration was in progress; this research initialization does not change either application. Voice Studio source: https://github.com/kaotickj/plagues-voice-studio (ID 1421759542, public, default main); active development branch and local checkout need verification.

## Scope

Three established research tracks: speech synthesis and performance-preserving voice transformation (Voice Studio); music recognition, instrumental classification, hallucination mitigation and temporal alignment (Broadcast Station). The third track covers music generation, musical coherence and perceptual quality (Music Studio). Local Chat is supporting infrastructure, not a separate scientific research track; earlier scope descriptions are historical. Proposed outputs: academic monograph, two focused manuscripts, machine-readable supplemental evidence and reproduction tools. Publication requires explicit approval and verified evidence.

## Research priority and acceptance target (owner direction, 2026-11-27)

The owner rescinded the scientific-work pause. The Broadcast Station instrumental-versus-vocal detection result is satisfactory for the current direction; preserve its frozen protocols, results and outstanding validation tasks. Defer further instrumental milestone work, including independent holdout scoring and modern-music validation, and return to it after the lyrics objective below. This change of priority does not certify the instrumental feature for production or authorize publication.

The current recognition and reference policy is [methodology/README.md](methodology/README.md). Verified embedded Good Neighbor Blues lyrics are authoritative, evaluation-only ground truth after all candidates freeze. Recognition acceptance is normalized 1-WER >=0.95, zero insertions and zero unsupported hallucinations; report S/D/I separately. Temporal alignment is evaluated separately. No independent human transcription or acoustic verification of the authoritative lyrics is required.

Existing ordinary-English majority review (95.58% normalized accuracy, four unsupported insertions) and the one-song written-reference comparison (96.43%, one insertion) are development evidence, **not** satisfaction of the zero-insertion goal. Continue the research, application and private synchronization requirements in this handoff. Production and publication gates remain separate and closed.

### Goodneighbor Blues development checkpoint (2026-11-27)

Corpus order and evaluation isolation are maintained in methodology/README.md. Earlier provisional-reference and independent-performed-word requirements are superseded for the authoritative Good Neighbor Blues benchmark; preserved historical results are unchanged.

- Read-only local inventory found 339 MP3/WAV files in the Goodneighbor Blues music tree (199 MP3, 140 WAV), including alternate encodings and duplicates. Source MP3s in a selected title audit commonly carried lyric tags; no complete corpus-level tag or identity audit was claimed. The existing ordinary-English Experiment 26 source hashes matched nine local Payday Blues MP3s exactly. The checked local variants of several Fallout titles did not byte-match Experiment 26 input hashes; resolve source/input provenance before reusing those comparisons as a paired baseline.
- Existing historical development results, not new inference: nine ordinary-English majority-review recordings scored 95.58% normalized accuracy with four reference-relative insertions; the one-song written-reference comparison scored 96.43% with one insertion. Experiment 27 flagged 232 of 1,722 saved word timings, including 192 nonpositive durations, without independent word-boundary truth. Experiment 28 withheld independent end-to-end accuracy and hallucination claims. These results do not satisfy the new target.
- Owner-authorized local GPU protocol (2026-11-28): for GPU operations in research contributions, experiments and development of Broadcast Station Handy and Voice Studio, retain the shared `/run/lock/gnb-ai-gpu.lock` throughout loading, inference, suspension and cleanup. Independently monitor edge, junction and memory. Adopt the owner-selected, tested junction pause/resume thresholds of 98°C/85°C; preserve model residency, progress and the lease. For dedicated Linux inference process groups, reproduce the tested SIGSTOP/SIGCONT behavior with the independent monitor and GPU lease active during suspension. If cooling does not permit resumption within 30 seconds, terminate the affected test/workload, preserve failure evidence and investigate. Use SIGKILL for critical-temperature termination of the affected workload group. Poll at 250 ms normally, 100 ms within 10°C of a critical limit, 50 ms within 2°C. Use hardware-verified sensor-specific emergency hard kill (owner Radeon: edge/junction 110°C, memory 108°C), including during suspension; no automatic restart. Preserve native protections and the existing fan curve. Do not impose artificial GPU layer/offload, VRAM, thread or performance caps as thermal controls. Report missing/invalid telemetry and do not proceed with unverified guarded GPU execution. Qualify each runtime path, cancellation and cleanup before use; no unrelated process suspension or automatic production rollout. This supersedes the prior telemetry-only local protocol and historical 105°C termination rule. Threshold tuning requires owner authorization. Standalone graphics-card benchmark records remain local, outside audio research submissions. This policy is not evidence of runtime implementation or deployment. Historical Handy guard observations remain preserved; implementation and qualification pending.
- This checkpoint performed no new model inference, protected-holdout access, reference adjudication, code change, application installation or production activation. Academic leg: owner-authorized handoff maintenance; application leg: no application change; publication: withheld pending authorization. Local master AGENTS.md was updated and its correction verified at SHA-256 `1b95412bfa3de38cf440b28811e98b1c0f9ffaf45e1a865aa920202bda2ce6a0`.

**Current next step:** Experiment 1E remains unexecuted. The separate experiment worker stopped before reference access and scoring. Preserve 1A–1D frozen candidates; future authorized scoring must follow methodology/README.md, verify source/candidate identities, and retrieve the exact experiment receipt. This policy task runs no inference or Experiment 1E.

Latest verified scientific integration: `1f1ae95174ae07e78ff4190c281fa0e1729de8f0`, job `broadcast-station--GNB-EXPERIMENT-1D--1`, receipt timestamp `2026-11-27T17:59:40.995208+00:00`. Application handoff through 1D: `d8a3fc2a98afceaf1e7a03b52304ddf5f671b69b`. All six disagreement regions resolved by majority; accuracy remains unscored. Scientific source baseline and later handoff revisions remain distinct. The coordinator's immutable 1C/1D manifests retain their original pending application leg; later application handoffs provide subsequent accounting without rewriting manifests.


## Current research state

See broadcast-station/experiments/INITIAL_STATUS.md and voice-studio/experiments/INITIAL_STATUS.md. These are provisional historical summaries, not an import of primary experimental records.

Broadcast Station: local research dossier covers experiments 01–32; obtain the latest actual file and raw reports from the researcher. Prior reports indicate 32F and 32G3 complete on the development corpus. 32G4 protocol frozen; 200 new recordings acquired; 32G4B blind inference complete for all 200 recordings; independent labeling and scoring remain pending. Independent listening labels, final scoring and modern-music validation pending. Production gate remains closed. Do not tune against holdout or reveal predictions to independent labelers.

Voice Studio: earlier engine comparisons, Speak As listening evaluations, long-form reader and local acceleration engineering exist; primary records not yet audited. Do not turn anecdotal preferences into statistical results.

## Deferred program backlog (not the immediate execution queue)

1. Import the latest verified Broadcast Station dossier, experiment protocols, scripts and compact result reports; record provenance and hashes.
2. Recover Voice Studio research records, verify repository identity and catalogue experiments by evidence quality.
3. Complete frozen Broadcast Station holdout validation and modern-music testing; separate catalog scoring from independent human labels.
4. Establish literature review, statistical plan and ethics/disclosure records.
5. Draft manuscripts only against audited evidence, with transparent limitations.
6. Inventory generated audio and other bulk data; preserve necessary metadata, source IDs, checksums, exact acquisition/reproduction scripts and any irreplaceable evidence. Remove only approved disposable data after active experiments finish and record verification succeeds.

## Research environment (reported, verify before use)

Owner-authorized local GPU protocol (2026-11-28): for GPU operations in research contributions, experiments and development of Broadcast Station Handy and Voice Studio, retain the shared `/run/lock/gnb-ai-gpu.lock` throughout loading, inference, suspension and cleanup. Independently monitor edge, junction and memory. Adopt the owner-selected, tested junction pause/resume thresholds of 98°C/85°C; preserve model residency, progress and the lease. For dedicated Linux inference process groups, reproduce the tested SIGSTOP/SIGCONT behavior with the independent monitor and GPU lease active during suspension. If cooling does not permit resumption within 30 seconds, terminate the affected test/workload, preserve failure evidence and investigate. Use SIGKILL for critical-temperature termination of the affected workload group. Poll at 250 ms normally, 100 ms within 10°C of a critical limit, 50 ms within 2°C. Use hardware-verified sensor-specific emergency hard kill (owner Radeon: edge/junction 110°C, memory 108°C), including during suspension; no automatic restart. Preserve native protections and the existing fan curve. Do not impose artificial GPU layer/offload, VRAM, thread or performance caps as thermal controls. Report missing/invalid telemetry and do not proceed with unverified guarded GPU execution. Qualify each runtime path, cancellation and cleanup before use; no unrelated process suspension or automatic production rollout. This supersedes the prior telemetry-only local protocol and historical 105°C termination rule. Threshold tuning requires owner authorization. Standalone graphics-card benchmark records remain local, outside audio research submissions. This policy is not evidence of runtime implementation or deployment. Local environment: Debian 13, AMD Radeon RX 7600 XT, ROCm 7.1.

## Owner-directed continuity clarification (2026-11-27)

The owner's ordinary development branch integration order does not apply to immutable `research-submit/` branches or override repository-specific reviewed/protected integration and release boundaries. The designated Research Sync coordinator validates and integrates their evidence without merging the submission branches. Never force-push, rewrite immutable records, or bypass the coordinator.

The sole local master path is `/home/kaotickj/AgentShared/AGENTS.md`. The home entry point must route there. A complete replacement is delivered separately for owner installation; do not claim it installed until verified. The prior verified lyrics checkpoint was `2d631815dea01035ab68ecc61a0d843693dd3ac2`. This maintenance updates policy only; no local file edit, inference, application code change, production activation or publication is claimed. Application leg pending local worker reconciliation; publication withheld_pending_authorization.

## Maintenance

For every meaningful milestone, submit exact source references, status, commands, results, blockers, deviations and next actions; the designated coordinator maintains this file and CHANGELOG.md. Routine remote producers use immutable research-submit/ branches and never overwrite shared continuation records. Keep the working application handoffs distinct. No dependence on chat history should remain after the evidence migration. Do not claim records have been imported until they actually exist here.

## Standing synchronization requirement (2026-11-25)

Follow [SYNCHRONIZATION.md](SYNCHRONIZATION.md). Every meaningful authorized research milestone must account for the academic leg, applicable application leg and publication disposition. Record failures, evidence, exact revisions, receipts and pending/not-applicable reasons. Local Chat is in scope but native registry support remains pending. Default publication disposition is withheld_pending_authorization; private synchronization never authorizes release. No unpublished findings may be pushed to public Voice Studio. Historical imports are still pending. Application recovery branch heads were not modified when this policy was adopted, to avoid disrupting the ongoing local reconciliation.

## Research Sync implementation milestone — 2026-11-25

Service source and 31 synthetic acceptance tests added under `tools/research-sync/`. Initial test-environment failures and passing rerun logs retained in the task receipts. Deployment and historical imports are not yet certified by this commit. Desktop launcher and local evidence discovery are accessible; dirty Voice Studio worktrees and active Handy recovery remain untouched. Blind 32G4 labels and active holdout outputs are excluded from ingestion. No GPU experiments or cleanup performed.

<!-- research-sync:begin -->
## Plague’s Research Sync
Latest immutable submission: `voice-studio--ACAR-ASR-01-CAPTIONS-GPU-PILOT-CONT-SCORE--1`.
Machine-readable records: `research-sync-index/`. Remote receipts are maintained in the private local service state. Application-leg status is recorded separately in each manifest.
<!-- research-sync:end -->

## Durable execution checkpoint — 2026-11-25

40 research packages remotely verified at this checkpoint. See `supplementary-material/research-sync-checkpoint-20261125/` for receipts, 52-row Broadcast reconciliation, file inventories, test failures and passing tests, and exact resume instructions. Work remains in progress. Timer installed but not yet enabled. External mounted-backup discovery still running; protected 32G4 outputs/labels excluded. Application workflow branches verified; active integration remains pending. Speak As includes Chatterbox direct audio conversion, separately from Seed-VC and IndexTTS transcription/re-synthesis; selective historical source package prepared for next sync. Two original packages quarantined before publication after scope review found unrelated game-repair records; corrected immutable revision 2 imported. No source data removed, no inference launched, active worktrees preserved.

Requested funding configuration copied unchanged from Python-Music-Player `.github/FUNDING.yml`, source Git blob `360f7de2729665232bd9458affbeb474754400d6`, SHA-256 `49cc612f21ce9e3b44faafe886b71c57f8b58c8f1a75c3f22b664adf4f751614`.

## 32G4B blind inference completion — 2026-11-25

The uploaded blind-results JSON has been independently checked for raw SHA-256, exact 200-recording ID set and frozen-rule consistency. See [completion receipt](broadcast-station/results/32G4B/blind-inference-completion-receipt.json). This is a metadata-only academic sync; individual predictions and labels remain sealed until independent labels are frozen. No performance claim or production approval. The application handoff leg remains pending to preserve ongoing Handy recovery, and the local synchronization service must reconcile this direct GitHub commit on resume. Do not rerun inference merely to duplicate this result. Preserve the original file and verify its digest before scoring.

## Distributed Research Sync qualification

2026-11-25: Distributed remote intake and coordinator
CLI implemented in an isolated local workspace.
All 43 acceptance tests passed (31 original, 12 new).

Evidence: supplementary-material/distributed-research-sync-20261125.
Protocol: tools/research-sync/DISTRIBUTED.md.

Existing production state contained 42 verified jobs
and two quarantined jobs. No database replacement
or historical import repetition required.

Next: verify this commit, install the qualified program,
perform live remote submission tests, activate remote
polling and record deployment receipts.

Strict server-side single-writer permissions and
submission branch retention remain pending.


## Distributed Research Sync deployment

2026-11-25: Distributed coordinator installed and
live remote integration verified. All 43 isolated
acceptance tests passed. The synthetic submission
was integrated without merging its source branch.

Automatic remote polling configured through the
existing systemd user timer. Manual systemd service
execution verified successfully.

See supplementary-material/distributed-research-sync-20261125/
deployment-receipt.json for the complete deployment record.

Routine agents must use immutable research-submit/
branches. Server-enforced write permissions and branch
retention remain outstanding. The earlier historical
research recovery backlog is a separate assignment.

## Historical checkpoint archive

The dated entries below are preserved provenance, not current operating instructions. Their old next steps, provisional-reference requirements and thermal limits are superseded by the current sections above and AGENTS.md. Do not rerun completed work from an archived next-step sentence.

## Local Chat: historical related-workstream scope (2026-11-25; superseded 2026-11-27)

Current owner direction: Local Chat is supporting infrastructure, not a separate scientific research track. Preserve the following historical scope record; do not use it to authorize new work.

By owner direction, include Plague's Local Chat in the research scope for relevant speech-to-text and text-to-speech work. Source repository: https://github.com/kaotickj/local-chat (GitHub ID 1466936854, private, default main; inspected source checkpoint cf337127ec24de7c6232a2f8f3fedaa155de83aa). Keep the application and its source private; do not publish or mirror private implementation details, conversations, recordings, credentials, settings, logs or model assets.

Potential cross-project research: conversational ASR, TTS voice quality and prosody, Piper/Kokoro routing, sentence buffering and streaming synthesis latency, interruption/cancellation, hands-free turn-taking and acoustic feedback, separate runtime environments, and shared GPU contention. The inspected repository is a sanitized source-only checkpoint; its README explicitly excludes experimental Parakeet/transcription and newer hands-free feedback changes. Do not assume the checkpoint matches the currently installed application or claim acoustic results from source inspection or synthetic tests.

Next: inventory relevant Local Chat evidence and source revisions when authorized; distinguish measured experiments from engineering and subjective observations. Preserve only authorized sanitized findings in this private academic repository. The existing Research Sync project registry supports Broadcast Station and Voice Studio only; a separately qualified registry extension is needed before accepting native Local Chat experiment submissions. No Local Chat code, settings, runtime or installed application changes were requested or made. This is an owner-requested scope note, not an experimental result or publication authorization.

## Governance, selective publication and repository synchronization — verified 2026-11-26

Canonical private academic repository ID 1472274998, main; verified baseline 15b98f0d9c28b6eea679389f9c88a329f3312c0d. Separate publication destination ID 1472956382, main, private; verified HEAD 8f5f3573186728ccdba723acc0ecb691b5ea154e. Both remain private. Master implementation roadmap: https://github.com/kaotickj/applied-computational-audio-research/issues/3.

### Completed and independently checked on GitHub

- Contributor policy PR #1 merged. Owner approved SRRL v1.0, Research Participation Agreement and Publication Policy; PR #4 merge ae051ab63a2232d4dbf02569663555ae90bc546b. Initial destination staging commit 75c64de2d915dbe9fd2878a8172fbf392acf8a09.
- Original controlled publisher PR #2 merged at ef66c2160f333329af936cb62551a907debb7704; Actions run 45795383906 passed qualification; release skipped.
- Policy reconciliation PR #5 merged at 89ec2e57c523e9b6b6ae9c6e73da49700c8f0d8b; exact tree equality with reviewed branch head 9fd694e20bbac5f17ca3042a952b8d7d8ca11ac0 verified. Thirteen documentation changes integrated, including GOVERNANCE.md, worker boundaries, three-leg synchronization, evidence retention, zero-regression acceptance, Local Chat policy registration and release authorization requirements. LICENSE and RESEARCH_AGREEMENT.md unchanged.
- Owner-authorized private-to-private governance staging: destination commit 8f5f3573186728ccdba723acc0ecb691b5ea154e added CONTRIBUTING.md and updated PUBLICATION_POLICY.md. All four files verified against canonical main: LICENSE f0f7230133e5bcd09281fabc7de9df905b5593fe; RESEARCH_AGREEMENT.md 584be01314b7869f58ce6dfcf2d5a07973dc2f3b; PUBLICATION_POLICY.md 46027fa180a8ffee810ee51ea5aa725044f6e5e8; CONTRIBUTING.md d8a23361759230ccf339aeea470bc8a1d6363a37. Destination contains only these four governance files and README.md at verification. Description and 20 topics verified. Staging is not publication, license activation or automated transfer qualification. Some public-facing documents refer to private internal policies; clarify these before launch without exporting private operational records.
- Authorization-gate PR #6 merged at 15b98f0d9c28b6eea679389f9c88a329f3312c0d; reviewed head 25087e9795f4b483782ef9db4076e8f049209f1f. Actions run https://github.com/kaotickj/applied-computational-audio-research/actions/runs/45800858109 completed successfully: qualification success, release skipped. Merged tree matches tested tree exactly. No live transfer or credentials verified.

### Current operational requirements

Follow GOVERNANCE.md, SYNCHRONIZATION.md, tools/research-sync/DISTRIBUTED.md and tools/publication/README.md. Canonical academic and applicable application legs remain mandatory; record separate publication disposition. Default withheld_pending_authorization is compliant. Existing Research Sync intake schema remains unchanged; record publication disposition in narrative or coordinator ledger pending migration. Trusted producers submit immutable packages; restricted workers receive sanitized task packages through authorized intake. Git repository read permissions are not path-level isolation. Server-enforced isolation, worker onboarding and assignment coordination remain unimplemented.

Publisher transfer manifest schema 1 and separate authorization schema 1 bind exact earlier source commit, manifest SHA-256, later authorization commit and SHA-256, owner dispatch, file rights, documented audit, license scope, destination identity, visibility and expected HEAD. Structural checks do not establish truth of rights/consent/audit attestations. New schema-2 receipts distinguish dry runs and synthetic transfers from actual public release. Only the fixed harmless methodology/publication-qualification.md fixture can be transferred live in the qualification phase; existing nonidentical fixture must not be overwritten. Real private transfers and public releases blocked by the merged implementation. No separate visibility or public release authorization has been granted.

### Next actions and blockers (ordered infrastructure work)

1. Local coordinator: under its process lock, verify repository identity, remote push URL, clean checkout and current remote main; reconcile remote commits non-destructively before local integration; preserve any local unpushed evidence and report conflicts. Verify local systemd service/timer and queue/receipts independently; do not infer runtime state from GitHub. Prior verified deployment remains historical evidence, not a new runtime check. Read research-sync remote-status and compare the index/receipts; do not repeat already verified jobs. GitHub-side governance maintenance did not obtain the local coordinator lock.
2. Isolate publication credentials before configuration. No repository-wide secret exposed to untrusted worker workflows. Qualify owner-only trusted execution and destination-only Contents read/write access; do not share tokens in chat or commit credentials. Verify current source privacy and destination identity before any operation.
3. Prepare exact fixed synthetic fixture and manifest at a canonical source commit; separately prepare reviewed authorization record at later canonical commit. Owner manually dispatches credential-free dry run with source/authorization SHAs, both SHA-256 digests, release ID and expected destination HEAD; then separately authorize the private synthetic live test once credential isolation is verified. Archive verified schema-2 receipt before artifact expiry; inspect destination before retry after failure. No real release until a separately reviewed enablement change.
4. Qualify backward-compatible publication receipt ingestion and three-leg accounting, including negative tests, deduplication and recovery. Extend Local Chat registry only after qualification; do not mislabel its submissions. Implement worker assignments/claims, scoped access, trusted intake, server-side enforcement and branch retention; do not grant access without authorization.
5. Prepare public-facing README, citation, roadmap, methodology and collaboration guidance from approved materials; clarify internal-only links. Audit destination history, branches, issues, PRs, assets, logs and artifacts, rights, consent and license scope. Owner separately approves visibility and release. No findings disclosed or public launch authorized.

Scientific work continues independently of infrastructure: preserve 32G4B sealed predictions and independent label blinding, complete independent labeling and scoring under frozen protocol, do not tune against holdout, keep production gate closed. Preserve historical evidence and do not launch inference or delete data for this governance maintenance. AI-assisted documentation; no scientific claims changed.

## Local coordinator reconciliation and publication qualification — 2026-11-26

Owner-authorized Debian 13 maintenance, serialized under the installed coordinator process lock. Discovered the service, config, lock, SQLite database and checkout from the installed systemd unit/config; did not assume their location. Clean local main advanced non-destructively from 70ff090ed2066bb7ca01f4cedb5b3681b448e187 to verified remote 33faf575a9ab5a7506f9014d2e94858dab220dc3 (15 commits behind, zero unpushed commits). Both repository IDs, private visibility and canonical push URL verified.

- Queue: 74 verified jobs, two pre-existing quarantined jobs; 74 index entries. All verified receipt/index hashes and immutable file hashes checked against the checkout, receipt commits confirmed in remote main history. SQLite quick_check passed. No job rerun, database replacement, holdout access, new experiment or cleanup. Remote status: four submissions with verified queue jobs, no branch anomalies.
- Existing user timer remains enabled/active; normal remote polling after reconciliation and deployment returned success (exit 0). Program/database backup made under the existing private state directory before extension deployment. Installed module hashes, service status, reconciliation record and tests are archived in supplementary-material/publication-qualification-20261126/.
- Qualified and deployed explicit coordinator-only `publication-intake` and `accounting`: 57 Research Sync tests passed, including legacy regression and receipt provenance/deduplication/recovery checks. Publication tests: 41 passed. Legacy manifests/jobs unchanged; new receipt ledger is additive and created only on valid intake. All 76 jobs retain withheld_pending_authorization; applicable application blockers are preserved. Infrastructure application leg: not applicable, no application code changed.
- Receipt intake requires exact schema-2 fixed synthetic content, approved source/authorization bindings and ancestry, a successful owner-dispatched canonical GitHub workflow, exact artifact bytes and destination checks. It archives exact bytes privately, rejects conflicting runs and restores interrupted archives without rerunning jobs. No genuine schema-2 receipt is available: prior run 45800858109 was rechecked (qualification success, release skipped, zero artifacts). Offline fixture receipts are test evidence only and were not ingested as real receipts.
- Credential isolation is NOT provisioned or certified. Repository secret names and environments were empty at inspection. Same-user file permissions/keyrings cannot isolate a credential from desktop workers. Source workflow no longer references PUBLICATION_TOKEN and explicitly blocks publish=true until an owner-controlled execution boundary is independently qualified. No token requested, installed or exposed. See tools/publication/CREDENTIAL_ISOLATION.md for owner-only scope/setup and required access-denial verification. Do not spoof GitHub identity for local live execution.

### Exact prepared synthetic package (pending owner review)

Release: synthetic-qualification-20261126. Source commit: `2cce78cddaeb1b8451009502501ed449fe27d621`. Manifest SHA-256: `9c9d55e5b26d23ec2b4c15afb90fdd8ff30d3898934cfb9ebb111227532bdc60`. Separate later pending authorization commit: `215a168d0d71e8ad77f315aab114e25ae03c2b96`; authorization SHA-256: `fd3cc4b7a744b378b32d36c53a81205ad8023a7679367e8a9a9f4987f6d47185`. Expected destination main: `8f5f3573186728ccdba723acc0ecb691b5ea154e` (private, ID 1472956382). Only methodology/publication-qualification.md, exact SYNTHETIC_TEXT, SHA-256 f64ab38aecc3890f84ebc6637d1031ee1e629e2f2a5c14412567c2d1c636643a. Destination has no reserved fixture and remains unchanged.

Credential-free preflight against these exact committed objects passed content/hash checks and correctly reported `blocked: owner approval record missing`. This is **not** a successful owner-dispatched dry run and not a schema-2 publication receipt. The authorization decision and audit remain pending; no owner approval was manufactured. Owner review will produce a new later authorization commit/hash, followed by owner dispatch of the formal dry run. After separate isolated credential qualification, a separately authorized private synthetic live test remains required. Never overwrite a nonidentical destination fixture. Real publication and visibility changes remain disabled.

Next: owner-controlled isolated execution/credential setup and access-denial evidence; owner audit/approval of exact fixture and authorization record; formal credential-free dispatch; separately approved synthetic live transfer and genuine receipt archival. Current importer supports authenticated GitHub-artifact provenance only; any isolated local runner needs a separately reviewed dispatch/provenance adapter. Real release enablement remains separate. Roadmap: issue #3. AI-assisted engineering; scientific claims and production gate unchanged.

## Owner architecture decision and local infrastructure audit — 2026-11-26

The owner suspended separate publication infrastructure. The intended future is a single public canonical academic repository with controlled contributions and automated policy enforcement. This is direction for design, **not** authorization to change visibility. Both repositories were independently checked private at the start of this audit; canonical main was 412b6a26e963d80e06f3880306cd9028ca6ff0fa. The separate destination remains private and unchanged at 8f5f3573186728ccdba723acc0ecb691b5ea154e at last verification.

The session's local Research Sync reconciliation, 74 verified receipts/index entries, two pre-existing quarantined jobs, private evidence archive and read-only academic/application accounting are retained. No database replacement, verified job rerun, force push, scientific inference, protected holdout access, application test or cleanup. The installed coordinator and timer remain the authoritative private intake.

Separate-transfer workflow was removed from the active tree and the publisher entrypoint now fails closed. Session-created synthetic fixture, manifest, pending authorization, preflight and separate-destination receipt intake were removed from the active tree through ordinary commits; their historical commits and evidence remain available. No schema-2 receipt was ever ingested and no token was installed by this session. The isolated-runner plan and previous exact-input instructions are superseded. See supplementary-material/publication-qualification-20261126/ARCHITECTURE_INVENTORY.md for the exact inventory.

Existing governance and synchronization documents still contain separate-destination and three-leg wording. They are historical pending full owner-reviewed reconciliation; do not treat them as current release authority. Before any public launch, complete the comprehensive disclosure audit of current tree and history, branches, issues, PRs, logs/artifacts, submission objects, secrets, rights, consent, protected validation materials and private application content. Design and qualify public contribution controls, branch protections, automated policy checks, access boundaries and incident response. Update issue #3 and obtain separate owner approval before visibility change. Scientific research and application testing remain on standby. AI-assisted infrastructure audit; no scientific claims changed.

The temporary architecture notice in AGENTS.md, SYNCHRONIZATION.md and PUBLICATION_POLICY.md flags obsolete separate-destination directions without silently rewriting approved policy terms. Full replacement requires owner review after disclosure inventory.


## Disclosure audit and isolated sanitization checkpoint - 2026-11-26

**Gate at the 2026-11-26 checkpoint (superseded for scientific work on 2026-11-27):** research and application tests remained suspended. No public release, visibility change, production migration, history replacement or new inference was authorized at that checkpoint. Single canonical research repository remains the intended architecture; the former separate destination remains private and unchanged. This checkpoint supersedes earlier publication qualification directions. Academic leg: maintenance branch pending coordinator integration; application leg: not applicable (no application changes); publication disposition: withheld_pending_authorization.

### Verified audit baseline and reproducible local evidence

- Canonical private repository ID 1472274998, main at `3b06dcc66e04c834bd7160e95776dcc5a3f9f294` before this documentation branch. Operational coordinator checkout was reported clean at that HEAD. Last coordinator qualification: 74 verified jobs, two existing quarantined jobs, 44 passing Research Sync tests after separate-publication suspension. Do not infer current timer/database state from GitHub.
- Private local audit workspace: `$HOME/acar-sanitization-zAFvEZ/`. Unmodified detached remote mirror `full-remote.git`; original main-only rehearsal `candidate.git`; full rewritten candidate `full-sanitized.git`; restricted object list `restricted-blobs.txt`; reference snapshots `full-refs-before.txt`, `full-refs-cloned.txt`, `full-refs-after.txt`; commit mapping `full-sanitized.git/filter-repo/commit-map`; disclosure reports `disclosure-screening/{summary.json,findings.jsonl,skipped.json}`. Keep original mirrors, audit reports and archive private. They include sensitive material and must not be added to this repository. Archive supplied to the prior audit session: `acar.zip`. These locations are resume pointers, not publishable evidence.
- The remote mirror captured 11 branch heads and six server-managed pull-request heads (17 advertised refs at that checkpoint). It was disconnected using `git config --remove-section remote.origin` to preserve refs; ordinary remote removal had reduced the earlier rehearsal to one ref. No remote configured in either candidate. A later documentation branch/PR or other remote change requires a refreshed remote inventory and baseline before final remediation.
- Initial restricted artifact: non-scientific historical file-transfer metadata, containing an opaque completion token and associated download information. Git blob `b14c6bc5f31907a6a82222467d759ee10b405748`, evidence SHA-256 `2cc151966fe3ff2889534503e0d962ddda38b40abb46599758abc85f89ea6c58`, registered in `broadcast-station/experiments/HISTORICAL-RECOVERY-PART3/revisions/0001/manifest.json` and `research-sync-index/broadcast-station--HISTORICAL-RECOVERY-PART3--1.json`. Token validity not tested; do not access, print, transmit or test credentials. Exact-key scan of 5,998 original local blobs found the sensitive transfer keys in one blob. Other acquisition URL/script references were reviewed separately; no blanket removal.
- Rehearsal command on disconnected full candidate: `git filter-repo --force --strip-blobs-with-ids "$AUDIT/restricted-blobs.txt" --prune-empty never --prune-degenerate never --preserve-commit-hashes`. The last option preserves hash references in commit messages, not commit IDs. Candidate main `7bc1b0d01ddb04cb031bbd9f3e8d16d99521248c`; all 109 original commits mapped to new IDs, all 17 reference mappings passed, 6,899 Git objects passed `git fsck --full`. Restricted blob absent. Compared every mapped recursive commit tree (path, mode, type, object ID), with 493,680 preserved file occurrences, 82 restricted occurrences removed, zero unexpected differences. Parent/topology and full receipt qualification still required.
- Gitleaks original report 40 findings; candidate `gitleaks detect --source "$AUDIT/full-sanitized.git" --log-opts="--all" --redact --no-banner` reported 39 findings, 102 commits scanned. Count reduction is consistent with removal, not proof remaining findings are benign or that all 109 commits were scanned by Gitleaks. Independently classify remaining alerts and scan all objects/refs. The 39 mostly appear to be hashes/opaque identifiers; do not blanket suppress.
- Candidate Research Sync reconciliation: 74 index records and 74 matching embedded/on-disk manifests, canonical manifest digest verification, 5,626 registered evidence entries, 5,625 present, one expected exclusion, zero unexpected errors. This checked presence and canonical manifest consistency, not independent rehashing of every evidence file or migration of actual coordinator receipts. Original manifests/indexes remain unchanged and still register the excluded receipt. Preserve original verification receipts, commit mapping, plans and immutable records; do not fabricate verification of rewritten commits. Operational state and remote history were not rewritten.

### Screening and additional findings

Prior archive inspection reported 5,997 candidate blobs screened, none skipped. Counts are matching blobs (overlap possible), not confirmed violations:

| Indicator | Current main | Historical only | Total |
|---|---:|---:|---:|
| GitHub/API credential patterns and transfer completion tokens | 0 | 0 | 0 |
| Private key header | 0 | 1 | 1 |
| Signed URL | 1 | 0 | 1 |
| Home paths | 2130 | 3 | 2133 |
| Storage paths | 30 | 3 | 33 |
| Email indicators | 10 | 7 | 17 |
| Private application references | 305 | 97 | 402 |
| Protected validation indicators | 27 | 96 | 123 |
| Third-party rights indicators | 91 | 29 | 120 |
| Lyrics/transcript indicators | 273 | 0 | 273 |

- Historical private key header in `tools/publication/test_publish.py` classified as synthetic rejection-test fixture in prior inspection; independently confirm. Additional sensitive Voice Studio SPEAK-AS diagnostic log: blob `aca468282a488acc9c8c9853264e18ec4e246057`, 736,816 bytes, two signature-bearing Hugging Face Xet download occurrences with stated expiration 2026-11-11 19:49:22 UTC. Prior inspection identified session/user/network metadata. Treat as restricted pending classification and remediation, even though stated expiry has passed. Identify manifest/index/receipt dependencies; preserve original privately and consider a separately hashed sanitized derivative if scientifically useful. Do not access or test URL validity.
- Prior inspection identified 443 manifest entries referencing private application checkouts (437 JSON, three logs, two Markdown, one YAML). References alone are not proprietary disclosure. Review actual source, algorithms, configurations, endpoints and implementation material; obtain owner approval for uncertain classifications.
- Path and identifier review: retain legitimate attribution and necessary provenance; use logical paths only where appropriate, preserving semantics and tracking transformed digests. No global blind replacements or reversible public private-path mappings.
- Protected validation: 123 keyword matches include 87 historical handoff versions and eight changelog versions. 32G4B metadata-only completion receipt is not a raw prediction dataset; 32G4C documentary reports require separate classification. Prior inspection does not establish release eligibility or independently completed scoring. Keep per-record predictions, labels and unblinding material protected; no tuning, scoring, unsealing or new experiments. Verify current protocol status from actual records without accessing sealed content.
- Rights audit remains open: LOC metadata, model/source licenses, lyrics/transcripts, consent and derivative rights. Preserve citations, permissible metadata and methods where redistribution cannot be established. Public availability alone is not permission.
- GitHub resource inventory at baseline: 11 branches, six closed PRs (#1, #2, #4, #5, #6, #7), issue #3 open; four historical Actions runs (45801820426, 45800858109, 45798992962, 45795383906), artifact listings empty at inspection; no releases, Wiki/Pages disabled, Discussions enabled. Tag query unavailable and reviews, discussions, logs, forks, caches and hidden/retained refs not fully verified. Local rewrite does not remove server-managed PR refs or cached objects. Determine supported GitHub sensitive-data removal and document residual exposure. Do not force push or change visibility.

### Worker continuation assignment (owner requested prompt; execution not yet verified)

Complete remaining authorized audit, isolated remediation development and qualification in parallel workstreams where available, with one integration owner. Do not resume scientific or application work. Use the baseline and reports above; avoid repeating completed checks without cause. Full research dossier remains separate and must be kept synchronized by the coordinator.

1. Classify all disclosure findings (approved, sanitized, restricted, false positive, owner decision, insufficient information); independently confirm Gitleaks findings and signed URL/test fixture classifications. Complete privacy, proprietary, third-party rights, protected validation and GitHub resource audits. Never print sensitive values. Verify issuer-side revocation/expiry through authorized administrative channels where feasible, without testing credential use.
2. After classification, derive a single comprehensive candidate from the preserved original baseline refreshed for any authorized remote changes. Record every approved exclusion/transformation, original/derivative SHA-256, scientific significance, reason, private retention and commit mapping. Public redaction ledger must not reveal restricted data. Verify all mapped commits, parents/merge topology, refs, expected trees, checksums, object integrity, all-object/reachable-history credential scans and manifest/index dependencies. Preserve all originals under restricted controls. No operational history rewrite.
3. Inspect actual coordinator code and state; qualify a narrowly scoped redaction/provenance mechanism on isolated copies of SQLite, receipts, plans, outbox and index. Preserve 74 prior verified jobs and two quarantined jobs, distinguish historical receipts from new sanitized-state verification, validate all evidence hashes, avoid broad exceptions and test bypass/recovery/concurrency/identity failures. Do not overwrite original receipts or modify production state.
4. Qualify pre-submission restricted staging and preventive contribution checks for secret/signed URL/HTTP header/PII/protected-data/proprietary/unlicensed/binary/archive risks. Public PR checks alone are too late to prevent initial disclosure. Preserve legitimate reproducibility material; test acceptance and rejection, locking and transactional integrity.
5. Reconcile single-repository governance (GOVERNANCE, AGENTS, LICENSE, RESEARCH_AGREEMENT, CONTRIBUTING, PUBLICATION_POLICY, DATA_AVAILABILITY, SYNCHRONIZATION and Research Sync docs), retain owner-approved SRRL principles and lawful independent research rights. No separate publisher restoration. Prepare owner-reviewed migration/rollback, GitHub support procedure, server-side restrictions and roadmap issue #3 updates. No actual visibility change, force push, deletion, sealed-data access or production deployment without explicit separate authorization.
6. Maintain root handoff after milestones via coordinator-approved maintenance and keep dossier synchronized. Report verified results, commands, evidence pointers, tests, deviations, outstanding blockers and owner decisions. Complete independent authorized work even if one workstream is blocked. Final decision report must distinguish isolated readiness, production migration approval and eventual release approval.

This checkpoint is AI-assisted documentation based on prior GitHub inspection and owner-supplied terminal output/archive audit. It does not certify complete disclosure review, rights clearance, operational migration, server-side purge, scientific validation or publication. Coordinator must integrate reviewed handoff under process lock with clean current main; no direct main update from this documentation session.

## Owner clarification: research priorities and unchanged Voice Studio GPU policy (2026-11-28)

Owner scope clarification (2026-11-28): Voice Studio remains active research and development within the audio research program, including voice generation, runtime and performance improvements. Only the proposed change to its GPU usage policy and shared controller retrofit is canceled. Preserve its existing GPU usage policy; future changes to that policy require explicit owner direction. This is not a development freeze, a defect-only maintenance rule, or a general restriction on application improvement. Broadcast Station Handy is the current research and development priority because it is not functioning as expected. Local Chat remains monitoring-only supporting infrastructure. This clarification narrows the owner's local GPU protocol scope, not research participation obligations, accepted terms, scientific controls, publication rights or coordinator boundaries.

Handy targeted offline integration and application regression are complete; engineering evidence/accounting and live lifecycle/engine qualification remain separate outstanding legs. Activation remains disabled. This documentation increment does not certify academic receipt integration of engineering tests or authorize a release. The overbroad stability-first proposal in the earlier governance branch revision is superseded. Coordinator review and serialized integration required.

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

Publication: withheld_pending_authorization.
