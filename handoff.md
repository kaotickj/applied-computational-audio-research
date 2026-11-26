# Research program handoff

Updated 2026-11-25. This file is the authoritative research-program continuation record, not a substitute for the separate application handoffs.

## Identity and ownership

Principal researcher: Kaotick Jay. Research repository: https://github.com/kaotickj/applied-computational-audio-research (ID 1472274998, private, main). Keep private until explicit owner authorization. Read AGENTS.md and PUBLICATION_POLICY.md before any changes.

Broadcast Station source: https://github.com/kaotickj/plagues-broadcast-station-handy (ID 1471026644). Original public repository https://github.com/kaotickj/plagues-broadcast-station is prohibited for Handy development. A separate recovery integration was in progress; this research initialization does not change either application. Voice Studio source: https://github.com/kaotickj/plagues-voice-studio (ID 1421759542, public, default main); active development branch and local checkout need verification.

## Scope

Two established research tracks: speech synthesis and performance-preserving voice transformation (Voice Studio); music recognition, instrumental classification, hallucination mitigation and temporal alignment (Broadcast Station). Local Chat is an additional related private research workstream to be inventoried, as documented below. Proposed outputs: academic monograph, two focused manuscripts, machine-readable supplemental evidence and reproduction tools. Publication requires explicit approval and verified evidence.

## Current research state

See broadcast-station/experiments/INITIAL_STATUS.md and voice-studio/experiments/INITIAL_STATUS.md. These are provisional historical summaries, not an import of primary experimental records.

Broadcast Station: local research dossier covers experiments 01–32; obtain the latest actual file and raw reports from the researcher. Prior reports indicate 32F and 32G3 complete on the development corpus. 32G4 protocol frozen; 200 new recordings acquired; 32G4B blind inference complete for all 200 recordings; independent labeling and scoring remain pending. Independent listening labels, final scoring and modern-music validation pending. Production gate remains closed. Do not tune against holdout or reveal predictions to independent labelers.

Voice Studio: earlier engine comparisons, Speak As listening evaluations, long-form reader and local acceleration engineering exist; primary records not yet audited. Do not turn anecdotal preferences into statistical results.

## Next actions

1. Import the latest verified Broadcast Station dossier, experiment protocols, scripts and compact result reports; record provenance and hashes.
2. Recover Voice Studio research records, verify repository identity and catalogue experiments by evidence quality.
3. Complete frozen Broadcast Station holdout validation and modern-music testing; separate catalog scoring from independent human labels.
4. Establish literature review, statistical plan and ethics/disclosure records.
5. Draft manuscripts only against audited evidence, with transparent limitations.
6. Inventory generated audio and other bulk data; preserve necessary metadata, source IDs, checksums, exact acquisition/reproduction scripts and any irreplaceable evidence. Remove only approved disposable data after active experiments finish and record verification succeeds.

## Research environment (reported, verify before use)

Debian 13; AMD Radeon RX 7600 XT; ROCm 7.1. Independent GPU safety thresholds: pause >=95 C, resume <=85 C, stop >=105 C or sensor failure; poll 250 ms. No new inference initiated by repository initialization.

## Maintenance

For every meaningful milestone, update this file and CHANGELOG.md with exact source references, status, commands, results, blockers, deviations and next actions. Keep the working application handoffs distinct. No dependence on chat history should remain after the evidence migration. Do not claim records have been imported until they actually exist here.

## Standing synchronization requirement (2026-11-25)

Follow [SYNCHRONIZATION.md](SYNCHRONIZATION.md). Every research milestone from both projects must be synchronized into this private academic repository while continuing to maintain the respective application repositories. Record failures, evidence, application revisions, research revisions and pending legs. No unpublished findings may be pushed to public Voice Studio. Historical imports are still pending. Application recovery branch heads were not modified when this policy was adopted, to avoid disrupting the ongoing local reconciliation.

## Research Sync implementation milestone — 2026-11-25

Service source and 31 synthetic acceptance tests added under `tools/research-sync/`. Initial test-environment failures and passing rerun logs retained in the task receipts. Deployment and historical imports are not yet certified by this commit. Desktop launcher and local evidence discovery are accessible; dirty Voice Studio worktrees and active Handy recovery remain untouched. Blind 32G4 labels and active holdout outputs are excluded from ingestion. No GPU experiments or cleanup performed.

<!-- research-sync:begin -->
## Plague’s Research Sync
Latest immutable submission: `broadcast-station--33-WHITEPAPER--3`.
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

## Local Chat: related private research workstream (2026-11-25)

By owner direction, include Plague's Local Chat in the research scope for relevant speech-to-text and text-to-speech work. Source repository: https://github.com/kaotickj/local-chat (GitHub ID 1466936854, private, default main; inspected source checkpoint cf337127ec24de7c6232a2f8f3fedaa155de83aa). Keep the application and its source private; do not publish or mirror private implementation details, conversations, recordings, credentials, settings, logs or model assets.

Potential cross-project research: conversational ASR, TTS voice quality and prosody, Piper/Kokoro routing, sentence buffering and streaming synthesis latency, interruption/cancellation, hands-free turn-taking and acoustic feedback, separate runtime environments, and shared GPU contention. The inspected repository is a sanitized source-only checkpoint; its README explicitly excludes experimental Parakeet/transcription and newer hands-free feedback changes. Do not assume the checkpoint matches the currently installed application or claim acoustic results from source inspection or synthetic tests.

Next: inventory relevant Local Chat evidence and source revisions when authorized; distinguish measured experiments from engineering and subjective observations. Preserve only authorized sanitized findings in this private academic repository. The existing Research Sync project registry supports Broadcast Station and Voice Studio only; a separately qualified registry extension is needed before accepting native Local Chat experiment submissions. No Local Chat code, settings, runtime or installed application changes were requested or made. This is an owner-requested scope note, not an experimental result or publication authorization.

## Governance and policy reconciliation checkpoint — 2026-11-26

Owner approved SRRL v1.0, RESEARCH_AGREEMENT.md and PUBLICATION_POLICY.md. PR #1 contributor policy, PR #4 governance documents (merge ae051ab63a2232d4dbf02569663555ae90bc546b) and PR #2 controlled publisher (merge ef66c2160f333329af936cb62551a907debb7704) were verified on canonical main. Publisher qualification passed in Actions run 45795383906 (release job skipped). Destination kaotickj/applied-computational-audio (ID 1472956382, private, main) contains the initially approved policy copies at 75c64de2d915dbe9fd2878a8172fbf392acf8a09. No findings or public release. Canonical repo ID 1472274998 remains private. The roadmap is issue #3.

Owner authorized policy reconciliation. Branch docs/policy-reconciliation-20261126 contains policy implementation commit 95879b9461a0ca6f0ff9cf0b7887354b9b5ccd76: GOVERNANCE.md (authority and worker roles), AGENTS.md, SYNCHRONIZATION.md, DATA_AVAILABILITY.md, CONTRIBUTING.md, PUBLICATION_POLICY.md, methodology/README.md, tools/research-sync/DISTRIBUTED.md, tools/publication/README.md, tools/publication/authorization-record-template.md and README.md. LICENSE and RESEARCH_AGREEMENT.md remain byte-identical. This continuation entry is proposed for coordinator integration, not evidence that the reconciliation branch has merged. Coordinator must reconcile with current main under its lock, preserve any newer evidence/checkpoints, verify the integrated files, and update issue #3 with the actual merge receipt. Public-facing copies of revised appropriate policies remain pending private staging or qualified publication, with separate disclosure authorization; the destination is not the canonical record.

Operational decisions: one canonical private record; separate application, academic and publication dispositions; withheld_pending_authorization is compliant; private staging is not publication. Local Chat registry extension remains pending. Existing Research Sync manifest format and publisher schema 1 remain unchanged; use narrative/ledger dispositions until qualified migration. The publisher's companion authorization record is policy-required but not automatically enforced; implement and qualify binding of approval/rights/audit record to exact manifest before real public release. Scoped credentials, private synthetic transfer, receipt archival/import, server-side permission enforcement, worker enrollment, assignment claims/leases, intake helper, branch retention, Local Chat registry, and public launch remain pending. No new inference, data cleanup, application writes or visibility change. Scientific gates unchanged: protect sealed evidence, complete independent labeling and scoring, no tuning against holdout, no production approval. AI-assisted governance implementation; human/coordinator verification required.
