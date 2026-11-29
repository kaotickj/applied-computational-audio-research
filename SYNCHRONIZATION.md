# Cross-repository research synchronization

Established 2026-11-25; reconciliation authorized 2026-11-26. See GOVERNANCE.md for authority and implementation boundaries.

Every meaningful milestone from authorized research workstreams must be accounted for in the canonical public academic repository, with restricted primary evidence preserved in controlled local storage. Maintain applicable application records and record disclosure disposition. Routine rights-cleared reports and reproduction scripts are authorized without separate manual approval.

## Repository registry

| Role | Repository | GitHub ID | Visibility at verification |
|---|---|---|---|
| Canonical academic research | kaotickj/applied-computational-audio-research | 1472274998 | Public |
| Former separate publication destination (suspended) | kaotickj/applied-computational-audio | 1472956382 | Historical only |
| Local Chat application (registry extension pending) | kaotickj/local-chat | 1466936854 | Private |
| Voice Studio application | kaotickj/plagues-voice-studio | 1421759542 | Public |
| Music Studio application (registered) | kaotickj/plagues-blues-singer-genie | 1427842480 | Public |
| Broadcast Station Handy application | kaotickj/plagues-broadcast-station-handy | 1471026644 | Private |
| Legacy Broadcast Station (not a Handy development target) | kaotickj/plagues-broadcast-station | 1429312720 | Public |

Verify identity, remote URL, active branch and HEAD before each write; visibility is not an identity gate. Verify each application's active development branch and actual local checkout before editing or execution. Never modify the legacy repository for Handy research.

## Milestone workflow

1. Preserve the protocol, exact experiment identity, source revision, commands, model/runtime versions, compact primary results, failures, analysis, limitations and provenance. Record SHA-256 hashes where applicable.
2. Maintain the applicable application repository and its handoff with the relevant engineering changes, tests and research status. Record the application commit or explicitly state why no application change is needed.
3. Submit public-safe academic records via the registered voice-studio, broadcast-station or music-studio namespace. Local Chat registry support remains pending; never mislabel it. The coordinator updates shared handoff and index records. Record cross-project methods in methodology/ or supplementary-material/.
4. Cross-reference exact application commit identifiers and research record paths/commits as appropriate. Verify the remote commits and record any pending synchronization. If one repository cannot be updated, mark that leg pending and resume it at the next opportunity; never claim full sync prematurely.
5. Keep restricted data, confidential drafts, private application code, credentials and sealed validation evidence outside public Git. Share rights-cleared scientific findings and reproduction scripts in the canonical research repository. Never mirror restricted history.
6. Do not commit regenerable bulk audio, weights, caches or large intermediates; preserve reproducibility and irreplaceable evidence per DATA_AVAILABILITY.md.

Sync applies to successful, failed, blocked and exploratory experiments, as well as confirmed findings. It does not require copying the entire application codebase into this research repository or committing unrelated application changes. Existing historical evidence remains an import backlog until verified and committed.

The visibility-independent coordinator is deployed and live-qualified at academic integration commit `853b16fdf2ba052351777a77d8c14954c972f117`. Runtime finalization and scheduled registered-journal recovery are also locally qualified. See tools/research-sync/README.md and handoff.md.

## Distributed agent coordination

Routine remote submissions follow
[the distributed submission protocol](tools/research-sync/DISTRIBUTED.md).

The integration coordinator is the designated writer for immutable research evidence and shared integration records. Agents submit evidence independently; the coordinator validates, queues, integrates and verifies it. Authorized engineering and governance agents merge their own ready PRs under AGENTS.md; this is not authority to merge research-submit branches or overwrite coordinator-owned records.

The owner's ordinary development branch integration order does not apply to immutable `research-submit/` branches or override repository-specific reviewed/protected integration and release boundaries. The designated Research Sync coordinator validates and integrates their evidence without merging the submission branches. Never force-push, rewrite immutable records, or bypass the coordinator.

The operational policy does not yet constitute
server-enforced branch permissions.

## Three-leg accounting and publication disposition

For each milestone record (1) application leg: verified commit, not applicable with reason, or pending/blocked with reason; (2) academic leg: immutable submission, integration commit and verified receipt or pending/blocked with reason; (3) publication disposition, accounted for by the coordinator; routine public reports are already authorized:

| Disposition | Meaning |
|---|---|
| withheld_pending_authorization | Restricted or separately controlled material retained locally. |
| approved_pending_publication | Eligible public report or formal release pending verified integration. |
| published_verified | Public-safe report or authorized formal release integrated and verified; receipt preserved. |
| blocked | Authorized publication cannot proceed; document reason and next step. |

Local staging and dry runs are not public disclosure. Withhold restricted material; report any outstanding applicable synchronization obligation. Use the deployed schema and record disclosure disposition in the narrative or coordinator ledger. Preserve historical receipts.

The owner authorizes routine public-safe reporting; separate formal releases, external deposits, visibility changes and SRRL release designations require applicable authorization. The former separate publication workflow is suspended. Public integration, formal publication, independent validation and production approval are distinct.

## Incremental completion gate (2026-11-27)

Initiate reporting without owner reminders at every meaningful milestone, including failures, discoveries, owner decisions and interruptions. Preserve evidence, update applicable application and local continuity records and research dossier, submit academic evidence through the approved route, and record publication disposition before advancing dependent work. Verify actual application and academic commits and coordinator receipt; distinguish staged, submitted, integrated and verified. If blocked, retain evidence, record exact incomplete leg, reason, responsible party and next action. Independent authorized work may continue only where continuity and integrity are not compromised. Never claim full synchronization with an outstanding applicable leg. Follow AGENTS.md; coordinator authority and restricted-evidence protections remain intact.

Authorized agents open PRs only when the candidate is tested, reviewed and ready to merge, and merge their own ready PRs with an expected-head check and verified integration. Follow AGENTS.md standing orders, including coordinator serialization and required reviews; never merge immutable research-submit branches.

## Runtime reporting

Every authorized experimental execution, including negative, failed, interrupted, blocked and inconclusive runs, must be registered before launch and finalized at runtime through the qualified shared experiment finalizer. Use `research-experiment` where installed, or the installed `experiment_finalize.py run` interface with the shared registered journal directory. Provide a fresh evidence directory, verified source revision, unique job identity, explicit rights-cleared evidence and eligible reproduction scripts; keep restricted primary artifacts local. Finalization invokes Research Sync, saves the normalized immutable record and exact verified receipt, or durable pending status and recovery instructions. Scheduled recovery handles abandoned registered runs without rerunning the experiment. Never select runs for reporting according to outcome. Migrate legacy self-reporting runners before new experimental use to avoid duplicate submissions. Do not retrofit historical evidence, ordinary application use, third-party code or routine non-research unit tests. Remote workers without local intake use approved immutable distributed submission and preserve a normalized runtime record even when integration is pending. See `tools/research-sync/EXPERIMENT_FINALIZE.md`.
