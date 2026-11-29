> **Owner decision, 2026-11-29: public canonical research.** The canonical repository is public by explicit owner authorization. The owner directs routine publication of disclosure-reviewed, rights-cleared scientific reports and welcomes independent public contributions via issues and pull requests. This decision supersedes conflicting private-destination and separate-publication architecture instructions below; those passages are historical, not operational authority. Every public branch, PR, issue and commit is a disclosure surface. Keep credentials, restricted recordings, personal paths, private application code, sealed validation evidence and materials without distribution rights outside public Git. Ordinary public contributors need not accept internal participation terms merely to contribute or criticize; scoped internal access and duties still require affirmative acceptance. Public visibility does not itself designate an SRRL Authorized Release, relicense historical materials, authorize external deposits or certify results. Preserve mandatory reporting, immutable evidence, coordinator-controlled integration and verified receipts. Until public-safe intake is qualified and deployed, retain reports locally and explicitly account for pending synchronization; do not bypass existing checks. See PUBLIC_RESEARCH_TRANSITION.md.

> Architecture notice (2026-11-26): The owner suspended the separate-destination publication mechanism and intends one canonical research repository after disclosure audit and policy reconciliation. References below to separate transfer or publication legs are historical pending reviewed replacement. No visibility change or release is authorized.

# Cross-repository research synchronization

Established 2026-11-25; reconciliation authorized 2026-11-26. See GOVERNANCE.md for authority and implementation boundaries.

Every meaningful milestone from authorized research workstreams, including Plague's Voice Studio, Plague's Broadcast Station: Handy Edition, Plague's Music Studio and relevant Local Chat work, must be recorded in this canonical private academic repository. Maintain the corresponding application repository where applicable and record a separate publication disposition. This is a standing completion criterion, not an optional end-of-project export. Public disclosure is never required merely to complete private research synchronization.

## Repository registry

| Role | Repository | GitHub ID | Visibility at verification |
|---|---|---|---|
| Canonical academic research | kaotickj/applied-computational-audio-research | 1472274998 | Private |
| Controlled publication destination | kaotickj/applied-computational-audio | 1472956382 | Private (future public-facing) |
| Local Chat application (registry extension pending) | kaotickj/local-chat | 1466936854 | Private |
| Voice Studio application | kaotickj/plagues-voice-studio | 1421759542 | Public |
| Music Studio application (registry extension pending) | kaotickj/plagues-blues-singer-genie | 1427842480 | Public |
| Broadcast Station Handy application | kaotickj/plagues-broadcast-station-handy | 1471026644 | Private |
| Legacy Broadcast Station (not a Handy development target) | kaotickj/plagues-broadcast-station | 1429312720 | Public |

Verify identity, visibility, active branch and HEAD before each write. Voice Studio active development branch and local checkout still require verification. Never modify the legacy repository for Handy research.

## Milestone workflow

1. Preserve the protocol, exact experiment identity, source revision, commands, model/runtime versions, compact primary results, failures, analysis, limitations and provenance. Record SHA-256 hashes where applicable.
2. Maintain the applicable application repository and its handoff with the relevant engineering changes, tests and research status. Record the application commit or explicitly state why no application change is needed.
3. Submit academic records for coordinator integration under voice-studio/ or broadcast-station/ in this private repository; the coordinator updates handoff.md and CHANGELOG.md. Music Studio and relevant Local Chat records require authorized sanitized intake until their respective registry extensions are qualified; never mislabel them as another project. Music Studio inclusion is an owner scope clarification, not deployment of native intake support. Record shared methodologies and cross-project findings in methodology/ or supplementary-material/.
4. Cross-reference exact application commit identifiers and research record paths/commits as appropriate. Verify the remote commits and record any pending synchronization. If one repository cannot be updated, mark that leg pending and resume it at the next opportunity; never claim full sync prematurely.
5. Keep unpublished scientific findings, restricted data, private code and research drafts private. Because Voice Studio and Music Studio are public, only publication-safe engineering changes and documentation may be pushed there; retain unpublished findings in this private repository until authorized. Do not mirror private research into public Git history.
6. Do not commit regenerable bulk audio, weights, caches or large intermediates; preserve reproducibility and irreplaceable evidence per DATA_AVAILABILITY.md.

Sync applies to successful, failed, blocked and exploratory experiments, as well as confirmed findings. It does not require copying the entire application codebase into this research repository or committing unrelated application changes. Existing historical evidence remains an import backlog until verified and committed.

The distributed coordinator is deployed as recorded in tools/research-sync/DISTRIBUTED.md. This revision does not deploy a new schema, registry extension or publication receipt importer, and does not authorize publication.

## Distributed agent coordination

Routine remote submissions follow
[the distributed submission protocol](tools/research-sync/DISTRIBUTED.md).

The integration coordinator is the designated writer
to main. Agents submit evidence independently; the
coordinator validates, queues, integrates and verifies it.

The owner's ordinary development branch integration order does not apply to immutable `research-submit/` branches or override repository-specific reviewed/protected integration and release boundaries. The designated Research Sync coordinator validates and integrates their evidence without merging the submission branches. Never force-push, rewrite immutable records, or bypass the coordinator.

The operational policy does not yet constitute
server-enforced branch permissions.

## Three-leg accounting and publication disposition

For each milestone record (1) application leg: verified commit, not applicable with reason, or pending/blocked with reason; (2) academic leg: immutable submission, integration commit and verified receipt or pending/blocked with reason; (3) publication disposition, owned by the coordinator and subject to owner release authorization:

| Disposition | Meaning |
|---|---|
| withheld_pending_authorization | Default; retained privately, no disclosure authorization. |
| approved_pending_publication | Exact release approved; transfer or receipt verification pending. |
| published_verified | Authorized public release and destination bytes/commit verified, receipt archived. |
| blocked | Authorized publication cannot proceed; document reason and next step. |

Private-to-private staging and dry runs are not public releases; record staging receipts separately and retain withheld_pending_authorization until public release approval. A withheld disposition does not block otherwise complete private synchronization; unresolved applicable application/academic legs must still be reported. Public release completion is separate. Use existing submission manifest format; record new dispositions in narrative evidence or a coordinator ledger until a backwards-compatible schema and receipt ingestion are qualified. Never reject a valid legacy submission solely for absence of an undeployed field.

Only the owner may authorize exact release contents, license scope and destination under PUBLICATION_POLICY.md. Use the controlled publication workflow documented at tools/publication/README.md. No automatic mirror, no private history, no propagation of protected evidence, and no publication on ordinary research commits. Publication approval, transfer verification, private integration, independent validation and production approval are distinct. Before any public launch, audit all destination history and resources and obtain separate visibility authorization.

## Incremental completion gate (2026-11-27)

Initiate reporting without owner reminders at every meaningful milestone, including failures, discoveries, owner decisions and interruptions. Preserve evidence, update applicable application and local continuity records and research dossier, submit academic evidence through the approved route, and record publication disposition before advancing dependent work. Verify actual application and academic commits and coordinator receipt; distinguish staged, submitted, integrated and verified. If blocked, retain evidence, record exact incomplete leg, reason, responsible party and next action. Independent authorized work may continue only where continuity and integrity are not compromised. Never claim full synchronization with an outstanding applicable leg. Follow AGENTS.md; no change to coordinator authority or publication gate.
