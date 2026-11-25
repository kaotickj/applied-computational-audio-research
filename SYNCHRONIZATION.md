# Cross-repository research synchronization

Effective 2026-11-25, by direction of the researcher.

Every research milestone from Plague's Voice Studio and Plague's Broadcast Station: Handy Edition must be recorded in this private academic repository in addition to maintaining the corresponding application repository. This is a standing completion criterion, not an optional end-of-project export.

## Repository registry

| Role | Repository | GitHub ID | Visibility at verification |
|---|---|---|---|
| Canonical academic research | kaotickj/applied-computational-audio-research | 1472274998 | Private |
| Voice Studio application | kaotickj/plagues-voice-studio | 1421759542 | Public |
| Broadcast Station Handy application | kaotickj/plagues-broadcast-station-handy | 1471026644 | Private |
| Legacy Broadcast Station (not a Handy development target) | kaotickj/plagues-broadcast-station | 1429312720 | Public |

Verify identity, visibility, active branch and HEAD before each write. Voice Studio active development branch and local checkout still require verification. Never modify the legacy repository for Handy research.

## Milestone workflow

1. Preserve the protocol, exact experiment identity, source revision, commands, model/runtime versions, compact primary results, failures, analysis, limitations and provenance. Record SHA-256 hashes where applicable.
2. Maintain the applicable application repository and its handoff with the relevant engineering changes, tests and research status. Record the application commit or explicitly state why no application change is needed.
3. Commit academic records under voice-studio/ or broadcast-station/ in this private repository; update handoff.md and CHANGELOG.md. Record shared methodologies and cross-project findings in methodology/ or supplementary-material/.
4. Cross-reference exact application commit identifiers and research record paths/commits as appropriate. Verify the remote commits and record any pending synchronization. If one repository cannot be updated, mark that leg pending and resume it at the next opportunity; never claim full sync prematurely.
5. Keep unpublished scientific findings, restricted data, private code and research drafts private. Because Voice Studio is public, only publication-safe engineering changes and documentation may be pushed there; retain unpublished findings in this private repository until authorized. Do not mirror private research into public Git history.
6. Do not commit regenerable bulk audio, weights, caches or large intermediates; preserve reproducibility and irreplaceable evidence per DATA_AVAILABILITY.md.

Sync applies to successful, failed, blocked and exploratory experiments, as well as confirmed findings. It does not require copying the entire application codebase into this research repository or committing unrelated application changes. Existing historical evidence remains an import backlog until verified and committed.

This policy defines an agent-operated workflow at each milestone. It does not install a background synchronization service or authorize publication.

## Distributed agent coordination

Routine remote submissions follow
[the distributed submission protocol](tools/research-sync/DISTRIBUTED.md).

The integration coordinator is the designated writer
to main. Agents submit evidence independently; the
coordinator validates, queues, integrates and verifies it.

The operational policy does not yet constitute
server-enforced branch permissions.
