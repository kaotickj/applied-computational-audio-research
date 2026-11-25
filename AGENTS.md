# Agent instructions

## Identity and authorization

Only write research records to `kaotickj/applied-computational-audio-research` (GitHub repository ID 1472274998, private, default branch main). Before a write verify repository identity, visibility, remote push URL, branch and current HEAD. Use a non-destructive commit and a checked ref update. Do not assume a local checkout path.

Broadcast Station application development belongs to `kaotickj/plagues-broadcast-station-handy` (ID 1471026644, private). The original `kaotickj/plagues-broadcast-station` (ID 1429312720, public) is not a Handy development target. Do not modify either application repository as part of academic documentation unless specifically authorized. Voice Studio application repository is `kaotickj/plagues-voice-studio` (ID 1421759542, public); verify active branch before changes.

Never make this research repository public, enable public distribution, deposit to Zenodo, submit manuscripts, add an open license or disclose private application code without explicit owner authorization.

## Research integrity

- Read root handoff.md before work; update it and CHANGELOG.md after meaningful milestones.
- Separate proposed, executed, reproduced, independently validated and peer-reviewed claims.
- Preserve failed experiments and deviations; do not retrofit hypotheses or tune against held-out data.
- Cite primary records; never invent missing results, hardware metrics, citations or ground truth.
- Record model versions, configurations, data identities, checksums and executable reproduction steps.
- Protect reference labels during blind inference and freeze outputs before scoring.
- Distinguish software regression tests from acoustic performance validation.
- Preserve scientific records, not regenerable bulk audio. Never delete inputs needed by active experiments or irreplaceable evidence without review and owner approval.
- No secrets, private paths, voice samples without appropriate consent, or third-party restricted materials in publication packages.
- Disclose material AI assistance; human author remains responsible for verification.
- For the existing local AMD research environment, use independent thermal monitoring at 250 ms, pause at >=95 C, resume at <=85 C, terminate at >=105 C or sensor failure. Verify hardware and safeguards before inference.

## Mandatory cross-repository synchronization

Follow [SYNCHRONIZATION.md](SYNCHRONIZATION.md) for every research milestone in either project. Maintain application repositories in addition to this academic record; record both commit references or explicit pending status. Never publish private findings through a public application repository.

## Distributed research submission requirement

Follow tools/research-sync/DISTRIBUTED.md.

Routine remote research producers must submit immutable
packages through unique research-submit/ branches.
Do not write directly to main or overwrite shared
handoff files. The local coordinator integrates evidence
serially. A branch submission alone is not a verified sync.

Never bypass scientific blinding or publication controls.
Record both academic and application synchronization
status, including explicit blockers.
