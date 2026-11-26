> Architecture notice (2026-11-26): The owner suspended the separate-destination publication mechanism and intends one canonical research repository after disclosure audit and policy reconciliation. References below to separate transfer or publication legs are historical pending reviewed replacement. No visibility change or release is authorized.

# Agent instructions

## Identity and authorization

Write canonical academic research records only to `kaotickj/applied-computational-audio-research` (GitHub repository ID 1472274998, private, default branch main). Before a write verify repository identity, visibility, remote push URL, branch and current HEAD. Use a non-destructive commit and a checked ref update. Do not assume a local checkout path.

Broadcast Station application development belongs to `kaotickj/plagues-broadcast-station-handy` (ID 1471026644, private). The original `kaotickj/plagues-broadcast-station` (ID 1429312720, public) is not a Handy development target. Do not modify either application repository as part of academic documentation unless specifically authorized. Voice Studio application repository is `kaotickj/plagues-voice-studio` (ID 1421759542, public); verify active branch before changes.

The canonical research repository remains private. The controlled publication destination is `kaotickj/applied-computational-audio` (ID 1472956382, main; private at verification). Local Chat is `kaotickj/local-chat` (ID 1466936854, private); its Research Sync registry support is pending. Do not expose Local Chat source, conversations, recordings, logs or settings. Verify identity, visibility, remote URL, branch and HEAD before every authorized write. Never make the canonical repository public, change visibility of the publication destination, publish material, deposit externally, submit manuscripts or disclose private application code without separate explicit owner authorization. SRRL v1.0 is adopted, but applies only to an Authorized Release under LICENSE and PUBLICATION_POLICY.md.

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
- For the existing local AMD research environment, use independent thermal monitoring at 250 ms, pause at >=95 C, resume at <=85 C, terminate at >=105 C or sensor failure. Respect the shared GPU lock and verify hardware and safeguards before inference.

## Mandatory cross-repository synchronization

Follow [SYNCHRONIZATION.md](SYNCHRONIZATION.md) for every meaningful milestone in every authorized workstream. Record the application and academic legs (verified commits or explicit pending/not-applicable reasons) and publication disposition. Withholding is compliant; private sync never authorizes publication. Never publish private findings through a public application repository.

## Distributed research submission requirement

Follow tools/research-sync/DISTRIBUTED.md.

Routine remote research producers must submit immutable
packages through unique research-submit/ branches.
Do not write directly to main or overwrite shared
handoff files. The local coordinator integrates evidence
serially. A branch submission alone is not a verified sync.

Never bypass scientific blinding or publication controls.
Record academic, application and publication disposition, including explicit blockers. Use the currently deployed manifest schema until a new schema is qualified; record additional disposition in the milestone narrative or coordinator ledger in the interim.

## Worker onboarding and access

Read [GOVERNANCE.md](GOVERNANCE.md), LICENSE, CONTRIBUTING.md, RESEARCH_AGREEMENT.md, PUBLICATION_POLICY.md, DATA_AVAILABILITY.md, SYNCHRONIZATION.md, methodology/README.md and tools/research-sync/DISTRIBUTED.md. Private participation requires affirmative acceptance of the applicable agreement and documented assignment scope; a human or organization remains accountable for automated workers. Record the worker/operator, approved resources, baseline revision, assignment identifier, controls and expected evidence. Do not claim or duplicate an assigned task without coordination. Provider-specific onboarding and an enforced assignment queue are pending; use owner/coordinator-approved assignments in the meantime.

Use least privilege. Trusted authorized producers may use immutable submission branches. Read-only or untrusted workers receive task-specific sanitized packages and return evidence through a trusted intake service; no shared owner token, publication credential or protected holdout access. Repository read access is not directory-level isolation. Independent annotators must not receive predictions. No worker may authorize public releases, change visibility, bypass the coordinator, use paid services or transfer restricted data without appropriate authorization. Technical enforcement is pending; these are operational boundaries, not claims of installed access controls.

Owner-authorized governance maintenance uses reviewed dedicated branches and serialized integration; the coordinator owns shared integration records. Never treat a research submission branch as a governance PR.
