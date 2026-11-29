# Public research opportunity discovery

**Source of truth:** [live GitHub research opportunity issues](https://github.com/kaotickj/applied-computational-audio-research/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22help%20wanted%22%20in%3Atitle%20%22Research%20opportunity%22). Check each issue's current state, labels, comments and scope. [Recruitment hub](https://github.com/kaotickj/applied-computational-audio-research/issues/36).

This table is a descriptive snapshot, not a declaration of live availability, an assignment queue, or a record of authorized internal work. New opportunities may appear in the live search before this table or the JSON index is updated. Closed or relabeled issues may remain listed as references.

| Opportunity | Workstream | Type | Resources |
| --- | --- | --- | --- |
| [BS-PUBLIC-01: Verify lyric-recognition scoring with synthetic test cases](https://github.com/kaotickj/applied-computational-audio-research/issues/31) | broadcast-station | metric-verification | CPU / Python |
| [BS-PUBLIC-02: Literature review of singing-voice ASR and hallucination mitigation](https://github.com/kaotickj/applied-computational-audio-research/issues/32) | broadcast-station | literature-review | Literature access |
| [BS-PUBLIC-03: Synthetic word-timing evaluation and alignment edge cases](https://github.com/kaotickj/applied-computational-audio-research/issues/33) | broadcast-station | metric-verification | CPU / Python |
| [MS-PUBLIC-01: Design a controlled perceptual evaluation of AI-generated music](https://github.com/kaotickj/applied-computational-audio-research/issues/34) | music-studio | protocol-design | Literature access |
| [VS-PUBLIC-01: Evaluation framework for prosody and long-form speech synthesis](https://github.com/kaotickj/applied-computational-audio-research/issues/35) | voice-studio | protocol-design | Literature access |
| [BS-PUBLIC-04: Singing-voice ASR: paired audio-only model benchmark](https://github.com/kaotickj/applied-computational-audio-research/issues/37) | broadcast-station | computational-experiment | CPU or contributor GPU |
| [BS-PUBLIC-05: Hallucination mitigation: compare consensus and abstention](https://github.com/kaotickj/applied-computational-audio-research/issues/38) | broadcast-station | computational-experiment | CPU or contributor GPU |
| [BS-PUBLIC-06: Forced alignment: compare local word-boundary estimators](https://github.com/kaotickj/applied-computational-audio-research/issues/39) | broadcast-station | computational-experiment | CPU or contributor GPU |
| [BS-PUBLIC-07: Vocal separation: measure impact on lyric recognition](https://github.com/kaotickj/applied-computational-audio-research/issues/40) | broadcast-station | computational-experiment | Contributor GPU recommended; CPU subset acceptable |
| [MS-PUBLIC-02: Music generation: compare local generation and decoder quality](https://github.com/kaotickj/applied-computational-audio-research/issues/41) | music-studio | computational-experiment | Contributor GPU or feasible CPU model |
| [VS-PUBLIC-02: Speech synthesis: compare prosody and long-form consistency](https://github.com/kaotickj/applied-computational-audio-research/issues/42) | voice-studio | computational-experiment | CPU or contributor GPU |
| [VS-PUBLIC-03: Quantization: measure speech model accuracy, quality and resource trade-offs](https://github.com/kaotickj/applied-computational-audio-research/issues/43) | voice-studio | computational-experiment | CPU or contributor GPU |

## Machine discovery

Read [assignments.json](assignments.json), with [schema.json](schema.json) (JSON Schema Draft 2020-12). For live enumeration, use the GitHub Issues API endpoint in the index or live search above. Paginate the REST issue list, exclude pull requests, and select open issues labeled `help wanted` whose titles start with `[Research opportunity] `. Fetch individual issues and comments for actual status, scope and coordination. Issue number and URL must correspond; IDs and issue numbers must be unique. If descriptions differ, the live issue wins.

The internal assignment section marks internal work as authorization-required and not listed. Internal assignments are coordinated only through existing [worker onboarding](../AGENTS.md#worker-onboarding-and-access), [governance](../GOVERNANCE.md) and [research workflow](../RESEARCH_WORKFLOW.md). Do not store internal scopes, claims, leases, protected evidence or Research Sync state here.
