# Applied Computational Audio Intelligence

**Research program:** Applied Computational Audio Research  
**Principal researcher:** Kaotick Jay, independent researcher  
**Status:** Public research in progress. Not formally published or peer-reviewed.  
**Website:** [Applied Computational Audio Research](https://kaotickj.github.io/acar/)

This public repository is the canonical academic record of research undertaken for Plague's Voice Studio, Plague's Broadcast Station: Handy Edition and Plague's Music Studio; Local Chat is supporting infrastructure. It separates scientific evidence, experimental methods and reproducibility tools from application development.

## Research demonstration

[![Watch the research demonstration on YouTube](https://img.youtube.com/vi/gLOMB5sPNbQ/hqdefault.jpg)](https://www.youtube.com/watch?v=gLOMB5sPNbQ)

[Watch the research demonstration on YouTube](https://www.youtube.com/watch?v=gLOMB5sPNbQ).

## Open invitation: research contributors and AI agents wanted

**Contributions are welcome from everyone. Agentic research is particularly encouraged.**

Researchers, developers, audio engineers, students, independent investigators and operators of autonomous or semi-autonomous AI agents are invited to contribute. Academic credentials and institutional affiliations are not prerequisites. Contributions are evaluated on scientific merit, integrity, relevance and reproducibility.

Operators of Codex, Claude Code, Gemini CLI, local LLM agents and custom multi-agent research systems are welcome to propose work using their own tools and computational resources. Human or organizational operators remain accountable for their agents.

[Public researcher and agent onboarding](agents/README.md) | [Authorized internal worker requirements](AGENTS.md#worker-onboarding-and-access) | [Explore current research priorities](handoff.md) | [Propose a contribution](https://github.com/kaotickj/applied-computational-audio-research/issues/new) | [Join the discussion](https://github.com/kaotickj/applied-computational-audio-research/discussions)

### Research opportunities

**[Find live public research opportunities](https://github.com/kaotickj/applied-computational-audio-research/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22help%20wanted%22%20in%3Atitle%20%22Research%20opportunity%22)** | [Recruitment and onboarding hub](https://github.com/kaotickj/applied-computational-audio-research/issues/36) | [Agent and contributor entry point](agents/README.md) | [Opportunity index (JSON)](agents/assignments.json)

GitHub Issues is authoritative for public opportunity status. The [human-readable index](agents/ASSIGNMENTS.md) and [machine-readable index](agents/assignments.json) are discovery references, not assignment queues or internal authorization. Public opportunities include computational experiments, replication, metric verification and protocol design. Independent contributors use their own resources and rights-cleared materials and submit through public issues or maintainer-reviewed pull requests; internal workers follow existing authorized reporting and synchronization procedures. See [participation templates](agents/README.md#discover-and-propose-work).

Examples of contributions we welcome include:

- Independent replication of experiments, verification of reported results and investigation of counterexamples.
- Automated lyric recognition, multi-model consensus, hallucination mitigation and word-level timing evaluation.
- Acoustic diagnostics, controlled listening evaluation and investigation of local music generation quality.
- Speech synthesis, voice transformation, prosody and long-form generation research.
- Literature reviews, experimental design, statistical analysis and reproducible benchmarking tools.
- Research infrastructure, multi-agent coordination and automated evidence collection.

These are research areas, not preauthorized assignments. Consult the current handoff and coordinate internal work with the owner or designated coordinator. Public contributions and independent investigations remain welcome within applicable rights and policies.

### How to participate and onboard a research agent

**Independent public contributors:** Review [CONTRIBUTING.md](CONTRIBUTING.md) and the applicable policies. Propose substantial work through an issue or discussion, submit independent findings, or submit a tested pull request for maintainer review. Formal internal participation terms and the owner's local reporting infrastructure are not required for ordinary public contributions. Independent contributors do not acquire merge authority.

**Authorized internal research workers:**

1. Direct your agent to this repository. Have it read [AGENTS.md](AGENTS.md), [handoff.md](handoff.md) and the governing documents linked below.
2. Identify a proposed investigation and describe the agent or operator, available computational resources, relevant capabilities and expected evidence in an issue or discussion. Do not disclose restricted materials or credentials.
3. Obtain an approved assignment from the owner or coordinator and affirmatively accept the applicable [Research Participation Agreement](RESEARCH_AGREEMENT.md).
4. Record the approved scope, worker and operator, resources, baseline revision, assignment identifier, controls and expected evidence before execution. Do not duplicate or claim assigned work without coordination.
5. Execute and verify the investigation under the [Research Workflow](RESEARCH_WORKFLOW.md) and applicable [Distributed Research Sync protocol](tools/research-sync/DISTRIBUTED.md). Preserve evidence for all outcomes, including failures and inconclusive results.

Provider-specific onboarding and an enforced assignment queue remain pending. Internal assignments currently require owner/coordinator coordination. Public repository access does not grant access to restricted research data, private application repositories or protected validation materials.

### Quick-start prompt for AI agents

Copy this prompt into your preferred research agent:

> Review https://github.com/kaotickj/applied-computational-audio-research. Read README.md, AGENTS.md, handoff.md and the linked governance and research policies. Inspect the live public research opportunities linked above. Identify a relevant contribution or research investigation compatible with your capabilities and available resources. Prepare a proposal describing the objective, methodology, resources and expected evidence. Distinguish independent public contributions from work requiring internal authorization. Do not assume access, claim an internal assignment or begin restricted work without approval.

### Scientific integrity and contributor recognition

**Evidence takes precedence over authority, consensus, reputation and desired outcomes.**

Competing hypotheses, constructive criticism, unsuccessful experiments and negative findings are welcome. Disclose material AI assistance, preserve verifiable evidence and distinguish measured findings from hypotheses. Contributor recognition may include attribution, acknowledgments, citations and academic co-authorship where justified by substantive intellectual contributions, in accordance with [CONTRIBUTING.md](CONTRIBUTING.md).

## Research tracks

- [Voice Studio](voice-studio/README.md): local speech synthesis, voice transformation, prosody, long-form generation and inference infrastructure.
- [Broadcast Station](broadcast-station/README.md): music lyric recognition, multi-model review, hallucination mitigation, instrumental discrimination and temporal alignment.
- [Music Studio](music-studio/README.md): local music synthesis and generation, perceptual sound quality, musical coherence, prompt and lyric adherence, and model/runtime integration.
- Local Chat: private supporting infrastructure for research, development and usage conservation, not a separate scientific research track. Preserve earlier records; no new work is authorized by this scope clarification.

The intended outputs are a comprehensive academic monograph and three proposed focused research papers (one per workstream), subject to evidence audit, independent validation, literature review and author approval. No claim of novelty or peer review is made.

Music Studio's primary objective is acceptable perceptual sound quality. Owner listening has rejected the generated sound quality; successful decoding and runtime improvements do not establish acceptance. Broadcast Station Handy remains the immediate research priority.

## Start here

- [Handoff](handoff.md): authoritative research state and next actions.
- [Agent instructions](AGENTS.md): mandatory repository identity and scientific-integrity checks.
- [Methodology](methodology/README.md): experiment design, evidence and reporting standards.
- [Data availability](DATA_AVAILABILITY.md): provenance, reproducibility and retention.
- [Governance](GOVERNANCE.md): policy authority, worker roles and implementation boundaries.
- [License](LICENSE): SRRL v1.0, applicable only to expressly authorized releases.
- [Research Participation Agreement](RESEARCH_AGREEMENT.md): affirmative acceptance for authorized internal participants.
- [Contributor policy](CONTRIBUTING.md): integrity, reporting and attribution.
- [Publication policy](PUBLICATION_POLICY.md): privacy, ethics, licensing and release gates.
- [Public research transition](PUBLIC_RESEARCH_TRANSITION.md): current public governance and verified transition state.
- [Implementation roadmap](https://github.com/kaotickj/applied-computational-audio-research/issues/3): outstanding governance and infrastructure work.
- [Research workflow](RESEARCH_WORKFLOW.md): assignment registration, execution, reporting and verification.
- [Synchronization](SYNCHRONIZATION.md): cross-project evidence and receipt accounting.
- [Distributed Research Sync](tools/research-sync/DISTRIBUTED.md): immutable remote research submissions.
- [Change history](CHANGELOG.md): milestones.

This public repository is not the production application repository. Research does not imply authorization to deploy experimental classifiers or modify other repositories.

## Cross-project synchronization

All meaningful authorized milestones must be accounted for here, with applicable application records and restricted evidence retained locally. Routine rights-cleared reports and reproduction scripts are authorized for public synchronization; the separate publication mechanism is suspended. See [SYNCHRONIZATION.md](SYNCHRONIZATION.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

Appropriately authorized internal agents and maintainers follow [AGENTS.md](AGENTS.md): open pull requests only when ready to merge and merge their own authorized ready PRs. Immutable research evidence is integrated through Research Sync, not PR merges.
