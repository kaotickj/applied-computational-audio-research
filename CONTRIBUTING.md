# Contributing to Applied Computational Audio Research

## 1. Introduction

Applied Computational Audio Research is an independent research program founded by Kaotick Jay, investigating computational audio intelligence, speech synthesis, voice transformation, music recognition, music synthesis and generation, musical coherence and perceptual audio quality, hallucination mitigation, temporal alignment and related technologies.

We welcome contributions from researchers, developers, engineers, students, independent investigators and other interested individuals, regardless of institutional affiliation, academic credentials or professional background.

Contributions are evaluated on their scientific merit, integrity, reproducibility and relevance.

**Evidence takes precedence over authority, consensus, reputation and desired outcomes.**

## 2. Repository access and publication status

The canonical academic repository is public. Ordinary public contributors may submit issues, independent reports and pull requests without accepting internal participation terms. Scoped internal access requires explicit authorization and affirmative acceptance of the applicable agreement.

Public access does not confer access to restricted datasets, private applications, sealed validation materials or confidential manuscripts. Independent public research under valid SRRL permissions does not require internal participation.

All publication and disclosure activities must comply with [PUBLICATION_POLICY.md](PUBLICATION_POLICY.md).

The three scientific workstreams are Voice Studio, Broadcast Station Handy Edition and Music Studio. Local Chat is supporting infrastructure. See [Music Studio](music-studio/README.md) and AGENTS.md for current scope and acceptance boundaries.

## 3. Welcomed contributions

The research program welcomes:

- Original research and experimental investigations.
- Independent replication of existing experiments.
- Alternative methodologies and competing hypotheses.
- Identification and correction of errors in published or unpublished findings.
- Negative results and unsuccessful experiments.
- Counterexamples that challenge existing conclusions.
- Improvements to experimental design and statistical analysis.
- Relevant literature reviews and verified references.
- Software, algorithms and reproducibility tools.
- Dataset annotation and evaluation methodologies.
- Documentation and accessibility improvements.
- Constructive criticism of research methods, assumptions and conclusions.

Contributors are not expected to agree with existing findings. Well-supported disagreement is encouraged.

## 4. Scientific integrity

All contributors must adhere to the following principles:

1. Report results accurately, completely and without deliberate misrepresentation.
2. Preserve unsuccessful experiments and unfavorable findings.
3. Clearly distinguish measured observations from assumptions, interpretations and hypotheses.
4. Never fabricate experimental data, citations, measurements or ground truth.
5. Disclose methodological limitations, deviations and potential sources of bias.
6. Avoid selective reporting intended to produce a preferred conclusion.
7. Do not retrospectively alter experimental objectives or acceptance criteria without documenting the change.
8. Distinguish statistical significance, practical significance and engineering usefulness.
9. Clearly separate development-corpus findings from independent validation.
10. Correct identified errors openly and preserve the history of those corrections.

Research integrity takes precedence over publication objectives, performance targets and development schedules.

## 5. Experimental reporting requirements

Substantive research contributions must include, where applicable:

- A unique experiment identifier and revision.
- Research objectives and hypotheses.
- Experimental methodology and predefined acceptance criteria.
- Dataset descriptions, acquisition sources and identifiers.
- Ground-truth provenance and verification status.
- Model names, versions, quantization and configuration.
- Software revisions and execution environments.
- Relevant hardware and runtime information.
- Exact execution commands and reproduction scripts.
- Input and output checksums.
- Primary experimental results.
- Statistical analysis and uncertainty.
- Failed runs, exclusions and protocol deviations.
- Conclusions and limitations.
- Contributor identities and relevant disclosures.
- Recommended next steps.

Machine-readable evidence should accompany narrative reports whenever practical.

Experiments must be clearly classified according to their actual status:

| Status | Meaning |
|---|---|
| Proposed | Designed but not executed |
| Executed | Conducted with recorded results |
| Reproduced | Results reproduced under documented conditions |
| Independently validated | Evaluated through an appropriate independent validation procedure |
| Peer-reviewed | Formally reviewed through an identified scholarly process |

A proposed experiment must never be presented as an executed experiment. Reproduction must not be confused with independent validation.

Refer to the repository's [methodology](methodology/README.md) and [AGENTS.md](AGENTS.md) for additional requirements.

## 6. Reproducibility

Research should be reproducible by a suitably equipped independent investigator.

Contributors should provide sufficient information to reproduce their results without relying on private conversations, undocumented assumptions or inaccessible execution history.

Where full reproduction is prevented by proprietary models, restricted datasets, hardware requirements or other limitations, these restrictions must be disclosed.

Synthetic tests, software regression tests and real-world acoustic evaluations must be identified separately.

Successful software execution does not, by itself, establish scientific validity.

## 7. Independent validation and research blinding

Contributors must protect the independence of validation procedures.

- Development and held-out evaluation datasets must remain separate.
- Experimental protocols and acceptance thresholds must be frozen before designated blind evaluations.
- Predictions must not be disclosed to independent annotators before reference labels are finalized.
- Held-out results must not be used to tune the evaluated system.
- Accidental disclosure or contamination must be reported immediately.
- Contaminated validation datasets must not be represented as independent evidence.

Access to protected experimental materials requires explicit authorization.

## 8. Regression prevention and performance integrity

Research claiming an improvement must evaluate potential regressions alongside intended benefits.

Aggregate performance improvements must not conceal deterioration in individual cases, protected capabilities or previously correct outputs.

For experiments involving automatic transcription correction, the research program adopts the following strict acceptance principle:

**An improvement in aggregate transcription accuracy does not justify the introduction of new transcription errors.**

Candidate automatic correction mechanisms must demonstrate zero verified newly introduced errors on their designated acceptance corpus before being considered for production integration.

This requirement does not constitute a guarantee of error-free operation on unseen recordings.

Uncertain corrections should be withheld or presented for further verification rather than automatically applied.

Exploratory research that fails an acceptance criterion remains a valid research contribution when accurately documented.

## 9. Artificial intelligence assistance

AI-assisted research, software development, analysis and documentation are permitted.

Contributors must disclose material AI assistance, including its role in:

- Experimental design.
- Software and script generation.
- Data processing and analysis.
- Interpretation of findings.
- Literature discovery.
- Manuscript and documentation preparation.

Human contributors remain accountable for the accuracy, integrity and originality of their submissions.

AI-generated citations, experimental claims, calculations and technical assertions must be independently verified before inclusion.

AI systems may not be listed as academic authors. Their contributions should be documented through appropriate methodological disclosures and acknowledgments.

Unsupervised AI-generated submissions without meaningful human verification may be rejected.

## 10. Contributor recognition and academic authorship

Contributors deserve appropriate recognition for their work.

Recognition may include:

- Git commit attribution.
- Contributor acknowledgments.
- Citation of research contributions.
- Attribution within experimental reports.
- Recognition in supplementary research materials.
- Academic co-authorship when justified by substantive contributions.

Academic authorship is not automatically granted by submitting code, opening an issue, reviewing a document or contributing an isolated experiment.

Authorship decisions should reflect actual intellectual contributions, participation in manuscript preparation or critical revision, approval of the final work and accountability for the relevant research.

Where appropriate, contributions may be described using the CRediT contributor-role taxonomy.

Authorship disputes should be discussed transparently and resolved before publication.

Honorary authorship, undisclosed ghost authorship and deliberate misappropriation of contributions are prohibited.

## 11. Intellectual property and licensing

Contributors must have the necessary rights and permissions to submit their contributions.

Third-party code, datasets, recordings, publications, models and other materials must be properly attributed and used in accordance with applicable rights and licensing conditions.

Contributors retain ownership of their original work, subject to any expressly agreed licensing or contribution terms.

SRRL v1.0 has been adopted as the general research licensing framework and applies only to expressly authorized releases. Submission does not grant unrestricted redistribution or publication rights. Contributor permissions are governed by the applicable accepted submission terms and Research Participation Agreement; material changes require appropriate notice and acceptance.

No contribution may knowingly introduce materials that infringe the intellectual property rights of others.

## 12. Data privacy, consent and research ethics

Contributors must respect the privacy, dignity and rights of individuals whose data may be used in research.

Voice recordings, personal information and identifiable audio must be handled according to applicable consent, legal and ethical requirements.

Contributors must document relevant data acquisition permissions and restrictions.

Do not submit:

- Credentials, authentication tokens or secrets.
- Unnecessary personal information.
- Private communications or recordings without authorization.
- Restricted datasets or identifiable voice samples without appropriate permission.
- Proprietary application code without authorization.
- Materials whose redistribution rights cannot be established.

Research involving voice cloning, speech transformation or identifiable vocal characteristics must address consent and potential misuse where applicable.

Refer to [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) for evidence retention and data-handling requirements.

## 13. Contribution workflow

### General contributions

Contributors to the public canonical repository should ordinarily:

1. Open an issue or discussion for substantial proposed changes.
2. Create an appropriately scoped branch or fork.
3. Make and test the proposed contribution.
4. Prepare supporting documentation and evidence.
5. Submit a pull request explaining the contribution only when the candidate is tested and ready to merge.
6. Participate constructively in the review process.
7. Address identified concerns and document revisions.

Minor documentation corrections may be submitted directly through pull requests without prior discussion.

Internal agents follow the authorized collaborator workflow and standing PR orders below.

### Formal research submissions

Authorized research producers must follow [SYNCHRONIZATION.md](SYNCHRONIZATION.md) and the [Distributed Research Sync protocol](tools/research-sync/DISTRIBUTED.md).

Where the distributed protocol applies:

- Research submissions must use unique immutable submission branches.
- Evidence packages must include the required manifests and provenance.
- Submission branches must not be overwritten or force-pushed.
- The designated coordinator is responsible for integration.
- Contributors must not directly modify shared research handoffs or indexes.
- Successful submission is not equivalent to verified integration.

Application-repository synchronization must be recorded separately where applicable, together with academic integration and publication disposition. Withholding restricted materials is compliant; routine public-safe reports require no separate manual approval. Public contributions and independent reports do not require private repository access; use authorized public reporting channels without restricted data. See SYNCHRONIZATION.md for internal operations.

## 14. Automated workflows and computational resources

GitHub Actions and other automated systems may be used for appropriate research and engineering tasks, including:

- Evidence validation and checksum verification.
- Software regression testing.
- Reproduction of statistical calculations.
- CPU-compatible benchmarks.
- Documentation validation.
- Research package integrity checks.

Automated workflows must not circumvent publication restrictions, research blinding, access controls or privacy requirements.

Contributors must not introduce unauthorized paid services, excessive resource consumption or unapproved external data transfers.

Hardware-intensive experiments must comply with documented safety requirements appropriate to the execution environment. Authorized automated workers operate within assigned scope under an accountable human or organization; follow applicable accepted operational policies, shared resource locking and restricted-access controls. The local shared experiment finalizer and registered recovery timer are qualified; authorized internal runners must adopt the runtime reporting workflow. Independent public contributors are not required to install the owner's local tools.

## 15. Contribution review and acceptance

Contributions will be evaluated according to:

- Relevance to the research program.
- Scientific integrity.
- Methodological soundness.
- Quality and completeness of evidence.
- Reproducibility.
- Accuracy of claims.
- Appropriate handling of uncertainty.
- Compliance with ethical and privacy requirements.
- Compatibility with established research protocols.
- Regression and safety considerations.

Contributions may be accepted, returned for revision, deferred or rejected.

Negative findings and disagreements must not be rejected merely because they contradict existing conclusions.

Where practical, maintainers should provide clear, evidence-based reasons for substantive rejection decisions.

Acceptance into the repository does not constitute formal academic peer review, publication approval or production deployment authorization.

## 16. Professional conduct

Participants are expected to maintain a respectful, constructive research environment.

Criticism should address evidence, methodology, interpretations and conclusions rather than personal characteristics.

Harassment, discrimination, threats, intimidation, deliberate disruption and personal attacks are unacceptable.

Contributors must disclose relevant conflicts of interest that could materially influence their work.

Disagreements should be resolved through reasoned discussion, reproducible evidence and appropriate independent review.

## 17. Responsible disclosure and corrections

Security vulnerabilities, exposed credentials, privacy violations and restricted-data disclosures should be reported privately to the repository owner or designated maintainers.

Do not disclose sensitive details through public issues, discussions or pull requests.

Scientific errors should be reported with sufficient supporting evidence to permit investigation.

Corrections must preserve an appropriate record of the original finding, the identified problem, the corrected result and any affected conclusions.

Contributors who identify errors in their own work are encouraged to report them promptly.

## 18. Research governance

The principal researcher and designated maintainers are responsible for coordinating the research program, maintaining experimental standards and reviewing contributions.

The repository owner retains responsibility for publication authorization, licensing decisions and repository governance.

Research findings remain subject to revision when new evidence warrants reconsideration.

Administrative authority does not substitute for scientific evidence.

This policy may be revised as the research program develops. Material changes should be documented and communicated to contributors.

---

**Foundational principle**

The objective of this research program is not to prove that a particular model, methodology or application is superior.

Its objective is to discover what is demonstrably true, understand why it is true, establish where it ceases to be true, and preserve sufficient evidence for others to independently examine those conclusions.

## Internal central continuity reporting (2026-11-29)

Authorized internal producers must verify the central AGENTS.md master before execution and reconcile it after each finalized registered run, regardless of scientific outcome. Use the owner-local continuity adapter around the existing finalizer when available as described in [the research workflow](RESEARCH_WORKFLOW.md#central-continuity-hook) and [finalizer guide](tools/research-sync/EXPERIMENT_FINALIZE.md#central-continuity-adapter). Record unresolved receipt, access or recovery blockers and reconcile existing evidence without rerunning inference. Initial local reconciliation is verified by the owner; live wrapper and automatic recovery integration remain pending. This supplements, not replaces, all other reporting obligations and does not apply the owner's local infrastructure to independent public contributors.

## Internal research reporting cadence (2026-11-27)

Authorized internal research producers must report each meaningful increment as it occurs, including failed, interrupted, inconclusive and blocked work, methodological changes, technical discoveries and owner decisions. Preserve primary evidence and update applicable handoffs before advancing dependent work. Follow AGENTS.md and SYNCHRONIZATION.md for the completion gate, immutable submissions and verified receipt accounting. Every authorized experiment must register before execution and produce its normalized record through the coordinator during finalization, including negative, failed and interrupted runs; recover abandoned registered executions without rerunning. A conversation, proposed update or unverified submission is not completion. This clarification applies to internal authorized work, not independent public research absent applicable agreement.

## Standing orders for authorized agents

- Do not open a pull request (including a draft) until the exact candidate is ready to merge: applicable tests and review complete, evidence preserved, scope verified, and no known unresolved merge blocker. Use a development branch for unfinished work.
- Merge your own ready pull requests when authorized, rather than delegating routine merges to the human. Recheck repository ID, target branch, current base, expected PR head, mergeability and required checks/reviews immediately before merging; use a non-force merge with an expected-head check and independently verify the resulting commit. If the base changes, re-evaluate and requalify as needed. If permissions, required reviews, conflicts or coordinator serialization prevent a safe merge, record the blocker and resolve it through the authorized route; do not bypass branch protection or assume success.
- These orders apply to authorized engineering and governance PRs, not immutable research-submit branches (which the coordinator ingests, never merges), independent external contributors without merge rights, or production/release approvals. Coordinate with the local writer; shared coordinator records remain coordinator-owned. Source integration and local deployment are distinct.
