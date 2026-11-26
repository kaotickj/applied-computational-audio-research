# Research methodology

Use explicit questions, hypotheses, outcomes, eligibility criteria, experimental controls, model identities, hardware/software settings and a documented analysis plan. Record exploratory threshold selection separately from frozen independent validation. Preserve deviations and failures.

Each experiment record should include identifier, status, dates, investigator, question, input manifest, source provenance, ground truth quality, protocol hash, model/runtime details, commands, results, uncertainty, failure cases, limitations and next steps. Link primary reports rather than duplicating or inventing values.

For music recognition, report word error rate and its insertion/deletion/substitution components, normalized metrics with exact definitions, and instrumental false positives/false negatives. Report confidence intervals and paired comparisons where justified by study design. For speech synthesis/voice conversion, distinguish intelligibility, speaker similarity, naturalness, prosody and human preference; do not treat one as a proxy for all others.

Independence requires appropriate recording identity separation and independent reference labels; catalog labels alone do not establish audio-verified truth. Blind classification output must be frozen before scoring. Synthetic benchmarks supplement, not replace, real-world validation.

## Reporting and acceptance

Use the applicable reporting fields in LICENSE section 6 and CONTRIBUTING.md section 5; authorized participants report every meaningful milestone under RESEARCH_AGREEMENT.md section 5, including negative, exploratory, failed and blocked work. Identify applicable license/release IDs, experiment revision, execution dates, attribution, conflicts of interest, material AI assistance, frozen acceptance/exclusion criteria, deviations, failures, uncertainty, regressions and continuation steps. Explain unavailable or legally restricted evidence; do not invent it. Distinguish proposed, executed, reproduced, independently validated and peer-reviewed results. Preserve primary records and verified receipts according to DATA_AVAILABILITY.md.

Automatic transcription correction: aggregate accuracy improvements shall not justify newly introduced transcription errors. Candidate mechanisms must demonstrate zero verified newly introduced errors on their designated acceptance corpus before consideration for production integration; uncertain lexical changes are withheld or flagged. This is a production acceptance criterion, not an assertion of zero unseen errors or a condition on independent research. Accurately documented unsuccessful experiments remain legitimate contributions. Do not change frozen protocols or tune against holdouts; report contamination and distinguish catalog/written references from acoustically verified labels.

Human annotation, independent reproduction, replication on independent data, and scholarly peer review are distinct. Automated worker or software test success is not independent human validation. Document listener independence, access segregation, adjudication and label freeze before scoring where applicable; audit consent and ethics before recruitment or release.
