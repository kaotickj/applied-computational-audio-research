# Acoustic Fingerprinting and Documentary Reference Resolution for Automated Music Recognition

## Reducing transcription hallucinations through recording identification, independent reference evidence, and multi-model acoustic analysis

Author: Kaotick Jay (proposed byline, subject to author approval)  
Research program: Applied Computational Audio Intelligence  
Research series: Experiment 33, with antecedent experiments 32G and 32H  
Version: 0.1 (2026-11-25)  
Status: Private working whitepaper; preliminary results and proposed validation. Not peer reviewed. Not approved for public distribution.

## Abstract

Automatic lyric transcription of music can generate unsupported words, repeat output, or fail when presented with music without linguistic vocals. Suppressing transcription for instrumentals introduces the opposite hazard: losing lyrics in genuine vocal recordings. This whitepaper investigates a recording-first alternative for known music: local acoustic fingerprints, external recording identity lookup, corroboration of recording and composition metadata, and independently documented reference labels. A stratified 48-recording pilot from a local music collection yielded 37 instrumental candidates under a previously frozen acoustic classifier, but no independently established reference labels. Two local automatic speech recognition engines returned 46 successful results in 96 full-song attempts on original mixed audio; 50 attempts terminated with a decoder repetition guard. For 20 eligible commercial recordings, AcoustID returned 17 fingerprint matches, 13 of which were linked to MusicBrainz recording identifiers; five were single strong candidates, eight ambiguous. These are feasibility measurements, not classification accuracy or accepted identity counts. The proposed next phase resolves candidate identities, freezes documentary labels before comparison, and evaluates a conservative evidence-fusion policy on separate development and validation cohorts. The system is designed to preserve vocal content when evidence is uncertain and to avoid external disclosure of private recordings.

## 1. Problem and objectives

Plague's Broadcast Station requires reliable differentiation of vocal recordings from instrumentals before preparing synchronized lyrics. An erroneous instrumental decision may remove real words from the broadcast; an erroneous vocal decision may yield fabricated text, wasted inference, and incorrect captions. A recording identity can provide evidence independent of the acoustic classifier, and may enable reuse of authorized lyrics rather than repeated generation. This study does not assume that every identifiable composition has retrievable lyrics or that a fingerprint proves an exact release version.

Research questions:

- RQ1: What fraction of eligible recordings can be identified and corroborated using fingerprints, local tags and recording-level metadata?
- RQ2: Can documentary evidence establish independent vocal/instrumental reference classes with explicit unresolved outcomes?
- RQ3: How frequently do frozen acoustic and recognition decisions disagree with these references?
- RQ4: Can evidence fusion reduce false vocal suppression and unsupported lyric generation while preserving instrumental screening coverage?
- RQ5: What computational and network costs can be avoided by a recording-first workflow?

Hypotheses are prospective, not results: recording-level identification plus independent documentation should increase reference coverage for commercial music; credible positive evidence of vocals should protect those recordings from suppression; lookup and caching may reduce unnecessary ASR work. Private and unknown recordings require a distinct local-only route.

## 2. Background and terminology

Chromaprint generates compact audio fingerprints for AcoustID-style identification [1]. AcoustID accepts a fingerprint and full audio duration and can return ranked matches and linked MusicBrainz metadata [2]. It is not a universal proof of recording identity. MusicBrainz distinguishes a work (the intellectual creation) from recordings of that work [3]. An instrumental recording can be linked to a work that has lyrics [4]; karaoke, live performances, edits and alternate versions require recording-specific interpretation [5]. A lyric publication at work level is evidence of the existence of words, not necessarily that words are present in every recording.

Operational classes: vocal (intentional audible singing or spoken linguistic content, including rap), instrumental (no such intentional content), uncertain/unresolved (insufficient or conflicting evidence). Record nonlexical vocals, incidental crowd noise, karaoke backing vocals, mixed medleys and spoken interludes separately when relevant; ambiguous cases remain unresolved. An empty ASR result, repetition guard or absent lyric metadata is not positive instrumental evidence.

## 3. Antecedent evidence and experimental corpus

Local discovery found 15,933 audio files, not necessarily unique recordings. A seeded, stratified discovery sample contained 624 files. The metadata categories were 567 no lyrics field, 43 mixed lyrics and directions, 10 bracket-only instructions, and four read errors. The ten bracket-only fields represented two instruction sets; shared generation instructions are not proof of shared audio or instrumental content.

Exact file and standardized mono PCM SHA-256 comparison yielded 620 successful decodes, 14 redundant byte-identical files and 20 redundant identical decoded signals in total, leaving 600 representatives. Four files failed decoding and subsequent FFprobe inspection. Chromaprint screening of 236 title/duration candidate pairs found 235 with similarity at least 0.95 under a 0.95 overlap requirement. Twenty identical decoded-audio controls matched perfectly. All 50 random cross-collection comparison pairs were noncomparable under the overlap requirement; specificity was not established. No additional near-duplicate exclusions were made. Connected suspected-duplicate groups were used only for conservative pilot sampling (434 groups).

The frozen modern pilot used seed 320803, 48 different suspected groups, 12 commercial-other, 10 mixed-lyrics, 10 bracket-only, eight electronic and eight speech candidates. These strata are not reference labels. Prepared mono/stereo WAVs were hashed. G023 had MP3 decode warnings but passed the standardized mono hash check. The classifier was unchanged from 32G3 and reproduced the earlier 32D baseline. The historical development corpus had achieved 169/170 agreement with catalog labels, not independently verified truth. The separate 200-recording historical holdout remains sealed; independent human review is deferred (six partial labels preserved). Do not use that holdout to develop or select thresholds.

## 4. Preliminary experimental results

### 4.1 Frozen modern acoustic classifier (32H3A)

All 48 recordings completed separation and feature classification. There were 37 instrumental candidates and 11 retained for vocal processing, including one abstention. The candidate rate was 77.1%. The high rate motivates independent validation but does not establish errors. Peak observed GPU temperature was 86 C with no thermal pauses. No production authorization resulted.

### 4.2 Independent full-song ASR on original audio (32H4A revision 2)

Qwen3-ASR 1.7B Q8_0 and Cohere Transcribe Q8_0 each attempted all 48 original recordings using Handy/Vulkan, not the Demucs stems. Qwen completed 30/48 (23 nonempty, seven empty), with 18 repetition failures; Cohere completed 16/48 (all nonempty), with 32 repetition failures. Total: 46 successful attempts and 50 status-19 repetition failures out of 96 (52.1%). The first revision stopped on one such failure and was retained. The revised policy treats repetition as unavailable evidence and continues with the second engine; unexpected errors stop the run. Peak observed GPU temperature was 90 C. Model identifiers and backend were checked; model-weight hashes were not independently verified in this experiment. This is an original-mixture experiment, not an equivalent comparison with earlier separated-vocal recognition. Neither nonempty results nor empty results establish reference labels.

### 4.3 Recording-first feasibility (33A1 and 33A2)

FFmpeg 7.1.5-0+deb13u1 with Chromaprint algorithm 1 generated base64 fingerprints from up to 120 seconds of each prepared stereo recording, with full track duration recorded for lookup. All 48 fingerprints succeeded. The two private collections were excluded from external lookup; 28 recordings remained local and 20 were eligible. The AcoustID application key remained local. Lookup used POST, a minimum one-second interval, and no database submission or raw audio transfer.

| Outcome | Count | Fraction of 20 |
|---|---:|---:|
| Single strong match | 5 | 25% |
| Ambiguous identity | 8 | 40% |
| Unmapped fingerprint | 4 | 20% |
| No match | 3 | 15% |
| Network/service lookup failure | 0 | 0% |

Fingerprint match coverage was 17/20 (85%); MusicBrainz-linked candidate coverage was 13/20 (65%). Single strong means exactly one unique linked recording ID in the response and a top mapped score of at least 0.90. This does not establish correctness. No identities were automatically accepted or reference labels assigned. These descriptive proportions apply to the selected 20 recordings, not the library or a random population.

## 5. Proposed identity and reference protocol

33A3: preserve ranked AcoustID candidate scores and IDs; query MusicBrainz recording, work, release, artist credit, ISRC and duration information as available. Independently search by verified local title/artist metadata when links are unavailable. A provisional candidate criterion is acoustic score >=0.90, normalized artist/title agreement, and duration difference <=3 seconds; these are exploratory choices, not calibrated probabilities. Metadata-only matches cannot claim fingerprint confirmation. Record bounded search/truncation, unavailable data, contradictory candidates and multiple release versions. Resolve ambiguity only with corroborating recording-specific evidence; otherwise abstain. At drafting time this stage has no verified execution receipt.

33B: freeze an evidence ledger without consulting per-recording acoustic classifier or ASR outputs. For each anonymous ID preserve source recording hash, recording/work identifiers, recording version, source URL, retrieval date, evidence type, rationale, proposed class, reviewer/provenance and unresolved reason. Official artist/label release notes, recording-specific credits and licensed or official lyric sources should be prioritized; independently corroborate community database claims. Explicit instrumental recording attributes or documented instrumental releases can support an instrumental class, subject to version and backing-vocal ambiguity. A work-level lyric source can support a vocal class when the performance is independently established as vocal. Absence of lyrics, unavailable sources or a failed lookup cannot prove instrumental status. Keep conflicting cases unresolved; no forced class balance. For private/generated recordings, use provenance and authorized original generation materials locally; intended lyrics/instrumental settings require corroboration. Do not export raw lyrics or private fingerprints.

Freeze a versioned reference ledger and its SHA-256 before joining model outputs. Although aggregate acoustic results are already known, no per-recording predictions should inform documentary label decisions. Document reviewer exposure and potential bias. Distinguish documentary labels, automated reference evidence and human-verified labels; do not claim equivalence. If possible, a second evidence reviewer adjudicates ambiguous cases without seeing model predictions. No extensive listening task is required for this stage; unresolved cases remain excluded from definitive scoring and included in coverage reporting.

## 6. Evaluation and proposed application policy

33C: join the frozen reference ledger to the existing 32H3A and 32H4A results by recording ID and source hash. Publish aggregate confusion counts for known classes, not just an overall percentage. Report reference coverage across all eligible recordings, identity coverage, ambiguity, errors and unresolved cases. For the instrumental decision report instrumental recall (instrumentals proposed instrumental / reference instrumentals), vocal suppression rate (reference vocals proposed instrumental / reference vocals), precision, abstention rate, and performance by stratum and provenance. Report uncertainty using exact or Wilson binomial intervals when appropriate, and account for suspected recording groups and nonrandom sampling; don't infer population estimates from this pilot. Separately report ASR completion, repetition, empty/nonempty outcomes, and corroboration with documented vocal status. Quantify actual unsupported lyric generation only where a suitable authorized reference and defined alignment or comparison metric exist.

33D: propose an evidence-fusion policy in a development cohort: recording-first lookup for authorized commercial files, local metadata and acoustic evidence for unknown/private material, vocal evidence veto, uncertain retention, independent ASR recovery and final alignment only for accepted content. Do not treat missing metadata, fingerprint failure, or decoder repetition as a negative vocal vote. For production, separate identity confirmation, rights/access to lyrics, lyric verification and time alignment. Never display unverified model output as authoritative lyrics. Do not suppress automatically until an independently validated gate passes. Preserve the historical gate of at least 98% instrumental detection and zero observed vocal suppression as a candidate qualification requirement; explicitly report sample-size uncertainty and do not imply zero population risk. A new recording-group-disjoint validation cohort must remain unused during tuning. Changes require separate authorization and verified application handoff. Measure CPU/GPU time, wall time, network/cache performance and actual avoided inference before claiming efficiency.

## 7. Reproducibility, security, and limitations

Record software versions, seed, frozen thresholds, input and script hashes, per-stage provenance, service request settings, and versioned evidence receipts. Preserve failed experiments. External database contents change; retain timestamped local responses and hashes. Use bounded rates and cache; do not publish credentials, raw audio, proprietary lyrics, or protected reference mappings. Check service terms before production/commercial use and separately obtain rights for lyric retrieval/display. No new application code, public publication, license grant, or independent validation is authorized by this draft. The small, deliberately enriched pilot, incomplete metadata, possible duplicate clustering, undocumented/private material, and incomplete documentary labels preclude accuracy or generalization claims. The prior 32H2B comparison lacked usable negative controls. The full-song ASR test did not verify weights independently, and its failure rates cannot be assumed to generalize to vocal stems. No formal literature review or novelty assessment is complete; these are release prerequisites. AI assistance contributed to planning, scripting, interpretation and this draft; the human author must review and approve all claims and disclosure before release.

## 8. Evidence register

Private repository: kaotickj/applied-computational-audio-research. Relevant committed report paths are under broadcast-station/experiments/<experiment>/revisions/<revision>/report.json (32H3A preparation uses preparation-report.json).

| Evidence | Verified academic commit |
|---|---|
| 32G4C deferral | 11dfbcdd204e5012cd8a0cb3bb918e90f830e001 |
| 32H1 metadata discovery | a47386834313da00abb051404e7492dce0bb341a |
| 32H2 recording identity | 761a214e61d40a507b7667aa7941f94c3c0f7ac3 |
| 32H2B acoustic fingerprints | 6fa2dff2afcf5cc49b5efe1e46e70a4a1220eb0d |
| 32H3A preparation | 22edf7ce51c3d83199d8cd01ef7ee5f2e99f9da5 |
| 32H3A acoustic inference | 680c2748dab87a251024a6458c909f9120bfc516 |
| 32H4A initial incomplete run | 3e4cdb44555a3e652b6cda92d718a0860580426d |
| 32H4A revision 2 | 4f5455ae9efb05832743c9129ae5e36b3e60901f |
| 33A1 fingerprint preparation | 77ef67e22c00012662b38578e0b6a29e92feedf5 |
| 33A2 AcoustID lookup | 02a7e4d87b489bd6bf9645ecc361e03997ea0e4b |

Commit receipts are recorded in the research workflow; the latest recognition and lookup reports were independently retrieved via the repository connector. This draft is not an exhaustive independent re-audit of every earlier experiment.

## References (technical documentation, accessed 2026-11-25)

1. Chromaprint project. https://acoustid.org/chromaprint
2. AcoustID. Web Service documentation. https://acoustid.org/webservice
3. MusicBrainz. Work documentation. https://musicbrainz.org/doc/Work
4. MusicBrainz. Instrumental relationship attribute. https://musicbrainz.org/relationship-attribute/c031ed4f-c9bb-4394-8cf5-e8ce4db512ae
5. MusicBrainz. Performance relationship type. https://musicbrainz.org/relationship/a3005666-a872-32c3-ad06-98af558e99b0

## 9. Revision plan

Version 0.2: incorporate verified 33A3 identity resolution and 33B documentary ledger protocol/results. Version 0.3: add frozen comparisons and error analysis. Version 0.4: report development/independent validation, performance and application integration evidence. Release candidate: complete literature and rights review, evidence audit, author approval, and publication-policy checks. No public release without explicit authorization.
