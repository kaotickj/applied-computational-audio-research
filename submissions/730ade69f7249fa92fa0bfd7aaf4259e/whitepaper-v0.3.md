# Acoustic Fingerprinting and Documentary Reference Resolution for Automated Music Recognition

## Reducing transcription hallucinations through recording identification, independent reference evidence, and multi-model acoustic analysis

Author: Kaotick Jay (proposed byline, subject to author approval)  
Research program: Applied Computational Audio Intelligence  
Research series: Experiments 33 and 34, with antecedent experiments 32G and 32H  
Version: 0.3 (2026-11-25)  
Status: Private working whitepaper; preliminary results and proposed validation. Not peer reviewed. Not approved for public distribution.

## Abstract

Automatic lyric transcription of music can generate unsupported words, repeat output, or fail when presented with music without linguistic vocals. Suppressing transcription for instrumentals introduces the opposite hazard: losing lyrics in genuine vocal recordings. This whitepaper investigates a recording-first alternative for known music: local acoustic fingerprints, external recording identity lookup, corroboration of recording and composition metadata, and independently documented reference labels. A stratified 48-recording pilot from a local music collection yielded 37 instrumental candidates under a previously frozen acoustic classifier, but no independently established reference labels. Two local automatic speech recognition engines returned 46 successful results in 96 full-song attempts on original mixed audio; 50 attempts terminated with a decoder repetition guard. For 20 eligible commercial recordings, AcoustID returned 17 fingerprint matches, 13 of which were linked to MusicBrainz recording identifiers; five were single strong candidates, eight ambiguous. These are feasibility measurements, not classification accuracy or accepted identity counts. Subsequent identity and documentary evaluation established a 12-recording modern reference subset and a 200-recording historical catalog-based holdout. The frozen classifier achieved 93.5% historical agreement but only 8.3% on the extended modern subset, including ten of eleven vocal recordings proposed instrumental. These outcomes fail qualification and motivate processing-path auditing, branch-local validity and independent singing-voice detection. A subsequent 992-evaluation specialized detector benchmark and ablation demonstrated 98/100 historical instrumental detection, 100/100 historical vocal preservation and 12/12 modern documentary agreement with a development-derived standalone MusicNN mixture threshold. These are exposed development data, not independent qualification. A processing audit found a substantial shift in relative separated vocal energy, with unresolved worker differences. A new group-disjoint validation cohort is required. The system is designed to preserve vocal content when evidence is uncertain and to avoid external disclosure of private recordings.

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

The frozen modern pilot used seed 320803, 48 different suspected groups, 12 commercial-other, 10 mixed-lyrics, 10 bracket-only, eight electronic and eight speech candidates. These strata are not reference labels. Prepared mono/stereo WAVs were hashed. G023 had MP3 decode warnings but passed the standardized mono hash check. The classifier was unchanged from 32G3 and reproduced the earlier 32D baseline. The historical development corpus had achieved 169/170 agreement with catalog labels, not independently verified truth. At version 0.1 the separate 200-recording historical holdout was sealed; independent human review was deferred (six partial labels preserved). Version 0.2 reports the subsequent catalog-based scoring and error analysis in section 10. It is no longer an untouched holdout for future revisions.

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

33A3: preserve ranked AcoustID candidate scores and IDs; query MusicBrainz recording, work, release, artist credit, ISRC and duration information as available. Independently search by verified local title/artist metadata when links are unavailable. A provisional candidate criterion is acoustic score >=0.90, normalized artist/title agreement, and duration difference <=3 seconds; these are exploratory choices, not calibrated probabilities. Metadata-only matches cannot claim fingerprint confirmation. Record bounded search/truncation, unavailable data, contradictory candidates and multiple release versions. Resolve ambiguity only with corroborating recording-specific evidence; otherwise abstain. At version 0.1 this stage had no verified execution receipt; see section 10 for subsequent results.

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

## 10. Revision 0.2: Executed identity, reference and holdout evaluations (2026-11-25 local time)

This section supersedes the prospective status descriptions in sections 4-6 and 9 where applicable. The original v0.1 remains immutable. The newly reported results are preliminary research, not production qualification.

### 10.1 Modern documentary identity and reference coverage

33A3 examined 20 eligible commercial recordings with 134 MusicBrainz requests (one retry-exhausted request). Nine had a single corroborated candidate, one had multiple corroborated candidates, four had unresolved candidates and six had no resolved candidates. Fourteen had candidate evidence and thirteen had work relationships. No exact recording ID was formally accepted.

33B froze a documentary ledger before joining individual model predictions. Nine primary references comprised eight vocals and one instrumental. Three additional vocal references had consistent documentary evidence despite unresolved exact-version identity. The extended set therefore contained eleven vocals and one instrumental (12/20, 60% coverage); eight commercial recordings and 28 private recordings remained without reference labels. Public recording sources and decision rationales are retained locally. No second reviewer or independent listening was completed. The cited documentary sources require a final source audit before publication; labels are provisional.

33C verified the frozen ledger and acoustic prediction hashes and checked all 96 ASR receipts against the committed aggregate counts. Both 32F and 32G3 produced the following identical results:

| Modern reference tier | Instrumentals detected / total | Vocals preserved / total | Vocals incorrectly proposed instrumental | Accuracy |
|---|---:|---:|---:|---:|
| Primary | 0/1 | 1/8 | 7/8 | 1/9 (11.1%) |
| Extended (includes primary) | 0/1 | 1/11 | 10/11 | 1/12 (8.3%) |

The word suppression describes the potential consequence of an instrumental-candidate decision, not actual broadcast suppression. These results reveal a severe mismatch on this selected documented subset, not a population estimate. A processing/configuration defect, source separation behavior, and genuine domain shift remain competing explanations. The single instrumental provides no meaningful estimate of instrumental recall. Qwen returned nonempty text for five of eleven extended vocal references, empty text for one, and repetition failure for five; Cohere returned nonempty text for one and repetition failure for ten. Both engines failed with repetition on the one instrumental. Nonempty is not verified lyrical accuracy; repetition is not evidence of instrumental status.

### 10.2 Archival provenance as a classifier-independent reference

The original 32G4C listening protocol remains deferred with six preserved independent labels. The owner approved a parallel documentary approach, 32G4C-DOC. The audit verified 200 LOC National Jukebox item and matrix identities, original archive size and MD5, original SHA-256 and 400 prepared WAV hashes against frozen acquisition and blind input records. All 200 passed. The reference counts were 100 catalog instrumentals and 100 catalog vocals, with 36 instrumental and 100 vocal records carrying additional supporting roles or description indicators from the same catalog. Sixty-four relied on explicit catalog classification alone. No conflicts were detected by the specified automated rules; this is not a guarantee of no catalog errors.

Because the catalog was used for cohort selection, the reference is independent of the classifier, not independent of the selection catalog. A separate archival source and human listening comparison have not been completed. A failed preflight due to a mistyped hardcoded input checksum was preserved and corrected against the original committed readiness checksum. The frozen ledger was synchronized before scoring; no threshold was modified.

32G4C-DOC-SCORING results:

| Metric | 32F | 32G3 |
|---|---:|---:|
| Correct instrumental decisions | 85/100 | 88/100 |
| Instrumentals retained | 15 | 12 |
| Vocals preserved | 99/100 | 99/100 |
| Vocals proposed instrumental | 1 | 1 |
| Accuracy | 184/200 (92.0%) | 187/200 (93.5%) |
| Abstentions (counted as retain) | 7 | 7 |

The candidate improved three decisions, regressed none, and shared thirteen errors with the baseline. Candidate instrumental precision was 88/89 (98.88%). Instrumental recall Wilson 95% interval: 80.19%-93.00%; vocal suppression interval: 0.18%-5.45%. These intervals describe binomial uncertainty under the assumed labels and do not account for sampling or catalog error. The supporting-details subset detected 29/36 instrumentals and preserved 99/100 vocals. The frozen historical numerical qualification target (>=98 instrumentals detected and zero vocals suppressed) FAILED. Production remains unqualified. Compared with 169/170 development agreement, historical holdout agreement declined by 5.91 percentage points.

### 10.3 Historical error analysis and development implications (34A)

All seven abstentions were catalog instrumentals, accounting for seven of twelve misses; all seven lacked valid pitch. Aggregate error flags show seven missed instrumentals below -6 dB, eight below 0.75 activity, ten below 0.02 YAMNet positive coverage, eleven below -2 dB, and one with positive YAMNet vocal detection. These flags overlap and do not establish which thresholds should be changed without paired analysis.

The one suppressed vocal had energy ratio -7.49 dB, activity 0.9373, median adjacent pitch change 0.09184 semitones, YAMNet coverage 0.2791, and positive YAMNet vocal detection. The baseline energy branch overrode the positive detector. The global valid-pitch prerequisite also blocks otherwise evaluable baseline branches. These are concrete development hypotheses, not validated repairs. Evaluate branch-local validity, a protective vocal evidence veto, and segment-level features; audit the modern processing path before attributing its failure to model generalization. Test music-specific voice detectors against both full mixtures and separated stems, independently and in ablation experiments. A single detector or absence of an ASR transcript must not authorize suppression.

Both evaluated datasets are now exposed for development/error analysis and must not be reused as final independent holdouts. Freeze the revised policy before a new group-disjoint evaluation, including sufficient modern instrumentals, modern vocals, historical recordings, and difficult vocal/instrumental mixtures. Retain unresolved cases and report reference coverage separately. Documentary identity may be evaluated as a distinct routing feature, not a substitute for independent evidence; report acoustic-only and known-identity routes separately to avoid circular evaluation.

### 10.4 Model preservation and resource policy

The owner approved the Land of Misfit Models policy. All downloaded models, including unsuccessful models and variants, must be permanently retained with checksums, metadata, licenses and provenance. No automated eviction or deletion. New model files and temporary installation space must fit on the internal Debian ext4 filesystem while preserving at least 300 GiB available; external drives remain read-only. A capacity snapshot recorded 473.8 GiB free. Before acquiring models, check exact sizes, existing copies, dependencies, working space and applicable licensing. The policy is recorded, not yet enforced by application code. Models with noncommercial licenses remain research-only unless appropriate permissions are obtained.

### 10.5 Additional evidence register

| Experiment | Academic commit |
|---|---|
| 33A3 identity resolution | 79f6a159d37e016c18220fbe0948898b92534c36 |
| 33B frozen documentary references | e5b300f35290469cd8f0f526d2dfd7b3e79be9d1 |
| 32G4C-DOC archival audit | 7afe2236bed939be30092241fdfa880417208d2d |
| 32G4C-DOC-SCORING | ed731e8b6bcdcea52a04dae0f93f148861d374a8 |
| 33C modern evaluation | f1ba632a2d9acb8dbb9033547f9f8c7f09a0465f |
| 34A error analysis | 13e154dd802ad071b2e35fb03ae7b57550c7d50e |
| 34 model retention policy | 8ee889650d68ef1a17a89d3e231e5a419b403b8a |

Version 0.3 should include processing-path audit and specialized detector benchmarks, subsequent revisions evidence-fusion development, ablation, and genuinely independent validation. No public distribution or production deployment is authorized.

## 11. Revision 0.3: Specialized detector qualification, ablation and retrospective processing audit (2026-11-25 local time)

This section supersedes the prospective development statements in sections 6, 9 and 10.3. Both existing reference cohorts are development evidence. No independent qualification or public release is claimed.

### 11.1 Acquisition, isolation and reproducibility

Two Essentia voice/instrumental graph models were acquired from the publisher's voice_instrumental directory: voice_instrumental-musicnn-msd-2 and voice_instrumental-vggish-audioset-1. Their graph and metadata SHA-256 values were retained; publisher documentation and license were preserved. Initial interrupted acquisition attempts were retained. The research runtime was isolated on Debian 13 with Python 3.13.5, essentia-tensorflow 2.1b6.dev1389, NumPy 2.2.6, PyYAML 6.0.2 and six 1.17.0, with retained hashed wheels. Both algorithms produced finite two-column instrumental/voice scores on a 16-second synthetic signal. CPU affinity was limited to four logical processors and GPU visibility disabled. The models are research-only pending commercial licensing review.

The 34B benchmark processed 200 historical and 48 modern recordings through both models using the prepared 16 kHz mono mixture and separated vocal stem. All 992 evaluations completed in 2121.86 seconds with zero recorded failures. Median per-recording processing times (including loading and hash verification) were 2.128/2.104 seconds for historical MusicNN mixture/stem, 3.672/3.788 seconds for modern MusicNN, 1.616/1.611 seconds for historical VGGish, and 2.414/2.419 seconds for modern VGGish. These are observed batch processing times on the test host, not production end-to-end latency. No GPU inference was requested. All saved score receipts were checksum-verified. Despite scheduler warnings, all 32 deterministic fresh-instance comparisons matched within the predeclared absolute 1e-5 and relative 1e-4 tolerances; maximum observed absolute difference was 1.1920928955078125e-7. The spot-check does not establish equivalence for every recording.

### 11.2 Predeclared decision rules and comparative outcomes

Initial scoring used mean instrumental minus mean voice score >0, voice-positive window coverage below 0.05 at score >=0.5, and strict maximum voice score <0.5. Reference labels were joined after inference and reproducibility checks. The mean-dominance rule produced:

| Route | Historical instrumental detected | Historical vocals preserved | Modern extended instrumental detected | Modern extended vocals preserved |
|---|---:|---:|---:|---:|
| 32G3 frozen baseline | 88/100 | 99/100 | 0/1 | 1/11 |
| MusicNN mixture | 92/100 | 100/100 | 1/1 | 11/11 |
| MusicNN vocal stem | 83/100 | 100/100 | 1/1 | 10/11 |
| VGGish mixture | 98/100 | 75/100 | 1/1 | 9/11 |
| VGGish vocal stem | 94/100 | 100/100 | 1/1 | 9/11 |

The modern primary tier is nested inside the extended tier and is not an independent replication. Its eight vocals and one instrumental were all correctly classified by MusicNN mixture. The 36 initial comparative result sets are retained. Positive windows do not independently establish linguistic vocal content, and these models' training overlap with the evaluated recordings has not been ruled out.

### 11.3 Complementarity and ablation

At the original mean-dominance thresholds, 87 historical instrumentals were identified by both MusicNN mixture and VGGish stem, five by MusicNN only, seven by VGGish only, and one by neither. Their union detected 99/100 historical instrumentals while preserving 100/100 historical vocals, but incorrectly proposed two of eleven modern vocals as instrumental. The intersection detected 87/100 historical instrumentals and preserved all observed vocals. Branch-local pitch validity increased 32G3 historical instrumental recall from 88 to 95/100 without correcting its one historical vocal error or ten modern vocal errors. Applying a blanket YAMNet veto reduced historical recall to 79/100, preserving all historical vocals but still missing one modern vocal.

An exploratory grid of 8,405 combinations of MusicNN margin, VGGish margin and MusicNN positive-window coverage contained 6,888 configurations with zero observed vocal errors across both cohorts and 708 meeting the development target (at least 98 historical instrumentals, the single modern instrumental, and no observed vocal errors). All 708 successful configurations produced one distinct decision pattern; 672 added no detections beyond the corresponding MusicNN threshold. A complete local 3-by-3 margin neighborhood met the target for 334 configurations. These are correlated parameter settings, not independent evidence. Standalone MusicNN thresholds -0.20, -0.19, -0.18 and -0.17 each achieved the same target counts; no tested standalone VGGish threshold achieved all targets. More negative MusicNN thresholds below -0.20 were not investigated in this sweep. The proposed pre-holdout candidate is MusicNN on the prepared original mono mixture, instrumental candidacy when mean instrumental score minus mean voice score is strictly greater than -0.18. This interior sampled threshold is proposed, not yet frozen. It gives 98/100 historical instrumental detection, 100/100 historical vocal preservation and 12/12 extended modern agreement (210/212 combined, 99.06%). The combined fraction is descriptive only. No fusion advantage at the successful operating point was demonstrated. Separation can potentially be avoided during initial screening; actual application resource savings remain unmeasured.

### 11.4 Processing-path audit and competing explanations

All 248 prepared mono, stereo and stem provenance chains were rechecked against frozen records and 496 cached MusicNN audio-statistics receipts were verified. Demucs checkpoint/hash, device, seed, overlap, shifts, YAMNet hash/labels and window/threshold settings were equal between the historical and modern separation configurations. Frozen classifier, numerical version, base GPU runner and signal runner were also equal. The worker SHA-256 differed, and normalized adapted runner sources were not identical. The local normalized runner diff was retained and hashed, not exported. A packaging rejection caused by the unlisted local diff was corrected without rerunning the scientific audit. Detailed worker and runner difference attribution remains open.

| Median measurement | Historical instrumentals (100) | Historical vocals (100) | Modern vocals (11) |
|---|---:|---:|---:|
| Stem/original energy ratio (dB) | -23.03 | -1.27 | -9.20 |
| Activity fraction | 0.1189 | 0.9534 | 0.6482 |
| Original RMS | 0.0911 | 0.0802 | 0.1574 |
| Stem RMS | 0.00577 | 0.06331 | 0.06008 |
| YAMNet positive coverage | 0.00299 | 0.14992 | 0.27767 |

Independent RMS ratios were closely consistent with the reported energy ratios at the aggregate level, and all reported stem/original duration ratios were one. YAMNet was positive on 10/11 modern vocal references, yet the earlier classifier proposed ten of eleven as instrumental. The -6 dB branch treats relative vocal energy as absence evidence; the modern vocal ratio distribution is markedly shifted. The single modern instrumental had a ratio of -56.25 dB and missing pitch, explaining its vulnerability to the global validity prerequisite. Comparable absolute stem RMS medians and higher modern mixture RMS suggest mixture/separation-dependent energy behavior, not proven causation by mastering or genre. The cohort design, selection, recording production, separation behavior, reference uncertainty and worker differences remain confounders. The 36 unresolved modern recordings remain unscored; 15 are MusicNN candidates at -0.18, not confirmed instrumentals.

### 11.5 Next protocol and release constraints

Before new independent testing, review the remaining runner/worker differences, freeze the exact model graph, metadata, runtime, preprocessing, score aggregation, threshold, decision boundary and fail-open behavior. Propose a group-disjoint 600-recording evaluation with 150 historical instrumentals, 150 historical vocals, 150 modern instrumentals and 150 modern vocals. Freeze recording identity and reference evidence independently of model scores; keep ambiguous cases and reference coverage visible. The proposed qualification target is at least 98% instrumental recall and zero observed vocal suppression, with cohort-specific counts, interval estimates, abstentions, and coverage reported. At 150 instrumentals per era, 147/150 meets the proposed per-era recall criterion; zero errors in 300 vocals is not evidence of zero population risk. No threshold changes or selection based on final evaluation results. If the gate fails, retain results and use a separate development cohort before any new holdout. Instrumental candidacy remains distinct from permission to suppress lyric processing or display. Copyright, model licensing, documentary source audit, independent reference quality, application handoff, author approval and literature review remain release prerequisites.

### 11.6 Additional evidence register

| Evidence | Verified academic commit |
|---|---|
| 34B model acquisition revision 2 | 9af02b07d00fff628fb89cd15e8ed69f255ac66f |
| 34B runtime | ae64ebf1ca9ba932104ead5471d0c2debe018da4 |
| 34B benchmark | c88dada2f069d57195657af7e30e106c7447324e |
| 34B reproducibility | ee764f3dc10c1e66dea2b1bdc19ba2ca065c7671 |
| 34B initial scoring | 0182237786de0b912d7d4afe3baab215831b0c4f |
| 34C complementary evidence | 5653af03e455544b229063caa2dc7f6e42efea87 |
| 34D ablation | 774acdab80c8d7a96e6ab29c778390a435f9d142 |
| 34E processing-path audit | 3f8511e2fe1371f543ca2b0463d8a894fa1eb820 |

Technical resource: Essentia publisher model directory, https://essentia.upf.edu/models/classifiers/voice_instrumental/ (acquisition evidence recorded in 34B; commercial permissions not established). Private research only; no application code changed or production deployment authorized.
