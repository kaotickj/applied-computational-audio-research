# GNB-SING-19F-1: Independent cached acoustic evidence

## Research question

Does an alternative acoustic model provide stronger phoneme-class or boundary-event evidence for the persistent failures established in GNB-SING-19E-2B?

## Methodology and attribution

The previously exposed NUS development recordings and phoneme annotations are attributed to Duan et al. [Duan2013]. Existing acoustic captures are inherited from the SOFA and Wav2Vec2 model sources [SOFA; Wav2Vec2].

This experiment extends the original 18A comparison by scoring paired evidence on established failure cohorts, rather than repeating inference or fitting.

The frozen 16B-3/17D single-token mapping and 18A per-recording lexical class set are retained. For alternative single-token pronunciations, use the maximum native score as in the inherited comparison. Multi-token candidates are not evaluated as frame classes.

Strict mapped top1 requires the target score to exceed every mapped competitor. Conservative rank counts competing ties ahead of the target. Full-vocabulary support compares the best target candidate against all non-target classes, including structural classes.

Native frames are scored separately. The matched grid uses alternate frame centers and the nearest native SOFA frame center. The inherited 18A center association is retained; boundary-adjacent center mismatches are counted explicitly. No clock offset is fitted.

Model-specific margins are descriptive within-model measurements. No heterogeneous score pooling or calibration is performed.

The existing 18B-3 CTC entry/exit posterior medians are evaluated separately using their inherited center-clock convention. They remain transition proxies, not validated physical occupancy boundaries.

Acoustic support wins do not constitute corrected alignments. The original combined repair predictions are unchanged.

All class features, clocks, CTC event estimates and original path identities are frozen before opening the timing annotations.

## Internal provenance

https://github.com/kaotickj/applied-computational-audio-research/tree/4c4ce61af448788736846f24c5866f8ac336274d/broadcast-station/experiments/GNB-SING-18A/revisions/0001

https://github.com/kaotickj/applied-computational-audio-research/tree/f3014a377497b1d91a25e2bbe0bd77bd1294970f/broadcast-station/experiments/GNB-SING-18B-3/revisions/0001

https://github.com/kaotickj/applied-computational-audio-research/tree/e1a3ea66dc511a6d2904df100c0a926f6bb1f73d/broadcast-station/experiments/GNB-SING-19E-2B/revisions/0001

https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7286120548

## Results

### all_lexical

- Occurrences: 1846
- Matched coverage: 1845
- Matched frames: 21702
- SOFA-only support: 6870
- Alternate-only support: 1885
- Neither supports target: 8135
- Both support target: 4812
- Alternate higher-support occurrences: 564
- SOFA higher-support occurrences: 848
- CTC proxy joint successes: {"sofa": 740, "alternate": 1042}

### all_vowels

- Occurrences: 782
- Matched coverage: 782
- Matched frames: 15278
- SOFA-only support: 5830
- Alternate-only support: 704
- Neither supports target: 7023
- Both support target: 1721
- Alternate higher-support occurrences: 151
- SOFA higher-support occurrences: 490
- CTC proxy joint successes: {"sofa": 85, "alternate": 191}

### sustained_severe

- Occurrences: 12
- Matched coverage: 12
- Matched frames: 939
- SOFA-only support: 145
- Alternate-only support: 51
- Neither supports target: 722
- Both support target: 21
- Alternate higher-support occurrences: 1
- SOFA higher-support occurrences: 4
- CTC proxy joint successes: {"sofa": 0, "alternate": 0}

### sustained_successful

- Occurrences: 59
- Matched coverage: 59
- Matched frames: 4237
- SOFA-only support: 1583
- Alternate-only support: 86
- Neither supports target: 1766
- Both support target: 802
- Alternate higher-support occurrences: 8
- SOFA higher-support occurrences: 43
- CTC proxy joint successes: {"sofa": 0, "alternate": 0}

### sustained_nonsevere_failure

- Occurrences: 16
- Matched coverage: 16
- Matched frames: 1207
- SOFA-only support: 531
- Alternate-only support: 7
- Neither supports target: 617
- Both support target: 52
- Alternate higher-support occurrences: 0
- SOFA higher-support occurrences: 12
- CTC proxy joint successes: {"sofa": 0, "alternate": 0}

### ordinary_failed

- Occurrences: 87
- Matched coverage: 87
- Matched frames: 1286
- SOFA-only support: 221
- Alternate-only support: 99
- Neither supports target: 901
- Both support target: 65
- Alternate higher-support occurrences: 23
- SOFA higher-support occurrences: 27
- CTC proxy joint successes: {"sofa": 5, "alternate": 18}

### adjacent_controls

- Occurrences: 170
- Matched coverage: 170
- Matched frames: 1400
- SOFA-only support: 312
- Alternate-only support: 182
- Neither supports target: 391
- Both support target: 515
- Alternate higher-support occurrences: 64
- SOFA higher-support occurrences: 62
- CTC proxy joint successes: {"sofa": 72, "alternate": 104}

Complete native, matched, duration-stratified, paired and anonymized recording aggregates are provided in diagnostic-summary.json.

## Limitations

- Previously exposed development corpus.
- Only four recordings; severe sustained failures are concentrated in two recordings.
- Acoustic captures differ in temporal resolution and model training domain.
- Original alternate windowed inference has not been established as full-recording equivalent.
- Model-specific logits and margins are not directly comparable or calibrated physical probabilities.
- CTC blank is not physical silence.
- Frozen pronunciation mapping was not acoustically validated; multi-token candidates are excluded from the framewise comparison.
- Frame observations within occurrences are correlated.
- No independent natural validation or blind recognition acceptance is established.
- The prospective blind recognition target remains 98% normalized accuracy, with zero unsupported hallucinations and word insertions.
- No reference-directed candidate selection, new inference, fitting or production changes.
- Restricted acoustic arrays and occurrence records remain local.
- Material AI assistance: ChatGPT.

## References

### [Duan2013]

Duan, Z., Fang, H., Li, B., Sim, K. C., and Wang, Y. (2013). The NUS Sung and Spoken Lyrics Corpus: A Quantitative Comparison of Singing and Speech. APSIPA ASC 2013.

https://doi.org/10.1109/APSIPA.2013.6694316

Application: Identity of the previously acquired singing corpus and its phoneme annotation provenance.

Limitation: Four previously exposed development recordings; not independent validation of singing or blind lyrics.

### [SOFA]

SOFA: Singing-Oriented Forced Aligner. Upstream repository and SOFA-combined model card.

https://github.com/qiuqiao/SOFA

https://huggingface.co/Silasimo/SOFA-combined

Application: Provenance of the existing native acoustic emission evidence captured in GNB-SING-18A.

Limitation: The exact previously captured arrays are reused. No model reloading, training or new inference. Native scores are not calibrated physical probabilities.

### [Wav2Vec2]

Meta/Facebook. wav2vec2-lv-60-espeak-cv-ft. Published phoneme-recognition model card.

https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft

Application: Independent model architecture and cached alternate CTC acoustic evidence.

Limitation: Speech phoneme recognition evidence is not a validated singing occupancy model. CTC blank is not physical silence; transition medians are not calibrated physical boundary estimates.

