# GNB-SING-19D-2: Full-recording acoustic evidence

## Research question

Does the complete cached acoustic evidence distinguish weak phoneme-class support, occurrence competition, duration loss and sequence displacement?

## Methodology and attribution

The NUS corpus and phone annotations are attributed to Duan et al. [Duan2013]. The original exposed cohort and frozen reference policy are unchanged.

Acoustic emission provenance is attributed to the inherited SOFA-combined and alternate Wav2Vec2 model sources [SOFA; Wav2Vec2]. No additional inference is performed.

Repeated vowel acoustics motivate the class-versus-occurrence distinction [ChangLee2017]. Hierarchical timing work motivates the neighboring-phone investigation [Huang2022]. Neither published algorithm is implemented or reproduced here.

Known-text timing remains separate from blind lyric recognition [Chu2026]. The prospective 98% recognition target is not a timing acceptance threshold.

Frame ranks, acoustic margins, support partitioning and signed residual cluster diagnostics are original experimental procedures in this research program.

All full-recording features and ordered occurrence paths are frozen before reference timestamp access. The existing 100 ms and 500 ms timing definitions are preserved. The diagnostics do not alter predictions.

Coordinator guidance:

- https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7276467740
- https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7276494034
- https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7276791741
- https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7277078898

## Primary internal evidence

https://github.com/kaotickj/applied-computational-audio-research/tree/874b9d1b3781efc3aefb0620a46fadda03bc6840/broadcast-station/experiments/GNB-SING-19D-1/revisions/0001

## Results

| Profile | Sustained occurrences | Joint successes | Severe |
| --- | ---: | ---: | ---: |
| baseline | 87 | 59 | 12 |
| combined_repair | 87 | 59 | 12 |
| constant_preservation | 87 | 59 | 12 |

### Severe sustained-vowel evidence

#### baseline

- Expected reference frames: 6489
- Covered reference frames: 6489
- Mean reference rank: 6.0147550935911065
- Mean predicted rank: 11.80124340648056
- Reference top1 support frames: 1125
- Reference support partition: {"own": 1047, "silence": 0, "other": 78, "same_label": 0, "different_label": 78}
- Coherent cluster lengths: {"0": 9, "2": 1, "10": 2}

#### combined_repair

- Expected reference frames: 6489
- Covered reference frames: 6489
- Mean reference rank: 6.0147550935911065
- Mean predicted rank: 13.134842530125475
- Reference top1 support frames: 1125
- Reference support partition: {"own": 1044, "silence": 0, "other": 81, "same_label": 0, "different_label": 81}
- Coherent cluster lengths: {"0": 9, "2": 1, "10": 2}

#### constant_preservation

- Expected reference frames: 6489
- Covered reference frames: 6489
- Mean reference rank: 6.0147550935911065
- Mean predicted rank: 13.134456757299247
- Reference top1 support frames: 1125
- Reference support partition: {"own": 1044, "silence": 0, "other": 81, "same_label": 0, "different_label": 81}
- Coherent cluster lengths: {"0": 9, "2": 1, "10": 2}

Complete aggregate results, per-recording denominators, missingness, signed timing summaries, overlapping diagnostic flags and paired comparisons are preserved in diagnostic-summary.json.

The diagnostic does not establish which intervention would improve timing. Subsequent implementation must be justified by the measured results.

## Limitations

- Previously exposed development recordings.
- Sustained vowels are concentrated in two recordings.
- Acoustic class support is not occurrence identity.
- Strict top1 and logit margins are not calibrated probabilities.
- Frame observations are correlated.
- Reference-dependent classifications are diagnostic only.
- Cohorts can overlap; counts must not be added indiscriminately.
- No qualified pitch or voicing cache is available.
- No causal, production-readiness or independent-validation claim.
- Literature metadata, abstracts and relevant model cards were checked; complete advisory-paper HTML was not accessible in this session. No claim of independently reviewing every full text.
- Material AI assistance: ChatGPT.

## References

### [Duan2013]

Duan, Z., Fang, H., Li, B., Sim, K. C., and Wang, Y. (2013). The NUS Sung and Spoken Lyrics Corpus: A Quantitative Comparison of Singing and Speech. APSIPA ASC 2013.

https://doi.org/10.1109/APSIPA.2013.6694316

Application: Corpus identity and phone annotation provenance. The existing four-recording exposed subset is reused.

Limitation: This subset is not independent validation of the complete corpus or of Goodneighbor Blues.

### [ChangLee2017]

Chang, S., and Lee, K. (2017). Lyrics-to-Audio Alignment by Unsupervised Discovery of Repetitive Patterns in Vowel Acoustics. IEEE Access.

https://doi.org/10.1109/ACCESS.2017.2738558

Application: Repeated vowel acoustics motivate separating phoneme-class evidence from occurrence identity.

Limitation: Canonical time warping is not implemented here. Shared-label support cannot identify a unique occurrence.

### [Huang2022]

Huang, J., Benetos, E., and Ewert, S. (2022). Improving Lyrics Alignment through Joint Pitch Detection. ICASSP 2022.

https://arxiv.org/abs/2202.01646

Application: Motivates investigating alignment errors at more than one temporal scale.

Limitation: No pitch detection, line-boundary model, multitask training or new inference is performed.

### [Chu2026]

Chu, W., et al. (2026). FA-Bench: A Benchmark for Phone- and Word-Level Timestamp Accuracy in Forced Alignment and ASR on Clean and Noisy Speech. arXiv:2609.32396v2.

https://arxiv.org/abs/2609.32396v2

Application: Supports separate evaluation of known-text alignment and recognized-transcript timing.

Limitation: Speech benchmark preprint. Its benchmark results and calibration properties are not transferred to singing.

### [SOFA]

SOFA: Singing-Oriented Forced Aligner. Upstream implementation and SOFA-combined model card.

https://github.com/qiuqiao/SOFA

https://huggingface.co/Silasimo/SOFA-combined

Application: Provenance of inherited native acoustic emission scores captured in GNB-SING-18A.

Limitation: No model loading or training in this experiment. Acoustic scores are not calibrated physical probabilities.

### [Wav2Vec2]

Meta/Facebook. wav2vec2-lv-60-espeak-cv-ft. Published phoneme-recognition model card.

https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft

Application: Provenance of inherited alternate CTC evidence used by the frozen dual-disagreement flag.

Limitation: No new model inference. CTC event locations are not physical phoneme boundaries.

