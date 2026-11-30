# GNB-SING-19E-2B: Natural-recording occupancy diagnosis

## Research question

Can reference-compatible phoneme intervals be represented under the original repair-region topology, and how competitive are their maximum scores and normalized path masses?

## Methodology and attribution

The NUS corpus and phone annotations are attributed to Duan et al. [Duan2013]. SOFA and alternate Wav2Vec2 acoustic evidence are inherited from frozen model captures [SOFA; Wav2Vec2]. No model is reloaded.

Forward-backward calculation follows established dynamic-programming methodology [Rabiner1989]. Soft path aggregation is motivated by [Rousso2026], while duration-stratified evaluation addresses the duration-compression motivation in [KimLee2026].

The original repair objectives and qualified scalable solver remain unchanged. External methods are not reimplemented or independently validated here.

All unconstrained marginals, hard interval log masses, alternatives, objective arrays and occurrence identities are frozen before timing reference access.

Reference events require both boundaries to fall within 100 ms of their annotations. Event feasibility, maximum score deficit and normalized log partition difference are distinct measurements.

Duration strata were prespecified for descriptive evaluation, not as learned correction thresholds.

## Internal primary evidence

https://github.com/kaotickj/applied-computational-audio-research/tree/f7c8786bc4d2b4392600a0d3b0edf1c2eb6f0811/broadcast-station/experiments/GNB-SING-19C-2/revisions/0001

https://github.com/kaotickj/applied-computational-audio-research/tree/d1f9ec54a498e163486b2ff50b6d61ea3edaba96/broadcast-station/experiments/GNB-SING-19E-2A/revisions/0001

https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7285301542

## Results

### local_acoustic_control

- Severe sustained occurrences: 12
- Covered: 12
- Geometry: {"feasible": 12}
- Feasible events: 12
- Zero-deficit events: 0
- Positive-deficit events: 12
- Score deficit distribution: {"count": 12, "mean": 281.30695188266594, "median": 201.32545025832792, "p05": 33.71253808773599, "p95": 664.9904437521728, "minimum": 33.71253808773599, "maximum": 731.1521436129706}
- Log event mass distribution: {"count": 12, "mean": -280.56849477606437, "median": -203.94854486899385, "p05": -668.986677347273, "p95": -30.65891685578299, "minimum": -739.7014885409908, "maximum": -30.65890705414131}

### combined_repair

- Severe sustained occurrences: 12
- Covered: 12
- Geometry: {"feasible": 12}
- Feasible events: 12
- Zero-deficit events: 0
- Positive-deficit events: 12
- Score deficit distribution: {"count": 12, "mean": 265.67470979769, "median": 202.88924593458887, "p05": 7.032204676280344, "p95": 655.3038726726884, "minimum": 7.032204676280344, "maximum": 716.7973772842652}
- Log event mass distribution: {"count": 12, "mean": -263.87107554903076, "median": -201.42280436539113, "p05": -658.8589007081201, "p95": -2.561154786136876, "minimum": -724.3626418401673, "maximum": -2.561144984893872}

### constant_preservation

- Severe sustained occurrences: 12
- Covered: 12
- Geometry: {"feasible": 12}
- Feasible events: 12
- Zero-deficit events: 0
- Positive-deficit events: 12
- Score deficit distribution: {"count": 12, "mean": 327.6570564138032, "median": 226.34216610766134, "p05": 111.73960560139469, "p95": 706.1538726726887, "minimum": 83.01624893972803, "maximum": 829.7973772842661}
- Log event mass distribution: {"count": 12, "mean": -327.55085428220747, "median": -223.86460885951828, "p05": -709.4388934792183, "p95": -115.50252699498274, "minimum": -836.7184569558658, "maximum": -90.17252381189428}

### acoustic_preservation

- Severe sustained occurrences: 12
- Covered: 12
- Geometry: {"feasible": 12}
- Feasible events: 12
- Zero-deficit events: 0
- Positive-deficit events: 12
- Score deficit distribution: {"count": 12, "mean": 271.8354438670719, "median": 202.88924593458864, "p05": 7.032204676280344, "p95": 688.1063933882505, "minimum": 7.032204676280344, "maximum": 789.6918677632921}
- Log event mass distribution: {"count": 12, "mean": -271.3395482084555, "median": -203.60707130827632, "p05": -692.140252112559, "p95": -3.640441299008535, "minimum": -798.262703341914, "maximum": -3.6404338200845814}

### strong_acoustic_preservation

- Severe sustained occurrences: 12
- Covered: 12
- Geometry: {"feasible": 12}
- Feasible events: 12
- Zero-deficit events: 0
- Positive-deficit events: 12
- Score deficit distribution: {"count": 12, "mean": 277.90998474032403, "median": 202.88924593458864, "p05": 7.032204676280344, "p95": 720.9089141038121, "minimum": 7.032204676280344, "maximum": 862.586358242318}
- Log event mass distribution: {"count": 12, "mean": -277.51847571838863, "median": -203.70148127702464, "p05": -724.8894091924575, "p95": -3.8493155025370016, "minimum": -871.0261965690497, "maximum": -3.8493088706190974}

Complete profile, cohort, duration-stratified, paired and anonymized recording results appear in diagnostic-summary.json.

## Limitations

- Previously exposed natural development recordings.
- Sustained occurrences concentrated in two recordings.
- Probabilities are conditional on the original repair window and its objective, not calibrated whole-recording physical-boundary probabilities.
- Outside-region occurrences are included in timing denominators but have no window probability diagnostic.
- Individual feasible events do not imply simultaneous multi-occurrence feasibility.
- Objective scores from different profiles are not pooled.
- No reference-selected correction or new predictions.
- No new audio acquisition, waveform reading or inference.
- No actual ROCm execution or production promotion.
- No independent natural validation.
- References inherit previously documented source-access limitations; no new full-text literature review claimed.
- Restricted primary features and occurrence-level records remain local.
- Material AI assistance: ChatGPT.

## References

### [Rabiner1989]

Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE, 77(2), 257-286.

https://doi.org/10.1109/5.18626

Application: Forward-backward and maximum-path dynamic-programming methodology.

Limitation: The present graph uses frozen acoustic and entry scores, not a newly estimated generative HMM.

### [Rousso2026]

Rousso, R., Cohen, E., and Keshet, J. (2026). Fully Differentiable Neural Forced Alignment via Soft Dynamic Programming. arXiv:2606.25460.

https://arxiv.org/abs/2606.25460

Application: Motivates comparing hard alignment with normalized alternative-path aggregation.

Limitation: No external model, training procedure, or source implementation is imported. Speech evidence does not establish singing performance.

### [KimLee2026]

Kim, H., and Lee, K. (2026). Vocal Music under Phoneme-Conditional Analysis. arXiv:2608.30823v1.

https://arxiv.org/abs/2608.30823

Application: Duration-bias findings motivate joint interval diagnostics rather than onset-only confidence.

Limitation: Inherited literature motivation from 19E-1 and coordinator comment 7278279158. No new full-text replication, threshold transfer, or independent natural validation is claimed.

### [Duan2013]

Duan, Z., Fang, H., Li, B., Sim, K. C., and Wang, Y. (2013). The NUS Sung and Spoken Lyrics Corpus: A Quantitative Comparison of Singing and Speech. APSIPA ASC 2013.

https://doi.org/10.1109/APSIPA.2013.6694316

Application: Corpus identity and phone annotation provenance. The existing four-recording exposed subset is reused.

Limitation: This subset is not independent validation of the complete corpus or of Goodneighbor Blues.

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

