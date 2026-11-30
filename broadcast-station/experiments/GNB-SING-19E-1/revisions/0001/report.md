# GNB-SING-19E-1: Exact probabilistic occupancy qualification

## Research question

Can the existing ordered occupancy objective be evaluated with exact maximum-path and normalized alternative-path calculations without changing its topology or hard output?

## Methodology and research attribution

The investigation of soft path aggregation is motivated by Rousso, Cohen and Keshet [Rousso2026]. Their speech training approach is not implemented here.

The forward-backward and maximum-path recurrence follows established dynamic-programming principles [Rabiner1989]. Our occurrence-specific graph and interval-mass qualification are applications to the existing research decoder.

Duration compression reported by Kim and Lee [KimLee2026] motivates distinguishing onset evidence from complete phoneme occupancy. No duration correction is fitted.

The objective uses the original acoustic and entry scores with temperature fixed at 1.0. Optional silence, mandatory lexical occupancy, minimum-duration substates and predecessor ordering remain unchanged.

Joint entry/exit interval mass is calculated directly, not as the product of marginal probabilities.

The maximum-score deficit for a constrained event and the difference between constrained and unrestricted log partition functions are distinct quantities.

The exhaustive duration oracle is independent of the dynamic-programming recurrence.

## Primary internal evidence

https://github.com/kaotickj/applied-computational-audio-research/tree/f7c8786bc4d2b4392600a0d3b0edf1c2eb6f0811/broadcast-station/experiments/GNB-SING-19C-2/revisions/0001

https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7278279158

https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7278432223

## Qualification results

| Test | Result |
| --- | ---: |
| cases | 360 |
| feasible | 246 |
| impossible | 114 |
| oracle paths enumerated | 5745 |
| basic hard path comparisons | 174 |
| expanded hard path comparisons | 72 |
| entry exit joint comparisons | 516 |
| k best comparisons | 246 |
| feasible constraints | 198 |
| impossible constraints | 294 |
| score shift comparisons | 246 |
| repeated label cases | 216 |
| uniform tie cases | 120 |
| extreme score cases | 120 |
| maximum log partition residual | 7.275957614183426e-12 |
| maximum probability mass residual | 1.4551915228366852e-11 |
| hard path reproduction passed | True |
| partition normalization passed | True |
| joint interval mass passed | True |
| k best distinct boundaries passed | True |
| constrained partition passed | True |
| numerical stability passed | True |

## Limitations

- Synthetic qualification only.
- No natural recordings or timing references accessed.
- No evidence of natural-recording timing improvement.
- Full interval matrices and exhaustive enumeration are limited to tiny synthetic graphs.
- Hard repair comparison uses a disclosed CPU port of the original torch recurrence, not actual ROCm execution.
- Production-scale memory and runtime are unqualified.
- Model-relative path mass is not calibrated physical boundary probability.
- No external model code, weights or training data imported.
- No production changes or parameter fitting.
- Material AI assistance: ChatGPT.

## References

### [Rousso2026]

Rousso, R., Cohen, E., and Keshet, J. (2026). Fully Differentiable Neural Forced Alignment via Soft Dynamic Programming. arXiv:2606.25460.

https://arxiv.org/abs/2606.25460

Application: Motivates comparing maximum-score alignment with soft aggregation of alternative paths.

Limitation: Speech model and differentiable training research; neither the FALCON model nor its implementation is imported or validated here.

### [Rabiner1989]

Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE, 77(2), 257-286.

https://doi.org/10.1109/5.18626

Application: Established forward-backward and maximum-path dynamic-programming methodology.

Limitation: Our graph uses existing unnormalized acoustic and entry scores, not a newly fitted generative HMM.

### [KimLee2026]

Kim, H., and Lee, K. (2026). Vocal Music under Phoneme-Conditional Analysis. arXiv:2608.30823v1.

https://arxiv.org/abs/2608.30823

Application: Duration-bias observations reported in section 3.4 motivate distinguishing accurate onsets from accurate complete occupancy.

Limitation: Section 3.4 details were reviewed by the coordinator in issue comment 7278279158. Publication metadata and abstract were independently verified by the worker. No independent full-text replication claimed. NUS overlap prevents independent validation; their duration bins are not correction thresholds.

