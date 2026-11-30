# GNB-SING-19E-2A: Scalable probabilistic occupancy

## Research question

Can the qualified exact occupancy objective be evaluated on representative synthetic repair-window sizes without quadratic joint interval storage?

## Methodology and attribution

Forward-backward and maximum-path computation follow established dynamic-programming methodology [Rabiner1989].

Comparison of hard alignment and normalized alternative paths is motivated by [Rousso2026]. Joint interval diagnostics are motivated by duration-compression evidence [KimLee2026]. No external algorithm implementation or model weights are imported.

The compact backpointer implementation and selected interval queries are new engineering contributions to the existing qualified research graph.

The existing graph, entry scores, acoustic scores, predecessor order, minimum occupancy and temperature remain unchanged.

Entry and exit events are constrained directly on graph transitions. Joint interval mass is computed from prefix, internal occupancy and suffix scores, not the product of separate boundary marginals.

The constrained maximum-score deficit and normalized log event mass remain distinct measurements.

Core retained arrays scale with frames times states times bounded alternative count, plus linear occurrence-boundary arrays. Reported process peak RSS includes the interpreter, parent imports, tests and temporary allocations, not just solver arrays.

## Internal provenance

https://github.com/kaotickj/applied-computational-audio-research/tree/167bbd80d699726a7c812bd966d8bc39ba2236a5/broadcast-station/experiments/GNB-SING-19E-1/revisions/0001

https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7278588709

https://github.com/kaotickj/applied-computational-audio-research/issues/46#issuecomment-7284876702

## Results

| Measurement | Result |
| --- | ---: |
| new tiny cases | 96 |
| feasible tiny cases | 60 |
| impossible tiny cases | 36 |
| parent hard path comparisons | 60 |
| oracle paths enumerated | 1696 |
| selected interval queries | 6704 |
| feasible events | 108 |
| impossible events | 120 |
| multi occurrence events | 48 |
| score shift comparisons | 60 |
| maximum log partition residual | 1.4551915228366852e-11 |
| maximum probability mass residual | 1.4551915228366852e-11 |
| stress cases | 3 |
| maximum stress frames | 24000 |
| maximum stress occurrences | 48 |
| all hard paths reproduced | True |
| selected joint queries qualified | True |
| multi occurrence constraints qualified | True |
| compact alternatives qualified | True |
| full joint matrices in scalable solver | False |

## Synthetic scalability results

| Frames | Occurrences | Solver seconds | Core array bytes |
| ---: | ---: | ---: | ---: |
| 256 | 5 | 0.011185 | 202838 |
| 3072 | 17 | 0.173112 | 7766306 |
| 24000 | 48 | 2.042533 | 167952817 |

## Limitations

- Synthetic CPU qualification only.
- No natural recordings, timing references or new inference.
- No actual ROCm parity established.
- No physical-boundary calibration established.
- No independent natural-recording validation.
- Retained array accounting is not total peak memory.
- Exhaustive oracle enumeration is confined to tiny fixtures.
- Full interval matrices are used only by tiny test oracles.
- No production deployment or parameter fitting.
- Historical application handoff headings describing 19D-2 and 19E-1 as guarded ROCm comparisons were inherited reporting-template wording, not the actual scientific execution. Immutable evidence is unchanged.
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

