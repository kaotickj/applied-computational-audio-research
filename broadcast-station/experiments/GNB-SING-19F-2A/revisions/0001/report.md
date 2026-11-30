# GNB-SING-19F-2A: Cached SOFA boundary-head diagnostic

## Methodology

SOFA boundary-head outputs were captured previously using ROCm in GNB-SING-18A. The exact pinned source and capture identities were verified [1,3].

Native edge logits and the original documented sigmoid/rescale/adjacent-frame transformation were evaluated separately. The NumPy transformation is a numerical emulation, not a claim of GPU parity.

Reference-free scores, interior plateau maxima, clocks and baseline occurrence identities were frozen before timing annotation access.

Evaluation uses the inherited 100 ms endpoint tolerance and frozen NUS development cohort [2,4,5].

Peak amplitude and density accompany proximity. No reference-directed repair or prediction substitution is performed.

## Results

### all_lexical

- Occurrences: 1846
- Original hard joint successes: 1640
- Original severe failures: 45
- Native mapped top1: 53.75928538475425
- Reference joint boundary evidence coverage: 1846
- Both reference endpoints have nearby peaks: 1846

### all_vowels

- Occurrences: 782
- Original hard joint successes: 667
- Original severe failures: 26
- Native mapped top1: 49.314678681527155
- Reference joint boundary evidence coverage: 782
- Both reference endpoints have nearby peaks: 782

### sustained

- Occurrences: 87
- Original hard joint successes: 59
- Original severe failures: 12
- Native mapped top1: 49.096276112624885
- Reference joint boundary evidence coverage: 87
- Both reference endpoints have nearby peaks: 87

### sustained_severe

- Occurrences: 12
- Original hard joint successes: 0
- Original severe failures: 12
- Native mapped top1: 17.59901371551857
- Reference joint boundary evidence coverage: 12
- Both reference endpoints have nearby peaks: 12

### sustained_successful

- Occurrences: 59
- Original hard joint successes: 59
- Original severe failures: 0
- Native mapped top1: 56.247004860683234
- Reference joint boundary evidence coverage: 59
- Both reference endpoints have nearby peaks: 59

### sustained_nonsevere_failure

- Occurrences: 16
- Original hard joint successes: 0
- Original severe failures: 0
- Native mapped top1: 48.55463596017752
- Reference joint boundary evidence coverage: 16
- Both reference endpoints have nearby peaks: 16

### ordinary_failed

- Occurrences: 87
- Original hard joint successes: 0
- Original severe failures: 14
- Native mapped top1: 22.166986781154673
- Reference joint boundary evidence coverage: 87
- Both reference endpoints have nearby peaks: 87

### adjacent_controls

- Occurrences: 170
- Original hard joint successes: 135
- Original severe failures: 13
- Native mapped top1: 58.905534748231375
- Reference joint boundary evidence coverage: 170
- Both reference endpoints have nearby peaks: 170


## Limitations

- Boundary peaks are not phoneme identities.
- Nearby peaks do not establish a legal alignment.
- Dense or weak peaks may inflate proximity coverage.
- Raw and transformed amplitudes have different semantics.
- No terminal boundary evidence is extrapolated.
- A sustained vowel may contain musical note changes.
- SOFA heads are correlated, not independent reviewers.
- Only four previously exposed development recordings.
- No new model loading, inference, fitting or deployment.
- No blind recognition acceptance claim.
- Prospective blind recognition still requires >=98% normalized accuracy and zero unsupported hallucinations or word insertions.
- Material AI assistance: ChatGPT.

## References

[1] SOFA: Singing-Oriented Forced Aligner. Pinned upstream implementation.

https://github.com/qiuqiao/SOFA/blob/9549c6a86d16019c817eefe4bb8183405da524cc/modules/task/forced_alignment.py

Separate boundary head and original sigmoid/rescale/adjacent-frame transformation.

Same-model evidence, not an independent reviewer or calibrated boundary probability.

[2] Duan et al. (2013). The NUS Sung and Spoken Lyrics Corpus: A Quantitative Comparison of Singing and Speech.

https://doi.org/10.1109/APSIPA.2013.6694316

Inherited corpus and annotation provenance.

Previously exposed development recordings.

[3] GNB-SING-18A, revision 1.

https://github.com/kaotickj/applied-computational-audio-research/tree/4c4ce61af448788736846f24c5866f8ac336274d/broadcast-station/experiments/GNB-SING-18A/revisions/0001

Frozen ROCm acoustic outputs.



[4] GNB-SING-19E-2B, revision 1.

https://github.com/kaotickj/applied-computational-audio-research/tree/e1a3ea66dc511a6d2904df100c0a926f6bb1f73d/broadcast-station/experiments/GNB-SING-19E-2B/revisions/0001

Frozen alignment paths and failure cohorts.



[5] GNB-SING-19F-1, revision 1.

https://github.com/kaotickj/applied-computational-audio-research/tree/27528e479792588da3e3a77a633be72cccf0bb75/broadcast-station/experiments/GNB-SING-19F-1/revisions/0001

Frozen class-rank evidence and cohort controls.



