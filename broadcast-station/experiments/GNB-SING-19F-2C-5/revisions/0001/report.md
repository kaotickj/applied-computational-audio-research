# GNB-SING-19F-2C-5: Cached comparative acoustic diagnostic

Previously exposed natural development corpus.

No neural inference or new alignment predictions.

## Matched acoustic classification

| Cohort | Occurrences | Frames | SOFA | Alternate | FALCON | FALCON only |
|---|---:|---:|---:|---:|---:|---:|
| all_lexical | 1846 | 21496 | 51.000% | 31.183% | 38.519% | 2593 |
| all_vowels | 782 | 15195 | 45.515% | 16.321% | 41.316% | 2431 |
| sustained | 87 | 6378 | 43.227% | 16.902% | 42.631% | 1157 |
| sustained_severe | 12 | 939 | 32.907% | 10.863% | 34.398% | 181 |
| sustained_successful | 59 | 4232 | 44.164% | 21.503% | 47.755% | 822 |
| sustained_nonsevere_failure | 16 | 1207 | 47.970% | 5.468% | 31.069% | 154 |
| ordinary_vowels | 695 | 8817 | 47.170% | 15.901% | 40.365% | 1274 |
| all_severe | 45 | 1388 | 33.285% | 19.669% | 36.311% | 251 |
| repeated_adjacent | 22 | 172 | 83.721% | 50.000% | 55.814% | 5 |
| merged_adjacent | 4 | 219 | 80.365% | 8.219% | 24.658% | 4 |
| aa_ao_merged | 95 | 1973 | 53.827% | 8.464% | 50.329% | 353 |
| adjacent_controls | 170 | 1381 | 63.650% | 50.398% | 29.689% | 43 |

## Interpretation constraints

- The comparison uses a shared 37-class mapping.
- Native unmerged diagnostics are separately preserved.
- Class support is not transcription accuracy.
- Cosine dissimilarity is not boundary probability.
- CTC blank is not physical silence.
- Interior controls may contain musical note changes.
- Frame observations are temporally correlated.
- Four exposed recordings do not establish independent validation.
- No parameter selection, decoder fusion or production promotion.

## Research attribution

- Rousso, R., Cohen, E., and Keshet, J. (2026). Fully Differentiable Neural Forced Alignment via Soft Dynamic Programming. (https://doi.org/10.48550/arXiv.2606.25460). FALCON acoustic representations and adjacent latent transition evidence.
- FALCON pinned author implementation (https://github.com/MLSpeech/FALCON/blob/3d6e3d876ebaf2472757720d92222d55dd7410f8/utils.py). Explicit TIMIT-to-LeeHon class mapping. Code-derived mapping, not acoustic equivalence.
- Duan, Z., Fang, H., Li, B., Sim, K. C., and Wang, Y. (2013). The NUS Sung and Spoken Lyrics Corpus: A Quantitative Comparison of Singing and Speech. (https://doi.org/10.1109/APSIPA.2013.6694316). Corpus and annotation provenance.
- SOFA: Singing-Oriented Forced Aligner (https://github.com/qiuqiao/SOFA/blob/9549c6a86d16019c817eefe4bb8183405da524cc/modules/task/forced_alignment.py). Inherited boundary transformation and native SOFA acoustic evidence.
- Meta/Facebook. wav2vec2-lv-60-espeak-cv-ft. Published phoneme-recognition model card. (https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft). Frozen alternate CTC acoustic evidence.

AI assistance: ChatGPT.
