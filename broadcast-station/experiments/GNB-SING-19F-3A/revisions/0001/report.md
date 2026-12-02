# GNB-SING-19F-3A: Joint-pitch checkpoint static qualification

Private research acquisition and static inspection.

Completed: True

| Checkpoint | Bytes | Serialization | Acquisition |
|---|---:|---|---|
| checkpoint_Baseline | 57289716 | zip | downloaded_verified |
| checkpoint_MTL | 68900020 | zip | downloaded_verified |
| checkpoint_BDR | 1858932 | zip | downloaded_verified |

## Limitations

- Static inspection does not establish safe model loading.
- No runtime qualification or acoustic inference was performed.
- Native clocks and checkpoint architecture remain unverified at runtime.
- No recognition, alignment or production readiness claim.
- No authorization for unrestricted checkpoint redistribution.

## References

- Huang, J., Benetos, E., and Ewert, S. (2022). Improving Lyrics Alignment Through Joint Pitch Detection. ICASSP, pp. 451-455. (https://arxiv.org/abs/2202.01646). Joint phoneme recognition and pitch supervision.
- Pinned author implementation (https://github.com/jhuang448/LyricsAlignment-MTL/tree/dde51396875c65fd4fd4cc8f0c523fffec1002be). Published baseline, multitask and boundary checkpoints.
- Meseguer-Brocal, Cohen-Hadria and Peeters (2020). Creating DALI, a Large Dataset of Synchronized Audio, Lyrics, and Notes. (https://zenodo.org/records/2577915). Training corpus provenance and rights limitations.

AI assistance: ChatGPT.
