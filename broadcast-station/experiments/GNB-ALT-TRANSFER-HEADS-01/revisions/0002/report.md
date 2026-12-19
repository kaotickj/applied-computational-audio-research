# What changed after removing plain section headings?

ACAR #46 · Exploratory reference audit · Local analysis of six previously scored recordings

The gap-based cuts had fewer edits on 5 of six recordings and the fixed grid on 1. The same Qwen model and isolated vocals were used throughout. After removing six structural labels, the 30-second grid required **561 edits on 2231 words (74.85% agreement)**. Whisper gap cuts required **544 (75.62%)**. No draft passed the 98% strict, zero-insertion threshold. The data support assisted drafting only. They do not establish how many exact words were sung, how long manual correction takes or whether word timing improved.

## Why the counts changed

One embedded sheet contained six plain-text section names outside brackets. Marker inspection identified these labels and a separate four-response ambiguity after all predictions and cue decisions were frozen and before examining scores. The [original score record][primary] remains unchanged. This audit reproduces its rows from the private hypotheses, then removes only those six section names from the R2 scoring copy. No new model calls were made and no hypotheses, audio, timing, metadata, thresholds or cue decisions were modified.

| Metric | Fixed | Gap-based |
| --- | ---: | ---: |
| Before label removal, edits / words | 567 / 2237 | 550 / 2237 |
| After label removal, substitutions / deletions / insertions | 195 / 348 / 18 | 213 / 310 / 21 |
| Edits allowing the previously accepted compound spacing | 561 | 544 |
| Lines with an edit | 167 / 357 | 165 / 357 |
| Whole lines deleted on the edit path | 43 | 36 |
| Repeated lines matched verbatim, by occurrence | 77 / 192 | 79 / 192 |
| Surplus repeated-line matches | 2 | 0 |
| Short inserted words within two positions of cuts | 4 / 7 | 3 / 10 |
| Alerts for a terminal discrepancy | 0 | 0 |

## Paired results with structural labels removed

| ID | Pool | Words | Fixed S / D / I | Fixed agreement | Gap S / D / I | Gap agreement | Whole lines lost, fixed / gap |
| --- | --- | ---: | --- | ---: | --- | ---: | --- |
| R1 | A | 444 | 12 / 4 / 3 | 95.72% | 15 / 2 / 0 | 96.17% | 0 / 0 |
| R2 | A | 349 | 11 / 21 / 0 | 90.83% | 13 / 20 / 3 | 89.68% | 3 / 3 |
| R3 | B | 194 | 5 / 0 / 6 | 94.33% | 6 / 2 / 2 | 94.85% | 0 / 0 |
| R4 | B | 164 | 6 / 4 / 0 | 93.90% | 7 / 1 / 1 | 94.51% | 0 / 0 |
| R5 | C | 563 | 89 / 171 / 9 | 52.22% | 95 / 160 / 8 | 53.29% | 21 / 20 |
| R6 | C | 517 | 72 / 148 / 0 | 57.45% | 77 / 125 / 7 | 59.57% | 19 / 13 |

## Why a single percentage is misleading

The table below groups takes by the original selection pools. Each contains only two performances. These descriptive figures cannot isolate genre, production effects or singer identity.

| Pool | Reference words | Fixed edits | Gap edits | Fixed agreement | Gap agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 793 | 51 | 53 | 93.57% | 93.32% |
| B | 358 | 21 | 19 | 94.13% | 94.69% |
| C | 1080 | 489 | 472 | 54.72% | 56.30% |

R5 includes four plausible lexical responses within brackets in a call-and-response section. The primary reference preserves them. Excluding just those four spans as a sensitivity check changes R5 from 269 and 263 edits over 563 words to 277 and 271 over 551 words, respectively. No other repeats were dropped or rearranged. Exact placement, whether each response was performed and any mismatch between the written arrangement and the recording still require independent audio evidence.

The two pool C performances contribute 472 of 544 gap-method edits. The gap method lost fewer complete lines overall but produced more inserted words. The near-join counts cannot establish causation. The cut positions are lexical approximations. A deleted line on a particular edit path does not prove the singer performed a line that the model skipped.

The terminal test had no three-word terminal insertion or deletion cases to detect. R3's extra full-mix ending check stopped for repetition, leaving no usable anchor. It cannot be counted as evidence for correct coverage. All twelve main drafts finished without a repetition stop. A clean ending also cannot rule out a missing middle passage.

## Reproduction and provenance

Use the same local [six-song recordings, frozen decisions and word-scoring code][primary] from GNB-ALT-TRANSFER-01 revision 2. The [paired sample clocks][clocks] covered every sample. Run normalize_labels.py with Python 3.11 or later for the isolated shape checks. On R2 only, apply structural to the v1 normalized sheet, removing the six heading lines at zero-based positions 0, 9, 19, 30, 48 and 67. Confirm equivalence to removing raw lines 0, 9, 19, 30, 48 and 69 before the original bracket decisions. Preserve the other five normalized sheets. For the alternate R5 reference only, remove zero-based bracket occurrences 31–34 inclusive from the raw text and retain all other marker decisions. Call the same evaluate.measure with each reference and each saved ordered block sequence. Pooled agreement is one minus total unit edits divided by total reference words. Per-line and boundary conventions are those of the source report. Use [the earlier scorer provenance][prior] and the original [segmentation rationale][segment] for interpretation. The project owner supplied authoritative embedded-text scope and spelling conventions. ChatGPT and Codex assisted with software, checks and reporting. Media, text, local machine details, hashes of private inputs and unredacted receipts stay private. No deployment or change to product defaults.

[primary]: https://github.com/kaotickj/applied-computational-audio-research/blob/618506fbd87f65f3dff58c1411b5b7c68cc2e858/broadcast-station/experiments/GNB-ALT-TRANSFER-01/revisions/0002/report.md
[clocks]: https://github.com/kaotickj/applied-computational-audio-research/blob/80088c7a0f0572e0b795733313c1e4866c99c3c2/broadcast-station/experiments/GNB-ALT-TRANSFER-01-CLOCK/revisions/0001/report.md
[prior]: https://github.com/kaotickj/applied-computational-audio-research/tree/24421ec77aab07137b38a9677ad569bf18151055/broadcast-station/experiments/GNB-CONSENSUS-01/revisions/0002
[segment]: https://futuremirex.com/portal/wp-content/uploads/2026/lyrics-transcription/UFAL-PMCG-Qwen-ASR.pdf

## Report provenance

The [first reference audit](https://github.com/kaotickj/applied-computational-audio-research/blob/2dd693db4ea992decc7c168b679cbb6f5330b3a0/broadcast-station/experiments/GNB-ALT-TRANSFER-HEADS-01/revisions/0001/execution-report.json) saved the scores and normalization helper before an isolated report import failed. Revision 2 renders those identical, hash-checked files. No inference or scoring was repeated.
