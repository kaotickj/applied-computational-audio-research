# Full-song test of fixed and gap-based cuts on isolated vocals

ACAR #46 · GNB-ALT-TRANSFER-01 · Exploratory local engineering result

## Findings

The paired analysis includes 6 of six recordings (0 conditional, 0 without a usable sheet). Across 2237 scored reference words, the fixed grid incurred 567 edits (74.65% agreement). Gap cuts incurred 550 (75.41%). The grid had fewer edits on 1 songs, gap cuts on 5, with 0 ties. The same decoder saw the entire isolated vocal timeline in either arm. These are differences from embedded lyric sheets. Artist identity, singing accuracy and time saved in a real editing session were not independently verified.

| Take | Pool | Words | Fixed S / D / I | Fixed agreement | Gap S / D / I | Gap agreement | Affected lines, fixed / gap | Lines |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| R1 | A | 444 | 12 / 4 / 3 | 95.72% | 15 / 2 / 0 | 96.17% | 15 / 13 | 76 |
| R2 | A | 355 | 11 / 27 / 0 | 89.30% | 13 / 26 / 3 | 88.17% | 18 / 19 | 74 |
| R3 | B | 194 | 5 / 0 / 6 | 94.33% | 6 / 2 / 2 | 94.85% | 7 / 7 | 20 |
| R4 | B | 164 | 6 / 4 / 0 | 93.90% | 7 / 1 / 1 | 94.51% | 6 / 7 | 15 |
| R5 | C | 563 | 89 / 171 / 9 | 52.22% | 95 / 160 / 8 | 53.29% | 68 / 68 | 93 |
| R6 | C | 517 | 72 / 148 / 0 | 57.45% | 77 / 125 / 7 | 59.57% | 59 / 57 | 85 |

An asterisk marks a reference held out of pooled scores because its status or bracket interpretation was unresolved. No other track replaces it. The prespecified spelling sensitivity produced 567 and 550 edits, respectively. The [ACAR acceptance criterion][criteria] also requires no unsupported hallucinations. 0 fixed and 0 gap drafts met the numerical part of that gate (at least 98% strict agreement and zero insertions). No automatic acceptance or change to production follows from these counts.

| Review indicators | Fixed | Gap |
| --- | ---: | ---: |
| Lines affected by at least one edit | 173/363 | 171/363 |
| Whole lines deleted on the edit path | 49 | 42 |
| Repeated-line occurrences found verbatim | 77/192 | 79/192 |
| Surplus verbatim repeated-line matches | 2 | 0 |
| Short inserted words within two output positions of a cut, out of all short inserted words | 4/7 | 3/10 |
| Edits near joins across all optimal alignment paths | 115–185 | 63–196 |
| Output word positions near joins | 214/1901 | 238/1942 |
| End discrepancies caught / large end discrepancies | 0/0 | 0/0 |
| Alerts on clean last lines / clean ends | 0/5 | 0/4 |
| Optional ending alerts and replay seconds | 0 / 0 | 0 / 0 |
| Logical decode wall seconds | 172.94 | 179.76 |

Ratios with a zero denominator have no eligible observations. Near-join counts measure lexical proximity. Cuts can coincide with difficult music, silence or short words. The differences cannot identify what caused any one edit. Line counts are a review proxy without a time study. Repeated-line matches can occur in other phrases and do not establish correct placement.

## Execution

The [clock pass](https://github.com/kaotickj/applied-computational-audio-research/blob/80088c7a0f0572e0b795733313c1e4866c99c3c2/broadcast-station/experiments/GNB-ALT-TRANSFER-01-CLOCK/revisions/0001/report.md) took 694.99 seconds including preparation. Six separations took 178.6 supervised seconds. 146 unique Qwen windows, including the additional ending tests, took 389.52 supervised seconds. These are elapsed observations on a shared machine. Each arm's logical time includes the time of any identical windows reused. The clock stage is unnecessary for the fixed grid alone. The review cue uses the clock in either arm.

## Revision history

The [first attempt](https://github.com/kaotickj/applied-computational-audio-research/blob/07f354bc50297e9b180c0a954f1c747b5bc817c7/broadcast-station/experiments/GNB-ALT-TRANSFER-01/revisions/0001/execution-report.json) stopped at a synthetic assertion before the GPU stage or reference access. One remaining copy of two identical phrases admits either placement. The fixed traceback matches the later copy. Revision 2 corrects that test and adds a separate unique final phrase for the terminal-deletion check. The metrics and selection are unchanged.

## Reproduction, scope and attribution

1. This owner-directed transfer test carries forward the two prespecified variants of [GNB-ALT-CUTS-01][prior]. Six additional development takes came from three owner-designated collections. The private source and exposure inventories were checked by recording digest, family, prior assignments and indexed PCM where available. Exclude uncertain versions, known instrumentals and previously scored or exposed families. Take the first two eligible MP3s in ascending SHA-256 order per collection with embedded lyrics flagged and 150–420 second durations. Administrative inventories alone do not count as recognition. No prior recognition found in scope is a bounded claim. It cannot rule out unindexed aliases or pretraining. Pools provide collection variety, without a verified count of singers. These are exploratory transfers outside the previous acoustic comparison. No protected cohort was used.
2. Following the separation and segmentation questions in [ACAR’s earlier review][review], prepare one [HTDemucs](https://github.com/facebookresearch/demucs) vocal estimate per performance. Use local safe weights, a full 44.1 kHz stereo float decode in FFmpeg, seed 202, center by the mono mean and divide by the mono standard deviation, split inference with shifts zero and overlap 0.25, inverse normalize, average the vocal channels and save float PCM. Resample the whole mix and whole stem separately to 16 kHz mono signed PCM16. Keep all samples and permit a one-sample difference only at the exclusive endpoint. Verify both concatenated stem partitions against the same PCM digest.
3. As in [Sourada and Hajič][midpoints], seek gaps indicated by an independent recognizer. [Faster-whisper](https://github.com/SYSTRAN/faster-whisper) 1.2.1 and CTranslate2 4.9.1 use large-v3 INT8 on each complete mix, English, beam 1, temperature 0, previous context disabled, VAD disabled, word timestamps on. Only successive segment times select cuts. Use methods.py gaps and partition. Take the latest positive gap midpoint between 20 and 30 seconds after the last boundary, otherwise advance 30 seconds. Compare with a 30-second fixed grid. Never discard the last remainder. Use separate fresh [Handy](https://github.com/cjpais/Handy) 0.10.1 file invocations with the [Qwen3-ASR 1.7B Q8_0 model][qwen] and --transcribe-file, --model, --device-index 0, --json. Confirm Vulkan0 on the AMD Radeon RX 7600 XT. No hints or reference input. Decode once per unique PCM window, retaining empty outputs and any repetition or length stops as empty for scoring. Join in order with spaces. No language-model merge, deduplication, unknown-word masking or adaptive retries.
4. Freeze ending decisions before opening any lyric text. Reuse the [previous ending test][prior] and the separate review concern raised by [Borodin et al.][ends]. Compare each draft with separate final 60-second mix and stem decodes. Require both rightmost three-token anchors to imply three or more extra or missing words in the same direction. For a short draft require a matching Whisper suffix anchor followed by two later words with at least two nonquiet 20 ms stem frames each. For an extra tail require three final seconds of low energy. Quiet means RMS below 10% of peak, adapting the energy idea of [Syed et al.][energy]. These views share sources and models. Never add or remove words. Score up to one optional 60-second replay against a proxy of at least three terminal insertions or deletions. A clean end requires an unchanged final line and no terminal insertions or deletions. Other cases remain indeterminate. No conclusion about whether extra sounds were sung.
5. Use the embedded reference on that exact MP3 only after all hypotheses and cues are frozen. Retain raw fields, versioned decisions and normalized digests privately. The v1 parser in evaluate.py distinguishes structural directions from role-tagged words and preserves unresolved spans conditionally. Any additional marker decisions are made from the markers alone, blind to both predictions. Preserve word order, non-bracketed text and repeats. Score with [ACAR’s existing scorers][scores] and report the same one accepted split-compound sensitivity separately. Strict lowercase ASCII word tokens retain internal apostrophes and ignore punctuation and digits. S, D and I count unit substitutions, deletions and insertions. Agreement is one minus (S+D+I) divided by reference words. Resolve equal traceback costs in diagonal, deletion, insertion order. Charge insertions to the following line, or the last line at the end. An all-deleted line has every reference token deleted. For identical repeated reference lines of at least three words count disjoint exact occurrences in the draft per phrase, capped at expected counts, with surplus matches separate.
6. Short insertions are one- or two-token insertion runs. Count each inserted token at most once if within the last two or first two output tokens adjoining an internal cut. Keep the all-optimal-path near-cut bounds for all edits separately, including deletions at the intervening gaps. Run evaluate.py with Python 3.11+ alongside the three sibling scorers to exercise the synthetic checks. Pass the cleaned sheet, list of unmodified blocks and either an empty mapping or the privately frozen split-compound mapping to measure. The public spelling fixture is synthetic. The [preceding study][prior] supplies historical repeat, real-vocal and nonvocal controls using the same engine. Those are carry-forward checks only. No fresh negative controls or measured improvements to timing are claimed here.

Recordings, track digests, reference text, private annotations and drafts remain local. The code, counts and clock data permit consistency checks. Exact replication requires authorized source access. ChatGPT and Codex assisted the project owner with design, code, analysis and reporting. No external inference, retraining or application change.

[prior]: https://github.com/kaotickj/applied-computational-audio-research/blob/4bbaff1c53412db2f86e971263bf6a2c14bdf29a/broadcast-station/experiments/GNB-ALT-CUTS-01/revisions/0001/report.md
[review]: https://github.com/kaotickj/applied-computational-audio-research/blob/cfee281db23a4128bef1453f29abd104bef31f75/broadcast-station/experiments/GNB-ALT-BASELINE-01/revisions/0001/report.md
[midpoints]: https://futuremirex.com/portal/wp-content/uploads/2026/lyrics-transcription/UFAL-PMCG-Qwen-ASR.pdf
[qwen]: https://huggingface.co/handy-computer/Qwen3-ASR-1.7B-gguf/tree/92282af1610a2db19d66f2bef1e260f5deca782d
[energy]: https://arxiv.org/html/2506.15514v1
[ends]: https://arxiv.org/abs/2608.15940
[scores]: https://github.com/kaotickj/applied-computational-audio-research/tree/24421ec77aab07137b38a9677ad569bf18151055/broadcast-station/experiments/GNB-CONSENSUS-01/revisions/0002
[criteria]: https://github.com/kaotickj/applied-computational-audio-research/blob/bdadf481cf72e3fbc3bf5bc896d80083c737d6cf/AGENTS.md
