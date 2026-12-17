# A practical full-song baseline for local lyric recognition

ACAR [issue 46](https://github.com/kaotickj/applied-computational-audio-research/issues/46) · GNB-ALT-BASELINE-01 · 17 December 2026 · Exploratory evidence review and reanalysis

**Start with Qwen3-ASR 1.7B. Test whether better phrase boundaries and a better choice of input can reduce missed or invented words.** Keep the exact full mix as well as any vocal estimate. The most competitive small entrant in a recent challenge used a separate recognizer to decide where to cut the song. Letting a language model rewrite those words gave higher error rates on every test set in the same comparison. A much larger system did benefit from fusion. The evidence supports testing distinct roles for different models.

This targeted review considers English song recognition, full-song or multilingual benchmarks that include English, public methods with enough detail to inform a local test, and explicitly labeled vendor claims. Searches covered MIREX, ISMIR, ICME workshops, arXiv, Google, YouTube, Spotify, AudioShake and model or evaluation repositories. This is a selection of quantitative anchors, not an exhaustive leaderboard. No new audio was decoded, uploaded or independently auditioned.

## What to beat

Word error rate (WER) counts substitutions, deletions and insertions per reference word. Lower is better. One minus WER is reference agreement and cannot certify what a vocalist actually sang.

| Full-song test | Best MIREX entry | Whisper | Qwen with Whisper cuts | Two drafts merged by Qwen3-8B | Added error from merging vs Qwen |
|---|---:|---:|---:|---:|---:|
| Jam-ALT, four languages | 14.70% | 28.60% | 25.93% | 26.22% | +0.29 points |
| MUSDB-ALT, English | 16.17% | 27.40% | 21.81% | 23.62% | +1.81 points |
| JamendoLyrics++, English | 17.68% | 26.25% | 21.44% | 24.95% | +3.51 points |

**Published measurements.** WER from the [MIREX 2026 results][1], independently checked against the [December 16 snapshot][2]. The rightmost differences are our arithmetic. The sets contain 79, 39 and 80 songs respectively [1, 4, 5]. Keep each row separate. The additional English set uses a reduced scoring scheme. For the winning entry, the organizers report author-supplied outputs for the Spanish Jam-ALT subset and MUSDB-ALT after 32 GB V100 memory failures. Neither full reproducibility on that GPU nor equivalence to a local run is established.

- **The winning pipeline.** [Frangiadaki and colleagues][3] found boundaries from Demucs mdx_extra vocals, recognized the original mix with Whisper large-v3 and kept word timing in a second pass. Music Flamingo contributed structural cues, Parakeet offered another reading, and Kimi K3 reconciled full-song drafts. On their separate 195-song DALI evaluation, first-pass Whisper scored 27.36% WER, structured Whisper also 27.36%, and final fusion 22.37%. That comparison changes several components. It does not isolate a voting effect. A reported RTX 3090 run does not establish local residency for every component.
- **Practical open comparator.** [Sourada and Hajič][4] used faster-whisper large-v2, beam five, previous-text conditioning off, gap midpoints between segments and clips up to 30 seconds. Qwen3-ASR 1.7B used greedy BF16 decoding and detected the language per clip. The team reported 5.3 GB peak device memory and 349 seconds per audio hour for the Qwen path on an NVIDIA A40. Adding the text merger took 17.3 GB and 631 seconds per hour. These are development measurements on different hardware. The Qwen entry's line-break score was weaker than the merger's in all three official tables. Choose words separately from formatting.
- **Commercial comparison.** [AudioShake's December 16 release][6] reports 14.4% WER on four-language Jam-ALT for Transcript 4. This is vendor-reported, outside the MIREX comparison. Its word timing claim is a different metric. The [Qwen report, Table 7][7] gives Gemini 2.5 Pro 12.18% and Qwen3-ASR 1.7B 14.60% on internal English full songs with accompaniment. The same inputs are unavailable for an independent comparison here. Neither figure measures YouTube lyric accuracy.
- **Why video captions can look better.** [Google][8] announced Gemini Transcribe 1 for YouTube captions and reported 2.2% on a non-streaming speech benchmark. [Artificial Analysis][9] lists conversational, parliamentary and earnings-call data, with no dedicated singing test. YouTube also supports [uploaded captions and supplied-text synchronization][10] and [recommends reviewing automatic captions][11]. A good-looking caption track alone does not establish blind recognition performance. [Google Research's E2E Segmenter][12] found a 5% relative WER improvement on long YouTube speech by learning boundaries from acoustic and decoding evidence. It motivates testing phrase boundaries here, without predicting a 5% singing gain.

## What changes when only the cuts change?

[Syed and colleagues, Tables IV and V][5] used Whisper large-v2, supplied language and five-run averages. They estimated vocal energy from separation and used the boundaries on several different signals. Reported WER follows.

| Input to recognizer | Jam-ALT native → vocal-energy cuts | MUSDB-ALT native → vocal-energy cuts |
|---|---:|---:|
| Original mix | 23.02 → 20.35% | 25.82 → 22.72% |
| Estimated vocals | 22.87 → 20.72% | 21.90 → 20.07% |
| Studio vocals | unavailable | 17.51 → 14.98% |

In the English portion of Jam-ALT, both signals with vocal-energy cuts reached 24.73%. The separator had training overlap with MUSDB, a limitation acknowledged by the authors. Reference-guided short lines and independently segmented full songs are different tasks. The authors' [MSS-ALT implementation][13] and [Jam-ALT evaluation toolkit][14] are available. Earlier [Cífka et al.][15] results also caution that estimated vocals can worsen recognition. A verified original lead and backing pair, an extracted vocal signal and a finished mix should each have their own label.

## How much could selection recover locally?

**Original retrospective ACAR analysis.** We reused every matching block in the [three-engine acquisition][16] and the archived [scoring and review implementation][17]. One previously exposed recording, 354.142 seconds of HTDemucs vocal audio, nine consecutive blocks, 245 words on the author's written sheet. Q is Handy Qwen3-ASR 1.7B Q8_0, C is Handy Cohere Transcribe March 2026 Q8_0, W is faster-whisper large-v3 INT8. These particular runs used CPU. The stopped C opening is ineligible. Q's empty opening remains in the draft. No fresh or withheld recording was accessed.

We ask how few edits would remain **if a selector already knew the reference**. This bounds available alternatives and cannot be deployed as a recognizer. The method uses the alternative-word structure of [Mangu, Brill and Stolcke][18], with our earlier reference-free Q-anchored columns [17] and a new exact edit-distance search. For each block choose a whole returned transcript, or independently select an existing word or gap at each aligned position. A missing engine never supplies a gap. The latter is deliberately optimistic and can form implausible sequences. There is no added language model. Preserve order, repetitions and all blocks. Minimize *whole-song* reference distance over the graph. Report strict ACAR spelling and a separate pre-existing single compound-spacing allowance. No universal space removal.

|Scoring|Available streams|Fewest edits choosing whole blocks|Fewest edits choosing by aligned position|
|---|---|---:|---:|
|strict|Q|23|23|
|strict|QC|23|20|
|strict|QW|23|21|
|strict|QCW|23|18|
|spacing|Q|7|7|
|spacing|QC|7|6|
|spacing|QW|7|5|
|spacing|QCW|7|4|

After accepting the one compound spelling, Qwen alone needed 7 edits. Even a perfect reference-assisted choice between whole blocks could save at most 0. Free choice among the aligned alternatives could save at most 3, leaving 4 edits. These are lower bounds on edits within each fixed graph. The real majority rule [17] produced 11 edits. Neither a perfect selector nor a gap in a text alignment establishes the presence or absence of singing.

With that same spacing allowance, between 4 and 4 of the 7 edits touched the selected boundary neighborhoods. These cover 29 of 245 draft words and 36 of 246 possible deletion gaps. The count does not predict the effect of changing a boundary, which can change the entire decode.

Whole-block selection alone cannot reach the numerical 98% threshold here. To exploit the finer alternatives, a selector must distinguish genuine corrections from harmful ones without the answer sheet. That ability has not been established.

The last column of each text analysis in results.json records how many edits touch the two output words on either side of each internal cut, taking the union across cuts. Insertions and substitutions use candidate positions. Deletions use candidate gaps no more than two positions from a cut. We retain the smallest and largest possible count over all minimum-edit alignments following the [earlier ambiguity analysis][19]. Empty blocks can make a cut coincide with the beginning of the text. These are lexical neighborhoods. They do not establish physical word times or prove a cut caused an error.

The [Voxtral comparison][20] illustrates the danger of choosing by one successful track. Its earlier [combined lead and backing result][21] reached 98.26% on one exposed recording. On the separate extracted-vocal test, Voxtral had 95 edits after the spacing allowance, including 66 insertions. Examination of that retained draft found assistant commentary and an unsupported attribution at the end despite zero detected loops. This is a text observation. It is not an independent listening judgment. Different performances, stem origins, device paths and segmentation prevent isolating any one cause.

## Proposed local experiments in priority order

**Hardware feasibility.** The owner's test host exposes roughly 16 GiB of Radeon VRAM, 47 GiB of OS-visible RAM and a six-core Ryzen 5 5600X. Inspection found HTDemucs, Whisper large-v3, Qwen3-ASR 1.7B and the matching Qwen alignment family locally. Handy Q8_0 and the separate Transformers path are different runtimes. The desktop launcher selects a Handy development profile. Its stored Handy engine points at Voxtral while its alignment backend names Qwen. Neither field proves which engine ran a particular job. The packaged Python recognition helper also has an energy-minimum cut routine around 40 seconds. The nine archived fixed blocks are a research comparator, not a claim about the default launcher path. Measure the exact resolved engine and input of a disposable copy as a separate application control.

The A40 result [4] makes a sequential test plausible. It does not guarantee AMD compatibility, throughput or memory residency. Use the already qualified execution paths, CPU for the existing faster-whisper comparison if necessary and a separately verified Radeon path where supported. Release one engine before loading the next. Record actual backend, precision, memory peak, real-time factor, cold start, separation time and total elapsed time. Never silently substitute models. No installation or training is required for a *local adaptation* using large-v3 and HTDemucs. Claiming a direct reproduction would require the papers' exact versions, input preparation, precision, code and scoring.

### 1. Measure the effects of segmentation and signal independently

1. Freeze paired recordings before decoding. Reuse exposed controls only for engineering. Include a long instrumental opening, a quiet or brief pickup, a verified repeated phrase, a sung ending, instrumental guitar, and a full negative where available. Keep a supplied sheet out of recognition and routing. Preserve every raw return including stopped or empty blocks. Bind source and derivatives by hash and duration. For tracks with original lead and backing stems, qualify version and timing before a separate comparison.
2. Hold Qwen weights, backend, language policy, precision and decoder fixed. Retain the existing 40-second separated control. Compare **both** original mix and extracted vocals on identical boundaries under three rules. Use (a) a fixed 30-second grid, (b) gaps between Whisper segments, and (c) gaps in HTDemucs vocal energy. This separates window duration, cut placement and signal effects. Compare 40 vs 30 on the same separated signal. A single whole-original run with the same engine can be an additional diagnostic only if the runtime's internal segmentation is recorded [7]. Do not confound engine changes with cut changes.
3. For a reproducible, complete-coverage adaptation of [4, 5, 12], consider midpoint candidates 20–30 seconds after the last cut. Rule (b) uses positive gaps between adjacent time-ordered Whisper segments. Rule (c) uses runs of at least one second below 0.10 of peak frame RMS on 16 kHz vocals, in non-overlapping 20 ms frames. With either method choose the latest eligible midpoint or fall back to 30 seconds. Keep the final remainder and the complete timeline, including all instrumental gaps. Log forced cuts. The cut finder can never veto or supply a word. These proposed constants have not been validated on songs. This differs from earlier short crops, overlapping output merges and silence deletion.
4. Inspect first and last lines, backing responses, and each occurrence of true repeats separately. Count unsupported lines and false words per instrumental minute. Do not infer an instrumental from empty output. Do not remove an interjection by phrase alone. A failed decode remains visible and its missing content counts in the full-song score.

### 2. Catch invented prose and missing endings without rewriting the song

Use archived non-repeating assistant prose [20], genuine repetitions [17], and [unreliable two-transcript suffix alerts][22] as development cases. Predeclare a discrepancy test between a candidate's last passage and a separately decoded local ending with preceding context. Require a second source of information such as an independently supported period without vocals. Keep the original plus one optional replay cue per contiguous dispute. Do not auto-truncate anything. Count missed sung endings, missed extra passages, alerts on correct passages, and replay seconds. Compare against plain loop checks and the two-engine review baseline [17]. Include genuine conversational singing to test false alarms. The ASR preprint by [Borodin et al.][23] motivates separately counting suppressed fabrications and lost real words. Its null-token intervention was not validated here. Do not treat an end token or a CTC blank as physical silence.

### 3. Separate recognition from the job the listener needs

Where verified lyrics exist, preserve the authored text, keeping non-sung bracket instructions out of the timing input while retaining sung responses and repeats. Test timing independently. Compare present alignment against a boundary-aware variant, following the distinction in [Spotify's pitch and boundary study][24] and the two-pass separation in [3]. Count unmatched words, median and 90th-percentile absolute onset error, first-vocal error, early intro highlighting, changes outside an edited phrase, and edit → align → save → reopen equality. An aligner can place an incorrect word. Neither its confidence nor its timing score qualifies a blind transcript.

## Decision rule

- Freeze the best development recipe before opening untouched evaluation references. Keep versions of one song together, hold out singers when possible, and report ordinary English separately from domain vocabulary. Start with eligible owner recordings. Use public comparisons only with matching permissions, exact audio editions, released metrics and full coverage. No new holdout is claimed in this review.
- For an initial pilot aim for at least six fresh full songs across two or more voices plus vocal and instrumental controls. A small pilot can reject an approach but cannot establish general performance. For larger sets report pooled and song-level WER, per-song changes and uncertainty resampled by song or singer. Report all exclusions and failures. Retain the research gate of at least 98% normalized agreement, zero insertions and zero unsupported hallucinations [25]. On a 245-word sheet that permits at most four edits, subject to the other conditions. Keep spacing sensitivity separate and do not raise a personal review cue for an accepted spelling alone.
- Require fewer actual corrections, no lost real repeats or new unsupported lines, and lower review effort on the same tracks. Distinguish estimated cue duration from measured correction time. Report the share of correct passages flagged and incorrect passages missed. Keep public benchmark scores [14] separate from ACAR scoring. No automatic promotion.

## Reproduction and limits

Run `python3 -I -B compare.py /path/to/scorer` with Python 3.11+ and the public [revision 2 directory][17] containing score.py, vote.py and metrics.py. It checks the search against exhaustive enumeration and recomputes the published contrasts from manually transcribed table entries. For an equivalent private test supply another argument, a JSON object with a reference string, a map of allowed spacing variants and an ordered blocks array of Q, C and W strings, using null for stopped C. Use lowercase English alphabetic words, preserve internal apostrophes and remove stage instructions before scoring. Exact private reproduction requires the original protected transcripts. No text, recordings, user paths, prompts or model files are included. AI assistance from ChatGPT and Codex covered literature retrieval, design, implementation, analysis and writing. Jay supplied the problem, controls, official sheet and preferred spelling treatment.

## References and attribution

1. [MIREX 2026, Lyrics Transcription Results][1]. Official WER tables and execution caveats.
2. [FutureMIREX, archived results][2]. Snapshot and links to the original team submissions.
3. [M. Frangiadaki et al., Structured Long-Form Lyrics Transcription, MIREX 2026][3]. Extended abstract, §§2–4, Tables 1–2.
4. [T. Sourada and J. Hajič jr., Simple ASR Beats Audio-LLMs, MIREX 2026][4]. Extended abstract, §§3–5 and Table 2.
5. [J. Syed, I. Meresman-Higgs, O. Cífka and M. Sandler, Exploiting Music Source Separation for Automatic Lyrics Transcription with Whisper, ICMEW 2025][5]. Tables IV–V, separation and split limitations.
6. [AudioShake, Transcript 4, 16 Dec 2026][6]. Vendor table.
7. [X. Shi et al., Qwen3-ASR Technical Report, 2026][7]. §4.4, internal English set.
8. [P. Haghani and A. Beckerman, Google, 10 Dec 2026][8]. Speech benchmark and YouTube product announcement.
9. [Artificial Analysis, AA-WER v2.2][9]. Non-streaming methodology.
10. [YouTube Help, Add subtitles and captions][10]. Auto-sync and manual inputs.
11. [YouTube Help, Use automatic captioning][11]. Known limitations.
12. [W. R. Huang et al., E2E Segmenter, Interspeech 2022][12]. Speech-only segmentation evidence.
13. [J. Syed and contributors, MSS-ALT][13]. Research implementation for [5].
14. [AudioShake, alt-eval][14]. Benchmark scoring implementation.
15. [O. Cífka, H. Schreiber, L. Miner and F.-R. Stöter, Lyrics Transcription for Humans, ISMIR 2024][15]. Reference revision, formatting and separation effects.
16. [ACAR, GNB-CONSENSUS-01-PAIR r1][16]. Source identities and CPU acquisition of the three model streams, including Handy, HTDemucs and faster-whisper credits.
17. [ACAR, GNB-CONSENSUS-01 r2][17]. Frozen comparator, ordering and scoring code.
18. [L. Mangu, E. Brill and A. Stolcke, Finding consensus in speech recognition, Computer Speech & Language 14, 2000][18]. Confusion-network motivation. Our search uses no posterior probabilities.
19. [ACAR, GNB-LYR-PATH-01][19]. Minimum edit path ambiguity.
20. [ACAR, GNB-VOXTRAL-STEM-01][20]. Exposed isolated-vocal test and primary artifact provenance.
21. [ACAR, recovered benchmark, section 4][21]. Historical native stem comparison.
22. [ACAR, GNB-LYR-END-01][22]. Prior suffix diagnostic.
23. [K. Borodin et al., The Null Token Knows, 2026 preprint][23]. Abstention costs, outside sung-word evaluation.
24. [J. Huang, E. Benetos and S. Ewert, Improving Lyrics Alignment through Joint Pitch Detection, ICASSP 2022][24]. Alignment only.
25. [ACAR recognition governance][25]. Prospective acceptance and evidence rules.

[1]: https://music-ir.org/mirex/wiki/2026%3ALyrics_Transcription_Results
[2]: https://futuremirex.com/mirex/wiki/2026%3ALyrics_Transcription_Results
[3]: https://futuremirex.com/portal/wp-content/uploads/2026/lyrics-transcription/Frangiadaki.pdf
[4]: https://futuremirex.com/portal/wp-content/uploads/2026/lyrics-transcription/UFAL-PMCG-Qwen-ASR.pdf
[5]: https://arxiv.org/html/2506.15514v1
[6]: https://www.audioshake.ai/post/transcript-4-lyric-transcription-ten-new-languages
[7]: https://arxiv.org/html/2601.21337v1
[8]: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-transcribe-1/
[9]: https://artificialanalysis.ai/speech-to-text/non-streaming
[10]: https://support.google.com/youtube/answer/2734796?hl=en
[11]: https://support.google.com/youtube/answer/6373554?hl=en
[12]: https://research.google/pubs/e2e-segmenter-joint-segmenting-and-decoding-for-long-form-asr/
[13]: https://github.com/jaza-syed/mss-alt
[14]: https://github.com/audioshake/alt-eval
[15]: https://arxiv.org/abs/2408.06370
[16]: https://github.com/kaotickj/applied-computational-audio-research/tree/1e8ac65b99d8d575e469ded627d54b47c1555ded/broadcast-station/experiments/GNB-CONSENSUS-01-PAIR/revisions/0001
[17]: https://github.com/kaotickj/applied-computational-audio-research/tree/24421ec77aab07137b38a9677ad569bf18151055/broadcast-station/experiments/GNB-CONSENSUS-01/revisions/0002
[18]: https://arxiv.org/abs/cs/0010012
[19]: https://github.com/kaotickj/applied-computational-audio-research/tree/a7d3ad69e0640a64d4c8b2ab40f417df2de58301/broadcast-station/experiments/GNB-LYR-PATH-01/revisions/0001
[20]: https://github.com/kaotickj/applied-computational-audio-research/blob/e52ac740d78c926a33d24a565c55202480b7aca8/broadcast-station/experiments/GNB-VOXTRAL-STEM-01/revisions/0001/report.md
[21]: https://github.com/kaotickj/applied-computational-audio-research/blob/0f4a8638f42bc6b3e13e72bd5ad5a69de92a885b/broadcast-station/experiments/RECOVERED-CONTROLS-ARCHIVES-1/revisions/0001/evidence/15683c3a0e35c42e3ada1a20a2c1ff52c898f1d4d2d31352222678bed783bc37.md#4-benchmark-evidence
[22]: https://github.com/kaotickj/applied-computational-audio-research/tree/a4f1618b4c0bd72386e4077fe4ab431a9cd094ff/broadcast-station/experiments/GNB-LYR-END-01/revisions/0001
[23]: https://arxiv.org/abs/2608.15940
[24]: https://research.atspotify.com/publications/improving-lyrics-alignment-through-joint-pitch-detection
[25]: https://github.com/kaotickj/applied-computational-audio-research/blob/bdadf481cf72e3fbc3bf5bc896d80083c737d6cf/AGENTS.md
