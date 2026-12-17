# Does changing where we split a song improve lyric recognition?

ACAR [issue 46](https://github.com/kaotickj/applied-computational-audio-research/issues/46) · GNB-ALT-CUTS-01 · 17 December 2026 Eastern

One previously seen song, 245 authored words, 44 lines. This is an engineering regression. Each row covers the entire same performance. The three archive rows use previous outputs and serve as controls.

|Signal and cuts|Strict edits|Spacing S / D / I|Spacing edits|Spacing 1 − WER|Lines touched|Fully deleted lines|First / last line edits|
|---|---:|---:|---:|---:|---:|---:|---:|
|stem40_stem|23|4 / 2 / 1|7|97.14%|6|0|0 / 0|
|grid_mix|31|9 / 0 / 4|13|94.69%|10|0|3 / 1|
|grid_stem|21|2 / 0 / 1|3|98.78%|3|0|0 / 0|
|whisper_mix|29|8 / 0 / 3|11|95.51%|9|0|3 / 1|
|whisper_stem|22|4 / 0 / 0|4|98.37%|4|0|0 / 0|
|energy_mix|34|7 / 1 / 8|16|93.47%|9|0|3 / 6|
|energy_stem|23|4 / 1 / 0|5|97.96%|5|0|0 / 0|
|archived_prose|109|26 / 3 / 66|95|61.22%|18|0|2 / 3|
|archived_short|69|5 / 49 / 1|55|77.55%|16|7|0 / 3|
|archived_CPU|23|5 / 1 / 1|7|97.14%|6|0|0 / 0|

## Matched contrasts

Moving from 40 to 30 seconds on vocals changed the spelling-tolerant edit count by -4. Lower is better. Each change below uses the same 30-second maximum. Positive differences mean more errors.

|Cut rule|Mix minus isolated|Mix minus fixed mix|Isolated minus fixed isolated|Windows|Fallback cuts|
|---|---:|---:|---:|---:|---:|
|grid|+10|+0|+0|12|0|
|whisper|+7|-2|+1|14|4|
|energy|+11|+3|+2|14|3|

## Independent checks

|Control|Seconds|Output words|False words/minute if instrumental|Exact phrase occurrences if labeled|
|---|---:|---:|---:|---:|
|phrase|7.000|4|—|1|
|guitar|5.000|0|0.0|—|
|repeat|15.000|32|—|2|
|repeat_mix|15.000|32|—|2|
|seven|25.000|0|0.0|—|
|pickup|3.000|2|—|—|
|instrumental|233.953|0|0.0|—|

These short controls test the engine where labeled. They do not replicate every boundary scheme. The verified instrumental receives a complete 30-second-grid pass. Pickup output measures word presence only.

## Optional ending cue

|Draft|Mix / vocal tail deltas|New decision|Old single-alternate cue|Loop|Trailing D / I|Replay seconds|
|---|---|---|---|---|---|---:|
|stem40_stem|0 / 0|no-consistent-difference |False|False|0 / 0|0|
|grid_mix|-1 / -1|no-consistent-difference |False|False|0 / 0|0|
|grid_stem|0 / 0|no-consistent-difference |False|False|0 / 0|0|
|whisper_mix|0 / 0|no-consistent-difference |False|False|0 / 0|0|
|whisper_stem|0 / 0|no-consistent-difference |False|False|0 / 0|0|
|energy_mix|-5 / -5|cue extra|False|False|0 / 0|60|
|energy_stem|0 / 0|no-consistent-difference |False|False|0 / 0|0|
|archived_prose|-58 / -58|cue extra|False|False|0 / 0|60|
|archived_short|31 / 31|cue short|True|False|31 / 0|60|
|archived_CPU|0 / 0|no-consistent-difference |False|False|0 / 0|0|
|removed_3|3 / 3|cue short|False|False|3 / —|60|
|removed_8|8 / 8|cue short|True|False|8 / —|60|
|removed_16|17 / 17|cue short|True|False|16 / —|60|
|repeat|0 / 0|no-consistent-difference |False|False|— / —|0|

Across the seven full runs and three archived outputs, the cue correctly directed 1 large terminal discrepancies and missed 0. It alerted on 0 of 5 reference-clean endings. 4 other endings were indeterminate under this proxy. These are repeated measures on one song. Separate artificial omissions and the real repeat are excluded from those counts.

Replay budget across seven new candidates, if all were reviewed individually, is 60 seconds. This is a hypothetical upper limit per proposed replay, with no human timing study.

## Execution

Full mix timing pass 174.71 s after a 2.96 s load. Qwen executed 103 distinct clips covering 105 requested windows in 199.16 s including loads. First model load 2878 ms. Local preparation to output freeze 390.73 s. The previously prepared separation took 190.8957215929986 seconds and is excluded. The device-wide sampled peak was 9471 MiB including unrelated allocations. Results include per-route summed wall time and real-time factor. Returned statuses were {'text': 83, 'empty': 18, 'stop19': 2}.

The full 30-second grid is the reference for the two gap methods. Choose no default from these data. Passing the lexical threshold on one exposed recording cannot establish freedom from hallucinations or performance on another singer. No listening, alignment or production acceptance is implied.

## Reproducible method and attribution

This is a local adaptation of experiments 1 and 2 of the [ACAR baseline][1]. The owner proposed testing the exposed performance. The research question concerns segmentation, the signal supplied to recognition, and the value of another check near the end. This experiment uses existing recordings and requires no network inference. All audio, references, recognizer output and machine logs remain private.

1. Recreate [the previous paired Qwen study][2] on the exposed recording from [the vocal preparation][3]. Check the catalog source, the [HTDemucs](https://github.com/facebookresearch/demucs) vocal estimate and saved input hashes. Decode each source to 16 kHz mono signed PCM16 using FFmpeg. Require complete identity of the old and reconstructed stem PCM. Allow at most one sample of final zero padding to equalize the clocks. Reassemble and check samples of each partition. Preserve the grid tail and every gap. Keep the same samples for corresponding cuts on both signals.
2. Following [Sourada and Hajič][4], run [faster-whisper][5] on the full original. Here use installed large-v3 INT8 on CPU, English, greedily with beam one, zero temperature, word timestamps, no previous text, no VAD. Only positive gaps between successive segment intervals inform cuts. Resolve overlaps by keeping the furthest prior end. Following [Syed et al.][6], also derive gaps from 20 ms non-overlapping vocal frame RMS below 0.10 of peak for at least one second. For each variable rule select the latest midpoint 20–30 seconds after the last cut or advance 30 seconds. Keep the last remainder intact when it fits. Google Research's [E2E Segmenter][7] motivated considering longer context for cut placement. This does not reproduce a trained segmenter or the exact published pipelines.
3. Run [Handy 0.10.1][8] with [Qwen3-ASR 1.7B Q8_0][9] on Vulkan0, same default language/decoder, no prompts. Use one fresh file invocation per unique PCM clip with --transcribe-file, --model, --device-index and --json. Retain all outputs. Fail for invalid backend or identity. Repetition/truncation stops and empty responses contribute zero words. Other execution failures stop the run. Concatenate in order with spaces, avoiding deduplication. The archived Qwen CPU row uses the previous backend. Other archived engines also differ in their model and input handling. Prose is the verified archived [Voxtral result][10], short is the historical stem draft of [the ending test][11].
4. Use [the earlier scoring and repeat controls][12] with the attached score.py and metrics.py. Score strictly and separately with the one owner-accepted split/closed spelling. The sheet excludes non-sung bracket directions. One minus WER compares to that sheet. S, D and I count substitutions, deletions and insertions. Count affected reference lines on that scorer's path and assign insertions to the following line, or the final line for trailing extras. Equivalent edit paths may distribute errors differently. methods.py includes lexical cut-distance bounds from [1] and the single-alternate detector from [11]. The associated project threshold [13] requires at least 98% strict agreement, no insertions and no unsupported hallucination. No lyric sheet was used for cuts, prompts or decisions. The study cannot verify every sung word, backing response, first onset or second of editing effort.
5. The owner identified the guitar, four-word vocal phrase, legitimate consecutive 13-word repeat and long instrumental lead-in. Use the first 25 seconds of that lead-in, ending well before the approximate 29.28-second pickup. The full negative uses a separately frozen instrumental label from the [earlier control study][14]. The brief pickup uses the first three seconds of [vavrek, You are, 2005][15], [CC BY-SA 2.0][16], resampled for private analysis, first singing annotation 0.440–2.162 seconds from [Ramona et al.][17]. There is no public redistribution of media. Repeats are counted in equal-length disjoint spans, with up to three substitutions in the secondary diagnostic. No nonverbal acoustic event is assigned an invented word by the scoring rule itself.
6. Before accessing scoring references, compare each primary draft with separate final 60-second mix and vocal decodes using the frozen compound equivalence. Anchor at the latest shared three-word sequence, seeking the latest occurrence in the primary and then the alternative. A positive delta counts more trailing words in the alternative. Require both differences in the same direction of magnitude at least three. For a short draft require two later words from the full Whisper clock after a matching anchor, each overlapping at least two active 20 ms stem frames. For a long draft require at least three seconds of final low vocal energy. These heuristics cannot prove what was sung. The two Qwen checks share a model. For the short repeated passage use the matching mix and retained Whisper vocal output, so the clock has a dependency. Compare the historical suffix detector [11] on the same isolated ending view and the simple loop check [12]. Inspired by [Borodin et al.][18], count extra and missing tails separately and never delete unsupported-looking words. At most one optional 60-second replay per draft. Artificial drops remove exactly 3, 8 or 16 normalized tokens from the archived CPU text. A large discrepancy proxy is at least three consecutive terminal insertions or deletions in the scorer's fixed traceback. A clean proxy requires an error-free final line and zero terminal insertions/deletions. This narrow proxy does not cover every narrative insertion. Inspect all retained raw decisions before considering wider use.

Run methods.py with Python 3.11 or later and the two bundled scorers to exercise synthetic assertions. Pass the same unmodified private texts into score.py and its optional third mapping argument for separate scores. results.json supplies exact boundaries as integer samples, per-line edit counts, empty and stopped counts and resource measurements. Inputs cannot be independently reproduced without authorized copies. This report covers engineering tests only. ChatGPT and Codex assisted with code, checking and reporting under the project owner's direction.

## Sources

The numbered links above credit the published methods, software and recordings that informed the test. The measurements and local adaptations are ACAR’s.

[4]: https://futuremirex.com/portal/wp-content/uploads/2026/lyrics-transcription/UFAL-PMCG-Qwen-ASR.pdf
[6]: https://arxiv.org/html/2506.15514v1
[7]: https://research.google/pubs/e2e-segmenter-joint-segmenting-and-decoding-for-long-form-asr/
[10]: https://github.com/kaotickj/applied-computational-audio-research/blob/e52ac740d78c926a33d24a565c55202480b7aca8/broadcast-station/experiments/GNB-VOXTRAL-STEM-01/revisions/0001/report.md
[11]: https://github.com/kaotickj/applied-computational-audio-research/tree/a4f1618b4c0bd72386e4077fe4ab431a9cd094ff/broadcast-station/experiments/GNB-LYR-END-01/revisions/0001
[18]: https://arxiv.org/abs/2608.15940
[13]: https://github.com/kaotickj/applied-computational-audio-research/blob/bdadf481cf72e3fbc3bf5bc896d80083c737d6cf/AGENTS.md
[1]: https://github.com/kaotickj/applied-computational-audio-research/blob/cfee281db23a4128bef1453f29abd104bef31f75/broadcast-station/experiments/GNB-ALT-BASELINE-01/revisions/0001/report.md
[2]: https://github.com/kaotickj/applied-computational-audio-research/tree/1e8ac65b99d8d575e469ded627d54b47c1555ded/broadcast-station/experiments/GNB-CONSENSUS-01-PAIR/revisions/0001
[3]: https://github.com/kaotickj/applied-computational-audio-research/tree/402f89e37fddf04ad022765dddfac253dfbe40b5/broadcast-station/experiments/GNB-COHERE-RECOVERY-01/revisions/0001
[5]: https://github.com/SYSTRAN/faster-whisper
[8]: https://github.com/cjpais/Handy
[9]: https://huggingface.co/handy-computer/Qwen3-ASR-1.7B-gguf/tree/92282af1610a2db19d66f2bef1e260f5deca782d
[12]: https://github.com/kaotickj/applied-computational-audio-research/tree/24421ec77aab07137b38a9677ad569bf18151055/broadcast-station/experiments/GNB-CONSENSUS-01/revisions/0002
[14]: https://github.com/kaotickj/applied-computational-audio-research/tree/81cfeb6a4ebe9134921c6744f87983b841f25604/broadcast-station/experiments
[15]: https://www.jamendo.com/album/125/
[16]: https://creativecommons.org/licenses/by-sa/2.0/
[17]: https://zenodo.org/records/2585988
