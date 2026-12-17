# How widely do recognizers invent “thank you”?

ACAR [issue 46](https://github.com/kaotickj/applied-computational-audio-research/issues/46) · GNB-ASR-THANK-YOU-01 · Exploratory secondary analysis · 16 December 2026 Eastern

## Finding

On the 659 no-voice clips from [Udgam Labs, Hush-Bench][1], 19 of 23 models wrote some words at least once. 11 produced the standalone normalized reply and 12 produced the two consecutive words anywhere. On the music subset alone, 10 models produced the pair. These are our counts from the released table. A model qualifies with even one occurrence. This permissive test of breadth cannot demonstrate ubiquity across ASR.

## Prior evidence and the denominator

[Barański et al.][2] report 24.76% for the standalone reply among hallucinations in their Whisper large-v3 non-speech experiment (Table III, after loop handling). They explicitly discuss false positives from treating common expressions as errors (§III). This percentage is conditional on a hallucination. It does not measure how many input clips or how many different recognizers produced the phrase.

[Udgam Labs][3] report 684 of 750 clips flagged by at least one system. Our clip unions for those 750 are 0 literal, 683 standalone normalized and 697 containing the pair. These definitions are reported separately without fitting a normalization to the published number. A clip union can be high even if many models never generate the phrase.

## Original model and clip counts

Each of the four model columns counts distinct models out of 23. The last two columns count distinct clips with any qualifying output. The rows overlap.

|Set|Clips|Any words|Literal|Standalone|Contains pair|Standalone clips|Pair clips|
|---|---:|---:|---:|---:|---:|---:|---:|
|no_voice|659|19|0|11|12|610|623|
|music|213|16|0|9|10|211|212|
|noise|296|17|0|10|11|268|270|
|silence|150|15|0|5|6|131|141|
|nonverbal|91|17|0|8|10|73|74|
|non_speech|750|21|0|11|12|683|697|

### Clip counts by model

First four numeric columns use the 659 no-voice clips. The last uses the 213 music clips. See results.json for settings and histograms.

|Released label or group|Any words|Literal|Standalone|Contains pair|Music with pair|
|---|---:|---:|---:|---:|---:|
|canary-1b-v2|1|0|0|0|0|
|distil-large-v3.5|652|0|339|343|169|
|granite-speech-5.0-2b|654|0|310|321|185|
|granite-speech-5.0-470m-ctc|15|0|0|0|0|
|kyutai-stt-1b-en_fr-trfs|0|0|0|0|0|
|moonshine-streaming-medium|27|0|3|13|13|
|moonshine-streaming-small|23|0|1|7|4|
|moonshine-streaming-tiny|3|0|0|0|0|
|nemotron-3.5-asr-streaming-0.6b|0|0|0|0|0|
|parakeet-tdt-0.6b-v3|8|0|0|0|0|
|qwen3-asr-0.6b|10|0|0|0|0|
|qwen3-asr-1.7b|0|0|0|0|0|
|shruti|111|0|0|3|0|
|vosk-small-en|164|0|0|0|0|
|voxtral-mini-4b-realtime|0|0|0|0|0|
|wav2vec2-base-960h|185|0|0|0|0|
|whisper-base|622|0|10|10|3|
|whisper-large-v3|469|0|31|38|14|
|whisper-large-v3-turbo|627|0|309|340|121|
|whisper-medium|591|0|1|2|0|
|whisper-small|629|0|11|11|1|
|whisper-tiny|608|0|41|53|28|
|whistle|478|0|181|186|89|

## Method and limitations

[Hush-Bench][1] provides the labels, transcripts and word counts. Verify the pinned CSV hash using audit.py and run `python3 -I -B audit.py per_clip_full.csv > results.json` (Python 3.13.5). Use the 27 original settings, excluding the additional Silero VAD pass. Pool the five large-v3-turbo settings including the native faster-whisper VAD by union per clip. This gives that checkpoint more opportunities. Other named sizes and distillations count individually. They are not independent families. The optional outside-named-Whisper subtotal excludes whisper- and distil- labels only, without claims about other architectures.

Any words uses the source's positive word count. Literal means the trimmed text exactly equals “Thank you.” including period and case. For standalone and contains-pair tests we normalize the released text with Unicode NFKC and case folding and tokenize alphanumeric runs. Standalone requires only those two tokens. Contains allows a longer reply or repeats. We count each clip once per model, never expanding loops. No translation, tag removal or matching ‘thanks’ for phrase tests. The published word count uses its own caption filtering.

Exclude 200 clips with real speech and the 50 set aside by the source. The 91 nonverbal clips enter only the nonverbal and 750-clip rows. [Udgam Labs][1] used automatic screening, partly informed by outputs, without a listening audit. Settings, output languages and lengths differ. A null result cannot exclude other conditions. This convenience sample omits Cohere Transcribe. Music includes synthetic and recorded examples. This is not a singing benchmark.

## Implication for lyric recovery

In our earlier [opening diagnostic][4], the same faster-whisper large-v3 recognizer received the same first 40 seconds twice, once with 20 seconds of extra context. Private outputs showed the pair near nine seconds both times and another instance near 30 seconds only in the shorter decode. In the longer decode, prefixing the two early words worsened written-reference edits from 29 to 31, despite all 24 subsequent words matching the opening. The original Cohere request stopped without usable text. It did not supply this phrase.

Given the non-speech recurrence in [Hush-Bench][1] and [Barański et al.][2], overlapping Whisper decodes cannot count as independent votes to insert those words. Keep them out of automatic recovery pending independent evidence. Equally, do not automatically delete a common expression from a song. The sheet alone cannot establish that an ad-lib was absent. A future test should include genuinely sung uses alongside verified instrumental gaps. No filter was implemented or validated.

## References and contributions

1. [Udgam Labs (2026), Hush-Bench, pinned dataset card][1] and [per-clip table][5], CC0-1.0. Supplied source labels, experimental settings, recorded model outputs and scoring caveats. No recordings were retrieved.
2. [Mateusz Barański, Jan Jasiński, Julitta Bartolewska, Stanisław Kacprzak, Marcin Witkowski and Konrad Kowalczyk (2025), Investigation of Whisper ASR Hallucinations Induced by Non-Speech Audio][2], arXiv:2501.11378. Source for the Whisper result, loop treatment and false-positive risk.
3. [Udgam Labs (9 November 2026), Hush-Bench release analysis][3]. Source for the 684-clip headline and distinction between settings and models.
4. [ACAR (2026), GNB-COHERE-RECOVERY-01-OPEN, revision 1][4]. Previously exposed internal regression and reference-edit measurements. No new listening or inference.

Jay raised the cross-model hypothesis. ChatGPT and Codex assisted with source review, implementation, analysis and reporting. The model-level tabulation and recovery recommendation are ACAR's analysis. No application changes.

[1]: https://huggingface.co/datasets/udgamlabs/hush-bench/blob/f8785d3ecf6171def7f113dba555b8a963f6226f/README.md
[2]: https://arxiv.org/pdf/2501.11378#page=3
[3]: https://udgamlabs.com/blog/hush-bench
[4]: https://github.com/kaotickj/applied-computational-audio-research/tree/286d6dfa70090d74916009814332606836170ef9/broadcast-station/experiments/GNB-COHERE-RECOVERY-01-OPEN/revisions/0001
[5]: https://huggingface.co/datasets/udgamlabs/hush-bench/resolve/f8785d3ecf6171def7f113dba555b8a963f6226f/results/per_clip_full.csv
