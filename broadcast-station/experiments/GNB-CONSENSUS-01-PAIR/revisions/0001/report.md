# Matched inputs for three-engine review

ACAR [issue 46](https://github.com/kaotickj/applied-computational-audio-research/issues/46), GNB-CONSENSUS-01-PAIR. This is the input qualification for a paired exploratory analysis. It tests completeness and records abstentions. It does not establish accuracy. See results.json for all return states, model revisions, times and counts if completed.

## Collection

Use all nine consecutive blocks (40 seconds, last shorter) from the existing [ACAR selective recovery run][1]. Verify hashes and reconstruct the entire 16 kHz mono PCM of the isolated vocal signal without a sample gap. Use the same samples for each model. Also include the earlier mixed guitar-only and short vocal examples and the separate real repeated passage from [ACAR controls][2]. All were exposed before this test. No source audio or lyrics are released.

Use the standard guard in [Handy][3] for CPU Q8_0 [Cohere Transcribe][4] and [Qwen3-ASR 1.7B][5]. Reuse all 12 Cohere outcomes and the four prior Qwen outcomes. Complete the eight Qwen gaps. Reuse three [earlier CPU Whisper results][6] and decode the other nine samples using [faster-whisper][7] large-v3 int8, two CPU threads, English, beam one, zero temperature, word time enabled, no conditioning on prior text, hints or VAD. No replacement for failed calls. Verify the input and artifact checksums before sealing the table. New calls are sequential. No GPU, external transcription, uploads, package changes or application changes.

## Prespecified downstream comparison

Freeze all outputs before scoring. Align normalized tokens to Qwen by minimum edits in each block. Preserve order and separate repeated occurrences. A stopped recognizer abstains. Compare Qwen alone, Qwen/Whisper disagreements and three-way review. Favor matching Cohere and Whisper alternatives only when both supply the same nonempty alternative with non-negligible vocal-stem signal near the Whisper interval. Use a maximum 100 ms frame RMS above -45 dBFS in the interval with 150 ms margins as a weak support check, never as proof of singing. Never delete a word on a blank vote. Keep the original and flag unresolved conflicts. Evaluate both majority-only review of unresolved cases and review of all disagreements, including proposed changes. Pad intervals by two seconds, merge overlaps and locate missing timestamps using adjacent anchors or the entire block. Count strict reference edits, missed or flagged discrepant lines, correct lines flagged and replay duration. Include a secondary sensitivity to an existing compound spelling. Preserve and score the known guitar, sung phrase and repeat separately. No automatic changes. Agreement between related errors can fail as in [the ACAR non-speech audit][8].

## Attribution and limitations

Jay proposed consensus review. ChatGPT and Codex assisted with design, implementation and reporting. ACAR designed the rule and tabulation. Recordings, predictions and source fingerprints stay private. Different model failures and music leakage can coexist. No independent full-song listening labels are implied.

1. [ACAR selective recovery][1] supplied segment definitions, model identities and archived outputs.
2. [ACAR guard experiment][2] supplied historical controls, receipts and guard behavior.
3. [Handy][3] supplied the local CPU interface.
4. [Cohere Transcribe][4] and [Qwen3-ASR][5] supplied the underlying recognizers. Exact deployed revisions appear in results.json.
5. [ACAR opening audit][6] supplied prior Whisper outputs and settings implemented with [SYSTRAN faster-whisper][7].
6. [ACAR phrase audit][8] motivated treating correlated outputs as fallible.

[1]: https://github.com/kaotickj/applied-computational-audio-research/tree/402f89e37fddf04ad022765dddfac253dfbe40b5/broadcast-station/experiments/GNB-COHERE-RECOVERY-01/revisions/0001
[2]: https://github.com/kaotickj/applied-computational-audio-research/tree/81cfeb6a4ebe9134921c6744f87983b841f25604/broadcast-station/experiments
[3]: https://github.com/cjpais/Handy
[4]: https://huggingface.co/handy-computer/cohere-transcribe-03-2026-gguf/tree/dfa4adebb64f3076b7b6b90b721275cc069cb421
[5]: https://huggingface.co/handy-computer/Qwen3-ASR-1.7B-gguf/tree/92282af1610a2db19d66f2bef1e260f5deca782d
[6]: https://github.com/kaotickj/applied-computational-audio-research/tree/286d6dfa70090d74916009814332606836170ef9/broadcast-station/experiments/GNB-COHERE-RECOVERY-01-OPEN/revisions/0001
[7]: https://github.com/SYSTRAN/faster-whisper
[8]: https://github.com/kaotickj/applied-computational-audio-research/blob/a18112a9a105a184e4f037d4915739eabe19d1a7/broadcast-station/experiments/GNB-ASR-THANK-YOU-01/revisions/0001/report.md
