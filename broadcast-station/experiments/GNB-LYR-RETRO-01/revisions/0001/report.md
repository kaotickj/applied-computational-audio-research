# Retrospective audit of a truncated sung transcript

GNB-LYR-RETRO-01, revision 1. Broadcast Station, recognition component of [ACAR issue 46](https://github.com/kaotickj/applied-computational-audio-research/issues/46). This owner-directed case analysis does not claim any public contributor assignment.

## Question and evidence

How much of the correction burden is a spacing convention, and how much reflects missing words? The November 20 archive contains three whole vocal stems derived by HTDemucs on CPU and transcribed once each by gpt-transcribe. One recording has a subsequently supplied official written sheet. Only that recording receives a full score. Receipt and response checks bind the original, separated audio, submitted encoding and saved draft. The second recording contributes a human-confirmed positive control for a genuine repeated passage. A third has no verified complete sheet in this batch. A separate blocked submission contributes no observations.

A local CPU Whisper large-v3 int8 pass on the final 120 seconds of the first stem used English, beam 1, temperature zero, independent windows and no lyric prompt. The saved eight-line ending was selected after inspecting the failure and before receipt of the official sheet. It excludes a disputed trailing two-word detection outside the selected chorus. A later 21-second mix and stem check using the same recognizer at beam 3 yielded different leading-word evidence. The author supplied the final wording. No model vote or signal-level threshold established acoustic truth. The earlier long-form forced alignment attempt refused all three inputs at the section-duration limit. There is no timing score.

## Analysis

For each condition see results.json. The primary comparison retains word boundaries. Lowercase English alphabetic tokens retain internal apostrophes. Exclude all square-bracket instructions and blank lines. Keep every chorus occurrence. The secondary analysis joins a single observed two-token spelling of one compound in both strings. That map was chosen after exposure and is kept with the private reference. No candidate text was corrected. Counts in one condition must use its own denominator.

Following [ACAR methodology](https://github.com/kaotickj/applied-computational-audio-research/blob/fea21268e438b4530d08bd67bce14293d6d26b1e/methodology/README.md), WER is (substitutions + deletions + insertions) divided by reference tokens. Normalized accuracy is one minus WER. The included standard-library scorer uses unit costs, tracing back diagonally before deletion then insertion. An all-deleted line has every token assigned to a deletion. Repeated words allow other optimal edit paths. Deletion runs and line counts are diagnostics, not proof that a singer skipped a line. A genuine repeat must be preserved even if adjacent. Instrumental error rate, unsupported content and physical word timing were not adjudicated. No confidence interval is warranted for a single exposed recording.

## Reproduction and limits

Use Python 3.11 or later and score.py on a clean line-separated reference and the original prediction. Supply the optional local compound map only for sensitivity analysis. For the ending use the last eight sung lines and the pre-correction candidate with timestamps removed. Original evidence is restricted. Public reproduction can test the scorer with invented data. Exact rescoring requires the private inputs. Public results contain no lyric text or source recordings.

Archived outputs predate this registration. This is descriptive recovery, with no prospective acceptance claim, new inference, or production change. Scoring the selected ending does not estimate whole-song improvement. Do not combine the two hypotheses into a benchmark prediction. The source revision identifies the Handy project baseline at recovery. The archived external inference was separate from that application. Exact historical application revision and provider model snapshot were not established. AI assistance from ChatGPT and Codex covered implementation, evidence recovery and writing.
