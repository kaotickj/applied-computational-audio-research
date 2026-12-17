# Does three-way review reduce the work of correcting sung words?

ACAR [issue 46](https://github.com/kaotickj/applied-computational-audio-research/issues/46), GNB-CONSENSUS-01, 17 December 2026 Eastern. Local, exposed regression. No production change.

On a 354.14-second vocal stem, the Qwen draft had 23 strict edits against 245 written words. The majority preview had 27. The preview improved 0 lines and worsened 3 by assigned edit count. Reviewing only unresolved positions left 8 discrepant preview lines without a direct flag. Keep this exploratory.

## Word and line results

|Draft|Substitutions|Deletions|Insertions|Edits|WER|Entire written lines deleted|Edits allowing one compound spelling|
|---|---:|---:|---:|---:|---:|---:|---:|
|Qwen|13|1|9|23|9.39%|0|7|
|Cohere retained blocks|22|1|6|29|11.84%|0|21|
|Whisper|21|2|16|39|15.92%|0|29|
|Majority preview|16|1|10|27|11.02%|0|11|

Of 265 aligned columns, 232 had three supported matches, 10 favored the original by two votes, 19 were unresolved and 4 suggested changes (3 substitutions and 1 addition). Applying just one proposal at a time to the original for diagnosis reduced edits in 0 cases, left them unchanged in 0 and increased them in 4. These effects need not add linearly.

## Review cost and residual risk

Each row scores the named text. Alert counts are reference-line proxies. Replay is the union of padded audio intervals. Flags do not guarantee the relevant word will be audible.

|Text and cues|Discrepant lines|Flagged / 44|Caught|False alarms|Missed lines|Edits on missed lines|Cues|Replay seconds|Replay share|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Original with Qwen/Whisper differences|14|18|11|7|3|5|16|142.64|40.3%|
|Original with all conflicts|14|21|12|9|2|3|19|164.84|46.5%|
|Original with proposals and unresolved|14|16|9|7|5|7|15|137.50|38.8%|
|Original with unresolved only|14|13|8|5|6|8|12|122.84|34.7%|
|Preview with unresolved only|16|13|8|5|8|12|12|122.84|34.7%|
|Preview with proposals and unresolved|16|16|11|5|5|7|15|137.50|38.8%|
|Preview with all conflicts|16|21|14|7|2|3|19|164.84|46.5%|

On the unchanged original, proposals plus unresolved cues saved 5.14 seconds and caught two fewer discrepant lines relative to Qwen/Whisper differences. The widest three-way policy still left 2 discrepant original lines without a direct flag. A clean vote cannot prove correct words or reveal all shared omissions.

## Controls (separate recordings)

|Output|Words over guitar|Exact short-phrase occurrences|Exact repeated units|Repeated units within three substitutions|
|---|---:|---:|---:|---:|
|Qwen|0|1|2|2|
|Cohere|0|1|2|2|
|Whisper|0|0|1|2|
|Preview|0|1|2|2|

On the main song's exposed opening, Qwen returned 0 words, Cohere had state stop19, Whisper returned 4 words and the preview retained 0. The opening remains acoustically unverified. No stopped run cast a silence vote. See the [earlier non-speech analysis][4].

## Decision

Keep Qwen as the editable first draft. Do not replace words on majority alone. All four proposed changes increased strict reference edits in individual tests, and the combined preview remained four edits worse after allowing the previously specified compound spelling. The widest three-way policy caught one more discrepant original line than two-way review at the cost of two additional false alarms and 22.20 more seconds of playback. These results do not establish a general improvement. A separate written reference can account for much of the apparent error. Neither a spacing match nor a disagreement proves the sung wording.

This is a reporting-only correction to [revision 1](https://github.com/kaotickj/applied-computational-audio-research/tree/7c9a86ba6bd586340efc654e6b53fa6c0d6091aa/broadcast-station/experiments/GNB-CONSENSUS-01/revisions/0001). The first runner recorded decisions and scores before Python isolated mode prevented importing the report formatter. The report now loads the local formatter via an explicit directory. The results and scoring scripts are byte-identical to the first receipt. No recognizer, routing or scoring was rerun.

## Frozen comparison

Use the [ACAR paired qualification][1] and its 36 return states on matching samples. Qwen3-ASR 1.7B Q8_0 provides the unedited draft, Cohere Transcribe March 2026 Q8_0 and faster-whisper large-v3 int8 provide alternatives. All hear the same signal. None can validate their shared errors independently. The [earlier recovery test][2] provides unmodified text scoring and the [loop experiment][3] provides the repetition guard. This is an exploratory method developed here. The previous non-speech audit [4] informed the requirement to abstain on incomplete support.

1. In each consecutive block, align each alternative to the primary tokens using unit edit distance. Resolve ties backwards by diagonal, deletion, insertion. Align additional words within each primary gap in sequence. Do not collapse separate repetitions. Stop states and runs of three or more identical groups spanning nine or more words (periods 1–12) block automatic decisions in a window. A successful empty result supplies no positive word.
2. Require a valid Whisper interval and some vocal-stem energy. Look at 100 ms frames within the interval plus 150 ms each side, allowing a final frame of at least 50 ms. One frame above −45 dBFS suffices. This is a prespecified plausibility check on the existing HTDemucs separation, not an independently calibrated voice detector. Instrument leakage can satisfy it. The two mixed controls have no separate stem here, so their recognition outputs are diagnostic and can never trigger preview edits.
3. Keep unanimous words and two-way primary matches when supported. Preview an alternative only if both others support the same nonempty token and the signal check passes. All other columns stay unchanged and unresolved. The all-conflicts policy includes low-support unanimity. The Qwen/Whisper comparator flags pair disagreements or failed pair states without a signal requirement. Never automatically delete on a pair of gaps. Neither alignments nor previews alter any original.
4. For a flagged column use its Whisper interval, else bound it with adjacent valid anchors, extending to a block edge if necessary. Pad by two seconds within the block and merge overlaps. Duration is a single traversal of those intervals. It excludes seeking, correction, repeats and any search for omitted vocals outside the intervals. Whisper timing can be wrong. The cue count, listening cost and actual human effort are different quantities.
5. Freeze predictions and routing before consulting the official written sheet. Exclude square-bracket directions. Lowercase English words, preserving internal apostrophes. Score strict edits and the earlier one-compound sensitivity. Compare entire concatenated drafts including all block edges. For the line proxy assign inserted words to the preceding line, with initial insertions assigned to the first. An empty flagged position touches the nearest mapped words either side. Count a line as caught if at least one flagged column maps to it, even if it is a different word. Silent omissions without a corresponding hypothesis may escape. Count line improvements by net change in assigned edits. Test proposals individually against the original only after sealing. None of this information feeds routing.
6. For the guitar and short vocal controls count output words and exact target occurrences respectively. On another recording the owner confirmed that a line repeats twice. Count disjoint matches to the archived 13-word unit exactly and separately with up to three substitutions, without assuming every word is certified. Report stopped windows and repeats separately. No held-out generalization, listening validation or deployment claim.

Reproduction on equivalent private fixtures uses the accompanying vote.py, metrics.py and score.py with Python 3.11+. Call vote.checks() for synthetic invariants. For each block call decide(item, samples, stem) with signed mono PCM16 at 16 kHz, start and duration in seconds, Q and C dictionaries carrying text/status, and W containing segments with text and word/start/end records under words. Join the returned columns in time order. Use lines(sheet, rows, key, rule) for Q or M and pair, all3, changes or unresolved. Exact private inputs and the decisions remain local.

## Sources and attribution

- [1] [ACAR GNB-CONSENSUS-01-PAIR][1] supplied same-window decoding records, exact model revisions, original recognition software credits and prespecified policies.
- [2] [ACAR GNB-COHERE-RECOVERY-01][2] supplied the unchanged local draft, word and line scorer, and separated audio definitions.
- [3] [ACAR GNB-COHERE-LOOP-01][3] supplied the looping proxy and owner-reviewed controls.
- [4] [ACAR GNB-ASR-THANK-YOU-01][4] analyzed [Udgam Labs Hush-Bench](https://udgamlabs.com/blog/hush-bench) alongside [Barański et al., 2025](https://arxiv.org/abs/2501.11378) and motivated treating repeated responses as dependent evidence. These sources do not establish vocal absence here.
- [Demucs by Défossez and contributors](https://github.com/facebookresearch/demucs) supplied the earlier HTDemucs stem. No separation was rerun.
- Jay proposed consensus and provided the primary written reference and listening observations. ChatGPT and Codex assisted with method design, code, evaluation and reporting. All reported voting results are new ACAR analysis.

[1]: https://github.com/kaotickj/applied-computational-audio-research/tree/1e8ac65b99d8d575e469ded627d54b47c1555ded/broadcast-station/experiments/GNB-CONSENSUS-01-PAIR/revisions/0001
[2]: https://github.com/kaotickj/applied-computational-audio-research/tree/402f89e37fddf04ad022765dddfac253dfbe40b5/broadcast-station/experiments/GNB-COHERE-RECOVERY-01/revisions/0001
[3]: https://github.com/kaotickj/applied-computational-audio-research/tree/81cfeb6a4ebe9134921c6744f87983b841f25604/broadcast-station/experiments/GNB-COHERE-LOOP-01/revisions/0001
[4]: https://github.com/kaotickj/applied-computational-audio-research/blob/a18112a9a105a184e4f037d4915739eabe19d1a7/broadcast-station/experiments/GNB-ASR-THANK-YOU-01/revisions/0001/report.md
