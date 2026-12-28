# Would another recognizer change which chunks get reviewed?

VS-MULTI-REVIEW-01 · exploratory saved-audio pilot · executed · 28 December 2026

Kaotick Jay, ACAR. Codex assisted with design, literature, implementation, analysis and reporting. The operator develops Voice Studio. No independent listening or product release is claimed.

## Decision

Across 8 of 8 chunks with both outputs, the two families returned identical normalized transcripts on 2. The strict two-family rule nominated 1 for a possible retry, sent 6 straight to listening and left 1 without a flag. These decisions concern screening alone. No audio was regenerated or replaced.

The two archived conditions use different history. There are **zero matched same-setting retry pairs**. Neither a gain in speech quality nor a reduction in hands-on editing time is identified. Keep original takes and investigate disagreements before automating replacement.

## What each recognizer returned

Each rate measures disagreement with the intended script. The same four scripted chunks occur twice. Counts are descriptive. Only one passage family is available, so a population interval would be misleading.

| Subset | Family | Returned | Exact | S | D | I | N | WER | 1 − WER | Wall s | RTF | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | W | 8/8 | 1 | 3 | 80 | 1 | 138 | 60.87% | 39.13% | 16.1759 | 0.1657 | 607.5 |
| all | Q | 8/8 | 2 | 10 | 70 | 1 | 138 | 58.70% | 41.30% | 104.8815 | 1.0746 | 3542.5 |
| U | W | 4/4 | 1 | 3 | 11 | 1 | 69 | 21.74% | 78.26% | 12.2079 | 0.2793 | 607.5 |
| U | Q | 4/4 | 2 | 1 | 11 | 1 | 69 | 18.84% | 81.16% | 54.8202 | 1.2543 | 3522.5 |
| F | W | 4/4 | 0 | 0 | 69 | 0 | 69 | 100.00% | 0.00% | 3.9681 | 0.0736 | 607.3 |
| F | Q | 4/4 | 0 | 9 | 59 | 0 | 69 | 98.55% | 1.45% | 50.0613 | 0.9289 | 3542.5 |

U uses no conditioning history. F uses fixed synthetic history. W is faster-whisper small.en. Q is Qwen3-ASR 0.6B. Failures count as empty for scoring and force human review. Time includes cold process startup and decoding, excluding common preparation. Peak is maximum reported RSS per successful worker. No GPU was exposed to either worker.

## Review burden on identical audio

| Rule | Clear | Listen now | Retry candidates | Flagged audio s | ASR calls planned | ASR wall s |
|---|---:|---:|---:|---:|---:|---:|
| all | 0 | 8 | 0 | 97.6 | 0 | 0 |
| W | 1 | 1 | 6 | 85.7067 | 8 | 16.1759 |
| Q | 2 | 1 | 5 | 76.24 | 8 | 104.8815 |
| dual | 1 | 6 | 1 | 85.7067 | 16 | 121.0575 |
| cascade | 1 | 6 | 1 | 85.7067 | 14 | 94.8301 |

The all-listen baseline covers the eight dry speech segments, excluding inserted gaps. Flagged audio includes potential retries. Listening in context, adjudication, synthesis, restarts and edits add work outside this proxy. The cascade reuses measured calls. Its totals are a replay, never a second timed run.

The cascade would leave these dual-review flags unseen — none. A disagreement cannot identify which transcript, if either, is right.

## Segment audit

| Chunk | Seconds | Longest quiet ms | Rail samples | W S/D/I | Q S/D/I | Pair | Dual action |
|---|---:|---:|---:|---|---|---|---|
| U1 | 9.467 | 1290 | 0 | 1/0/0 | 0/0/0 | different | listen |
| U2 | 8.427 | 760 | 0 | 0/0/1 | 0/0/1 | same | retry |
| U3 | 11.893 | 2000 | 0 | 0/0/0 | 0/0/0 | same | clear |
| U4 | 13.92 | 9570 | 0 | 2/11/0 | 1/11/0 | different | listen |
| F1 | 10.213 | 10 | 0 | 0/16/0 | 3/13/0 | different | listen |
| F2 | 13.747 | 0 | 0 | 0/17/0 | 1/16/0 | different | listen |
| F3 | 14.987 | 0 | 0 | 0/17/0 | 1/15/0 | different | listen |
| F4 | 14.947 | 0 | 0 | 0/19/0 | 4/15/0 | different | listen |

Both takes have three verified 180 ms digital gaps. Including adjacent low-energy blocks, join quiet ranged from 180 to 10100 ms. This does not measure intended pauses or audible defects.

Direct listening alerts from the physical checks — U4. No listener labels were used. False accepts, false rejects, unsupported speech, identity, prosody, preference and newly introduced defects remain unmeasured. Small edit counts cannot certify any of them.

## Evidence and next step

Cold ASR calls total 121.06 s over 97.60 s of dry audio. Wall time through scoring including integrity checks, slicing and common conversion was 124.77 s. Failures and skipped calls are explicit in [the results](results.json).

Prediction manifest SHA-256 `916314db4efcbeda6d4140862e9e6d448c1c2e7ba99ea78576bf2c10344dd30e`. See [frozen protocol, research basis and next pilot](protocol.md), [file identities](pins.json), [signal diagnostics](acoustics.json) and [frozen predictions by hash](predictions.json). The next experiment needs matched retakes, separate character and language strata, human adjudication and full-context listening. Preserve whole passages for independent testing.

No application change is needed for this isolated research. Private recordings, references, predictions, runtime locations and logs remain local.
