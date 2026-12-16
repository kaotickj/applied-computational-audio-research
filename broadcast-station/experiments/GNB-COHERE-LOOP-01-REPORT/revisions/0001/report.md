# Repetition stops on sung audio, diagnostic findings

This addendum to [GNB-COHERE-LOOP-01](https://github.com/kaotickj/applied-computational-audio-research/tree/81cfeb6a4ebe9134921c6744f87983b841f25604/broadcast-station/experiments/GNB-COHERE-LOOP-01/revisions/0001) preserves its incomplete outcome. No new inference. All attempts used the installed Handy 0.10.1 batch route and Cohere Transcribe 03-2026 Q8. The source assignment and unmodified scoring package remain linked there. No change to the application.

## Why changing the stop setting is insufficient

The 48 historical full-recording attempts contained 32 repetition stops. Of those, 19 described three-token loops and 14 had logged at least one earlier completed chunk. Log entries alone do not establish the correctness or recoverability of earlier output. On three selected 40-second openings with prior early stops, all three default CPU attempts reproduced status 19. Changing only the per-process guard request on those inputs yielded no usable text. All three produced explicit 512-token truncation with status 18. The logs cannot establish the words behind that limit. Neither failure indicates whether vocals are present.

Two equal contiguous halves returned both responses for the two vocal-track openings. Each had an empty part. One returned a seven-word block seven times, accounting for all 49 words. The other returned 27 words with no flagged loop but lacks a paired word reference. Neither constitutes established recovery. On the instrumental-track opening, one half was empty and the other still stopped with status 19.

## Positive controls and limitations

The four-word sung phrase was exact, and the guitar-only clip returned zero words, both with and without the guard. All three conditions retained two exact occurrences of the 13-word proxy in the separate owner-confirmed repeat. The 39-word written ending produced 12 strict edits with default decoding and 8 with two contiguous halves. Substitutions, deletions and insertions changed from 8/4/0 to 7/0/1. A previously exposed compound spacing convention gave 11 and 6 edits. These are written-reference comparisons. The tested excerpt differs from a preselected earlier locator passage and is unsuitable for a direct engine ranking.

Keep the normal stop. Reject unconditional splitting and automatic replacement. A future recovery test should retain completed passages, localize failures, and require independent evidence before accepting apparent recoveries. A text-loop flag could reject a genuine refrain. No automatic deletion or full-song claims follow from this diagnostic.

## Receipt interpretation

The original cpu_bound_logged boolean searched for wording absent from this build. The verification table uses the actual selected CPU device and quoted bound backend diagnostic lines per call. Check returned backend and requested device for successful JSON, hash every stderr and response against its original receipt, and distinguish explicit status 18 and a 512-token warning from generic failures. Session data is private. The original terminal output, missing results and metadata remain unchanged. Model checksum 931916663432fd895423a4291a8400221802b288967ca2d435fc5e3141c9e71e, executable c14fd6fe63b89467b6c6ebcbd4b01b049a95b630a1a21b118e70a1706558e867 and transcribe library 640e42b7797bc442320fbe4adfbfa653e09b842661b90db5e9c460a568abe779 are SHA-256 values of local files. AI assistance from ChatGPT and Codex for design, implementation and reporting.
