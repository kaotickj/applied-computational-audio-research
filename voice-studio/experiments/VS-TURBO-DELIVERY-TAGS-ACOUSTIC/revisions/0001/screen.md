# Turbo tag placement acoustic screen

Four one-call Chatterbox Turbo renders through distinct fresh ROCm worker sessions, matching startup seed 731, same model/runtime and local reference, temperature 0.8, no CPU fallback. This controls startup seed, not GPU determinism. No app defaults changed.

Plain/plain, tagged/plain and tagged/tagged used [narration] [dramatic] in that order. The two tagged-opening arms reuse identical opening PCM. All comparisons use straight concatenation without added silence, filters or gain changes.

| Arm | Duration (s) | Join (s) | Adjacent-sample jump (PCM16) | Join-adjacent quiet (ms) |
| --- | ---: | ---: | ---: | ---: |
| plain | 7.8 | 3.56 | 0 | 330 |
| opening_only | 9.28 | 5.04 | 0 | 460 |
| both | 9.84 | 5.04 | 1 | 510 |

Quiet proxy: 10 ms RMS blocks at −45 dBFS. Neither that nor the adjacent-sample jump establishes audible seam quality. Word completeness and listener ratings not yet adjudicated. One passage, voice and seed; no production or reliability claim.

References: [protocol audit](https://github.com/kaotickj/applied-computational-audio-research/commit/332a6a1a4d47f664b2472efe2cc99374753457dd), [pinned worker](https://github.com/kaotickj/plagues-voice-studio/blob/8cd727d6387592e733c184e411d388bb9afb400e/src/chatterbox_studio/rocm_child.py#L100), [Google Research long-form TTS evaluation](https://research.google/pubs/evaluating-long-form-text-to-speech-comparing-the-ratings-of-sentences-and-paragraphs/) (reason to retain full context alongside short excerpts). AI assistance: ChatGPT.
