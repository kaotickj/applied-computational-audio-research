# Three-part Bark thread: perceived speaker change despite direct PCM joins

Follow-up to ACAR #42 and the [verified three-part engineering run](https://github.com/kaotickj/applied-computational-audio-research/commit/950ce110b5cc8269ea8ec5b92bd3ad229163378b).

In informal owner listening, the second segment (starting at 6.107 s) sounded markedly unlike the first, with a perceived feminine quality. This is a listener description of the change, not a speaker identity or gender determination, a pitch measurement, an independent rating, or a test of causality.

The three emitted PCM segments were concatenated sample-for-sample with zero inserted frames. Thus the reported shift cannot be explained by an added bridge or inserted filler. The run has no matched fixed-history arm for this passage; it cannot isolate carried history as the cause, estimate how often the shift occurs, or compare failure rates. Do not promote this carried-history configuration as the default. A fixed-history stock preset on the same short passage would supply a useful next control before further tuning.

Source recordings, generated audio, prompts and identifying references remain local. Informal listening: project owner. Curation: ChatGPT.
