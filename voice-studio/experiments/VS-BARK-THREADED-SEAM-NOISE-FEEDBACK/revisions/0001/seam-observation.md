# Three-part Bark thread: separate report of audible seam noise

Follow-up to ACAR #42 and the [verified direct-PCM engineering run](https://github.com/kaotickj/applied-computational-audio-research/commit/950ce110b5cc8269ea8ec5b92bd3ad229163378b).

The owner clarified that a noise was audible at a join, in addition to the perceived voice change in the second segment. These are separate listening observations. The assembly inserted no frames, but a sample-exact hard cut can still create an audible transient. The measured adjacent-sample jumps were 6,343 and 3,917 PCM16 counts at the two joins (6.107 and 11.253 s). They make a hard-cut transient plausible, but do not determine whether the audible noise arose from the cut or from generated audio next to it.

A short edge-fade versus unmodified PCM comparison on this saved render could test seam noise without more inference. That would not test whether the speaker identity stayed consistent. No hardware use, rerender, repair or app change was performed for this report. Audio and references remain local. Informal listening: project owner. Curation: ChatGPT.
