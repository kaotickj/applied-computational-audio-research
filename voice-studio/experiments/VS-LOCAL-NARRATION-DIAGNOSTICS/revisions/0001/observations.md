# Local narration diagnostics: reference conditioning, pronunciation, and Bark continuity

ACAR VS-PUBLIC-02, [issue 42](https://github.com/kaotickj/applied-computational-audio-research/issues/42). Retrospective, exploratory evidence from the application work, not a benchmark or a release decision. Research direction and informal listening observations: project owner. Diagnostics and curation: ChatGPT.

## Measured workflow results

- **Qwen3-TTS 0.6B Base, Vulkan:** One paragraph used the same model file, executable, target text, exact same reference source, transcript, and seed. The preset path passed the original stereo reference; the generic path used a 24 kHz mono conversion. Raw playback durations were 11.68 and 12.56 s, with 3 and 4 internal quiet runs of at least 300 ms under the same RMS method. This is one controlled pair with no independent repetitions. It does not establish preferred delivery, which channel or resampling change mattered, or that the effect generalizes.
- **Exact reference transcript:** Held the original audio, seed and synthesis settings fixed; reused the earlier raw control. Updating the reference transcript changed output duration from 11.68 to 12.48 s; the gap count remained 3. The owner still heard an acronym error. The private transcript is not included.
- **Pronunciation probe:** On one short line with two occurrences of the same acronym, the hyphenated and dotted forms lasted 3.60 and 4.24 s. The dotted version produced an internal quiet interval of 1.02 s. Gap duration does not establish which phonemes were articulated. The owner later reported that the hyphenated form sounded right in a separate Voice Studio render. No general pronunciation rule or quantitative accuracy claim follows.
- **Bark Large reference conversion:** Two private authorized recordings were converted on ROCm with HuBERT layer 9, a GitMylo semantic quantizer and EnCodec 24 kHz at 6 kbps. Valid Bark token shapes/rates and successful GPU synthesis were checked. The short samples lasted 4.68 and 5.04 s and were not generation-seed controlled. In the longer same-passage comparison, both 2-segment renders used the same run seed and stock fixed-history policy. Durations were 27.913 and 24.873 s, in playback order. Comparison copies were loudness-matched with endings untrimmed. No clips, generated speech, prompt tokens, hashes of voice material or identifying reference labels are included.

## Owner listening notes, not objective scores

- Short Bark samples had natural cadence but both sounded rougher than expected; an extra sound was heard at an ending.
- The longer reads still sounded natural overall. The roughness was especially noticeable in the reference that does not normally sound gravelly. A clear voice change at a join was heard in the first longer read.
- This is one informed, non-blind listener and a small set of passages. No speech correctness, voice-similarity, absolute naturalness or SOTA claim is made. Source/decoder audio differences and phoneme-level locations have not been independently adjudicated.
- Next controlled checks: use the same opening waveform on both sides of a fixed-vs-carried history comparison, and test a codec-only round trip on the naturally smoother reference. Treat cadence, speaker continuity, unwanted tail sounds and voice quality as separate criteria.

## Implementation references

- [Suno Bark history prompt format](https://github.com/suno-ai/bark/blob/main/bark/assets/prompts/readme.md)
- [GitMylo HuBERT quantizer](https://github.com/gitmylo/bark-voice-cloning-HuBERT-quantizer)
- [Hugging Face Transformers Bark implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/bark/modeling_bark.py)
- Prior, separate fixed-history experiment: [verified archival result](https://github.com/kaotickj/applied-computational-audio-research/commit/4812f5c389357a9774bcf2eac7a5b0ce7149ee8d). The two private references and passages above are not the synthetic-reference case in that experiment.
