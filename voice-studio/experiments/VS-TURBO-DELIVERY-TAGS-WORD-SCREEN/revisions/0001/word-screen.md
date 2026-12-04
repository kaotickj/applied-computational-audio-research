# Turbo word screen

An offline whisper.cpp large-v3 quantized Vulkan check (Radeon RX 7600 XT) independently decoded all four saved clips from the [acoustic screen](https://github.com/kaotickj/applied-computational-audio-research/commit/03b0866e30f2244845ab8b17a72e05d1e723108d). No script was given to the recognizer.

- a_plain: Exact after case and punctuation normalization.
- a_tagged: Exact after case and punctuation normalization.
- b_plain: Exact after case and punctuation normalization.
- b_tagged: Exact after case and punctuation normalization.

An ASR transcript is a word-completeness proxy, not listening verification; recognition can miss omissions or alter phrasing. Not an estimate of WER or prosody. Raw transcripts and clips stay private. Method source: [whisper.cpp](https://github.com/ggml-org/whisper.cpp). AI assistance: ChatGPT.
