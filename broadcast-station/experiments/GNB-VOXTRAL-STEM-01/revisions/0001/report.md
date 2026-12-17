# Whole-track Voxtral on an existing isolated vocal

ACAR issue 46 · GNB-VOXTRAL-STEM-01 · 17 December 2026 Eastern

|Method|Substitutions|Deletions|Insertions|Edits / 245|1 − WER|Entire reference lines deleted|
|---|---:|---:|---:|---:|---:|---:|
|Voxtral (strict)|33|3|73|109|55.51%|0|
|Previous Qwen (strict)|13|1|9|23|90.61%|0|
|Voxtral (sensitivity)|26|3|66|95|61.22%|0|
|Previous Qwen (sensitivity)|5|1|1|7|97.14%|0|

Allowing the established compound spelling, the difference in edits (Voxtral minus Qwen) was +88. Voxtral took 44.598 seconds for inference and 48.22 seconds under supervision. Both exclude the earlier separation. The repetition diagnostic found 0 qualifying cycles in its longest detected run. It cannot rule out an invented extra line or certify a sung repeat.

## Method

Jay requested a direct test of the [November 24 Voxtral result][1] on the exposed song from [the three-model comparison][2]. We adopted its Handy Voxtral Mini 3B 2507 Q8_0 model, Vulkan device and one full-file invocation. The earlier benchmark combined separate lead and backing tracks supplied by the generator. No such pair was available here. We used the previously prepared HTDemucs vocal estimate from the verified catalog recording [3]. This is a practical transfer test rather than an exact reproduction of stem acquisition.

Check the source, stem and 16 kHz mono signed PCM archive against retained hashes. Recreate the PCM conversion and require sample equality with the concatenation of the nine previous windows. Use the full existing file, including silent regions. Verify locally cached [Voxtral weights][4] by SHA-256. In a private profile use [Handy][5] with --transcribe-file, --model, --device-index and --json, retaining default internal segmentation. Use one request only with no text prompts, alternate engine or automatic retry. Preserve raw output locally and check backend, model and duration before scoring. The retained [Qwen comparison][2] used CPU Q8_0 and nine separate calls. Input samples match, while device, chunk boundaries and recognizer differ. This comparison cannot attribute the result to model choice alone.

Freeze the response before opening the owner-provided lyric sheet. Use the earlier 245-word, 44-line reference with bracketed directions removed. Apply the unchanged [ACAR scorer][2] strictly and with the single previously specified split-versus-joined compound. Neither version rewrites the transcript. Use score.py with reference and prediction files and, for the second pass, the pre-existing one-entry JSON spelling map. The loop check in metrics.py looks for at least three adjacent equal blocks of one to twelve tokens with at least nine total tokens. Compare edit counts with the existing fixed baseline. The research target requires at least 98% normalized agreement, zero insertions and no unsupported content. Written discrepancies cannot independently establish what was sung. No timing evaluation, publication of private media or lyrics, software changes or recommendation to switch engines on one example.

## Attribution

- [1] [Broadcast Studio lyric recognition development handoff, November 24, 2026][1]. Earlier 98.26% result and complete-file Voxtral protocol. Different song and reference.
- [2] [ACAR GNB-CONSENSUS-01, revision 2][2]. Same recording, aggregate baseline, frozen compound sensitivity, editing and loop metrics.
- [3] [ACAR GNB-COHERE-RECOVERY-01][3] documents the previous preparation. The [Demucs project](https://github.com/facebookresearch/demucs) supplied the original separation method.
- [4] [Handy Computer, Voxtral Mini 3B GGUF at the deployed revision][4]. Quantization of [Mistral AI Voxtral Mini 3B 2507](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507).
- [5] [Handy][5] provided the local recognition command. Jay supplied the lyrics and suggested the test. ChatGPT and Codex assisted with implementation, verification and reporting. The new measurements are ACAR's work.

[1]: https://github.com/kaotickj/applied-computational-audio-research/blob/0f4a8638f42bc6b3e13e72bd5ad5a69de92a885b/broadcast-station/experiments/RECOVERED-CONTROLS-ARCHIVES-1/revisions/0001/evidence/15683c3a0e35c42e3ada1a20a2c1ff52c898f1d4d2d31352222678bed783bc37.md
[2]: https://github.com/kaotickj/applied-computational-audio-research/tree/24421ec77aab07137b38a9677ad569bf18151055/broadcast-station/experiments/GNB-CONSENSUS-01/revisions/0002
[3]: https://github.com/kaotickj/applied-computational-audio-research/tree/402f89e37fddf04ad022765dddfac253dfbe40b5/broadcast-station/experiments/GNB-COHERE-RECOVERY-01/revisions/0001
[4]: https://huggingface.co/handy-computer/Voxtral-Mini-3B-2507-gguf/tree/5690205813042c07cbaa86d2a9dcc585fcd31304
[5]: https://github.com/cjpais/Handy
