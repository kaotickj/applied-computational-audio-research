# GNB-SING-19F-2C-1: FALCON acquisition qualification

## Scope

Acquire the pinned author-published English TIMIT checkpoint for private noncommercial research. Verify source and checkpoint identity, inspect serialization statically, and establish the source-derived native clock geometry [1–4].

The author publishes MIT weight metadata. This does not independently establish underlying training-corpus rights or commercial deployment rights.

No checkpoint deserialization, model loading, training-data acquisition, dependency installation, neural inference or production changes.

## Results

- complete: True
- source_identity_verified: True
- weight_identity_verified: True
- weight_sha256: a8f223c6ebdc56506a358ce74748b588c983ae68a53da45d9bd1ce7c1f3af016
- weight_bytes: 347332226
- acquisition_disposition: downloaded_verified
- runtime_qualified: False
- checkpoint_deserialized: False

## Limitations and next step

Static inspection is not safe-loading qualification. Use a separately qualified isolated loading path. No arbitrary allowlisting or unrestricted pickle execution. All subsequent neural inference must use the qualified ROCm GPU runtime and established shared GPU protocol.

The proposed head-only adapter must avoid the upstream dense alignment decoder, preserve raw class logits and native similarity evidence, and qualify native clocks without reference-fitted offsets.

No blind recognition acceptance or singing performance has been established.

Prospective blind recognition remains governed by at least 98% normalized accuracy and zero unsupported hallucinations or insertions.

AI assistance: ChatGPT.

## References

[1] Rousso, R., Cohen, E., and Keshet, J. (2026). FALCON: Fully Differentiable Neural Forced Alignment.

https://arxiv.org/abs/2606.25460

Independent speech acoustic reviewer candidate.
Speech performance is not singing validation.

[2] FALCON author source repository.

https://github.com/MLSpeech/FALCON/tree/3d6e3d876ebaf2472757720d92222d55dd7410f8

Pinned architecture and serialization review.


[3] FALCON author-published TIMIT checkpoint.

https://huggingface.co/MLSpeech/FALCON-weights/blob/b94a36298af110fd78a6083ca4108f2a288125f7/falcon_timit_english.pt

Checkpoint identity and MIT license metadata.
Underlying corpus agreement and operational rights have not been independently established.

[4] Garofolo et al. (1993). TIMIT Acoustic-Phonetic Continuous Speech Corpus, LDC93S1.

https://doi.org/10.35111/17gk-bn40

Original training-corpus provenance.
Corpus not acquired in this experiment.

